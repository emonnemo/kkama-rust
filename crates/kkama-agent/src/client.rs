use futures::StreamExt;
use reqwest::Client;
use serde_json::{Value, json};
use std::time::Duration;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

#[derive(Debug, Clone, Default)]
pub struct ServerInfo {
    pub model: Option<String>,
    pub device: Option<String>,
    pub max_ctx: Option<usize>,
    pub cached_tokens: Option<usize>,
    pub reachable: bool,
}

#[derive(Debug, Clone, Default)]
pub struct UsageStats {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
    pub cached_tokens: Option<usize>,
    pub max_ctx: Option<usize>,
    pub prompt_tps: Option<f64>,
    pub decode_tps: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone)]
pub struct LlmReply {
    pub reasoning: String,
    pub content: String,
    pub tool_calls: Vec<ParsedToolCall>,
    pub usage: Option<UsageStats>,
}

#[derive(Debug, Clone)]
pub enum StreamDeltaEvent {
    Reasoning(String),
    Content(String),
}

#[derive(Debug)]
pub enum LlmError {
    Cancelled,
    Failed(String),
}

#[derive(Debug, Clone)]
pub struct RequestParams {
    pub model: String,
    pub temp: f32,
    pub max_tokens: usize,
    pub repeat_penalty: f32,
    pub thinking: bool,
}

#[derive(Clone)]
pub struct LlmClient {
    http: Client,
    base_url: String,
    api_key: String,
}

impl LlmClient {
    pub fn new(base_url: String, api_key: String) -> Result<Self, String> {
        let http = Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .build()
            .map_err(|e| format!("failed to build HTTP client: {e}"))?;
        let base_url = base_url.trim_end_matches('/').to_string();
        Ok(Self {
            http,
            base_url,
            api_key,
        })
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub fn is_local(&self) -> bool {
        let lower = self.base_url.to_ascii_lowercase();
        lower.starts_with("http://127.0.0.1")
            || lower.starts_with("http://localhost")
            || lower.starts_with("http://0.0.0.0")
            || lower.starts_with("http://[::1]")
    }

    fn server_root(&self) -> String {
        if let Some(stripped) = self.base_url.strip_suffix("/v1") {
            stripped.to_string()
        } else {
            self.base_url.clone()
        }
    }

    /// Best-effort probe of `/health` (kkama-rust / llama-server) and `/v1/models`.
    pub async fn probe_server(&self) -> ServerInfo {
        let mut info = ServerInfo::default();

        // 1. Try /health (kkama-rust exposes model, device, max_ctx, cached_tokens)
        let health_url = format!("{}/health", self.server_root());
        if let Ok(resp) = self
            .http
            .get(&health_url)
            .timeout(Duration::from_secs(2))
            .send()
            .await
        {
            if resp.status().is_success() {
                info.reachable = true;
                if let Ok(v) = resp.json::<Value>().await {
                    info.model = v.get("model").and_then(|x| x.as_str()).map(str::to_string);
                    info.device = v.get("device").and_then(|x| x.as_str()).map(str::to_string);
                    info.max_ctx = v
                        .get("max_ctx")
                        .and_then(|x| x.as_u64())
                        .map(|n| n as usize);
                    info.cached_tokens = v
                        .get("cached_tokens")
                        .and_then(|x| x.as_u64())
                        .map(|n| n as usize);
                }
            }
        }

        // 2. Fallback to /props for n_ctx (llama-server exposes context size here)
        if info.max_ctx.is_none() {
            let props_url = format!("{}/props", self.server_root());
            if let Ok(resp) = self
                .http
                .get(&props_url)
                .timeout(Duration::from_secs(2))
                .send()
                .await
            {
                if resp.status().is_success() {
                    info.reachable = true;
                    if let Ok(v) = resp.json::<Value>().await {
                        info.max_ctx = v
                            .get("default_generation_settings")
                            .and_then(|g| g.get("n_ctx"))
                            .or_else(|| v.get("n_ctx"))
                            .and_then(|x| x.as_u64())
                            .map(|n| n as usize);
                    }
                }
            }
        }

        // 3. Fallback to /v1/models for model name if /health didn't report one
        if info.model.is_none() {
            if let Ok(models) = self.list_models().await {
                info.reachable = true;
                if let Some(first) = models.into_iter().next() {
                    info.model = Some(first);
                }
            }
        }

        info
    }

    pub async fn list_models(&self) -> Result<Vec<String>, String> {
        let url = format!("{}/models", self.base_url);
        let resp = self
            .http
            .get(&url)
            .bearer_auth(&self.api_key)
            .timeout(Duration::from_secs(5))
            .send()
            .await
            .map_err(|e| format!("failed to query {url}: {e}"))?;

        if !resp.status().is_success() {
            return Err(format!("GET {url} returned {}", resp.status()));
        }
        let v: Value = resp
            .json()
            .await
            .map_err(|e| format!("invalid /models JSON: {e}"))?;
        let mut out = Vec::new();
        if let Some(arr) = v.get("data").and_then(|x| x.as_array()) {
            for item in arr {
                if let Some(id) = item.get("id").and_then(|x| x.as_str()) {
                    out.push(id.to_string());
                }
            }
        }
        Ok(out)
    }

    pub async fn chat_stream(
        &self,
        params: &RequestParams,
        messages: &[Value],
        tools: &[Value],
        delta_tx: mpsc::UnboundedSender<StreamDeltaEvent>,
        cancel: CancellationToken,
    ) -> Result<LlmReply, LlmError> {
        let url = format!("{}/chat/completions", self.base_url);

        let mut payload = json!({
            "model": params.model,
            "messages": messages,
            "temperature": params.temp,
            "max_tokens": params.max_tokens,
            "stream": true,
            "stream_options": { "include_usage": true },
        });
        if !tools.is_empty() {
            payload["tools"] = Value::Array(tools.to_vec());
        }
        if self.is_local() {
            payload["repeat_penalty"] = json!(params.repeat_penalty);
            payload["enable_thinking"] = json!(params.thinking);
        }

        let send_fut = self
            .http
            .post(&url)
            .bearer_auth(&self.api_key)
            .header("Accept", "text/event-stream")
            .json(&payload)
            .send();

        let resp = tokio::select! {
            _ = cancel.cancelled() => return Err(LlmError::Cancelled),
            res = send_fut => res.map_err(|e| {
                LlmError::Failed(format!("failed to connect to {url}: {e}"))
            })?,
        };

        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            return Err(LlmError::Failed(format!(
                "HTTP {} from {}: {}",
                status,
                url,
                body.trim()
            )));
        }

        let is_sse = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .map(|s| s.to_ascii_lowercase().contains("text/event-stream"))
            .unwrap_or(false);

        if !is_sse {
            let body = tokio::select! {
                _ = cancel.cancelled() => return Err(LlmError::Cancelled),
                res = resp.text() => res.map_err(|e| LlmError::Failed(e.to_string()))?,
            };
            return parse_non_streaming_response(&body, &delta_tx);
        }

        let mut byte_stream = resp.bytes_stream();
        let mut line_buf = String::new();
        let mut raw_pending: Vec<u8> = Vec::new();

        let mut reasoning = String::new();
        let mut content = String::new();
        let mut tool_calls: Vec<ParsedToolCall> = Vec::new();
        let mut usage: Option<UsageStats> = None;
        let mut splitter = ThinkSplitter::new();

        loop {
            let next_chunk = tokio::select! {
                _ = cancel.cancelled() => return Err(LlmError::Cancelled),
                item = byte_stream.next() => item,
            };

            let Some(chunk_res) = next_chunk else {
                break;
            };
            let chunk = chunk_res.map_err(|e| LlmError::Failed(format!("stream read error: {e}")))?;
            raw_pending.extend_from_slice(&chunk);

            // Decode valid UTF-8 prefix safely across chunk boundaries
            let valid_up_to = match std::str::from_utf8(&raw_pending) {
                Ok(_) => raw_pending.len(),
                Err(e) => e.valid_up_to(),
            };
            if valid_up_to > 0 {
                let s = std::str::from_utf8(&raw_pending[..valid_up_to]).unwrap_or("");
                line_buf.push_str(s);
                raw_pending.drain(..valid_up_to);
            }

            while let Some(nl_idx) = line_buf.find('\n') {
                let line = line_buf[..nl_idx].trim_end_matches('\r').to_string();
                line_buf.drain(..=nl_idx);

                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let Some(data) = trimmed.strip_prefix("data:") else {
                    continue;
                };
                let data = data.trim();
                if data == "[DONE]" {
                    flush_splitter(&mut splitter, &mut reasoning, &mut content, &delta_tx);
                    return Ok(LlmReply {
                        reasoning,
                        content,
                        tool_calls,
                        usage,
                    });
                }

                let Ok(v) = serde_json::from_str::<Value>(data) else {
                    continue;
                };

                if let Some(u) = parse_usage_timings(&v) {
                    usage = Some(u);
                }

                let delta = &v["choices"][0]["delta"];
                if let Some(rc) = delta
                    .get("reasoning_content")
                    .or_else(|| delta.get("reasoning"))
                    .and_then(|x| x.as_str())
                {
                    if !rc.is_empty() {
                        reasoning.push_str(rc);
                        let _ = delta_tx.send(StreamDeltaEvent::Reasoning(rc.to_string()));
                    }
                }

                if let Some(c) = delta.get("content").and_then(|x| x.as_str()) {
                    if !c.is_empty() {
                        for ev in splitter.push(c) {
                            match &ev {
                                StreamDeltaEvent::Reasoning(r) => reasoning.push_str(r),
                                StreamDeltaEvent::Content(t) => content.push_str(t),
                            }
                            let _ = delta_tx.send(ev);
                        }
                    }
                }

                if let Some(tcs) = delta.get("tool_calls").and_then(|x| x.as_array()) {
                    for tc in tcs {
                        let idx = tc.get("index").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                        while tool_calls.len() <= idx {
                            tool_calls.push(ParsedToolCall {
                                id: format!("call_{}", tool_calls.len()),
                                name: String::new(),
                                arguments: String::new(),
                            });
                        }
                        if let Some(id) = tc.get("id").and_then(|x| x.as_str()) {
                            if !id.is_empty() {
                                tool_calls[idx].id = id.to_string();
                            }
                        }
                        if let Some(name) = tc["function"].get("name").and_then(|x| x.as_str()) {
                            tool_calls[idx].name.push_str(name);
                        }
                        if let Some(a) = tc["function"].get("arguments").and_then(|x| x.as_str()) {
                            tool_calls[idx].arguments.push_str(a);
                        }
                    }
                }
            }
        }

        flush_splitter(&mut splitter, &mut reasoning, &mut content, &delta_tx);
        Ok(LlmReply {
            reasoning,
            content,
            tool_calls,
            usage,
        })
    }
}

fn flush_splitter(
    splitter: &mut ThinkSplitter,
    reasoning: &mut String,
    content: &mut String,
    delta_tx: &mpsc::UnboundedSender<StreamDeltaEvent>,
) {
    for ev in splitter.finish() {
        match &ev {
            StreamDeltaEvent::Reasoning(r) => reasoning.push_str(r),
            StreamDeltaEvent::Content(t) => content.push_str(t),
        }
        let _ = delta_tx.send(ev);
    }
}

fn parse_non_streaming_response(
    body: &str,
    delta_tx: &mpsc::UnboundedSender<StreamDeltaEvent>,
) -> Result<LlmReply, LlmError> {
    let v: Value =
        serde_json::from_str(body).map_err(|e| LlmError::Failed(format!("bad JSON: {e}")))?;
    let msg = &v["choices"][0]["message"];
    let mut reasoning = msg
        .get("reasoning_content")
        .or_else(|| msg.get("reasoning"))
        .and_then(|x| x.as_str())
        .unwrap_or("")
        .to_string();
    if !reasoning.is_empty() {
        let _ = delta_tx.send(StreamDeltaEvent::Reasoning(reasoning.clone()));
    }

    let mut content = String::new();
    if let Some(c) = msg.get("content").and_then(|x| x.as_str()) {
        let mut splitter = ThinkSplitter::new();
        for ev in splitter.push(c).into_iter().chain(splitter.finish()) {
            match &ev {
                StreamDeltaEvent::Reasoning(r) => reasoning.push_str(r),
                StreamDeltaEvent::Content(t) => content.push_str(t),
            }
            let _ = delta_tx.send(ev);
        }
    }

    let mut tool_calls = Vec::new();
    if let Some(tcs) = msg.get("tool_calls").and_then(|x| x.as_array()) {
        for (i, tc) in tcs.iter().enumerate() {
            tool_calls.push(ParsedToolCall {
                id: tc
                    .get("id")
                    .and_then(|x| x.as_str())
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("call_{i}")),
                name: tc["function"]["name"].as_str().unwrap_or("").to_string(),
                arguments: match &tc["function"]["arguments"] {
                    Value::String(s) => s.clone(),
                    other => serde_json::to_string(other).unwrap_or_else(|_| "{}".into()),
                },
            });
        }
    }

    let usage = parse_usage_timings(&v);
    Ok(LlmReply {
        reasoning,
        content,
        tool_calls,
        usage,
    })
}

fn parse_usage_timings(v: &Value) -> Option<UsageStats> {
    let usage_obj = v.get("usage").filter(|u| u.is_object());
    let timings_obj = v.get("timings").filter(|t| t.is_object());
    if usage_obj.is_none() && timings_obj.is_none() {
        return None;
    }

    let prompt_tokens = usage_obj
        .and_then(|u| u.get("prompt_tokens"))
        .and_then(|x| x.as_u64())
        .unwrap_or(0) as usize;
    let completion_tokens = usage_obj
        .and_then(|u| u.get("completion_tokens"))
        .and_then(|x| x.as_u64())
        .unwrap_or(0) as usize;
    let total_tokens = usage_obj
        .and_then(|u| u.get("total_tokens"))
        .and_then(|x| x.as_u64())
        .map(|n| n as usize)
        .unwrap_or(prompt_tokens + completion_tokens);

    let cached_tokens = timings_obj
        .and_then(|t| t.get("cached_tokens").or_else(|| t.get("cache_n")))
        .and_then(|x| x.as_u64())
        .map(|n| n as usize)
        .or_else(|| {
            usage_obj
                .and_then(|u| u.get("prompt_tokens_details"))
                .and_then(|d| d.get("cached_tokens"))
                .and_then(|x| x.as_u64())
                .map(|n| n as usize)
        });

    let max_ctx = timings_obj
        .and_then(|t| t.get("max_ctx"))
        .and_then(|x| x.as_u64())
        .map(|n| n as usize);

    let prompt_tps = timings_obj
        .and_then(|t| t.get("prompt_per_second"))
        .and_then(|x| x.as_f64());
    let decode_tps = timings_obj
        .and_then(|t| t.get("predicted_per_second"))
        .and_then(|x| x.as_f64());

    Some(UsageStats {
        prompt_tokens,
        completion_tokens,
        total_tokens,
        cached_tokens,
        max_ctx,
        prompt_tps,
        decode_tps,
    })
}

/// Incrementally separates inline `<think>...</think>` spans from normal assistant content,
/// safely handling tags split across SSE chunk boundaries.
struct ThinkSplitter {
    in_think: bool,
    pending: String,
}

impl ThinkSplitter {
    fn new() -> Self {
        Self {
            in_think: false,
            pending: String::new(),
        }
    }

    fn push(&mut self, chunk: &str) -> Vec<StreamDeltaEvent> {
        self.pending.push_str(chunk);
        let mut events = Vec::new();

        loop {
            let tag = if self.in_think { "</think>" } else { "<think>" };
            if let Some(pos) = self.pending.find(tag) {
                let before = self.pending[..pos].to_string();
                self.pending.drain(..pos + tag.len());
                if !before.is_empty() {
                    events.push(if self.in_think {
                        StreamDeltaEvent::Reasoning(before)
                    } else {
                        StreamDeltaEvent::Content(before)
                    });
                }
                self.in_think = !self.in_think;
                continue;
            }

            // Hold back any trailing prefix that could be the start of `tag`
            let hold = longest_tag_prefix_suffix(&self.pending, tag);
            let emit_len = self.pending.len().saturating_sub(hold);
            if emit_len > 0 {
                let emit = self.pending[..emit_len].to_string();
                self.pending.drain(..emit_len);
                events.push(if self.in_think {
                    StreamDeltaEvent::Reasoning(emit)
                } else {
                    StreamDeltaEvent::Content(emit)
                });
            }
            break;
        }
        events
    }

    fn finish(&mut self) -> Vec<StreamDeltaEvent> {
        if self.pending.is_empty() {
            return Vec::new();
        }
        let rest = std::mem::take(&mut self.pending);
        vec![if self.in_think {
            StreamDeltaEvent::Reasoning(rest)
        } else {
            StreamDeltaEvent::Content(rest)
        }]
    }
}

fn longest_tag_prefix_suffix(haystack: &str, tag: &str) -> usize {
    let max_check = haystack.len().min(tag.len().saturating_sub(1));
    for len in (1..=max_check).rev() {
        if haystack.is_char_boundary(haystack.len() - len)
            && haystack.ends_with(&tag[..len])
        {
            return len;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn think_splitter_handles_split_tags() {
        let mut sp = ThinkSplitter::new();
        let mut r = String::new();
        let mut c = String::new();
        for piece in ["Hel", "lo <thi", "nk>plan", "ning</thi", "nk> world!"] {
            for ev in sp.push(piece) {
                match ev {
                    StreamDeltaEvent::Reasoning(s) => r.push_str(&s),
                    StreamDeltaEvent::Content(s) => c.push_str(&s),
                }
            }
        }
        for ev in sp.finish() {
            match ev {
                StreamDeltaEvent::Reasoning(s) => r.push_str(&s),
                StreamDeltaEvent::Content(s) => c.push_str(&s),
            }
        }
        assert_eq!(r, "planning");
        assert_eq!(c, "Hello  world!");
    }
}
