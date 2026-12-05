use crate::engine::{InferenceEngine, RecurrentCheckpoint};
use crate::sampler::{Sampler, StopFilter};
use crate::tokenizer::{ChatTurn, ToolCallRef, Tokenizer};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum ContentField {
    Text(String),
    Parts(Vec<ContentPart>),
}

#[derive(Debug, Deserialize)]
struct ContentPart {
    #[serde(rename = "type")]
    kind: Option<String>,
    text: Option<String>,
}

impl ContentField {
    fn into_text(self) -> String {
        match self {
            ContentField::Text(s) => s,
            ContentField::Parts(parts) => parts
                .into_iter()
                .filter_map(|p| {
                    if p.kind.as_deref().unwrap_or("text") == "text" {
                        p.text
                    } else {
                        None
                    }
                })
                .collect::<Vec<_>>()
                .join(""),
        }
    }
}

#[derive(Debug, Deserialize)]
struct ToolCallFunctionIn {
    name: String,
    #[serde(default)]
    arguments: Value,
}

#[derive(Debug, Deserialize)]
struct ToolCallIn {
    function: ToolCallFunctionIn,
}

#[derive(Debug, Deserialize)]
struct ChatMessageIn {
    role: String,
    #[serde(default)]
    content: Option<ContentField>,
    #[serde(default)]
    tool_calls: Option<Vec<ToolCallIn>>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum StopParam {
    One(String),
    Many(Vec<String>),
}

impl StopParam {
    fn into_vec(self) -> Vec<String> {
        match self {
            StopParam::One(s) => vec![s],
            StopParam::Many(v) => v,
        }
    }
}

#[derive(Debug, Deserialize)]
struct ChatCompletionRequest {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ChatMessageIn>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default, alias = "max_completion_tokens")]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    repeat_penalty: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    stop: Option<StopParam>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    enable_thinking: Option<bool>,
}

#[derive(Debug, Clone, Serialize)]
struct ToolCallOut {
    id: String,
    #[serde(rename = "type")]
    kind: &'static str,
    function: ToolCallFunctionOut,
}

#[derive(Debug, Clone, Serialize)]
struct ToolCallFunctionOut {
    name: String,
    arguments: String,
}

#[derive(Serialize)]
struct ChatCompletionResponse {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<ChatChoice>,
    usage: Usage,
    timings: Timings,
}

#[derive(Serialize)]
struct ChatChoice {
    index: usize,
    message: AssistantMessage,
    finish_reason: &'static str,
}

#[derive(Serialize)]
struct AssistantMessage {
    role: &'static str,
    content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<ToolCallOut>>,
}

#[derive(Serialize)]
struct Usage {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
}

#[derive(Serialize)]
struct Timings {
    cached_tokens: usize,
    max_ctx: usize,
    prompt_ms: f64,
    prompt_per_second: f64,
    predicted_ms: f64,
    predicted_per_second: f64,
}

#[derive(Serialize)]
struct StreamChunk {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<StreamChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<Usage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    timings: Option<Timings>,
}

#[derive(Serialize)]
struct StreamChoice {
    index: usize,
    delta: StreamDelta,
    finish_reason: Option<&'static str>,
}

#[derive(Serialize)]
struct StreamToolCallDelta {
    index: usize,
    id: String,
    #[serde(rename = "type")]
    kind: &'static str,
    function: ToolCallFunctionOut,
}

#[derive(Serialize)]
struct StreamDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<StreamToolCallDelta>>,
}

pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub max_ctx: usize,
    pub default_max_tokens: usize,
    pub default_temp: f32,
    pub default_top_k: usize,
    pub default_top_p: f32,
    pub default_repeat_penalty: f32,
    pub default_thinking: bool,
    pub mtp_draft_k: usize,
    /// Human-friendly model name advertised via `/health` and `/v1/models`.
    /// Falls back to `InferenceEngine::model_id()` when empty.
    pub model_name: Option<String>,
}

pub fn serve<E: InferenceEngine>(
    engine: E,
    tok: &Tokenizer,
    scfg: ServerConfig,
    t_init: Instant,
) -> Result<(), String> {
    serve_loop(engine, tok, scfg, t_init)
}

#[derive(Default)]
struct RecurrentPrefixCache {
    sys_ckpt: Option<RecurrentCheckpoint>,
    turn_ckpt: Option<RecurrentCheckpoint>,
}

impl RecurrentPrefixCache {
    fn is_valid_match(
        ckpt: &RecurrentCheckpoint,
        prompt_tokens: &[u32],
        cached_tokens: &[u32],
    ) -> bool {
        let len = ckpt.tokens.len();
        len > 0
            && len < prompt_tokens.len()
            && cached_tokens.len() >= len
            && prompt_tokens[..len] == ckpt.tokens[..]
            && cached_tokens[..len] == ckpt.tokens[..]
    }

    fn best_match<'a>(
        &'a self,
        prompt_tokens: &[u32],
        cached_tokens: &[u32],
    ) -> Option<&'a RecurrentCheckpoint> {
        let mut best: Option<&'a RecurrentCheckpoint> = None;
        for ckpt in [&self.turn_ckpt, &self.sys_ckpt].into_iter().flatten() {
            if Self::is_valid_match(ckpt, prompt_tokens, cached_tokens)
                && best.map_or(true, |b| ckpt.tokens.len() > b.tokens.len())
            {
                best = Some(ckpt);
            }
        }
        best
    }

    /// Invalidate any checkpoint whose KV cache prefix will be overwritten (pos >= common).
    fn invalidate_after(&mut self, common: usize, prompt_tokens: &[u32]) {
        for slot in [&mut self.sys_ckpt, &mut self.turn_ckpt] {
            if let Some(ckpt) = slot.as_mut() {
                let len = ckpt.tokens.len();
                if len > common || prompt_tokens.get(..len) != Some(ckpt.tokens.as_slice()) {
                    ckpt.tokens.clear();
                }
            }
        }
    }
}

fn serve_loop<E: InferenceEngine>(
    mut engine: E,
    tok: &Tokenizer,
    scfg: ServerConfig,
    t_init: Instant,
) -> Result<(), String> {
    let addr = format!("{}:{}", scfg.host, scfg.port);
    let listener =
        TcpListener::bind(&addr).map_err(|e| format!("failed to bind {addr}: {e}"))?;

    let mtp_tag = if engine.mtp_enabled() {
        format!(", mtp=K{}", engine.mtp_draft_k())
    } else {
        String::new()
    };
    let model_id = scfg
        .model_name
        .as_deref()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| engine.model_id());
    eprintln!(
        "[kkama-rust] OpenAI-compatible server listening on http://{addr} (model={}, device={}, ctx={}, state={:.0} MB{mtp_tag}, init={:.1} ms)",
        model_id,
        engine.device_name(),
        scfg.max_ctx,
        engine.state_ram_mb(),
        t_init.elapsed().as_secs_f64() * 1000.0
    );
    eprintln!(
        "[kkama-rust] endpoints: GET /health | GET /v1/models | POST /v1/chat/completions (tools + SSE)"
    );

    let mut cached_tokens: Vec<u32> = Vec::new();
    let mut prefix_cache = RecurrentPrefixCache::default();
    let mut req_counter: u64 = 0;

    for stream_res in listener.incoming() {
        let mut stream = match stream_res {
            Ok(s) => s,
            Err(e) => {
                eprintln!("[server] accept error: {e}");
                continue;
            }
        };
        req_counter += 1;
        if let Err(e) = handle_connection(
            &mut stream,
            &mut engine,
            tok,
            &scfg,
            &mut cached_tokens,
            &mut prefix_cache,
            req_counter,
        ) {
            eprintln!("[server] request #{req_counter} error: {e}");
        }
    }
    Ok(())
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn read_http_request(stream: &mut TcpStream) -> Result<(String, String, Vec<u8>), String> {
    let mut reader = BufReader::new(stream.try_clone().map_err(|e| e.to_string())?);
    let mut request_line = String::new();
    let n = reader
        .read_line(&mut request_line)
        .map_err(|e| format!("read request line: {e}"))?;
    if n == 0 {
        return Err("empty connection".into());
    }
    let parts: Vec<&str> = request_line.split_whitespace().collect();
    if parts.len() < 2 {
        return Err(format!("malformed request line: {request_line:?}"));
    }
    let method = parts[0].to_string();
    let path = parts[1].split('?').next().unwrap_or(parts[1]).to_string();

    let mut content_length = 0usize;
    loop {
        let mut line = String::new();
        let h = reader
            .read_line(&mut line)
            .map_err(|e| format!("read header: {e}"))?;
        if h == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse().unwrap_or(0);
            }
        }
    }

    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader
            .read_exact(&mut body)
            .map_err(|e| format!("read body ({content_length} bytes): {e}"))?;
    }
    Ok((method, path, body))
}

fn write_json(stream: &mut TcpStream, status: &str, json: &str) -> Result<(), String> {
    let resp = format!(
        "HTTP/1.1 {status}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Access-Control-Allow-Headers: Content-Type, Authorization\r\n\
         Connection: close\r\n\r\n{}",
        json.len(),
        json
    );
    stream.write_all(resp.as_bytes()).map_err(|e| e.to_string())?;
    stream.flush().map_err(|e| e.to_string())
}

fn write_cors_preflight(stream: &mut TcpStream) -> Result<(), String> {
    let resp = "HTTP/1.1 204 No Content\r\n\
        Access-Control-Allow-Origin: *\r\n\
        Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
        Access-Control-Allow-Headers: Content-Type, Authorization\r\n\
        Content-Length: 0\r\n\
        Connection: close\r\n\r\n";
    stream.write_all(resp.as_bytes()).map_err(|e| e.to_string())?;
    stream.flush().map_err(|e| e.to_string())
}

fn write_sse_headers(stream: &mut TcpStream) -> Result<(), String> {
    let resp = "HTTP/1.1 200 OK\r\n\
        Content-Type: text/event-stream\r\n\
        Cache-Control: no-cache\r\n\
        Access-Control-Allow-Origin: *\r\n\
        Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
        Access-Control-Allow-Headers: Content-Type, Authorization\r\n\
        Connection: close\r\n\r\n";
    stream.write_all(resp.as_bytes()).map_err(|e| e.to_string())?;
    stream.flush().map_err(|e| e.to_string())
}

fn send_sse_chunk(stream: &mut TcpStream, chunk: &StreamChunk) -> Result<(), String> {
    let payload = serde_json::to_string(chunk).map_err(|e| e.to_string())?;
    stream
        .write_all(format!("data: {payload}\n\n").as_bytes())
        .map_err(|e| e.to_string())?;
    stream.flush().map_err(|e| e.to_string())
}

/// Parse `<tool_call>...</tool_call>` blocks from model output.
/// Supports BOTH Qwen3 JSON (`{"name": "...", "arguments": {...}}`) and
/// Qwen3.5/3.6 XML (`<function=name><parameter=k>v</parameter></function>`).
fn extract_tool_calls(text: &str, req_id: u64, tool_schemas: &[Value]) -> (String, Vec<ToolCallOut>) {
    let mut visible = String::new();
    let mut calls = Vec::new();
    let mut rest = text;
    let mut call_idx = 0usize;

    while let Some(start) = rest.find("<tool_call>") {
        visible.push_str(&rest[..start]);
        let after_open = &rest[start + "<tool_call>".len()..];
        let (inner, consumed_after_open) = if let Some(end) = after_open.find("</tool_call>") {
            (&after_open[..end], end + "</tool_call>".len())
        } else if let Some(fn_end) = after_open.find("</function>") {
            // Recover XML tool call even if model dropped the final `</tool_call>` tag.
            let slice_end = fn_end + "</function>".len();
            (&after_open[..slice_end], slice_end)
        } else {
            // Unclosed tag: keep remaining text visible.
            visible.push_str(&rest[start..]);
            rest = "";
            break;
        };
        if let Some((name, arguments)) = parse_single_tool_call(inner.trim(), tool_schemas) {
            call_idx += 1;
            calls.push(ToolCallOut {
                id: format!("call_{req_id}_{call_idx}"),
                kind: "function",
                function: ToolCallFunctionOut { name, arguments },
            });
        } else {
            // Fallback: couldn't parse, preserve raw block.
            visible.push_str(&rest[start..start + "<tool_call>".len() + consumed_after_open]);
        }
        rest = &after_open[consumed_after_open..];
    }
    visible.push_str(rest);
    (visible.trim().to_string(), calls)
}

fn schema_param_type<'a>(tool_schemas: &'a [Value], func_name: &str, param_key: &str) -> Option<&'a str> {
    for schema in tool_schemas {
        let f = schema.get("function").unwrap_or(schema);
        if f.get("name").and_then(|v| v.as_str()) == Some(func_name) {
            return f
                .get("parameters")
                .and_then(|p| p.get("properties"))
                .and_then(|props| props.get(param_key))
                .and_then(|prop| prop.get("type"))
                .and_then(|t| t.as_str());
        }
    }
    None
}

/// Strip at most one leading newline and one trailing newline added by `<parameter=k>\n...\n</parameter>`
/// while preserving all leading indentation spaces and intentional blank lines.
fn strip_xml_param_wrapper_newlines(raw: &str) -> &str {
    let s = raw
        .strip_prefix("\r\n")
        .or_else(|| raw.strip_prefix('\n'))
        .unwrap_or(raw);
    s.strip_suffix("\r\n")
        .or_else(|| s.strip_suffix('\n'))
        .unwrap_or(s)
}

fn parse_single_tool_call(inner: &str, tool_schemas: &[Value]) -> Option<(String, String)> {
    // 1. Qwen3 JSON format: {"name": "...", "arguments": {...}}
    if let Ok(v) = serde_json::from_str::<Value>(inner) {
        if let Some(name) = v.get("name").and_then(|n| n.as_str()) {
            let args = match v.get("arguments") {
                Some(Value::String(s)) => s.clone(),
                Some(other) => serde_json::to_string(other).unwrap_or_else(|_| "{}".into()),
                None => "{}".to_string(),
            };
            return Some((name.to_string(), args));
        }
    }

    // 2. Qwen3.5/3.6 XML format: <function=name><parameter=k>v</parameter></function>
    if let Some(f_start) = inner.find("<function=") {
        let after_f = &inner[f_start + "<function=".len()..];
        let f_end = after_f.find('>')?;
        let name = after_f[..f_end].trim().to_string();
        if name.is_empty() {
            return None;
        }
        let body = &after_f[f_end + 1..];
        let body = body.split("</function>").next().unwrap_or(body);

        let mut map = serde_json::Map::new();
        let mut cursor = body;
        while let Some(p_start) = cursor.find("<parameter=") {
            let after_p = &cursor[p_start + "<parameter=".len()..];
            let Some(p_gt) = after_p.find('>') else {
                break;
            };
            let key = after_p[..p_gt].trim().to_string();
            let after_val = &after_p[p_gt + 1..];
            let Some(p_end) = after_val.find("</parameter>") else {
                break;
            };
            let val_raw = strip_xml_param_wrapper_newlines(&after_val[..p_end]);
            let param_ty = schema_param_type(tool_schemas, &name, &key);
            let val = if param_ty == Some("string") {
                Value::String(val_raw.to_string())
            } else if param_ty.is_some() {
                serde_json::from_str::<Value>(val_raw.trim())
                    .unwrap_or_else(|_| Value::String(val_raw.to_string()))
            } else {
                // Unknown schema: parse JSON only for booleans/numbers/arrays/objects (never unwrap quoted strings or lose indentation)
                let t = val_raw.trim();
                let looks_non_string_json = t == "true"
                    || t == "false"
                    || t == "null"
                    || t.starts_with('{')
                    || t.starts_with('[')
                    || t.parse::<i64>().is_ok()
                    || t.parse::<f64>().is_ok();
                if looks_non_string_json && !val_raw.contains('\n') {
                    serde_json::from_str::<Value>(t)
                        .unwrap_or_else(|_| Value::String(val_raw.to_string()))
                } else {
                    Value::String(val_raw.to_string())
                }
            };
            map.insert(key, val);
            cursor = &after_val[p_end + "</parameter>".len()..];
        }
        let args = serde_json::to_string(&Value::Object(map)).unwrap_or_else(|_| "{}".into());
        return Some((name, args));
    }

    None
}

fn handle_connection<E: InferenceEngine>(
    stream: &mut TcpStream,
    engine: &mut E,
    tok: &Tokenizer,
    scfg: &ServerConfig,
    cached_tokens: &mut Vec<u32>,
    prefix_cache: &mut RecurrentPrefixCache,
    req_id: u64,
) -> Result<(), String> {
    let (method, path, body) = read_http_request(stream)?;

    if method == "OPTIONS" {
        return write_cors_preflight(stream);
    }

    let model_id = scfg
        .model_name
        .as_deref()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| engine.model_id());

    if method == "GET" && path == "/health" {
        let json = serde_json::json!({
            "status": "ok",
            "model": model_id,
            "device": engine.device_name(),
            "max_ctx": scfg.max_ctx,
            "cached_tokens": cached_tokens.len(),
        })
        .to_string();
        return write_json(stream, "200 OK", &json);
    }

    if method == "GET" && (path == "/v1/models" || path == "/models") {
        let now = unix_now();
        let json = serde_json::json!({
            "object": "list",
            "data": [
                {
                    "id": model_id,
                    "object": "model",
                    "created": now,
                    "owned_by": "kkama-rust"
                }
            ]
        })
        .to_string();
        return write_json(stream, "200 OK", &json);
    }

    if method == "POST" && (path == "/v1/chat/completions" || path == "/chat/completions") {
        let req: ChatCompletionRequest = match serde_json::from_slice(&body) {
            Ok(r) => r,
            Err(e) => {
                let err_json = serde_json::json!({
                    "error": { "message": format!("invalid JSON request: {e}"), "type": "invalid_request_error" }
                })
                .to_string();
                return write_json(stream, "400 Bad Request", &err_json);
            }
        };
        return handle_chat_completions(
            stream,
            engine,
            tok,
            scfg,
            cached_tokens,
            prefix_cache,
            req,
            req_id,
        );
    }

    let err_json = serde_json::json!({
        "error": { "message": format!("not found: {method} {path}"), "type": "not_found" }
    })
    .to_string();
    write_json(stream, "404 Not Found", &err_json)
}

struct OwnedTurn {
    role: String,
    content: String,
    tool_calls: Vec<(String, String)>,
}

#[allow(clippy::too_many_arguments)]
fn handle_chat_completions<E: InferenceEngine>(
    stream: &mut TcpStream,
    engine: &mut E,
    tok: &Tokenizer,
    scfg: &ServerConfig,
    cached_tokens: &mut Vec<u32>,
    prefix_cache: &mut RecurrentPrefixCache,
    req: ChatCompletionRequest,
    req_id: u64,
) -> Result<(), String> {
    let owned_turns: Vec<OwnedTurn> = req
        .messages
        .into_iter()
        .map(|m| {
            let content = m.content.map(|c| c.into_text()).unwrap_or_default();
            let tool_calls = m
                .tool_calls
                .unwrap_or_default()
                .into_iter()
                .map(|tc| {
                    let args_str = match tc.function.arguments {
                        Value::String(s) => s,
                        other => serde_json::to_string(&other).unwrap_or_else(|_| "{}".into()),
                    };
                    (tc.function.name, args_str)
                })
                .collect();
            OwnedTurn {
                role: m.role,
                content,
                tool_calls,
            }
        })
        .collect();

    let tool_call_refs: Vec<Vec<ToolCallRef<'_>>> = owned_turns
        .iter()
        .map(|t| {
            t.tool_calls
                .iter()
                .map(|(n, a)| ToolCallRef {
                    name: n.as_str(),
                    arguments: a.as_str(),
                })
                .collect()
        })
        .collect();

    let chat_turns: Vec<ChatTurn<'_>> = owned_turns
        .iter()
        .zip(tool_call_refs.iter())
        .map(|(t, tcs)| ChatTurn {
            role: t.role.as_str(),
            content: t.content.as_str(),
            tool_calls: tcs.as_slice(),
        })
        .collect();

    let req_tools: Vec<Value> = req.tools.unwrap_or_default();
    let tools_json: Vec<String> = req_tools
        .iter()
        .filter_map(|v| serde_json::to_string(v).ok())
        .collect();
    let has_tools = !tools_json.is_empty();

    let thinking = req.enable_thinking.unwrap_or(scfg.default_thinking);
    let formatted = tok.format_chat_messages_for_model(&chat_turns, &tools_json, thinking);
    let prompt_tokens = tok.encode(&formatted);
    if prompt_tokens.is_empty() {
        let err_json = serde_json::json!({
            "error": { "message": "prompt encoded to 0 tokens", "type": "invalid_request_error" }
        })
        .to_string();
        return write_json(stream, "400 Bad Request", &err_json);
    }
    if prompt_tokens.len() >= scfg.max_ctx {
        let err_json = serde_json::json!({
            "error": {
                "message": format!("prompt length {} exceeds max_ctx {}", prompt_tokens.len(), scfg.max_ctx),
                "type": "invalid_request_error"
            }
        })
        .to_string();
        return write_json(stream, "400 Bad Request", &err_json);
    }

    let temp = req.temperature.unwrap_or(scfg.default_temp);
    let top_p = req.top_p.unwrap_or(scfg.default_top_p);
    let top_k = req.top_k.unwrap_or(scfg.default_top_k);
    let repeat_penalty = req.repeat_penalty.unwrap_or_else(|| {
        if let Some(pp) = req.presence_penalty {
            if pp > 0.0 {
                return (1.0 + pp * 0.1).min(1.5);
            }
        }
        scfg.default_repeat_penalty
    });
    let max_tokens = req
        .max_tokens
        .unwrap_or(scfg.default_max_tokens)
        .min(scfg.max_ctx - prompt_tokens.len());
    let seed = req.seed.unwrap_or_else(unix_now);
    let model_name = req.model.unwrap_or_else(|| {
        scfg.model_name
            .clone()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| engine.model_id().to_string())
    });
    let stops = req.stop.map(|s| s.into_vec()).unwrap_or_default();

    let mut sampler = Sampler::new(temp, top_k, top_p, repeat_penalty, 64, seed);
    let mut stop_filter = StopFilter::new(stops);

    // Longest common prefix reuse with KV/recurrent state (always recompute at least the last prompt token).
    // For hybrid recurrent GDN models (Qwen3.5), check both live monotonic extension and saved GDN
    // checkpoints (`turn_ckpt` at last `<|im_start|>` and `sys_ckpt` at system+tools boundary) so
    // multi-turn tool calls and repeated agent sessions skip 80-99% of prefill!
    let mut common = 0usize;
    let max_common = cached_tokens.len().min(prompt_tokens.len().saturating_sub(1));
    while common < max_common && cached_tokens[common] == prompt_tokens[common] {
        common += 1;
    }

    if engine.is_recurrent() {
        let live_ok = common == cached_tokens.len() && common > 0;
        let best_ckpt = prefix_cache.best_match(&prompt_tokens, cached_tokens);
        let best_ckpt_len = best_ckpt.map_or(0, |c| c.tokens.len());

        if live_ok && common >= best_ckpt_len {
            // Keep live GDN + KV state as-is.
        } else if let Some(ckpt) = best_ckpt {
            engine.restore_checkpoint(ckpt);
            common = ckpt.tokens.len();
        } else {
            engine.reset_state();
            common = 0;
        }
        prefix_cache.invalidate_after(common, &prompt_tokens);
    }

    let t_prefill = Instant::now();
    let new_prompt = &prompt_tokens[common..];
    eprintln!(
        "[server] #{req_id} prefilling {} tok ({} cached)...",
        new_prompt.len(),
        common
    );

    let mut history: Vec<u32> = prompt_tokens.clone();
    let next_tok = if engine.is_recurrent() {
        // Identify BPE-safe `<|im_start|>` checkpoint boundaries:
        // - `sys_pos`: right after system+tools `<|im_end|>\n<|im_start|>` (reused across new chats)
        // - `turn_pos`: right after the final `<|im_start|>` before `assistant\n<think>...`
        //   (guaranteed identical on the next turn even after `<think>` is stripped from history!)
        let mut sys_pos: Option<usize> = None;
        let mut turn_pos: Option<usize> = None;
        if let Some(im_start_id) = tok.token_id("<|im_start|>") {
            let mut im_positions = Vec::new();
            for (idx, &tid) in prompt_tokens.iter().enumerate() {
                if tid == im_start_id {
                    im_positions.push(idx);
                }
            }
            if let Some(&last_im) = im_positions.last() {
                let tp = last_im + 1;
                if tp >= 16 && tp < prompt_tokens.len() {
                    turn_pos = Some(tp);
                }
            }
            if im_positions.len() >= 2 {
                let sp = im_positions[1] + 1;
                if sp >= 64 && turn_pos.map_or(sp < prompt_tokens.len(), |tp| sp < tp) {
                    sys_pos = Some(sp);
                }
            }
        }

        let mut cur_pos = common;
        if let Some(sp) = sys_pos {
            if sp > cur_pos {
                engine.prefill_prefix_no_logits(&prompt_tokens[cur_pos..sp], cur_pos);
                engine.save_checkpoint_slot(&prompt_tokens[..sp], &mut prefix_cache.sys_ckpt);
                cur_pos = sp;
            }
        }
        if let Some(tp) = turn_pos {
            if tp > cur_pos {
                engine.prefill_prefix_no_logits(&prompt_tokens[cur_pos..tp], cur_pos);
                engine.save_checkpoint_slot(&prompt_tokens[..tp], &mut prefix_cache.turn_ckpt);
                cur_pos = tp;
            }
        }
        let logits = engine.prefill_from(&prompt_tokens[cur_pos..], cur_pos);
        sampler.sample_with_history(logits, &history)
    } else {
        let logits = engine.prefill_from(new_prompt, common);
        sampler.sample_with_history(logits, &history)
    };
    let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

    cached_tokens.clear();
    cached_tokens.extend_from_slice(&prompt_tokens);

    let completion_id = format!("chatcmpl-{}-{req_id}", unix_now());
    let created = unix_now();

    // When `stream: true` AND `has_tools`, hold back text once `<tool_call>` begins so raw XML
    // doesn't leak into content deltas; emit structured `delta.tool_calls` at the end.
    let mut in_tool_call_stream = false;
    let mut tool_stream_buf = String::new();

    if req.stream {
        write_sse_headers(stream)?;
        let _ = send_sse_chunk(
            stream,
            &StreamChunk {
                id: completion_id.clone(),
                object: "chat.completion.chunk",
                created,
                model: model_name.clone(),
                choices: vec![StreamChoice {
                    index: 0,
                    delta: StreamDelta {
                        role: Some("assistant"),
                        content: None,
                        tool_calls: None,
                    },
                    finish_reason: None,
                }],
                usage: None,
                timings: None,
            },
        );
    }

    let t_decode = Instant::now();
    let mut pos = prompt_tokens.len();
    let mut completion_tokens = 0usize;
    let mut full_output = String::new();
    let mut utf8_buf: Vec<u8> = Vec::new();
    let mut finish_reason: &'static str = "length";
    let mut pending: VecDeque<u32> = VecDeque::new();
    pending.push_back(next_tok);
    let mut total_drafted = 0usize;
    let mut total_accepted = 0usize;

    while completion_tokens < max_tokens {
        let Some(cur_tok) = pending.pop_front() else {
            break;
        };
        if tok.is_eos(cur_tok) {
            finish_reason = "stop";
            break;
        }

        utf8_buf.extend_from_slice(&tok.decode_token_bytes(cur_tok));
        if let Ok(piece) = std::str::from_utf8(&utf8_buf) {
            let safe = stop_filter.push(piece);
            utf8_buf.clear();
            if !safe.is_empty() {
                if req.stream {
                    if has_tools {
                        if in_tool_call_stream {
                            tool_stream_buf.push_str(&safe);
                        } else if !tool_stream_buf.is_empty()
                            || safe.contains("<tool_call>")
                            || safe.contains('<')
                        {
                            // Hold potential `<tool_call>` prefix safely across token boundaries.
                            tool_stream_buf.push_str(&safe);
                            if let Some(idx) = tool_stream_buf.find("<tool_call>") {
                                in_tool_call_stream = true;
                                let prefix = tool_stream_buf[..idx].to_string();
                                tool_stream_buf.drain(..idx);
                                if !prefix.is_empty()
                                    && emit_sse_content(
                                        stream,
                                        &completion_id,
                                        created,
                                        &model_name,
                                        prefix,
                                    )
                                    .is_err()
                                {
                                    break;
                                }
                            } else {
                                // Keep only a trailing prefix of `<tool_call>` (starting at last `<`),
                                // flushing everything else immediately in exact token order.
                                let keep_from = tool_stream_buf
                                    .rfind('<')
                                    .filter(|&lt| "<tool_call>".starts_with(&tool_stream_buf[lt..]));
                                let flush = match keep_from {
                                    Some(0) => String::new(),
                                    Some(lt) => {
                                        let prefix = tool_stream_buf[..lt].to_string();
                                        tool_stream_buf.drain(..lt);
                                        prefix
                                    }
                                    None => std::mem::take(&mut tool_stream_buf),
                                };
                                if !flush.is_empty()
                                    && emit_sse_content(
                                        stream,
                                        &completion_id,
                                        created,
                                        &model_name,
                                        flush,
                                    )
                                    .is_err()
                                {
                                    break;
                                }
                            }
                        } else if emit_sse_content(
                            stream,
                            &completion_id,
                            created,
                            &model_name,
                            safe,
                        )
                        .is_err()
                        {
                            break;
                        }
                    } else if emit_sse_content(stream, &completion_id, created, &model_name, safe)
                        .is_err()
                    {
                        break;
                    }
                } else {
                    full_output.push_str(&safe);
                }
            }
            if stop_filter.is_stopped() {
                finish_reason = "stop";
                break;
            }
        }

        completion_tokens += 1;
        history.push(cur_tok);

        if completion_tokens >= max_tokens || pos >= scfg.max_ctx {
            break;
        }
        if pending.is_empty() {
            if engine.mtp_enabled() {
                let res = engine.speculative_step(cur_tok, pos, &mut sampler, &history, &|t| {
                    tok.is_eos(t)
                });
                total_drafted += res.drafted;
                total_accepted += res.accepted;
                cached_tokens.push(cur_tok);
                for &t in &res.tokens[..res.accepted] {
                    cached_tokens.push(t);
                }
                pos += res.accepted + 1;
                pending.extend(res.tokens);
            } else {
                let logits = engine.forward(cur_tok, pos);
                cached_tokens.push(cur_tok);
                pos += 1;
                pending.push_back(sampler.sample_with_history(logits, &history));
            }
        }
    }

    // Flush remaining UTF-8 and stop-filter buffers.
    let mut tail_combined = String::new();
    if !utf8_buf.is_empty() {
        let tail = String::from_utf8_lossy(&utf8_buf).into_owned();
        tail_combined.push_str(&stop_filter.push(&tail));
    }
    tail_combined.push_str(&stop_filter.finish());

    let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
    let pp_tps = new_prompt.len() as f64 / (prefill_ms / 1000.0).max(1e-9);
    let tg_tps = completion_tokens.saturating_sub(1) as f64 / (decode_ms / 1000.0).max(1e-9);
    let mtp_stat = if total_drafted > 0 {
        format!(
            " | mtp accept={}/{} ({:.0}%)",
            total_accepted,
            total_drafted,
            100.0 * total_accepted as f64 / total_drafted as f64
        )
    } else {
        String::new()
    };

    if req.stream {
        if has_tools {
            tool_stream_buf.push_str(&tail_combined);
            let (leftover_text, parsed_calls) = extract_tool_calls(&tool_stream_buf, req_id, &req_tools);
            if !leftover_text.is_empty() {
                let _ = emit_sse_content(
                    stream,
                    &completion_id,
                    created,
                    &model_name,
                    leftover_text,
                );
            }
            if !parsed_calls.is_empty() {
                finish_reason = "tool_calls";
                let deltas: Vec<StreamToolCallDelta> = parsed_calls
                    .into_iter()
                    .enumerate()
                    .map(|(idx, tc)| StreamToolCallDelta {
                        index: idx,
                        id: tc.id,
                        kind: tc.kind,
                        function: tc.function,
                    })
                    .collect();
                let _ = send_sse_chunk(
                    stream,
                    &StreamChunk {
                        id: completion_id.clone(),
                        object: "chat.completion.chunk",
                        created,
                        model: model_name.clone(),
                        choices: vec![StreamChoice {
                            index: 0,
                            delta: StreamDelta {
                                role: None,
                                content: None,
                                tool_calls: Some(deltas),
                            },
                            finish_reason: None,
                        }],
                        usage: None,
                        timings: None,
                    },
                );
            }
        } else if !tail_combined.is_empty() {
            let _ = emit_sse_content(stream, &completion_id, created, &model_name, tail_combined);
        }

        eprintln!(
            "[server] #{req_id} stream=true prompt={} (cached={}) -> {:.1} tok/s | gen={} -> {:.1} tok/s{mtp_stat} ({finish_reason})",
            prompt_tokens.len(),
            common,
            pp_tps,
            completion_tokens,
            tg_tps
        );

        let _ = send_sse_chunk(
            stream,
            &StreamChunk {
                id: completion_id,
                object: "chat.completion.chunk",
                created,
                model: model_name,
                choices: vec![StreamChoice {
                    index: 0,
                    delta: StreamDelta {
                        role: None,
                        content: None,
                        tool_calls: None,
                    },
                    finish_reason: Some(finish_reason),
                }],
                usage: Some(Usage {
                    prompt_tokens: prompt_tokens.len(),
                    completion_tokens,
                    total_tokens: prompt_tokens.len() + completion_tokens,
                }),
                timings: Some(Timings {
                    cached_tokens: common,
                    max_ctx: scfg.max_ctx,
                    prompt_ms: prefill_ms,
                    prompt_per_second: pp_tps,
                    predicted_ms: decode_ms,
                    predicted_per_second: tg_tps,
                }),
            },
        );
        let _ = stream.write_all(b"data: [DONE]\n\n");
        let _ = stream.flush();
        Ok(())
    } else {
        full_output.push_str(&tail_combined);
        let (content_opt, tool_calls_opt) = if has_tools {
            let (visible, calls) = extract_tool_calls(&full_output, req_id, &req_tools);
            if !calls.is_empty() {
                finish_reason = "tool_calls";
                let c = if visible.is_empty() {
                    None
                } else {
                    Some(visible)
                };
                (c, Some(calls))
            } else {
                (Some(full_output), None)
            }
        } else {
            (Some(full_output), None)
        };

        eprintln!(
            "[server] #{req_id} stream=false prompt={} (cached={}) -> {:.1} tok/s | gen={} -> {:.1} tok/s{mtp_stat} ({finish_reason})",
            prompt_tokens.len(),
            common,
            pp_tps,
            completion_tokens,
            tg_tps
        );

        let resp = ChatCompletionResponse {
            id: completion_id,
            object: "chat.completion",
            created,
            model: model_name,
            choices: vec![ChatChoice {
                index: 0,
                message: AssistantMessage {
                    role: "assistant",
                    content: content_opt,
                    tool_calls: tool_calls_opt,
                },
                finish_reason,
            }],
            usage: Usage {
                prompt_tokens: prompt_tokens.len(),
                completion_tokens,
                total_tokens: prompt_tokens.len() + completion_tokens,
            },
            timings: Timings {
                cached_tokens: common,
                max_ctx: scfg.max_ctx,
                prompt_ms: prefill_ms,
                prompt_per_second: pp_tps,
                predicted_ms: decode_ms,
                predicted_per_second: tg_tps,
            },
        };
        let json = serde_json::to_string(&resp).map_err(|e| e.to_string())?;
        write_json(stream, "200 OK", &json)
    }
}

fn emit_sse_content(
    stream: &mut TcpStream,
    id: &str,
    created: u64,
    model: &str,
    content: String,
) -> Result<(), String> {
    send_sse_chunk(
        stream,
        &StreamChunk {
            id: id.to_string(),
            object: "chat.completion.chunk",
            created,
            model: model.to_string(),
            choices: vec![StreamChoice {
                index: 0,
                delta: StreamDelta {
                    role: None,
                    content: Some(content),
                    tool_calls: None,
                },
                finish_reason: None,
            }],
            usage: None,
            timings: None,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn xml_tool_call_preserves_indentation_and_string_types() {
        let schemas = vec![
            json!({
                "type": "function",
                "function": {
                    "name": "edit_file",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": { "type": "string" },
                            "target": { "type": "string" },
                            "replacement": { "type": "string" }
                        }
                    }
                }
            }),
            json!({
                "type": "function",
                "function": {
                    "name": "read_file",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": { "type": "string" },
                            "start_line": { "type": "integer" }
                        }
                    }
                }
            }),
        ];

        let raw = "Updating file.\n<tool_call>\n<function=edit_file>\n<parameter=path>\nsrc/types/puzzle.ts\n</parameter>\n<parameter=target>\n    id: string;\n    title: string;\n</parameter>\n<parameter=replacement>\n    \"quoted\": 42,\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/a.ts\n</parameter>\n<parameter=start_line>\n25\n</parameter>\n</function>";

        let (visible, calls) = extract_tool_calls(raw, 7, &schemas);
        assert_eq!(visible, "Updating file.");
        assert_eq!(calls.len(), 2);

        assert_eq!(calls[0].function.name, "edit_file");
        let a0: Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert_eq!(a0["path"], "src/types/puzzle.ts");
        assert_eq!(a0["target"], "    id: string;\n    title: string;");
        assert_eq!(a0["replacement"], "    \"quoted\": 42,");

        assert_eq!(calls[1].function.name, "read_file");
        let a1: Value = serde_json::from_str(&calls[1].function.arguments).unwrap();
        assert_eq!(a1["path"], "src/a.ts");
        assert_eq!(a1["start_line"], 25);
    }
}
