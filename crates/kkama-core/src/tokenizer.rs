use crate::gguf::GgufFile;
use fancy_regex::Regex;
use std::collections::HashMap;

/// Qwen2 / Qwen3 byte-level BPE pre-tokenization pattern (matches llama.cpp `qwen2`).
const QWEN2_PRETOKENIZE_REGEX: &str =
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Qwen3.5 byte-level BPE pre-tokenization pattern (adds Unicode combining marks `\p{M}`).
const QWEN35_PRETOKENIZE_REGEX: &str =
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

pub struct Tokenizer {
    pub id_to_token: Vec<String>,
    pub token_type: Vec<i32>,
    token_to_id: HashMap<String, u32>,
    /// (left_id, right_id) -> (merge_rank, merged_id)
    merges: HashMap<(u32, u32), (usize, u32)>,
    /// Special tokens (type != 1), sorted by descending byte length for greedy matching.
    special_tokens: Vec<(String, u32)>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    pre_regex: Regex,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
    pub xml_tool_calls: bool,
}

fn build_gpt2_byte_maps() -> ([char; 256], HashMap<char, u8>) {
    let mut is_direct = [false; 256];
    for b in 33..=126 {
        is_direct[b] = true;
    }
    for b in 161..=172 {
        is_direct[b] = true;
    }
    for b in 174..=255 {
        is_direct[b] = true;
    }

    let mut byte_to_char = ['\0'; 256];
    let mut char_to_byte = HashMap::with_capacity(256);
    let mut extra = 0u32;
    for b in 0..256usize {
        let ch = if is_direct[b] {
            char::from_u32(b as u32).unwrap()
        } else {
            let c = char::from_u32(256 + extra).unwrap();
            extra += 1;
            c
        };
        byte_to_char[b] = ch;
        char_to_byte.insert(ch, b as u8);
    }
    (byte_to_char, char_to_byte)
}

impl Tokenizer {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, String> {
        let tokens_val = gguf
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_array())
            .ok_or("missing tokenizer.ggml.tokens")?;

        let mut id_to_token = Vec::with_capacity(tokens_val.len());
        let mut token_to_id = HashMap::with_capacity(tokens_val.len());
        for (i, v) in tokens_val.iter().enumerate() {
            let s = v.as_str().ok_or("non-string token in vocab")?.to_string();
            token_to_id.insert(s.clone(), i as u32);
            id_to_token.push(s);
        }

        let token_type: Vec<i32> = gguf
            .metadata
            .get("tokenizer.ggml.token_type")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .map(|v| match *v {
                        crate::gguf::GgufValue::I32(x) => x,
                        crate::gguf::GgufValue::U32(x) => x as i32,
                        _ => 1,
                    })
                    .collect()
            })
            .unwrap_or_else(|| vec![1; id_to_token.len()]);

        let mut special_tokens = Vec::new();
        for (i, (&ty, tok)) in token_type.iter().zip(id_to_token.iter()).enumerate() {
            if ty != 1 && !tok.is_empty() {
                special_tokens.push((tok.clone(), i as u32));
            }
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let merges_val = gguf
            .metadata
            .get("tokenizer.ggml.merges")
            .and_then(|v| v.as_array())
            .ok_or("missing tokenizer.ggml.merges")?;

        let mut merges = HashMap::with_capacity(merges_val.len());
        let mut merged_buf = String::new();
        for (rank, v) in merges_val.iter().enumerate() {
            let pair_str = v.as_str().ok_or("non-string merge entry")?;
            if let Some((left, right)) = pair_str.split_once(' ') {
                if let (Some(&l_id), Some(&r_id)) = (token_to_id.get(left), token_to_id.get(right))
                {
                    merged_buf.clear();
                    merged_buf.push_str(left);
                    merged_buf.push_str(right);
                    if let Some(&m_id) = token_to_id.get(&merged_buf) {
                        merges.insert((l_id, r_id), (rank, m_id));
                    }
                }
            }
        }

        let (byte_to_char, char_to_byte) = build_gpt2_byte_maps();
        let pre_name = gguf.meta_str("tokenizer.ggml.pre").unwrap_or("qwen2");
        let pre_pattern = match pre_name {
            "qwen35" => QWEN35_PRETOKENIZE_REGEX,
            _ => QWEN2_PRETOKENIZE_REGEX,
        };
        let pre_regex = Regex::new(pre_pattern)
            .map_err(|e| format!("failed to compile pretokenize regex: {e}"))?;

        let xml_tool_calls = gguf
            .meta_str("tokenizer.chat_template")
            .map(|tpl| tpl.contains("<function="))
            .unwrap_or(false)
            || pre_name == "qwen35";

        let eos_token_id = gguf.meta_u32("tokenizer.ggml.eos_token_id").unwrap_or(151645);
        let pad_token_id = gguf
            .meta_u32("tokenizer.ggml.padding_token_id")
            .unwrap_or(151643);

        Ok(Self {
            id_to_token,
            token_type,
            token_to_id,
            merges,
            special_tokens,
            byte_to_char,
            char_to_byte,
            pre_regex,
            eos_token_id,
            pad_token_id,
            xml_tool_calls,
        })
    }

    #[allow(dead_code)]
    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    /// Encode text into token IDs, respecting special tokens like `<|im_start|>`, `<think>`, etc.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut pos = 0;
        let bytes_len = text.len();

        while pos < bytes_len {
            let rest = &text[pos..];

            // Find the earliest special token occurrence in `rest`.
            let mut next_special: Option<(usize, usize, u32)> = None;
            for (sp, id) in &self.special_tokens {
                if let Some(idx) = rest.find(sp.as_str()) {
                    let candidate = (idx, sp.len(), *id);
                    if next_special.map_or(true, |best| {
                        candidate.0 < best.0 || (candidate.0 == best.0 && candidate.1 > best.1)
                    }) {
                        next_special = Some(candidate);
                        if idx == 0 {
                            break;
                        }
                    }
                }
            }

            match next_special {
                Some((0, sp_len, sp_id)) => {
                    out.push(sp_id);
                    pos += sp_len;
                }
                Some((idx, sp_len, sp_id)) => {
                    self.encode_ordinary(&rest[..idx], &mut out);
                    out.push(sp_id);
                    pos += idx + sp_len;
                }
                None => {
                    self.encode_ordinary(rest, &mut out);
                    break;
                }
            }
        }
        out
    }

    fn encode_ordinary(&self, text: &str, out: &mut Vec<u32>) {
        let mut single = String::with_capacity(4);
        let mut ids: Vec<u32> = Vec::new();

        for mat in self.pre_regex.find_iter(text).flatten() {
            let chunk = mat.as_str();
            ids.clear();

            for &b in chunk.as_bytes() {
                single.clear();
                single.push(self.byte_to_char[b as usize]);
                if let Some(&id) = self.token_to_id.get(&single) {
                    ids.push(id);
                }
            }

            // Greedy BPE merge by lowest rank.
            while ids.len() >= 2 {
                let mut best_rank = usize::MAX;
                let mut best_pos = usize::MAX;
                let mut best_merged = 0u32;

                for i in 0..ids.len() - 1 {
                    if let Some(&(rank, merged_id)) = self.merges.get(&(ids[i], ids[i + 1])) {
                        if rank < best_rank {
                            best_rank = rank;
                            best_pos = i;
                            best_merged = merged_id;
                        }
                    }
                }

                if best_pos == usize::MAX {
                    break;
                }
                ids[best_pos] = best_merged;
                ids.remove(best_pos + 1);
            }

            out.extend_from_slice(&ids);
        }
    }

    /// Decode a single token to raw bytes (handles GPT-2 byte-level unicode mapping).
    pub fn decode_token_bytes(&self, id: u32) -> Vec<u8> {
        let idx = id as usize;
        if idx >= self.id_to_token.len() {
            return Vec::new();
        }
        let tok = &self.id_to_token[idx];
        if self.token_type[idx] != 1 {
            return tok.as_bytes().to_vec();
        }
        let mut bytes = Vec::with_capacity(tok.len());
        for ch in tok.chars() {
            if let Some(&b) = self.char_to_byte.get(&ch) {
                bytes.push(b);
            } else {
                let mut buf = [0u8; 4];
                bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            }
        }
        bytes
    }

    #[allow(dead_code)]
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            bytes.extend_from_slice(&self.decode_token_bytes(id));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn is_eos(&self, id: u32) -> bool {
        id == self.eos_token_id || id == self.pad_token_id
    }

    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.token_to_id.get(token).copied()
    }

    /// Format a single-turn chat prompt matching Bonsai-8B's GGUF `tokenizer.chat_template`.
    pub fn format_chat_prompt(system: Option<&str>, user: &str, enable_thinking: bool) -> String {
        let mut msgs = Vec::new();
        if let Some(sys) = system {
            msgs.push(ChatTurn {
                role: "system",
                content: sys,
                tool_calls: &[],
            });
        }
        msgs.push(ChatTurn {
            role: "user",
            content: user,
            tool_calls: &[],
        });
        Self::format_chat_messages(&msgs, &[], enable_thinking)
    }

    /// Format a multi-turn OpenAI-style message list using this model's native tool-call format
    /// (Qwen3.5/3.6 XML `<function=...><parameter=...>` when `self.xml_tool_calls` is true,
    /// otherwise Qwen3 JSON `{"name": ..., "arguments": ...}`).
    pub fn format_chat_messages_for_model(
        &self,
        messages: &[ChatTurn<'_>],
        tools_json: &[String],
        enable_thinking: bool,
    ) -> String {
        Self::format_chat_messages_with_style(
            messages,
            tools_json,
            enable_thinking,
            self.xml_tool_calls,
        )
    }

    /// Format a multi-turn OpenAI-style message list (including optional tool schemas,
    /// assistant tool_calls, and tool responses) using Qwen3 JSON tool calls.
    pub fn format_chat_messages(
        messages: &[ChatTurn<'_>],
        tools_json: &[String],
        enable_thinking: bool,
    ) -> String {
        Self::format_chat_messages_with_style(messages, tools_json, enable_thinking, false)
    }

    pub fn format_chat_messages_with_style(
        messages: &[ChatTurn<'_>],
        tools_json: &[String],
        enable_thinking: bool,
        xml_tool_calls: bool,
    ) -> String {
        let mut s = String::new();
        let mut start_idx = 0usize;

        if !tools_json.is_empty() {
            s.push_str("<|im_start|>system\n");
            if let Some(first) = messages.first() {
                if first.role == "system" {
                    s.push_str(first.content);
                    s.push_str("\n\n");
                    start_idx = 1;
                }
            }
            if xml_tool_calls {
                s.push_str("# Tools\n\nYou have access to the following functions:\n\n<tools>");
                for t in tools_json {
                    s.push('\n');
                    s.push_str(t);
                }
                s.push_str(
                    "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n\
                     <tool_call>\n\
                     <function=example_function_name>\n\
                     <parameter=example_parameter_1>\n\
                     value_1\n\
                     </parameter>\n\
                     <parameter=example_parameter_2>\n\
                     This is the value for the second parameter\n\
                     that can span\n\
                     multiple lines\n\
                     </parameter>\n\
                     </function>\n\
                     </tool_call>\n\n\
                     <IMPORTANT>\n\
                     Reminder:\n\
                     - Function calls MUST follow the specified format: an inner <function=example_function_name> wrapped in <tool_call> and </tool_call>.\n\
                     - REQUIRED: Output the entire function call inside <tool_call> and </tool_call>. NEVER wrap function calls in markdown code blocks.\n\
                     - All required parameters must be specified.\n\
                     </IMPORTANT><|im_end|>\n",
                );
            } else {
                s.push_str(
                    "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
                     You are provided with function signatures within <tools></tools> XML tags:\n<tools>",
                );
                for t in tools_json {
                    s.push('\n');
                    s.push_str(t);
                }
                s.push_str(
                    "\n</tools>\n\nFor each function call, return a json object with function name and arguments \
                     within <tool_call></tool_call> XML tags:\n<tool_call>\n\
                     {\"name\": <function-name>, \"arguments\": <args-json-object>}\n\
                     </tool_call><|im_end|>\n",
                );
            }
        } else if let Some(first) = messages.first() {
            if first.role == "system" {
                s.push_str("<|im_start|>system\n");
                s.push_str(first.content);
                s.push_str("<|im_end|>\n");
                start_idx = 1;
            }
        }

        let slice = &messages[start_idx..];
        for (i, msg) in slice.iter().enumerate() {
            match msg.role {
                "user" | "system" => {
                    s.push_str("<|im_start|>");
                    s.push_str(msg.role);
                    s.push('\n');
                    s.push_str(msg.content);
                    s.push_str("<|im_end|>\n");
                }
                "assistant" => {
                    s.push_str("<|im_start|>assistant\n");
                    s.push_str(msg.content);
                    for (tc_idx, tc) in msg.tool_calls.iter().enumerate() {
                        if (tc_idx == 0 && !msg.content.is_empty()) || tc_idx > 0 {
                            s.push('\n');
                        }
                        if xml_tool_calls {
                            s.push_str("<tool_call>\n<function=");
                            s.push_str(tc.name);
                            s.push_str(">\n");
                            if let Ok(serde_json::Value::Object(map)) =
                                serde_json::from_str::<serde_json::Value>(tc.arguments)
                            {
                                for (k, v) in map {
                                    s.push_str("<parameter=");
                                    s.push_str(&k);
                                    s.push_str(">\n");
                                    match v {
                                        serde_json::Value::String(text) => s.push_str(&text),
                                        other => s.push_str(&other.to_string()),
                                    }
                                    s.push_str("\n</parameter>\n");
                                }
                            }
                            s.push_str("</function>\n</tool_call>");
                        } else {
                            s.push_str("<tool_call>\n{\"name\": \"");
                            s.push_str(tc.name);
                            s.push_str("\", \"arguments\": ");
                            s.push_str(tc.arguments);
                            s.push_str("}\n</tool_call>");
                        }
                    }
                    s.push_str("<|im_end|>\n");
                }
                "tool" => {
                    let prev_is_tool = i > 0 && slice[i - 1].role == "tool";
                    let next_is_tool = i + 1 < slice.len() && slice[i + 1].role == "tool";
                    if !prev_is_tool {
                        s.push_str("<|im_start|>user");
                    }
                    s.push_str("\n<tool_response>\n");
                    s.push_str(msg.content);
                    s.push_str("\n</tool_response>");
                    if !next_is_tool {
                        s.push_str("<|im_end|>\n");
                    }
                }
                other => {
                    s.push_str("<|im_start|>");
                    s.push_str(other);
                    s.push('\n');
                    s.push_str(msg.content);
                    s.push_str("<|im_end|>\n");
                }
            }
        }

        s.push_str("<|im_start|>assistant\n");
        if enable_thinking {
            s.push_str("<think>\n");
        } else {
            s.push_str("<think>\n\n</think>\n\n");
        }
        s
    }
}

pub struct ToolCallRef<'a> {
    pub name: &'a str,
    pub arguments: &'a str,
}

pub struct ChatTurn<'a> {
    pub role: &'a str,
    pub content: &'a str,
    pub tool_calls: &'a [ToolCallRef<'a>],
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xml_tool_template_formats_system_and_history() {
        let tc = [ToolCallRef {
            name: "edit_file",
            arguments: r#"{"path":"a.ts","target":"  const x = 1;\n  const y = 2;","replacement":"  const x = 2;"}"#,
        }];
        let msgs = [
            ChatTurn {
                role: "system",
                content: "You are a coder.",
                tool_calls: &[],
            },
            ChatTurn {
                role: "user",
                content: "update a.ts",
                tool_calls: &[],
            },
            ChatTurn {
                role: "assistant",
                content: "",
                tool_calls: &tc,
            },
            ChatTurn {
                role: "tool",
                content: "ok",
                tool_calls: &[],
            },
        ];
        let tools = vec![r#"{"type":"function","function":{"name":"edit_file"}}"#.to_string()];
        let out = Tokenizer::format_chat_messages_with_style(&msgs, &tools, false, true);
        assert!(out.contains("<function=example_function_name>"));
        assert!(out.contains("<function=edit_file>\n"));
        assert!(out.contains("<parameter=path>\na.ts\n</parameter>\n"));
        assert!(out.contains("<parameter=target>\n  const x = 1;\n  const y = 2;\n</parameter>\n"));
        assert!(!out.contains("{\"name\": \"edit_file\""));
    }
}
