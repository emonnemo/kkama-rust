use crate::agent::SYSTEM_PROMPT;
use crate::client::{LlmClient, LlmError, RequestParams};
use serde_json::{Value, json};
use std::fs;
use std::path::Path;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

const INSTRUCTION_CANDIDATES: &[&str] = &["KKAMA.md", "CLAUDE.md", "AGENTS.md"];
const MAX_INSTRUCTION_BYTES: usize = 8 * 1024;

#[derive(Debug, Clone)]
pub struct ProjectInstructions {
    pub filename: String,
    pub content: String,
    pub truncated: bool,
}

/// Look for `KKAMA.md`, `CLAUDE.md`, or `AGENTS.md` in the current workspace root.
pub fn load_project_instructions() -> Option<ProjectInstructions> {
    load_project_instructions_from(Path::new("."))
}

pub fn load_project_instructions_from(root: &Path) -> Option<ProjectInstructions> {
    for &name in INSTRUCTION_CANDIDATES {
        let p = root.join(name);
        if p.is_file() {
            if let Ok(raw) = fs::read_to_string(&p) {
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let (content, truncated) = if trimmed.len() > MAX_INSTRUCTION_BYTES {
                    let cut = trimmed.floor_char_boundary(MAX_INSTRUCTION_BYTES);
                    (
                        format!(
                            "{}\n\n... (truncated at {} bytes for local context budget)",
                            &trimmed[..cut],
                            MAX_INSTRUCTION_BYTES
                        ),
                        true,
                    )
                } else {
                    (trimmed.to_string(), false)
                };
                return Some(ProjectInstructions {
                    filename: name.to_string(),
                    content,
                    truncated,
                });
            }
        }
    }
    None
}

pub fn build_system_prompt(instructions: Option<&ProjectInstructions>) -> String {
    match instructions {
        Some(instr) => format!(
            "{SYSTEM_PROMPT}\n\nProject instructions ({}):\n{}",
            instr.filename, instr.content
        ),
        None => SYSTEM_PROMPT.to_string(),
    }
}

pub fn estimate_messages_tokens(messages: &[Value]) -> usize {
    let chars: usize = messages.iter().map(|m| m.to_string().len()).sum();
    chars / 4
}

pub struct CompactResult {
    pub new_messages: Vec<Value>,
    pub summary: String,
    pub before_est: usize,
    pub after_est: usize,
}

/// Ask the LLM to summarize the conversation history into a concise handoff message,
/// keeping the system prompt intact and dropping verbose older tool outputs.
pub async fn compact_conversation(
    client: LlmClient,
    params: RequestParams,
    messages: Vec<Value>,
    focus: Option<String>,
    cancel: CancellationToken,
) -> Result<CompactResult, LlmError> {
    if messages.len() <= 2 {
        return Err(LlmError::Failed(
            "Nothing to compact yet (conversation has too few turns).".to_string(),
        ));
    }

    let before_est = estimate_messages_tokens(&messages);
    let system_msg = messages[0].clone();

    // Build a condensed plain-text transcript of the history to summarize
    let mut transcript = String::new();
    for msg in &messages[1..] {
        let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("unknown");
        let content = msg.get("content").and_then(|v| v.as_str()).unwrap_or("");
        let snippet = if content.len() > 1500 {
            let cut = content.floor_char_boundary(1500);
            format!("{}... [truncated]", &content[..cut])
        } else {
            content.to_string()
        };
        if role == "tool" {
            let name = msg.get("name").and_then(|v| v.as_str()).unwrap_or("tool");
            transcript.push_str(&format!("[tool:{name}] {snippet}\n\n"));
        } else {
            transcript.push_str(&format!("[{role}] {snippet}\n\n"));
        }
    }

    let focus_clause = match focus.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(f) => format!("\nPrioritize preserving details related to: {f}"),
        None => String::new(),
    };

    let compact_prompt = format!(
        "Summarize the coding conversation below into a concise, factual handoff so work can continue seamlessly without losing important context.{focus_clause}\n\n\
         Include:\n\
         1. User's goal and constraints\n\
         2. Key files inspected or modified (with exact relative paths)\n\
         3. Decisions made, test results, and current status\n\
         4. Pending next steps or open issues\n\n\
         Keep it under 350 words.\n\n\
         --- CONVERSATION ---\n{transcript}"
    );

    let req_messages = vec![
        json!({
            "role": "system",
            "content": "You summarize coding sessions concisely and accurately. Do not invent file paths or facts."
        }),
        json!({
            "role": "user",
            "content": compact_prompt
        }),
    ];

    let mut compact_params = params;
    compact_params.temp = 0.1;
    compact_params.thinking = false;
    compact_params.max_tokens = compact_params.max_tokens.clamp(512, 1024);

    let (delta_tx, _delta_rx) = mpsc::unbounded_channel();
    let reply = client
        .chat_stream(&compact_params, &req_messages, &[], delta_tx, cancel)
        .await?;

    let summary = reply.content.trim().to_string();
    if summary.is_empty() {
        return Err(LlmError::Failed(
            "Model returned an empty compaction summary.".to_string(),
        ));
    }

    let new_messages = vec![
        system_msg,
        json!({
            "role": "user",
            "content": format!("[Compacted conversation summary]\n{summary}")
        }),
        json!({
            "role": "assistant",
            "content": "Understood. I have the compacted context and am ready to continue."
        }),
    ];
    let after_est = estimate_messages_tokens(&new_messages);

    Ok(CompactResult {
        new_messages,
        summary,
        before_est,
        after_est,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_kkama_md_with_priority() {
        let dir = std::env::temp_dir().join(format!(
            "kkama_ctx_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("CLAUDE.md"), "claude rules").unwrap();
        let found = load_project_instructions_from(&dir).unwrap();
        assert_eq!(found.filename, "CLAUDE.md");

        fs::write(dir.join("KKAMA.md"), "kkama rules").unwrap();
        let found2 = load_project_instructions_from(&dir).unwrap();
        assert_eq!(found2.filename, "KKAMA.md");
        assert!(build_system_prompt(Some(&found2)).contains("kkama rules"));

        let _ = fs::remove_dir_all(&dir);
    }
}
