use crate::client::{LlmClient, LlmError, RequestParams, StreamDeltaEvent, UsageStats};
use crate::git::EditCheckpoint;
use crate::tools::{
    ApprovalDecision, ApprovalRequest, DiffSummary, apply_prepared_edit, command_prefix,
    format_tool_summary, parse_tool_args, prepare_edit_file, run_command_streaming, tool_grep,
    tool_list_files, tool_read_file, tool_schemas,
};
use serde_json::{Value, json};
use std::collections::HashSet;
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;

pub const SYSTEM_PROMPT: &str = "\
You are kkama-agent, a concise local coding assistant working in the current project directory.
Rules:
- Inspect files with list_files, grep, and read_file before editing.
- Make minimal, exact edits with edit_file (provide exact target text including whitespace; use empty target only to create a new file).
- Verify changes with run_command when appropriate (e.g. cargo check, cargo test, python3).
- Keep answers short and direct. Do not repeat file contents unnecessarily.";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PermissionMode {
    Ask,
    AutoEdit,
    Plan,
    Yolo,
}

impl PermissionMode {
    pub fn next(self) -> Self {
        match self {
            Self::Ask => Self::AutoEdit,
            Self::AutoEdit => Self::Plan,
            Self::Plan => Self::Yolo,
            Self::Yolo => Self::Ask,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Ask => "ASK",
            Self::AutoEdit => "AUTO-EDIT",
            Self::Plan => "PLAN",
            Self::Yolo => "YOLO",
        }
    }
}

#[derive(Debug, Clone)]
pub enum AgentPhase {
    Connecting,
    Thinking,
    Generating,
    ToolRunning(String),
    WaitingApproval(String),
}

#[derive(Debug)]
pub enum AgentEvent {
    Phase(AgentPhase),
    ReasoningDelta(String),
    ContentDelta(String),
    StepUsage(UsageStats),
    AssistantStepDone {
        reasoning: String,
        content: String,
    },
    ToolStarted {
        step: usize,
        max_steps: usize,
        summary: String,
    },
    ToolOutputLine(String),
    EditDiffPreview(DiffSummary),
    EditCheckpoint(EditCheckpoint),
    ToolFinished {
        summary: String,
        preview: String,
        full_output: String,
        ok: bool,
    },
    ApprovalNeeded {
        request: ApprovalRequest,
        reply: oneshot::Sender<ApprovalDecision>,
    },
    Notice(String),
    TurnDone,
    TurnCancelled,
    Error(String),
}

#[derive(Debug, Clone)]
pub struct AgentConfig {
    pub params: RequestParams,
    pub max_steps: usize,
    pub mode: PermissionMode,
}

#[derive(Debug, Clone, Default)]
pub struct SessionPermissions {
    pub allow_all_edits: bool,
    pub allow_all_cmds: bool,
    pub allowed_cmd_prefixes: HashSet<String>,
}

pub struct TurnOutcome {
    pub messages: Vec<Value>,
    pub perms: SessionPermissions,
}

pub async fn run_agent_turn(
    client: LlmClient,
    config: AgentConfig,
    mut messages: Vec<Value>,
    mut perms: SessionPermissions,
    tx: mpsc::UnboundedSender<AgentEvent>,
    cancel: CancellationToken,
) -> TurnOutcome {
    let tools = tool_schemas();
    let mode = config.mode;
    if mode == PermissionMode::Yolo {
        perms.allow_all_edits = true;
        perms.allow_all_cmds = true;
    } else if mode == PermissionMode::AutoEdit {
        perms.allow_all_edits = true;
    }

    for step in 0..config.max_steps {
        if cancel.is_cancelled() {
            let _ = tx.send(AgentEvent::TurnCancelled);
            return TurnOutcome { messages, perms };
        }

        let _ = tx.send(AgentEvent::Phase(AgentPhase::Connecting));

        let (delta_tx, mut delta_rx) = mpsc::unbounded_channel();
        let tx_fwd = tx.clone();
        let fwd_handle = tokio::spawn(async move {
            let mut in_reasoning = false;
            let mut in_content = false;
            while let Some(ev) = delta_rx.recv().await {
                match ev {
                    StreamDeltaEvent::Reasoning(r) => {
                        if !in_reasoning {
                            in_reasoning = true;
                            let _ = tx_fwd.send(AgentEvent::Phase(AgentPhase::Thinking));
                        }
                        let _ = tx_fwd.send(AgentEvent::ReasoningDelta(r));
                    }
                    StreamDeltaEvent::Content(c) => {
                        if !in_content {
                            in_content = true;
                            let _ = tx_fwd.send(AgentEvent::Phase(AgentPhase::Generating));
                        }
                        let _ = tx_fwd.send(AgentEvent::ContentDelta(c));
                    }
                }
            }
        });

        let mut req_messages = messages.clone();
        if mode == PermissionMode::Plan {
            if let Some(sys) = req_messages.first_mut() {
                if let Some(content) = sys.get("content").and_then(|v| v.as_str()) {
                    sys["content"] = Value::String(format!(
                        "{content}\n\n[PLAN MODE ACTIVE: Read-only inspection only. Do NOT call edit_file or run_command; propose a plan instead.]"
                    ));
                }
            }
        }

        let reply_res = client
            .chat_stream(
                &config.params,
                &req_messages,
                &tools,
                delta_tx,
                cancel.clone(),
            )
            .await;
        let _ = fwd_handle.await;

        let reply = match reply_res {
            Ok(r) => r,
            Err(LlmError::Cancelled) => {
                let _ = tx.send(AgentEvent::TurnCancelled);
                return TurnOutcome { messages, perms };
            }
            Err(LlmError::Failed(e)) => {
                let _ = tx.send(AgentEvent::Error(e));
                return TurnOutcome { messages, perms };
            }
        };

        if let Some(usage) = reply.usage.clone() {
            let _ = tx.send(AgentEvent::StepUsage(usage));
        }

        let has_tool_calls = !reply.tool_calls.is_empty();
        let _ = tx.send(AgentEvent::AssistantStepDone {
            reasoning: reply.reasoning.clone(),
            content: reply.content.clone(),
        });

        if !has_tool_calls {
            messages.push(json!({
                "role": "assistant",
                "content": reply.content
            }));
            let _ = tx.send(AgentEvent::TurnDone);
            return TurnOutcome { messages, perms };
        }

        let tc_json: Vec<Value> = reply
            .tool_calls
            .iter()
            .map(|tc| {
                json!({
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": tc.arguments
                    }
                })
            })
            .collect();

        messages.push(json!({
            "role": "assistant",
            "content": reply.content,
            "tool_calls": tc_json
        }));

        for tc in &reply.tool_calls {
            if cancel.is_cancelled() {
                let _ = tx.send(AgentEvent::TurnCancelled);
                return TurnOutcome { messages, perms };
            }

            let (result_str, ok, summary) = match parse_tool_args(&tc.arguments) {
                Err(parse_err) => {
                    let sum = format!("{}(invalid JSON)", tc.name);
                    let _ = tx.send(AgentEvent::ToolStarted {
                        step: step + 1,
                        max_steps: config.max_steps,
                        summary: sum.clone(),
                    });
                    (
                        format!(
                            "Error: {parse_err}. Please call `{}` again with valid JSON arguments.",
                            tc.name
                        ),
                        false,
                        sum,
                    )
                }
                Ok(parsed_args) => {
                    let summary = format_tool_summary(&tc.name, &parsed_args);
                    let _ = tx.send(AgentEvent::ToolStarted {
                        step: step + 1,
                        max_steps: config.max_steps,
                        summary: summary.clone(),
                    });
                    let _ = tx.send(AgentEvent::Phase(AgentPhase::ToolRunning(summary.clone())));

                    let (res, ok) = execute_tool_async(
                        &tc.name,
                        &parsed_args,
                        mode,
                        &mut perms,
                        &tx,
                        cancel.clone(),
                    )
                    .await;
                    (res, ok, summary)
                }
            };

            let preview = summarize_tool_output(&result_str);
            let _ = tx.send(AgentEvent::ToolFinished {
                summary,
                preview,
                full_output: result_str.clone(),
                ok,
            });

            messages.push(json!({
                "role": "tool",
                "tool_call_id": tc.id,
                "name": tc.name,
                "content": result_str
            }));
        }
    }

    let _ = tx.send(AgentEvent::Notice(format!(
        "Reached --max-steps ({}) for this turn.",
        config.max_steps
    )));
    let _ = tx.send(AgentEvent::TurnDone);

    TurnOutcome { messages, perms }
}

async fn request_approval(
    request: ApprovalRequest,
    label: String,
    tx: &mpsc::UnboundedSender<AgentEvent>,
    cancel: CancellationToken,
) -> ApprovalDecision {
    let _ = tx.send(AgentEvent::Phase(AgentPhase::WaitingApproval(label)));
    let (reply_tx, reply_rx) = oneshot::channel();
    if tx
        .send(AgentEvent::ApprovalNeeded {
            request,
            reply: reply_tx,
        })
        .is_err()
    {
        return ApprovalDecision::Deny(None);
    }

    tokio::select! {
        _ = cancel.cancelled() => ApprovalDecision::Deny(Some("Cancelled by user.".into())),
        res = reply_rx => res.unwrap_or(ApprovalDecision::Deny(None)),
    }
}

async fn execute_tool_async(
    name: &str,
    args: &Value,
    mode: PermissionMode,
    perms: &mut SessionPermissions,
    tx: &mpsc::UnboundedSender<AgentEvent>,
    cancel: CancellationToken,
) -> (String, bool) {
    match name {
        "list_files" => {
            let args = args.clone();
            match tokio::task::spawn_blocking(move || tool_list_files(&args)).await {
                Ok(Ok(s)) => (s, true),
                Ok(Err(e)) => (format!("Error: {e}"), false),
                Err(e) => (format!("Error: {e}"), false),
            }
        }
        "read_file" => {
            let args = args.clone();
            match tokio::task::spawn_blocking(move || tool_read_file(&args)).await {
                Ok(Ok(s)) => (s, true),
                Ok(Err(e)) => (format!("Error: {e}"), false),
                Err(e) => (format!("Error: {e}"), false),
            }
        }
        "grep" => {
            let args = args.clone();
            match tokio::task::spawn_blocking(move || tool_grep(&args)).await {
                Ok(Ok(s)) => (s, true),
                Ok(Err(e)) => (format!("Error: {e}"), false),
                Err(e) => (format!("Error: {e}"), false),
            }
        }
        "edit_file" => {
            if mode == PermissionMode::Plan {
                return (
                    "Blocked: PLAN mode is read-only. Explain the proposed edit instead.".into(),
                    false,
                );
            }
            let prepared = match prepare_edit_file(args) {
                Ok(p) => p,
                Err(e) => return (format!("Error: {e}"), false),
            };
            if perms.allow_all_edits {
                // Still show the unified diff in the transcript when auto-approved
                let _ = tx.send(AgentEvent::EditDiffPreview(prepared.diff.clone()));
            } else {
                let req = ApprovalRequest::EditFile {
                    diff: prepared.diff.clone(),
                };
                match request_approval(req, format!("edit {}", prepared.raw_path), tx, cancel).await
                {
                    ApprovalDecision::AllowOnce => {}
                    ApprovalDecision::AllowSessionScope => perms.allow_all_edits = true,
                    ApprovalDecision::Deny(reason) => {
                        let msg = match reason {
                            Some(r) if !r.trim().is_empty() => format!("User declined edit: {r}"),
                            _ => "User declined edit.".to_string(),
                        };
                        return (msg, false);
                    }
                }
            }
            let checkpoint = prepared.to_checkpoint();
            match tokio::task::spawn_blocking(move || apply_prepared_edit(&prepared)).await {
                Ok(Ok(s)) => {
                    let _ = tx.send(AgentEvent::EditCheckpoint(checkpoint));
                    (s, true)
                }
                Ok(Err(e)) => (format!("Error: {e}"), false),
                Err(e) => (format!("Error: {e}"), false),
            }
        }
        "run_command" => {
            if mode == PermissionMode::Plan {
                return (
                    "Blocked: PLAN mode is read-only. Propose the command instead.".into(),
                    false,
                );
            }
            let Some(cmd) = args
                .get("command")
                .or_else(|| args.get("cmd"))
                .and_then(|v| v.as_str())
            else {
                return ("Error: missing required 'command'".into(), false);
            };
            let prefix = command_prefix(cmd);
            let allowed = perms.allow_all_cmds || perms.allowed_cmd_prefixes.contains(&prefix);
            if !allowed {
                let req = ApprovalRequest::RunCommand {
                    command: cmd.to_string(),
                    prefix: prefix.clone(),
                };
                match request_approval(req, format!("$ {cmd}"), tx, cancel.clone()).await {
                    ApprovalDecision::AllowOnce => {}
                    ApprovalDecision::AllowSessionScope => {
                        perms.allowed_cmd_prefixes.insert(prefix);
                    }
                    ApprovalDecision::Deny(reason) => {
                        let msg = match reason {
                            Some(r) if !r.trim().is_empty() => {
                                format!("User declined command: {r}")
                            }
                            _ => "User declined command.".to_string(),
                        };
                        return (msg, false);
                    }
                }
            }

            let _ = tx.send(AgentEvent::Phase(AgentPhase::ToolRunning(format!(
                "$ {cmd}"
            ))));
            let (line_tx, mut line_rx) = mpsc::unbounded_channel();
            let tx_fwd = tx.clone();
            let fwd = tokio::spawn(async move {
                while let Some(line) = line_rx.recv().await {
                    let _ = tx_fwd.send(AgentEvent::ToolOutputLine(line));
                }
            });

            let res = run_command_streaming(cmd, Some(line_tx), cancel).await;
            let _ = fwd.await;

            match res {
                Ok(s) => {
                    let ok = s.starts_with("exit_code: 0");
                    (s, ok)
                }
                Err(e) => (format!("Error: {e}"), false),
            }
        }
        other => (format!("Error: unknown tool '{other}'"), false),
    }
}

fn summarize_tool_output(output: &str) -> String {
    let lines: Vec<&str> = output.lines().collect();
    if lines.is_empty() {
        return "(empty)".to_string();
    }
    let preview: Vec<&str> = lines.iter().take(3).copied().collect();
    let mut joined = preview.join(" | ");
    if joined.len() > 140 {
        let cut = joined.floor_char_boundary(137);
        joined.truncate(cut);
        joined.push_str("...");
    }
    if lines.len() > 3 {
        format!("{joined} ({} lines)", lines.len())
    } else {
        joined
    }
}
