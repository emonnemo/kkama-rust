mod agent;
mod cli;
mod client;
mod clipboard;
mod context;
mod git;
mod session;
mod tools;
mod tui;

use agent::{AgentConfig, AgentEvent, PermissionMode, SessionPermissions, run_agent_turn};
use clap::Parser;
use cli::AgentArgs;
use client::{LlmClient, RequestParams};
use serde_json::json;
use std::io::{self, Write};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use tools::{ApprovalDecision, ApprovalRequest, DiffLine};

#[tokio::main]
async fn main() {
    if let Err(e) = run().await {
        eprintln!("[kkama-agent] error: {e}");
        std::process::exit(1);
    }
}

async fn run() -> Result<(), String> {
    let args = AgentArgs::parse();
    let client = LlmClient::new(args.base_url.clone(), args.api_key.clone())?;
    let server_info = client.probe_server().await;

    let instructions = context::load_project_instructions();
    let system_prompt = context::build_system_prompt(instructions.as_ref());

    let initial_session = if let Some(prefix) = &args.resume {
        Some(session::load_session_by_id_prefix(prefix, &system_prompt)?)
    } else if args.continue_last {
        session::load_latest_session(&system_prompt)?
    } else {
        None
    };

    let model = args
        .model
        .clone()
        .or_else(|| server_info.model.clone())
        .or_else(|| {
            initial_session
                .as_ref()
                .map(|s| s.summary.model.clone())
                .filter(|m| !m.is_empty())
        })
        .unwrap_or_else(|| "Ternary-Bonsai-8B".to_string());
    let max_ctx = args
        .max_ctx
        .or(server_info.max_ctx)
        .or_else(|| initial_session.as_ref().and_then(|s| s.summary.max_ctx))
        .unwrap_or(8192);

    if let Some(prompt) = args.prompt.clone() {
        return run_noninteractive(&args, client, model, system_prompt, initial_session, prompt)
            .await;
    }

    tui::run_tui(
        args,
        client,
        model,
        max_ctx,
        server_info,
        instructions,
        system_prompt,
        initial_session,
    )
    .await
}

async fn run_noninteractive(
    args: &AgentArgs,
    client: LlmClient,
    model: String,
    system_prompt: String,
    initial_session: Option<session::LoadedSession>,
    prompt: String,
) -> Result<(), String> {
    let mut messages = match &initial_session {
        Some(s) => s.messages.clone(),
        None => vec![json!({ "role": "system", "content": system_prompt })],
    };
    messages.push(json!({ "role": "user", "content": prompt }));

    let config = AgentConfig {
        params: RequestParams {
            model,
            temp: args.temp,
            max_tokens: args.max_tokens,
            repeat_penalty: args.repeat_penalty,
            thinking: args.thinking,
        },
        max_steps: args.max_steps,
        mode: if args.auto_approve {
            PermissionMode::Yolo
        } else {
            PermissionMode::Ask
        },
    };

    let perms = SessionPermissions {
        allow_all_edits: args.auto_approve,
        allow_all_cmds: args.auto_approve,
        ..Default::default()
    };

    let (tx, mut rx) = mpsc::unbounded_channel();
    let cancel = CancellationToken::new();
    let cancel_sig = cancel.clone();
    tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            cancel_sig.cancel();
        }
    });

    let handle = tokio::spawn(run_agent_turn(
        client, config, messages, perms, tx, cancel,
    ));

    let mut stdout = io::stdout();
    let mut printed_any = false;
    while let Some(ev) = rx.recv().await {
        match ev {
            AgentEvent::ReasoningDelta(r) => {
                eprint!("{r}");
                let _ = io::stderr().flush();
            }
            AgentEvent::ContentDelta(c) => {
                print!("{c}");
                let _ = stdout.flush();
                printed_any = true;
            }
            AgentEvent::AssistantStepDone { .. } => {
                if printed_any {
                    println!();
                    printed_any = false;
                }
            }
            AgentEvent::ToolStarted {
                step,
                max_steps,
                summary,
            } => {
                eprintln!("[tool {step}/{max_steps}] {summary}");
            }
            AgentEvent::ToolOutputLine(line) => {
                eprintln!("  | {line}");
            }
            AgentEvent::EditDiffPreview(diff) => {
                print_diff_plain(&diff);
            }
            AgentEvent::ToolFinished { preview, .. } => {
                eprintln!("  -> {preview}");
            }
            AgentEvent::ApprovalNeeded { request, reply } => {
                let prompt_txt = match &request {
                    ApprovalRequest::EditFile { diff } => {
                        print_diff_plain(diff);
                        "Apply edit?".to_string()
                    }
                    ApprovalRequest::RunCommand { command, prefix } => {
                        eprintln!("\n[run_command] $ {command}");
                        format!("Run command? (a = allow '{prefix}' for session)")
                    }
                };
                let decision = tokio::task::spawn_blocking(move || ask_stdin_confirm(&prompt_txt))
                    .await
                    .unwrap_or(ApprovalDecision::Deny(None));
                let _ = reply.send(decision);
            }
            AgentEvent::Notice(msg) => eprintln!("[kkama-agent] {msg}"),
            AgentEvent::TurnCancelled => eprintln!("\n[kkama-agent] cancelled"),
            AgentEvent::Error(e) => return Err(e),
            AgentEvent::Phase(_)
            | AgentEvent::StepUsage(_)
            | AgentEvent::EditCheckpoint(_)
            | AgentEvent::TurnDone => {}
        }
    }

    let _ = handle.await;
    Ok(())
}

fn print_diff_plain(diff: &tools::DiffSummary) {
    let verb = if diff.is_create { "CREATE" } else { "PATCH" };
    eprintln!(
        "\n[edit_file] {verb} {} (+{} -{})",
        diff.path, diff.added, diff.removed
    );
    for l in diff.lines.iter().take(40) {
        match l {
            DiffLine::HunkHeader(h) => eprintln!("  {h}"),
            DiffLine::Context { old_line, text, .. } => eprintln!("  {old_line:>4}   {text}"),
            DiffLine::Delete { old_line, text } => eprintln!("  {old_line:>4} - {text}"),
            DiffLine::Insert { new_line, text } => eprintln!("  {new_line:>4} + {text}"),
        }
    }
}

fn ask_stdin_confirm(prompt: &str) -> ApprovalDecision {
    print!("{prompt} [y/n/a(lways)]: ");
    let _ = io::stdout().flush();
    let mut ans = String::new();
    if io::stdin().read_line(&mut ans).is_err() {
        return ApprovalDecision::Deny(None);
    }
    match ans.trim().to_ascii_lowercase().as_str() {
        "y" | "yes" => ApprovalDecision::AllowOnce,
        "a" | "always" => ApprovalDecision::AllowSessionScope,
        _ => ApprovalDecision::Deny(None),
    }
}
