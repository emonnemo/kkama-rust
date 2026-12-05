pub mod composer;
pub mod picker;
pub mod render;
pub mod selection;
pub mod status;

use crate::agent::{
    AgentConfig, AgentEvent, AgentPhase, PermissionMode, SessionPermissions, TurnOutcome,
    run_agent_turn,
};
use crate::cli::AgentArgs;
use crate::client::{LlmClient, LlmError, RequestParams, ServerInfo, UsageStats};
use crate::clipboard::{ImageAttachment, build_multimodal_content, read_clipboard_image};
use crate::context::{
    CompactResult, ProjectInstructions, compact_conversation, estimate_messages_tokens,
};
use crate::git::{
    EditCheckpoint, GitStatus, probe_git_status, rollback_checkpoints, run_git_diff,
};
use crate::session::{
    LoadedSession, SessionStore, list_sessions_for_cwd, load_session_by_id_prefix,
    load_session_from_path,
};
use crate::tools::{
    ApprovalDecision, ApprovalRequest, DiffSummary, collect_workspace_files, run_command_streaming,
};
use composer::Composer;
use std::collections::VecDeque;
use crossterm::event::{
    DisableBracketedPaste, DisableMouseCapture, EnableBracketedPaste, EnableMouseCapture, Event,
    EventStream, KeyCode, KeyEvent, KeyEventKind, KeyModifiers, KeyboardEnhancementFlags,
    MouseButton, MouseEvent, MouseEventKind, PopKeyboardEnhancementFlags,
    PushKeyboardEnhancementFlags,
};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
    supports_keyboard_enhancement,
};
use futures::StreamExt;
use picker::{PickerKind, PopupPicker, SLASH_COMMANDS, expand_at_file_mentions};
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Block, BorderType, Borders, Paragraph, Scrollbar, ScrollbarOrientation, ScrollbarState,
};
use selection::{ClickTracker, SelectionMode, TextPos, TextSelection};
use serde_json::{Value, json};
use status::{StatusSnapshot, render_status_bar};
use std::io::{self, Stdout};
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, oneshot};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

const SPINNER_FRAMES: &[&str] = &["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

struct TerminalGuard {
    kb_enhanced: bool,
}

impl TerminalGuard {
    fn enter(mouse_capture: bool) -> io::Result<Self> {
        enable_raw_mode()?;
        let kb_enhanced = supports_keyboard_enhancement().unwrap_or(false);
        execute!(io::stdout(), EnterAlternateScreen, EnableBracketedPaste)?;
        if mouse_capture {
            execute!(io::stdout(), EnableMouseCapture)?;
        }
        if kb_enhanced {
            let _ = execute!(
                io::stdout(),
                PushKeyboardEnhancementFlags(KeyboardEnhancementFlags::DISAMBIGUATE_ESCAPE_CODES)
            );
        }
        Ok(Self { kb_enhanced })
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        if self.kb_enhanced {
            let _ = execute!(io::stdout(), PopKeyboardEnhancementFlags);
        }
        let _ = execute!(
            io::stdout(),
            DisableMouseCapture,
            DisableBracketedPaste,
            LeaveAlternateScreen,
            crossterm::cursor::Show
        );
        let _ = disable_raw_mode();
    }
}

#[derive(Clone)]
enum TranscriptItem {
    Banner {
        model: String,
        base_url: String,
        max_ctx: usize,
        thinking: bool,
        instructions_file: Option<String>,
        info: ServerInfo,
    },
    User(String),
    Thinking(String),
    Assistant(String),
    Diff(DiffSummary),
    GitDiff(String),
    Tool {
        summary: String,
        preview: String,
        full_output: String,
        ok: bool,
    },
    ApprovalPreview(ApprovalRequest),
    Notice(String),
    Error(String),
}

impl TranscriptItem {
    fn render(&self, width: usize, expanded: bool) -> Vec<Line<'static>> {
        match self {
            Self::Banner {
                model,
                base_url,
                max_ctx,
                thinking,
                instructions_file,
                info,
            } => render::render_banner(
                model,
                base_url,
                *max_ctx,
                *thinking,
                instructions_file.as_deref(),
                info,
                width,
            ),
            Self::User(text) => render::render_user_message(text, width),
            Self::Thinking(text) => render::render_thinking_block(text, width, expanded),
            Self::Assistant(text) => render::render_markdown(text, width),
            Self::Diff(diff) => render::render_diff_summary(diff, width),
            Self::GitDiff(diff) => render::render_git_diff(diff, width),
            Self::Tool {
                summary,
                preview,
                full_output,
                ok,
            } => render::render_tool_card(summary, preview, full_output, *ok, width, expanded),
            Self::ApprovalPreview(req) => render::render_approval_preview(req, width),
            Self::Notice(msg) => render::render_notice(msg, width),
            Self::Error(msg) => render::render_error(msg, width),
        }
    }
}

struct PendingApproval {
    label: String,
    session_label: String,
    selected: usize, // 0 = Allow once, 1 = Allow scope, 2 = Deny, 3 = Deny with note
    entering_note: bool,
    deny_note: String,
    reply: oneshot::Sender<ApprovalDecision>,
}

struct ActiveTurn {
    cancel: CancellationToken,
    started_at: Instant,
    phase: AgentPhase,
    live_reasoning: String,
    live_content: String,
    live_tool_output: Vec<String>,
    rx: mpsc::UnboundedReceiver<AgentEvent>,
    handle: JoinHandle<TurnOutcome>,
    approval: Option<PendingApproval>,
}

struct ActiveCompact {
    cancel: CancellationToken,
    started_at: Instant,
    handle: JoinHandle<Result<CompactResult, LlmError>>,
}

struct ActiveShell {
    command: String,
    cancel: CancellationToken,
    started_at: Instant,
    live_output: Vec<String>,
    line_rx: mpsc::UnboundedReceiver<String>,
    handle: JoinHandle<Result<String, String>>,
}

struct PendingClipboardRead {
    handle: JoinHandle<Result<Option<ImageAttachment>, String>>,
}

pub struct TuiState {
    client: LlmClient,
    model: String,
    temp: f32,
    max_tokens: usize,
    max_ctx: usize,
    max_ctx_explicit: bool,
    max_ctx_from_server: bool,
    repeat_penalty: f32,
    max_steps: usize,
    thinking: bool,
    mouse_capture: bool,
    auto_compact: bool,
    pending_auto_compact: bool,
    mode: PermissionMode,
    perms: SessionPermissions,
    system_prompt: String,
    session: Option<SessionStore>,
    git_status: Option<GitStatus>,
    git_tx: mpsc::UnboundedSender<Option<GitStatus>>,
    probe_tx: mpsc::UnboundedSender<ServerInfo>,
    checkpoints: Vec<EditCheckpoint>,
    next_checkpoint_seq: usize,
    context_warned: bool,
    messages: Vec<Value>,
    last_usage: Option<UsageStats>,
    transcript: Vec<TranscriptItem>,
    expanded_details: bool,
    cached_lines: Vec<Line<'static>>,
    cached_count: usize,
    cached_width: usize,
    cached_expanded: bool,
    scroll_offset: usize,
    follow_tail: bool,
    last_chat_height: usize,
    last_text_area: Rect,
    live_lines_snapshot: Vec<Line<'static>>,
    selection: Option<TextSelection>,
    click_tracker: ClickTracker,
    composer: Composer,
    queued_prompts: VecDeque<String>,
    picker: Option<PopupPicker>,
    workspace_files: Vec<String>,
    files_indexed: bool,
    active: Option<ActiveTurn>,
    active_compact: Option<ActiveCompact>,
    active_shell: Option<ActiveShell>,
    spinner_tick: usize,
    last_ctrl_c: Option<Instant>,
    ephemeral_hint: Option<(String, Instant)>,
    should_quit: bool,
    pending_images: Vec<ImageAttachment>,
    clipboard_read: Option<PendingClipboardRead>,
}

impl TuiState {
    #[allow(clippy::too_many_arguments)]
    fn new(
        args: &AgentArgs,
        client: LlmClient,
        model: String,
        max_ctx: usize,
        server_info: ServerInfo,
        instructions: Option<ProjectInstructions>,
        system_prompt: String,
        initial_session: Option<LoadedSession>,
        git_status: Option<GitStatus>,
        git_tx: mpsc::UnboundedSender<Option<GitStatus>>,
        probe_tx: mpsc::UnboundedSender<ServerInfo>,
    ) -> Self {
        let mode = if args.auto_approve {
            PermissionMode::Yolo
        } else {
            PermissionMode::Ask
        };
        let perms = SessionPermissions {
            allow_all_edits: args.auto_approve,
            allow_all_cmds: args.auto_approve,
            ..Default::default()
        };
        let instructions_file = instructions.as_ref().map(|i| {
            if i.truncated {
                format!("{} (truncated)", i.filename)
            } else {
                i.filename.clone()
            }
        });
        let max_ctx_explicit = args.max_ctx.is_some();
        let max_ctx_from_server = server_info.max_ctx.is_some();
        let banner = TranscriptItem::Banner {
            model: model.clone(),
            base_url: client.base_url().to_string(),
            max_ctx,
            thinking: args.thinking,
            instructions_file,
            info: server_info,
        };
        let session = match &initial_session {
            Some(loaded) => Some(SessionStore::from_loaded(loaded)),
            None => SessionStore::new_for_cwd(
                &model,
                if max_ctx_explicit || max_ctx_from_server {
                    Some(max_ctx)
                } else {
                    None
                },
            )
            .ok(),
        };
        let mut state = Self {
            client,
            model,
            temp: args.temp,
            max_tokens: args.max_tokens,
            max_ctx,
            max_ctx_explicit,
            max_ctx_from_server,
            repeat_penalty: args.repeat_penalty,
            max_steps: args.max_steps,
            thinking: args.thinking,
            mouse_capture: !args.no_mouse,
            auto_compact: !args.no_auto_compact,
            pending_auto_compact: false,
            mode,
            perms,
            system_prompt: system_prompt.clone(),
            session,
            git_status,
            git_tx,
            probe_tx,
            checkpoints: Vec::new(),
            next_checkpoint_seq: 1,
            context_warned: false,
            messages: vec![json!({
                "role": "system",
                "content": system_prompt
            })],
            last_usage: None,
            transcript: vec![banner],
            expanded_details: false,
            cached_lines: Vec::new(),
            cached_count: 0,
            cached_width: 0,
            cached_expanded: false,
            scroll_offset: 0,
            follow_tail: true,
            last_chat_height: 20,
            last_text_area: Rect::default(),
            live_lines_snapshot: Vec::new(),
            selection: None,
            click_tracker: ClickTracker::default(),
            composer: Composer::new(),
            queued_prompts: VecDeque::new(),
            picker: None,
            workspace_files: Vec::new(),
            files_indexed: false,
            active: None,
            active_compact: None,
            active_shell: None,
            spinner_tick: 0,
            last_ctrl_c: None,
            ephemeral_hint: None,
            should_quit: false,
            pending_images: Vec::new(),
            clipboard_read: None,
        };
        if let Some(loaded) = initial_session {
            state.restore_loaded_session(loaded);
        }
        state
    }

    fn is_busy(&self) -> bool {
        self.active.is_some() || self.active_compact.is_some() || self.active_shell.is_some()
    }

    fn start_shell_escape(&mut self, command: String) {
        let cmd = command.trim().to_string();
        if cmd.is_empty() {
            return;
        }
        self.push_item(TranscriptItem::User(format!("!{cmd}")));
        self.jump_to_bottom();

        let cancel = CancellationToken::new();
        let (line_tx, line_rx) = mpsc::unbounded_channel();
        let cmd_run = cmd.clone();
        let cancel_clone = cancel.clone();
        let handle = tokio::spawn(async move {
            run_command_streaming(&cmd_run, Some(line_tx), cancel_clone).await
        });

        self.active_shell = Some(ActiveShell {
            command: cmd,
            cancel,
            started_at: Instant::now(),
            live_output: Vec::new(),
            line_rx,
            handle,
        });
    }

    fn submit_input_now(&mut self, input: String) {
        if let Some(shell_cmd) = input.strip_prefix('!') {
            let trimmed = shell_cmd.trim();
            if trimmed.is_empty() {
                self.set_hint("Usage: !<shell command>, e.g. !cargo check");
            } else {
                self.start_shell_escape(trimmed.to_string());
            }
        } else {
            let images = std::mem::take(&mut self.pending_images);
            self.push_item(TranscriptItem::User(input.clone()));
            if !images.is_empty() {
                let labels = images
                    .iter()
                    .map(|i| i.label.as_str())
                    .collect::<Vec<_>>()
                    .join(", ");
                self.push_item(TranscriptItem::Notice(format!("Attached {labels}")));
            }
            self.start_turn(input, images);
        }
    }

    fn maybe_drain_queue(&mut self) {
        if !self.is_busy() {
            if let Some(next) = self.queued_prompts.pop_front() {
                self.submit_input_now(next);
            }
        }
    }

    fn trigger_git_refresh(&self) {
        let tx = self.git_tx.clone();
        tokio::spawn(async move {
            let st = probe_git_status().await;
            let _ = tx.send(st);
        });
    }

    fn trigger_server_probe(&self) {
        if self.max_ctx_explicit || self.max_ctx_from_server {
            return;
        }
        let client = self.client.clone();
        let tx = self.probe_tx.clone();
        tokio::spawn(async move {
            let info = client.probe_server().await;
            let _ = tx.send(info);
        });
    }

    fn apply_detected_max_ctx(&mut self, detected: usize) {
        if self.max_ctx_explicit || detected == 0 {
            return;
        }
        self.max_ctx_from_server = true;
        if self.max_ctx != detected {
            self.max_ctx = detected;
            self.context_warned = false;
            self.pending_auto_compact = false;
            if let Some(sess) = self.session.as_mut() {
                sess.max_ctx = Some(detected);
            }
            if let Some(TranscriptItem::Banner { max_ctx: b_ctx, .. }) = self.transcript.first_mut()
            {
                *b_ctx = detected;
                self.cached_lines.clear();
                self.cached_count = 0;
            }
        }
    }

    fn restore_loaded_session(&mut self, loaded: LoadedSession) {
        let id = loaded.summary.id.clone();
        let count = loaded.summary.message_count;
        self.session = Some(SessionStore::from_loaded(&loaded));
        self.messages = loaded.messages;
        self.last_usage = None;
        self.context_warned = false;
        self.transcript.truncate(1); // keep banner
        self.cached_lines.clear();
        self.cached_count = 0;
        self.scroll_offset = 0;
        self.selection = None;

        self.push_item(TranscriptItem::Notice(format!(
            "Resumed session {id} ({count} messages)"
        )));
        for msg in self.messages.clone().into_iter().skip(1) {
            let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("");
            let content = msg.get("content").and_then(|v| v.as_str()).unwrap_or("");
            match role {
                "user" => {
                    // Handle multimodal content (array with text + image_url parts)
                    let display = if let Some(arr) = msg.get("content").and_then(|v| v.as_array()) {
                        let mut parts = Vec::new();
                        let mut img_count = 0;
                        for part in arr {
                            if let Some(t) = part.get("text").and_then(|v| v.as_str()) {
                                parts.push(t.to_string());
                            } else if part.get("type").and_then(|v| v.as_str()) == Some("image_url") {
                                img_count += 1;
                            }
                        }
                        let text = parts.join(" ");
                        if img_count > 0 {
                            let label = if img_count == 1 { "1 image" } else { &format!("{img_count} images") };
                            if text.trim().is_empty() {
                                format!("[📎 {label}]")
                            } else {
                                format!("{text}\n[📎 {label} attached]")
                            }
                        } else {
                            text
                        }
                    } else {
                        // Strip verbose attached_files block from transcript display
                        content
                            .split("\n\n<attached_files>\n")
                            .next()
                            .unwrap_or(content)
                            .to_string()
                    };
                    if !display.trim().is_empty() {
                        self.push_item(TranscriptItem::User(display));
                    }
                }
                "assistant" => {
                    if !content.trim().is_empty() {
                        self.push_item(TranscriptItem::Assistant(content.to_string()));
                    }
                }
                "tool" => {
                    let name = msg.get("name").and_then(|v| v.as_str()).unwrap_or("tool");
                    let first = content.lines().next().unwrap_or("(output)");
                    let preview = if first.len() > 100 {
                        format!("{}...", &first[..first.floor_char_boundary(97)])
                    } else {
                        first.to_string()
                    };
                    let ok = !content.starts_with("Error:") && !content.starts_with("Blocked:");
                    self.push_item(TranscriptItem::Tool {
                        summary: format!("{name}(...)"),
                        preview,
                        full_output: content.to_string(),
                        ok,
                    });
                }
                _ => {}
            }
        }
        self.jump_to_bottom();
    }

    fn start_compact(&mut self, focus: Option<String>) {
        if self.messages.len() <= 2 {
            self.push_item(TranscriptItem::Notice(
                "Nothing to compact yet (conversation has too few turns).".into(),
            ));
            return;
        }
        let cancel = CancellationToken::new();
        let params = RequestParams {
            model: self.model.clone(),
            temp: self.temp,
            max_tokens: self.max_tokens,
            repeat_penalty: self.repeat_penalty,
            thinking: false,
        };
        let client = self.client.clone();
        let messages = self.messages.clone();
        let cancel_clone = cancel.clone();
        let handle = tokio::spawn(async move {
            compact_conversation(client, params, messages, focus, cancel_clone).await
        });
        self.active_compact = Some(ActiveCompact {
            cancel,
            started_at: Instant::now(),
            handle,
        });
    }

    fn ensure_file_index(&mut self) {
        if !self.files_indexed {
            self.workspace_files = collect_workspace_files(2000);
            self.files_indexed = true;
        }
    }

    fn refresh_composer_picker(&mut self) {
        // Don't clobber an explicit Model, Session, or Undo picker unless the user started typing again
        if matches!(
            self.picker.as_ref().map(|p| &p.kind),
            Some(
                PickerKind::Model { .. }
                    | PickerKind::Session { .. }
                    | PickerKind::Undo { .. }
            )
        ) && self.composer.is_empty()
        {
            return;
        }

        if let Some(slash_q) = self.composer.active_slash_query().map(str::to_string) {
            let prev_sel = match self.picker.as_ref().map(|p| &p.kind) {
                Some(PickerKind::Slash { .. }) => self.picker.as_ref().map(|p| p.selected).unwrap_or(0),
                _ => 0,
            };
            self.picker = PopupPicker::slash(&slash_q).map(|mut p| {
                p.selected = prev_sel.min(p.len().saturating_sub(1));
                p
            });
            return;
        }

        if let Some((start, end, q)) = self
            .composer
            .active_at_query()
            .map(|(s, e, q)| (s, e, q.to_string()))
        {
            self.ensure_file_index();
            let prev_sel = match self.picker.as_ref().map(|p| &p.kind) {
                Some(PickerKind::AtFile { .. }) => self.picker.as_ref().map(|p| p.selected).unwrap_or(0),
                _ => 0,
            };
            self.picker = PopupPicker::at_file(start, end, &q, &self.workspace_files).map(|mut p| {
                p.selected = prev_sel.min(p.len().saturating_sub(1));
                p
            });
            return;
        }

        if !matches!(
            self.picker.as_ref().map(|p| &p.kind),
            Some(
                PickerKind::Model { .. }
                    | PickerKind::Session { .. }
                    | PickerKind::Undo { .. }
            )
        ) {
            self.picker = None;
        }
    }

    fn push_item(&mut self, item: TranscriptItem) {
        self.transcript.push(item);
    }

    fn ensure_cache(&mut self, width: usize) {
        if self.cached_width != width || self.cached_expanded != self.expanded_details {
            self.cached_lines.clear();
            self.cached_count = 0;
            self.cached_width = width;
            self.cached_expanded = self.expanded_details;
        }
        if self.cached_count < self.transcript.len() {
            let expanded = self.expanded_details;
            for item in &self.transcript[self.cached_count..] {
                self.cached_lines.extend(item.render(width, expanded));
            }
            self.cached_count = self.transcript.len();
        }
    }

    fn scroll_up(&mut self, lines: usize) {
        self.follow_tail = false;
        self.scroll_offset = self.scroll_offset.saturating_sub(lines);
    }

    fn scroll_down(&mut self, lines: usize, total_lines: usize) {
        let max_scroll = total_lines.saturating_sub(self.last_chat_height);
        self.scroll_offset = (self.scroll_offset + lines).min(max_scroll);
        if self.scroll_offset >= max_scroll {
            self.follow_tail = true;
        }
    }

    fn jump_to_bottom(&mut self) {
        self.follow_tail = true;
    }

    fn estimated_tokens(&self) -> usize {
        estimate_messages_tokens(&self.messages)
    }

    fn set_hint(&mut self, msg: impl Into<String>) {
        self.ephemeral_hint = Some((msg.into(), Instant::now()));
    }

    fn total_transcript_lines(&self) -> usize {
        self.cached_lines.len() + self.live_lines_snapshot.len()
    }

    fn transcript_line(&self, idx: usize) -> Option<&Line<'static>> {
        if idx < self.cached_lines.len() {
            self.cached_lines.get(idx)
        } else {
            self.live_lines_snapshot.get(idx - self.cached_lines.len())
        }
    }

    fn screen_to_text_pos(&self, col: u16, row: u16) -> Option<TextPos> {
        let area = self.last_text_area;
        if area.width == 0 || area.height == 0 {
            return None;
        }
        if col < area.x
            || col >= area.x + area.width
            || row < area.y
            || row >= area.y + area.height
        {
            return None;
        }
        let total = self.total_transcript_lines();
        if total == 0 {
            return None;
        }
        let rel_y = (row - area.y) as usize;
        let line = (self.scroll_offset + rel_y).min(total - 1);
        let rel_x = (col - area.x) as usize;
        Some(TextPos { line, col: rel_x })
    }

    fn drag_to_text_pos(&mut self, col: u16, row: u16, total_lines: usize) -> Option<TextPos> {
        let area = self.last_text_area;
        if area.width == 0 || area.height == 0 || total_lines == 0 {
            return None;
        }
        if row < area.y {
            self.scroll_up(1);
            return Some(TextPos {
                line: self.scroll_offset.min(total_lines - 1),
                col: 0,
            });
        }
        if row >= area.y + area.height {
            self.scroll_down(1, total_lines);
            let bottom = (self.scroll_offset + area.height as usize)
                .saturating_sub(1)
                .min(total_lines - 1);
            return Some(TextPos {
                line: bottom,
                col: usize::MAX,
            });
        }
        let rel_y = (row - area.y) as usize;
        let line = (self.scroll_offset + rel_y).min(total_lines - 1);
        let rel_x = if col < area.x {
            0
        } else if col >= area.x + area.width {
            usize::MAX
        } else {
            (col - area.x) as usize
        };
        Some(TextPos { line, col: rel_x })
    }

    fn copy_text_with_hint(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        match selection::copy_to_clipboard(text) {
            Ok(()) => {
                let line_count = text.lines().count().max(1);
                let char_count = text.chars().count();
                let unit = if line_count == 1 { "line" } else { "lines" };
                self.set_hint(format!("Copied {line_count} {unit} ({char_count} chars) to clipboard"));
            }
            Err(e) => {
                self.set_hint(format!("Copy failed: {e}"));
            }
        }
    }

    fn start_turn(&mut self, user_input: String, images: Vec<ImageAttachment>) {
        let (augmented, attached) = expand_at_file_mentions(&user_input);
        if !attached.is_empty() {
            let list = attached
                .iter()
                .map(|p| format!("@{p}"))
                .collect::<Vec<_>>()
                .join(", ");
            self.push_item(TranscriptItem::Notice(format!("Attached {list}")));
        }

        let content = build_multimodal_content(&augmented, &images);
        self.messages.push(json!({ "role": "user", "content": content }));
        self.jump_to_bottom();

        let config = AgentConfig {
            params: RequestParams {
                model: self.model.clone(),
                temp: self.temp,
                max_tokens: self.max_tokens,
                repeat_penalty: self.repeat_penalty,
                thinking: self.thinking,
            },
            max_steps: self.max_steps,
            mode: self.mode,
        };

        let cancel = CancellationToken::new();
        let (tx, rx) = mpsc::unbounded_channel();
        let messages = self.messages.clone();
        let client = self.client.clone();
        let perms = self.perms.clone();
        let cancel_clone = cancel.clone();

        let handle = tokio::spawn(async move {
            run_agent_turn(client, config, messages, perms, tx, cancel_clone).await
        });

        self.active = Some(ActiveTurn {
            cancel,
            started_at: Instant::now(),
            phase: AgentPhase::Connecting,
            live_reasoning: String::new(),
            live_content: String::new(),
            live_tool_output: Vec::new(),
            rx,
            handle,
            approval: None,
        });
    }
}

#[allow(clippy::too_many_arguments)]
pub async fn run_tui(
    args: AgentArgs,
    client: LlmClient,
    model: String,
    max_ctx: usize,
    server_info: ServerInfo,
    instructions: Option<ProjectInstructions>,
    system_prompt: String,
    initial_session: Option<LoadedSession>,
) -> Result<(), String> {
    let orig_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let _ = execute!(
            io::stdout(),
            PopKeyboardEnhancementFlags,
            DisableMouseCapture,
            DisableBracketedPaste,
            LeaveAlternateScreen,
            crossterm::cursor::Show
        );
        let _ = disable_raw_mode();
        orig_hook(info);
    }));

    let _guard = TerminalGuard::enter(!args.no_mouse)
        .map_err(|e| format!("failed to enter TUI mode: {e}"))?;
    let backend = CrosstermBackend::new(io::stdout());
    let mut terminal =
        Terminal::new(backend).map_err(|e| format!("failed to initialize terminal: {e}"))?;
    terminal
        .clear()
        .map_err(|e| format!("failed to clear terminal: {e}"))?;

    let initial_git = probe_git_status().await;
    let (git_tx, mut git_rx) = mpsc::unbounded_channel();
    let (probe_tx, mut probe_rx) = mpsc::unbounded_channel();

    let mut state = TuiState::new(
        &args,
        client,
        model,
        max_ctx,
        server_info,
        instructions,
        system_prompt,
        initial_session,
        initial_git,
        git_tx,
        probe_tx,
    );
    let mut events = EventStream::new();
    let mut tick = tokio::time::interval(Duration::from_millis(90));

    loop {
        while let Ok(gs) = git_rx.try_recv() {
            state.git_status = gs;
        }
        while let Ok(info) = probe_rx.try_recv() {
            if let Some(ctx) = info.max_ctx {
                state.apply_detected_max_ctx(ctx);
            }
            if let Some(TranscriptItem::Banner { info: b_info, .. }) = state.transcript.first_mut()
            {
                if info.reachable && !b_info.reachable {
                    *b_info = info;
                    state.cached_lines.clear();
                    state.cached_count = 0;
                }
            }
        }
        let total_lines = draw_fullscreen(&mut terminal, &mut state)?;
        if state.should_quit {
            break;
        }

        let mut agent_event: Option<Option<AgentEvent>> = None;
        let mut compact_done: Option<Result<Result<CompactResult, LlmError>, tokio::task::JoinError>> = None;
        let mut shell_line: Option<Option<String>> = None;
        let mut shell_done: Option<Result<Result<String, String>, tokio::task::JoinError>> = None;
        let mut term_event: Option<Result<Event, io::Error>> = None;
        let mut clipboard_done: Option<Result<Result<Option<ImageAttachment>, String>, tokio::task::JoinError>> = None;
        let mut ticked = false;

        if let Some(active) = state.active.as_mut() {
            tokio::select! {
                ev = active.rx.recv() => { agent_event = Some(ev); }
                ev = events.next() => { term_event = ev; }
                _ = tick.tick() => { ticked = true; }
            }
        } else if let Some(compact) = state.active_compact.as_mut() {
            tokio::select! {
                res = &mut compact.handle => { compact_done = Some(res); }
                ev = events.next() => { term_event = ev; }
                _ = tick.tick() => { ticked = true; }
            }
        } else if let Some(shell) = state.active_shell.as_mut() {
            tokio::select! {
                line = shell.line_rx.recv() => { shell_line = Some(line); }
                res = &mut shell.handle => { shell_done = Some(res); }
                ev = events.next() => { term_event = ev; }
                _ = tick.tick() => { ticked = true; }
            }
        } else if let Some(clip) = state.clipboard_read.as_mut() {
            tokio::select! {
                res = &mut clip.handle => { clipboard_done = Some(res); }
                ev = events.next() => { term_event = ev; }
                _ = tick.tick() => { ticked = true; }
            }
        } else {
            tokio::select! {
                ev = events.next() => { term_event = ev; }
                _ = tick.tick() => { ticked = true; }
            }
        }

        if ticked {
            state.spinner_tick = state.spinner_tick.wrapping_add(1);
            if let Some((_, at)) = &state.ephemeral_hint {
                if at.elapsed() > Duration::from_secs(3) {
                    state.ephemeral_hint = None;
                }
            }
        }

        if let Some(ev_opt) = agent_event {
            match ev_opt {
                Some(ev) => handle_agent_event(&mut state, ev),
                None => finish_active_turn(&mut state).await,
            }
        }

        if let Some(Some(line)) = shell_line {
            if let Some(shell) = state.active_shell.as_mut() {
                shell.live_output.push(line);
                if shell.live_output.len() > 80 {
                    let drop_n = shell.live_output.len() - 80;
                    shell.live_output.drain(..drop_n);
                }
            }
        }

        if let Some(res) = shell_done {
            finish_active_shell(&mut state, res);
        }

        if let Some(res) = compact_done {
            state.active_compact = None;
            match res {
                Ok(Ok(compacted)) => {
                    state.messages = compacted.new_messages;
                    state.last_usage = None;
                    state.context_warned = false;
                    state.pending_auto_compact = false;
                    state.selection = None;
                    if let Some(sess) = state.session.as_mut() {
                        let _ = sess.record_replace("compact", &state.messages);
                    }
                    state.push_item(TranscriptItem::Notice(format!(
                        "Compacted conversation (~{} -> ~{} est tokens).",
                        render::format_k(compacted.before_est),
                        render::format_k(compacted.after_est),
                    )));
                    state.push_item(TranscriptItem::Assistant(compacted.summary));
                    state.jump_to_bottom();
                    state.maybe_drain_queue();
                }
                Ok(Err(LlmError::Cancelled)) => {
                    state.push_item(TranscriptItem::Notice("Compaction cancelled.".into()));
                }
                Ok(Err(LlmError::Failed(e))) => {
                    state.push_item(TranscriptItem::Error(format!("Compaction failed: {e}")));
                }
                Err(e) => {
                    state.push_item(TranscriptItem::Error(format!("Compaction task error: {e}")));
                }
            }
        }

        if let Some(res) = clipboard_done {
            state.clipboard_read = None;
            match res {
                Ok(Ok(Some(img))) => {
                    let count = state.pending_images.len() + 1;
                    state.pending_images.push(img);
                    state.set_hint(format!("{count} image(s) attached — Ctrl+V to add more, Enter to send"));
                }
                Ok(Ok(None)) => {
                    state.set_hint("No image in clipboard");
                }
                Ok(Err(e)) => {
                    state.set_hint(format!("Clipboard error: {e}"));
                }
                Err(e) => {
                    state.set_hint(format!("Clipboard task error: {e}"));
                }
            }
        }

        if let Some(Ok(ev)) = term_event {
            handle_term_event(&mut state, ev, total_lines).await;
        }
    }

    // Flush any remaining messages before exiting alternate screen
    if let Some(sess) = state.session.as_mut() {
        let _ = sess.sync_new_messages(&state.messages);
    }
    let resume_id = state
        .session
        .as_ref()
        .filter(|s| s.is_saved())
        .map(|s| s.id.clone());

    let base_url_for_hint = state.client.base_url().to_string();
    let explicit_max_ctx = if state.max_ctx_explicit {
        Some(state.max_ctx)
    } else {
        None
    };

    drop(terminal);
    drop(_guard);

    if let Some(id) = resume_id {
        let mut cmd = String::from("kkama-agent");
        if base_url_for_hint != "http://127.0.0.1:8080/v1" {
            cmd.push_str(&format!(" --url {base_url_for_hint}"));
        }
        if let Some(ctx) = explicit_max_ctx {
            cmd.push_str(&format!(" --max-ctx {ctx}"));
        }
        cmd.push_str(&format!(" --resume {id}"));
        println!("Resume this session with:\n  {cmd}");
    }

    Ok(())
}

fn finish_active_shell(
    state: &mut TuiState,
    res: Result<Result<String, String>, tokio::task::JoinError>,
) {
    let Some(shell) = state.active_shell.take() else {
        return;
    };
    let cmd = shell.command;
    let was_cancelled = shell.cancel.is_cancelled();

    match res {
        Ok(Ok(output)) => {
            let ok = output.starts_with("exit_code: 0");
            let first_lines: Vec<&str> = output.lines().take(3).collect();
            let mut preview = first_lines.join(" | ");
            if preview.len() > 140 {
                let cut = preview.floor_char_boundary(137);
                preview.truncate(cut);
                preview.push_str("...");
            }
            state.push_item(TranscriptItem::Tool {
                summary: format!("$ {cmd}"),
                preview,
                full_output: output.clone(),
                ok,
            });
            // Inject command output into conversation context so follow-ups can reference it
            state.messages.push(json!({
                "role": "user",
                "content": format!("[Shell command run by user]\n$ {cmd}\n{output}")
            }));
            state.messages.push(json!({
                "role": "assistant",
                "content": "Noted the command output."
            }));
            if let Some(sess) = state.session.as_mut() {
                let _ = sess.sync_new_messages(&state.messages);
            }
            state.files_indexed = false;
            state.trigger_git_refresh();
            state.jump_to_bottom();
            state.maybe_drain_queue();
        }
        Ok(Err(e)) => {
            if was_cancelled {
                state.push_item(TranscriptItem::Notice(format!("Cancelled `$ {cmd}`.")));
            } else {
                state.push_item(TranscriptItem::Error(format!("$ {cmd}: {e}")));
            }
            state.trigger_git_refresh();
        }
        Err(e) => {
            state.push_item(TranscriptItem::Error(format!("Shell task error: {e}")));
        }
    }
}

async fn finish_active_turn(state: &mut TuiState) {
    if let Some(active) = state.active.take() {
        let was_cancelled = active.cancel.is_cancelled();
        if let Ok(outcome) = active.handle.await {
            state.messages = outcome.messages;
            state.perms = outcome.perms;
            state.files_indexed = false;
            if let Some(sess) = state.session.as_mut() {
                let _ = sess.sync_new_messages(&state.messages);
            }
            state.trigger_git_refresh();
            state.trigger_server_probe();
        }
        if !was_cancelled {
            if state.pending_auto_compact && state.auto_compact && state.messages.len() > 2 {
                state.pending_auto_compact = false;
                state.push_item(TranscriptItem::Notice(
                    "Context reached >=85% — auto-compacting conversation...".into(),
                ));
                state.start_compact(None);
            } else {
                state.maybe_drain_queue();
            }
        }
    }
}

fn handle_agent_event(state: &mut TuiState, ev: AgentEvent) {
    match ev {
        AgentEvent::Phase(phase) => {
            if let Some(active) = state.active.as_mut() {
                active.phase = phase;
            }
        }
        AgentEvent::ReasoningDelta(delta) => {
            if let Some(active) = state.active.as_mut() {
                active.live_reasoning.push_str(&delta);
            }
        }
        AgentEvent::ContentDelta(delta) => {
            if let Some(active) = state.active.as_mut() {
                active.live_content.push_str(&delta);
            }
        }
        AgentEvent::StepUsage(usage) => {
            if let Some(server_ctx) = usage.max_ctx {
                state.apply_detected_max_ctx(server_ctx);
            }
            if state.max_ctx > 0 && usage.total_tokens > 0 {
                let pct = (usage.total_tokens * 100) / state.max_ctx;
                if pct >= 85 && state.auto_compact {
                    state.pending_auto_compact = true;
                } else if !state.context_warned && pct >= 80 {
                    state.context_warned = true;
                    state.push_item(TranscriptItem::Notice(format!(
                        "Context usage reached {pct}% ({}/{}) — run /compact to summarize older turns.",
                        render::format_k(usage.total_tokens),
                        render::format_k(state.max_ctx)
                    )));
                }
            }
            state.last_usage = Some(usage);
        }
        AgentEvent::AssistantStepDone { reasoning, content } => {
            if let Some(active) = state.active.as_mut() {
                active.live_reasoning.clear();
                active.live_content.clear();
            }
            if !reasoning.trim().is_empty() {
                state.push_item(TranscriptItem::Thinking(reasoning));
            }
            if !content.trim().is_empty() {
                state.push_item(TranscriptItem::Assistant(content));
            }
        }
        AgentEvent::ToolStarted {
            step: _,
            max_steps: _,
            summary,
        } => {
            if let Some(active) = state.active.as_mut() {
                active.live_tool_output.clear();
                active.phase = AgentPhase::ToolRunning(summary);
            }
        }
        AgentEvent::ToolOutputLine(line) => {
            if let Some(active) = state.active.as_mut() {
                active.live_tool_output.push(line);
                if active.live_tool_output.len() > 80 {
                    let drop_n = active.live_tool_output.len() - 80;
                    active.live_tool_output.drain(..drop_n);
                }
            }
        }
        AgentEvent::EditDiffPreview(diff) => {
            state.push_item(TranscriptItem::Diff(diff));
        }
        AgentEvent::EditCheckpoint(mut cp) => {
            cp.seq = state.next_checkpoint_seq;
            state.next_checkpoint_seq += 1;
            state.checkpoints.push(cp);
            state.trigger_git_refresh();
        }
        AgentEvent::ToolFinished {
            summary,
            preview,
            full_output,
            ok,
        } => {
            if let Some(active) = state.active.as_mut() {
                active.live_tool_output.clear();
            }
            state.push_item(TranscriptItem::Tool {
                summary,
                preview,
                full_output,
                ok,
            });
        }
        AgentEvent::ApprovalNeeded { request, reply } => {
            let (label, session_label) = match &request {
                ApprovalRequest::EditFile { diff } => (
                    format!("Apply edit to {}?", diff.path),
                    "Allow edits this session (a)".to_string(),
                ),
                ApprovalRequest::RunCommand { prefix, .. } => {
                    let short_pref = if prefix.len() > 22 {
                        format!("{}…", &prefix[..prefix.floor_char_boundary(21)])
                    } else {
                        prefix.clone()
                    };
                    (
                        "Run this command?".to_string(),
                        format!("Allow \"{short_pref}\" (a)"),
                    )
                }
            };
            state.push_item(TranscriptItem::ApprovalPreview(request));
            state.jump_to_bottom();
            if let Some(active) = state.active.as_mut() {
                active.approval = Some(PendingApproval {
                    label,
                    session_label,
                    selected: 0,
                    entering_note: false,
                    deny_note: String::new(),
                    reply,
                });
            }
        }
        AgentEvent::Notice(msg) => {
            state.push_item(TranscriptItem::Notice(msg));
        }
        AgentEvent::TurnCancelled => {
            let partial = state
                .active
                .as_mut()
                .map(|a| {
                    a.live_reasoning.clear();
                    a.live_tool_output.clear();
                    a.approval = None;
                    std::mem::take(&mut a.live_content)
                })
                .unwrap_or_default();
            if !partial.trim().is_empty() {
                state.push_item(TranscriptItem::Assistant(partial));
            }
            state.push_item(TranscriptItem::Notice("Cancelled.".into()));
        }
        AgentEvent::Error(err) => {
            state.push_item(TranscriptItem::Error(err));
        }
        AgentEvent::TurnDone => {}
    }
}

async fn handle_term_event(state: &mut TuiState, ev: Event, total_lines: usize) {
    match ev {
        Event::Paste(pasted) => {
            state.composer.insert_str(&pasted);
            state.refresh_composer_picker();
        }
        Event::Mouse(mouse) => handle_mouse_event(state, mouse, total_lines),
        Event::Key(key) => {
            if key.kind == KeyEventKind::Release {
                return;
            }
            handle_key(state, key, total_lines).await;
        }
        Event::Resize(_, _) => {
            state.selection = None;
        }
        _ => {}
    }
}

fn handle_mouse_event(state: &mut TuiState, mouse: MouseEvent, total_lines: usize) {
    match mouse.kind {
        MouseEventKind::ScrollUp => state.scroll_up(3),
        MouseEventKind::ScrollDown => state.scroll_down(3, total_lines),
        MouseEventKind::Down(MouseButton::Left) => {
            if let Some(pos) = state.screen_to_text_pos(mouse.column, mouse.row) {
                let clicks = state.click_tracker.register(pos);
                let sel = match clicks {
                    2 => {
                        if let Some((ws, we)) = state
                            .transcript_line(pos.line)
                            .and_then(|line| selection::word_bounds_at_col(line, pos.col))
                        {
                            TextSelection::start_word(pos.line, ws, we)
                        } else {
                            TextSelection::start_char(pos)
                        }
                    }
                    3 => TextSelection::start_line(pos.line),
                    _ => TextSelection::start_char(pos),
                };
                state.selection = Some(sel);
            } else {
                state.selection = None;
            }
        }
        MouseEventKind::Drag(MouseButton::Left) => {
            let is_dragging = state.selection.as_ref().map(|s| s.dragging).unwrap_or(false);
            if !is_dragging {
                return;
            }
            let Some(new_pos) = state.drag_to_text_pos(mouse.column, mouse.row, total_lines) else {
                return;
            };
            let mode = state
                .selection
                .as_ref()
                .map(|s| s.mode)
                .unwrap_or(SelectionMode::Char);
            let word_bounds = if mode == SelectionMode::Word {
                state
                    .transcript_line(new_pos.line)
                    .and_then(|line| selection::word_bounds_at_col(line, new_pos.col))
            } else {
                None
            };
            if let Some(sel) = state.selection.as_mut() {
                match sel.mode {
                    SelectionMode::Char => {
                        if new_pos != sel.anchor {
                            sel.has_dragged = true;
                        }
                        sel.focus = new_pos;
                    }
                    SelectionMode::Word => {
                        if let Some((ws, we)) = word_bounds {
                            if new_pos < sel.anchor {
                                sel.focus = TextPos {
                                    line: new_pos.line,
                                    col: ws,
                                };
                            } else {
                                sel.focus = TextPos {
                                    line: new_pos.line,
                                    col: we,
                                };
                            }
                        } else {
                            sel.focus = new_pos;
                        }
                    }
                    SelectionMode::Line => {
                        if new_pos.line < sel.anchor.line {
                            sel.focus = TextPos {
                                line: new_pos.line,
                                col: 0,
                            };
                        } else {
                            sel.focus = TextPos {
                                line: new_pos.line,
                                col: usize::MAX,
                            };
                        }
                    }
                }
            }
            if state.selection.as_ref().is_some_and(|s| s.has_dragged) && state.is_busy() {
                state.follow_tail = false;
            }
        }
        MouseEventKind::Up(MouseButton::Left) => {
            let Some(mut sel) = state.selection.take() else {
                return;
            };
            if !sel.dragging {
                state.selection = Some(sel);
                return;
            }
            sel.dragging = false;
            if sel.mode == SelectionMode::Char {
                if let Some(end_pos) = state.screen_to_text_pos(mouse.column, mouse.row) {
                    if end_pos != sel.anchor {
                        sel.has_dragged = true;
                        sel.focus = end_pos;
                    }
                }
            }
            if !sel.is_active_highlight() {
                return;
            }
            let text = selection::extract_selected_text(
                &sel,
                &state.cached_lines,
                &state.live_lines_snapshot,
            );
            if text.is_empty() {
                return;
            }
            state.copy_text_with_hint(&text);
            state.selection = Some(sel);
        }
        _ => {}
    }
}

async fn handle_key(state: &mut TuiState, key: KeyEvent, total_lines: usize) {
    // 1. Transcript scroll keys (always available)
    match key.code {
        KeyCode::PageUp => {
            let step = (state.last_chat_height / 2).max(3);
            state.scroll_up(step);
            return;
        }
        KeyCode::PageDown => {
            let step = (state.last_chat_height / 2).max(3);
            state.scroll_down(step, total_lines);
            return;
        }
        _ => {}
    }

    // 2. If an approval prompt is active, handle selector or deny-note input
    if let Some(active) = state.active.as_mut() {
        if let Some(ap) = active.approval.as_mut() {
            if ap.entering_note {
                match key.code {
                    KeyCode::Esc => {
                        ap.entering_note = false;
                        ap.deny_note.clear();
                    }
                    KeyCode::Enter => {
                        if let Some(ap) = active.approval.take() {
                            let note = ap.deny_note.trim().to_string();
                            let opt = if note.is_empty() { None } else { Some(note) };
                            let _ = ap.reply.send(ApprovalDecision::Deny(opt));
                        }
                    }
                    KeyCode::Backspace => {
                        ap.deny_note.pop();
                    }
                    KeyCode::Char('c') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                        if let Some(ap) = active.approval.take() {
                            let _ = ap.reply.send(ApprovalDecision::Deny(Some("Cancelled".into())));
                        }
                        active.cancel.cancel();
                    }
                    KeyCode::Char(c) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                        ap.deny_note.push(c);
                    }
                    _ => {}
                }
                return;
            }

            match key.code {
                KeyCode::Left | KeyCode::Up => {
                    ap.selected = if ap.selected == 0 { 3 } else { ap.selected - 1 };
                    return;
                }
                KeyCode::Right | KeyCode::Down | KeyCode::Tab => {
                    ap.selected = (ap.selected + 1) % 4;
                    return;
                }
                KeyCode::Char('y') | KeyCode::Char('Y') => {
                    if let Some(ap) = active.approval.take() {
                        let _ = ap.reply.send(ApprovalDecision::AllowOnce);
                    }
                    return;
                }
                KeyCode::Char('a') | KeyCode::Char('A') => {
                    if let Some(ap) = active.approval.take() {
                        let _ = ap.reply.send(ApprovalDecision::AllowSessionScope);
                    }
                    return;
                }
                KeyCode::Char('n') | KeyCode::Char('N') | KeyCode::Esc => {
                    if let Some(ap) = active.approval.take() {
                        let _ = ap.reply.send(ApprovalDecision::Deny(None));
                    }
                    return;
                }
                KeyCode::Char('d') | KeyCode::Char('D') => {
                    ap.entering_note = true;
                    ap.deny_note.clear();
                    return;
                }
                KeyCode::Char('c') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                    if let Some(ap) = active.approval.take() {
                        let _ = ap.reply.send(ApprovalDecision::Deny(Some("Cancelled".into())));
                    }
                    active.cancel.cancel();
                    return;
                }
                KeyCode::Enter => {
                    if ap.selected == 3 {
                        ap.entering_note = true;
                        ap.deny_note.clear();
                    } else if let Some(ap) = active.approval.take() {
                        let decision = match ap.selected {
                            0 => ApprovalDecision::AllowOnce,
                            1 => ApprovalDecision::AllowSessionScope,
                            _ => ApprovalDecision::Deny(None),
                        };
                        let _ = ap.reply.send(decision);
                    }
                    return;
                }
                _ => return,
            }
        }
    }

    // 3. If a popup picker (Slash / @file / Model) is open, intercept navigation & selection keys
    if state.picker.is_some() {
        match key.code {
            KeyCode::Up => {
                if let Some(p) = state.picker.as_mut() {
                    p.move_up();
                }
                return;
            }
            KeyCode::Down => {
                if let Some(p) = state.picker.as_mut() {
                    p.move_down();
                }
                return;
            }
            KeyCode::Esc => {
                state.picker = None;
                return;
            }
            KeyCode::Tab => {
                apply_picker_selection(state, false).await;
                return;
            }
            KeyCode::Enter
                if !key.modifiers.intersects(
                    KeyModifiers::SHIFT | KeyModifiers::ALT | KeyModifiers::CONTROL,
                ) =>
            {
                apply_picker_selection(state, true).await;
                return;
            }
            _ => {
                // If Model, Session, or Undo picker was open and user types a character, close it and pass through
                if matches!(
                    state.picker.as_ref().map(|p| &p.kind),
                    Some(
                        PickerKind::Model { .. }
                            | PickerKind::Session { .. }
                            | PickerKind::Undo { .. }
                    )
                ) {
                    state.picker = None;
                }
            }
        }
    }

    // 4. Global shortcuts
    if key.code == KeyCode::Char('o') && key.modifiers.contains(KeyModifiers::CONTROL) {
        state.expanded_details = !state.expanded_details;
        let msg = if state.expanded_details {
            "Expanded reasoning & tool outputs (Ctrl+O to collapse)"
        } else {
            "Collapsed reasoning & tool outputs (Ctrl+O to expand)"
        };
        state.set_hint(msg);
        return;
    }

    if key.code == KeyCode::Up && key.modifiers.contains(KeyModifiers::ALT) {
        if state.composer.is_empty() {
            if let Some(queued) = state.queued_prompts.pop_back() {
                state.composer.set_text(queued);
                state.set_hint("Popped queued prompt back to editor");
                return;
            }
        }
    }

    if key.code == KeyCode::BackTab {
        state.mode = state.mode.next();
        match state.mode {
            PermissionMode::Yolo => {
                state.perms.allow_all_edits = true;
                state.perms.allow_all_cmds = true;
            }
            PermissionMode::AutoEdit => {
                state.perms.allow_all_edits = true;
                state.perms.allow_all_cmds = false;
            }
            PermissionMode::Ask | PermissionMode::Plan => {
                state.perms.allow_all_edits = false;
                state.perms.allow_all_cmds = false;
            }
        }
        state.set_hint(format!("Mode switched to {}", state.mode.label()));
        return;
    }

    if key.code == KeyCode::Esc {
        if let Some(active) = state.active.as_ref() {
            active.cancel.cancel();
            state.set_hint("Cancelling...");
        } else if let Some(shell) = state.active_shell.as_ref() {
            shell.cancel.cancel();
            state.set_hint("Cancelling command...");
        } else if let Some(compact) = state.active_compact.as_ref() {
            compact.cancel.cancel();
            state.set_hint("Cancelling compaction...");
        } else if state.selection.is_some() {
            state.selection = None;
        } else if !state.follow_tail {
            state.jump_to_bottom();
        }
        return;
    }

    if key.code == KeyCode::Char('c') && key.modifiers.contains(KeyModifiers::CONTROL) {
        if let Some(active) = state.active.as_ref() {
            active.cancel.cancel();
            state.set_hint("Cancelling...");
            return;
        }
        if let Some(shell) = state.active_shell.as_ref() {
            shell.cancel.cancel();
            state.set_hint("Cancelling command...");
            return;
        }
        if let Some(compact) = state.active_compact.as_ref() {
            compact.cancel.cancel();
            state.set_hint("Cancelling compaction...");
            return;
        }
        if !state.composer.is_empty() {
            state.composer.clear();
            state.picker = None;
            state.last_ctrl_c = None;
            state.set_hint("Cleared input");
            return;
        }
        if let Some(prev) = state.last_ctrl_c {
            if prev.elapsed() < Duration::from_millis(1500) {
                state.should_quit = true;
                return;
            }
        }
        state.last_ctrl_c = Some(Instant::now());
        state.set_hint("Press Ctrl+C again to exit");
        return;
    }

    if key.code == KeyCode::Char('d') && key.modifiers.contains(KeyModifiers::CONTROL) {
        if !state.is_busy() && state.composer.is_empty() {
            state.should_quit = true;
            return;
        }
    }

    // Ctrl+V: paste image from clipboard
    if key.code == KeyCode::Char('v') && key.modifiers.contains(KeyModifiers::CONTROL) {
        if state.clipboard_read.is_some() {
            state.set_hint("Already reading clipboard...");
        } else {
            state.set_hint("Reading clipboard...");
            let handle = tokio::task::spawn_blocking(read_clipboard_image);
            state.clipboard_read = Some(PendingClipboardRead { handle });
        }
        return;
    }

    // 5. Composer editing keys
    let mut composer_changed = false;
    match key.code {
        KeyCode::Enter => {
            if key.modifiers.intersects(
                KeyModifiers::SHIFT | KeyModifiers::ALT | KeyModifiers::CONTROL,
            ) {
                state.composer.newline();
                composer_changed = true;
            } else if state.composer.consume_backslash_before_cursor() {
                state.composer.newline();
                composer_changed = true;
            } else if state.is_busy() {
                if let Some(input) = state.composer.take_submit() {
                    state.picker = None;
                    if input.starts_with('/') {
                        state.composer.set_text(input);
                        state.set_hint("Wait or press Esc before running slash commands");
                    } else if !state.pending_images.is_empty() {
                        state.set_hint("Cannot queue images while busy — wait or clear attachments");
                    } else {
                        state.queued_prompts.push_back(input);
                        state.set_hint(format!(
                            "Queued prompt ({}) — Alt+↑ to pull back",
                            state.queued_prompts.len()
                        ));
                    }
                }
            } else if let Some(input) = state.composer.take_submit() {
                state.picker = None;
                if input.starts_with('/') {
                    handle_slash_command(state, &input).await;
                } else {
                    state.submit_input_now(input);
                }
            }
        }
        KeyCode::Char('\n') => {
            state.composer.newline();
            composer_changed = true;
        }
        KeyCode::Char('j') if key.modifiers.contains(KeyModifiers::CONTROL) => {
            state.composer.newline();
            composer_changed = true;
        }
        KeyCode::Char('u') if key.modifiers.contains(KeyModifiers::CONTROL) => {
            state.composer.clear();
            if !state.pending_images.is_empty() {
                state.pending_images.clear();
                state.set_hint("Cleared input and attachments");
            } else {
                state.set_hint("Cleared input");
            }
            composer_changed = true;
        }
        KeyCode::Char('w') if key.modifiers.contains(KeyModifiers::CONTROL) => {
            state.composer.delete_word_back();
            composer_changed = true;
        }
        KeyCode::Char('a') if key.modifiers.contains(KeyModifiers::CONTROL) => {
            state.composer.move_home();
            composer_changed = true;
        }
        KeyCode::Char('e') if key.modifiers.contains(KeyModifiers::CONTROL) => {
            state.composer.move_end();
            composer_changed = true;
        }
        KeyCode::Backspace => {
            state.composer.backspace();
            composer_changed = true;
        }
        KeyCode::Delete => {
            state.composer.delete();
            composer_changed = true;
        }
        KeyCode::Left => {
            state.composer.move_left();
            composer_changed = true;
        }
        KeyCode::Right => {
            state.composer.move_right();
            composer_changed = true;
        }
        KeyCode::Home => {
            state.composer.move_home();
            composer_changed = true;
        }
        KeyCode::End => {
            state.composer.move_end();
            composer_changed = true;
        }
        KeyCode::Up => {
            state.composer.move_up();
            composer_changed = true;
        }
        KeyCode::Down => {
            state.composer.move_down();
            composer_changed = true;
        }
        KeyCode::Char(c) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
            state.composer.insert_char(c);
            composer_changed = true;
        }
        _ => {}
    }

    if composer_changed {
        state.selection = None;
        state.refresh_composer_picker();
    }
}

async fn apply_picker_selection(state: &mut TuiState, execute_on_enter: bool) {
    let Some(picker) = state.picker.take() else {
        return;
    };
    match picker.kind {
        PickerKind::Slash { indices } => {
            let Some(&cmd_idx) = indices.get(picker.selected) else {
                return;
            };
            let cmd = SLASH_COMMANDS[cmd_idx];
            if execute_on_enter {
                state.composer.clear();
                handle_slash_command(state, cmd.name).await;
            } else {
                // Tab completes command (with trailing space if it accepts args)
                let suffix = if cmd.args_hint.is_empty() { "" } else { " " };
                state.composer.set_text(format!("{}{suffix}", cmd.name));
                state.refresh_composer_picker();
            }
        }
        PickerKind::AtFile {
            start,
            end,
            matches,
        } => {
            if let Some(path) = matches.get(picker.selected) {
                state
                    .composer
                    .replace_range(start, end, &format!("@{path} "));
            }
        }
        PickerKind::Model { models, .. } => {
            if let Some(chosen) = models.get(picker.selected) {
                state.model = chosen.clone();
                state.push_item(TranscriptItem::Notice(format!(
                    "Switched model to {}",
                    state.model
                )));
                state.jump_to_bottom();
            }
        }
        PickerKind::Session { sessions } => {
            if let Some(chosen) = sessions.get(picker.selected) {
                match load_session_from_path(&chosen.path, &state.system_prompt) {
                    Ok(loaded) => state.restore_loaded_session(loaded),
                    Err(e) => state.push_item(TranscriptItem::Error(e)),
                }
            }
        }
        PickerKind::Undo { items } => {
            if let Some(chosen) = items.get(picker.selected) {
                match rollback_checkpoints(&mut state.checkpoints, chosen.stack_idx) {
                    Ok(notes) => {
                        let summary = notes.join("; ");
                        state.push_item(TranscriptItem::Notice(format!("Undo: {summary}")));
                        state.files_indexed = false;
                        state.trigger_git_refresh();
                    }
                    Err(e) => state.push_item(TranscriptItem::Error(e)),
                }
                state.jump_to_bottom();
            }
        }
    }
}

async fn handle_slash_command(state: &mut TuiState, input: &str) {
    let mut parts = input.split_whitespace();
    let cmd = parts.next().unwrap_or("");
    let arg = parts.next();
    let rest: String = input
        .strip_prefix(cmd)
        .unwrap_or("")
        .trim()
        .to_string();

    state.jump_to_bottom();

    match cmd {
        "/exit" | "/quit" => {
            state.should_quit = true;
        }
        "/mouse" => {
            state.mouse_capture = !state.mouse_capture;
            state.selection = None;
            let res = if state.mouse_capture {
                execute!(io::stdout(), EnableMouseCapture)
            } else {
                execute!(io::stdout(), DisableMouseCapture)
            };
            match res {
                Ok(()) => {
                    let msg = if state.mouse_capture {
                        "Mouse capture enabled (wheel scroll + built-in drag select/copy)."
                    } else {
                        "Mouse capture disabled (native terminal text selection active; use PageUp/PageDown to scroll)."
                    };
                    state.push_item(TranscriptItem::Notice(msg.into()));
                }
                Err(e) => {
                    state.push_item(TranscriptItem::Error(format!(
                        "Failed to toggle mouse capture: {e}"
                    )));
                }
            }
        }
        "/copy" => {
            let last_assistant = state.messages.iter().rev().find_map(|m| {
                if m.get("role").and_then(|v| v.as_str()) == Some("assistant") {
                    m.get("content")
                        .and_then(|v| v.as_str())
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string)
                } else {
                    None
                }
            });
            match last_assistant {
                Some(text) => state.copy_text_with_hint(&text),
                None => {
                    state.push_item(TranscriptItem::Notice(
                        "No assistant response to copy yet.".into(),
                    ));
                }
            }
        }
        "/clear" => {
            state.messages.truncate(1);
            state.last_usage = None;
            state.context_warned = false;
            if let Some(sess) = state.session.as_mut() {
                let _ = sess.record_replace("clear", &state.messages);
            }
            state.transcript.truncate(1);
            state.cached_lines.clear();
            state.cached_count = 0;
            state.scroll_offset = 0;
            state.selection = None;
            state.push_item(TranscriptItem::Notice("Conversation cleared.".into()));
        }
        "/compact" => {
            let focus = if rest.is_empty() { None } else { Some(rest) };
            state.start_compact(focus);
        }
        "/autocompact" => {
            state.auto_compact = !state.auto_compact;
            let status = if state.auto_compact {
                "enabled (triggers at 85% context)"
            } else {
                "disabled"
            };
            state.push_item(TranscriptItem::Notice(format!("Auto-compact {status}.")));
        }
        "/diff" => {
            match run_git_diff(arg).await {
                Ok(diff) if diff.trim().is_empty() => {
                    state.push_item(TranscriptItem::Notice(
                        "Working tree is clean (no git diff).".into(),
                    ));
                }
                Ok(diff) => {
                    state.push_item(TranscriptItem::GitDiff(diff));
                }
                Err(e) => {
                    state.push_item(TranscriptItem::Error(e));
                }
            }
            state.trigger_git_refresh();
        }
        "/undo" => {
            if state.checkpoints.is_empty() {
                state.push_item(TranscriptItem::Notice(
                    "No agent file edits to undo in this session.".into(),
                ));
            } else if arg.map(|s| s.eq_ignore_ascii_case("last")).unwrap_or(false)
                || state.checkpoints.len() == 1
            {
                let last_idx = state.checkpoints.len() - 1;
                match rollback_checkpoints(&mut state.checkpoints, last_idx) {
                    Ok(notes) => {
                        state.push_item(TranscriptItem::Notice(format!(
                            "Undo: {}",
                            notes.join("; ")
                        )));
                        state.files_indexed = false;
                        state.trigger_git_refresh();
                    }
                    Err(e) => state.push_item(TranscriptItem::Error(e)),
                }
            } else {
                state.picker = PopupPicker::undo(&state.checkpoints);
            }
        }
        "/resume" => {
            if let Some(prefix) = arg {
                match load_session_by_id_prefix(prefix, &state.system_prompt) {
                    Ok(loaded) => state.restore_loaded_session(loaded),
                    Err(e) => state.push_item(TranscriptItem::Error(e)),
                }
            } else {
                let sessions = list_sessions_for_cwd(20);
                if sessions.is_empty() {
                    state.push_item(TranscriptItem::Notice(
                        "No saved sessions found for this workspace yet.".into(),
                    ));
                } else {
                    state.picker = PopupPicker::session(sessions);
                }
            }
        }
        "/think" => {
            state.thinking = !state.thinking;
            let status = if state.thinking { "enabled" } else { "disabled" };
            state.push_item(TranscriptItem::Notice(format!(
                "Reasoning (<think>) {status}."
            )));
        }
        "/mode" => {
            state.mode = match arg.map(|s| s.to_ascii_lowercase()).as_deref() {
                Some("ask") => PermissionMode::Ask,
                Some("auto") | Some("auto-edit") => PermissionMode::AutoEdit,
                Some("plan") => PermissionMode::Plan,
                Some("yolo") => PermissionMode::Yolo,
                _ => state.mode.next(),
            };
            state.perms.allow_all_edits =
                matches!(state.mode, PermissionMode::AutoEdit | PermissionMode::Yolo);
            state.perms.allow_all_cmds = state.mode == PermissionMode::Yolo;
            state.push_item(TranscriptItem::Notice(format!(
                "Permission mode: {}",
                state.mode.label()
            )));
        }
        "/model" => {
            if let Some(new_model) = arg {
                state.model = new_model.to_string();
                state.push_item(TranscriptItem::Notice(format!(
                    "Model set to {}",
                    state.model
                )));
            } else {
                match state.client.list_models().await {
                    Ok(models) if !models.is_empty() => {
                        state.picker = PopupPicker::model(models, state.model.clone());
                    }
                    Ok(_) => {
                        state.push_item(TranscriptItem::Notice(format!(
                            "Active model: {} (server returned no model list)",
                            state.model
                        )));
                    }
                    Err(e) => {
                        state.push_item(TranscriptItem::Error(e));
                    }
                }
            }
        }
        "/stats" => {
            let msg = match &state.last_usage {
                Some(u) => format!(
                    "turns: {} | prompt: {} ({:.1} tok/s) | completion: {} ({:.1} tok/s) | total: {}/{} | cached: {}",
                    state.messages.len().saturating_sub(1),
                    u.prompt_tokens,
                    u.prompt_tps.unwrap_or(0.0),
                    u.completion_tokens,
                    u.decode_tps.unwrap_or(0.0),
                    u.total_tokens,
                    state.max_ctx,
                    u.cached_tokens.unwrap_or(0),
                ),
                None => format!(
                    "turns: {} | est tokens: ~{}/{}",
                    state.messages.len().saturating_sub(1),
                    state.estimated_tokens(),
                    state.max_ctx
                ),
            };
            state.push_item(TranscriptItem::Notice(msg));
        }
        "/help" => {
            let help = "\
Commands:
  /help                       Show this help
  /model [name]               Open interactive model picker or switch model
  /think                      Toggle <think> reasoning mode
  /mode [ask|auto|plan|yolo]  Switch permission mode (or press Shift+Tab)
  /compact [focus]            Summarize older turns to free context space
  /autocompact                Toggle automatic compaction at 85% context
  /resume [id]                Pick or resume a saved workspace session
  /diff [path]                Show colored git diff of workspace changes
  /undo [last]                Revert recent agent file edits via checkpoints
  /copy                       Copy last assistant response to clipboard
  /mouse                      Toggle mouse capture (off = native terminal select)
  /clear                      Reset conversation history
  /stats                      Show token, cache, and speed stats
  /exit                       Quit kkama-agent

Composer & Shortcuts:
  Enter                       Send prompt (or queue follow-up while busy)
  !<command>                  Run shell command directly & share output with model
  Shift+Enter / \\+Enter / Ctrl+J  Insert newline
  /                           Open slash-command palette
  @                           Fuzzy-search and attach workspace files
  Ctrl+O                      Expand / collapse reasoning & tool outputs
  Alt+↑                       Pull last queued prompt back into editor
  Shift+Tab                   Cycle permission mode
  PageUp / PageDown / Wheel   Scroll conversation history
  Mouse Drag / 2x / 3x Click  Select text & auto-copy to clipboard
  Esc / Ctrl+C                Cancel active generation or command";
            state.push_item(TranscriptItem::Assistant(help.to_string()));
        }
        _ => {
            state.push_item(TranscriptItem::Error(format!(
                "Unknown command '{cmd}'. Type /help."
            )));
        }
    }
}

fn draw_fullscreen(
    terminal: &mut Terminal<CrosstermBackend<Stdout>>,
    state: &mut TuiState,
) -> Result<usize, String> {
    let mut total_lines_out = 0usize;

    terminal
        .draw(|frame| {
            let area = frame.area();
            let approval_active = state
                .active
                .as_ref()
                .and_then(|a| a.approval.as_ref())
                .is_some();

            let activity_height = if approval_active { 3 } else { 1 };
            let picker_height = if !approval_active {
                state.picker.as_ref().map(|p| p.box_height()).unwrap_or(0)
            } else {
                0
            };
            let est_inner_w = area.width.saturating_sub(2).max(10) as usize;
            let desired_inner = state.composer.visual_row_count(est_inner_w).clamp(3, 8) as u16;
            let max_composer = area
                .height
                .saturating_sub(activity_height + picker_height + 5)
                .max(5);
            let composer_height = (desired_inner + 2).min(max_composer);
            let status_height = 1u16;

            let chunks = Layout::default()
                .direction(Direction::Vertical)
                .constraints([
                    Constraint::Min(3),
                    Constraint::Length(activity_height),
                    Constraint::Length(picker_height),
                    Constraint::Length(composer_height),
                    Constraint::Length(status_height),
                ])
                .split(area);

            // 1. Full-height scrollable transcript pane
            let chat_area = chunks[0];
            let text_area = Rect {
                x: chat_area.x + 1,
                y: chat_area.y,
                width: chat_area.width.saturating_sub(2),
                height: chat_area.height,
            };
            let chat_w = text_area.width.max(20) as usize;
            let chat_h = text_area.height as usize;
            state.last_chat_height = chat_h;
            state.last_text_area = text_area;

            state.ensure_cache(chat_w);

            let mut live_lines: Vec<Line<'static>> = Vec::new();
            if let Some(active) = &state.active {
                if !active.live_reasoning.is_empty() {
                    live_lines.extend(render::render_thinking_block(
                        &active.live_reasoning,
                        chat_w,
                        true,
                    ));
                }
                if !active.live_content.is_empty() {
                    live_lines.extend(render::render_markdown(&active.live_content, chat_w));
                }
                if !active.live_tool_output.is_empty() {
                    live_lines.extend(render::render_live_command_output(
                        &active.live_tool_output,
                        chat_w,
                    ));
                }
            }
            if let Some(shell) = &state.active_shell {
                if !shell.live_output.is_empty() {
                    live_lines.extend(render::render_live_command_output(
                        &shell.live_output,
                        chat_w,
                    ));
                }
            }
            state.live_lines_snapshot = live_lines;

            let total_lines = state.cached_lines.len() + state.live_lines_snapshot.len();
            total_lines_out = total_lines;
            let max_scroll = total_lines.saturating_sub(chat_h);
            if state.follow_tail {
                state.scroll_offset = max_scroll;
            } else if state.scroll_offset > max_scroll {
                state.scroll_offset = max_scroll;
            }

            let start = state.scroll_offset;
            let end = (start + chat_h).min(total_lines);
            let mut visible: Vec<Line<'static>> = Vec::with_capacity(end.saturating_sub(start));
            let cached_len = state.cached_lines.len();
            for idx in start..end {
                let raw_line = if idx < cached_len {
                    &state.cached_lines[idx]
                } else {
                    &state.live_lines_snapshot[idx - cached_len]
                };
                if let Some((cs, ce)) = state.selection.as_ref().and_then(|s| s.line_col_range(idx)) {
                    visible.push(selection::highlight_line(raw_line, cs, ce));
                } else {
                    visible.push(raw_line.clone());
                }
            }

            frame.render_widget(Paragraph::new(visible), text_area);

            if total_lines > chat_h {
                let mut sb_state = ScrollbarState::new(max_scroll).position(state.scroll_offset);
                let scrollbar = Scrollbar::new(ScrollbarOrientation::VerticalRight)
                    .begin_symbol(None)
                    .end_symbol(None)
                    .track_symbol(Some("│"))
                    .thumb_symbol("┃")
                    .style(Style::default().fg(Color::DarkGray));
                frame.render_stateful_widget(scrollbar, chat_area, &mut sb_state);
            }

            // 2. Activity / inline approval bar
            let activity_lines = build_activity_lines(state, !state.follow_tail);
            frame.render_widget(Paragraph::new(activity_lines), chunks[1]);

            // 3. Optional inline popup picker (/, @file, /model)
            if picker_height > 0 {
                if let Some(p) = &state.picker {
                    let p_block = Block::default()
                        .title(Span::styled(
                            p.title(),
                            Style::default()
                                .fg(Color::Cyan)
                                .add_modifier(Modifier::BOLD),
                        ))
                        .borders(Borders::ALL)
                        .border_type(BorderType::Rounded)
                        .border_style(Style::default().fg(Color::DarkGray));
                    let p_inner = p_block.inner(chunks[2]);
                    frame.render_widget(p_block, chunks[2]);
                    let p_lines = p.render_lines(p_inner.width as usize);
                    frame.render_widget(Paragraph::new(p_lines), p_inner);
                }
            }

            // 4. Bordered multi-line composer
            let shell_prefix = state.composer.starts_with_bang();
            let border_color = if approval_active {
                Color::DarkGray
            } else if shell_prefix {
                Color::Green
            } else if state.is_busy() {
                Color::Yellow
            } else {
                Color::Cyan
            };
            let mut block = Block::default()
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(border_color));
            if shell_prefix {
                block = block.title(Span::styled(
                    " Shell mode (!cmd) ",
                    Style::default()
                        .fg(Color::Green)
                        .add_modifier(Modifier::BOLD),
                ));
            } else if !state.pending_images.is_empty() {
                let count = state.pending_images.len();
                block = block.title(Span::styled(
                    format!(" 📎 {count} image(s) attached "),
                    Style::default()
                        .fg(Color::Magenta)
                        .add_modifier(Modifier::BOLD),
                ));
            }
            let inner = block.inner(chunks[3]);
            frame.render_widget(block, chunks[3]);

            let placeholder = if state.is_busy() {
                "Type & press Enter to queue next message (Esc to cancel)..."
            } else {
                "Ask anything · / commands · @ files · ! shell command..."
            };
            let (composer_lines, cur_x, cur_y) = state.composer.render_view(
                inner.width as usize,
                inner.height as usize,
                placeholder,
            );
            frame.render_widget(Paragraph::new(composer_lines), inner);

            let entering_deny_note = state
                .active
                .as_ref()
                .and_then(|a| a.approval.as_ref())
                .map(|ap| ap.entering_note)
                .unwrap_or(false);

            if entering_deny_note {
                if let Some(ap) = state.active.as_ref().and_then(|a| a.approval.as_ref()) {
                    let cx = chunks[1].x + 14 + ap.deny_note.len() as u16;
                    let cy = chunks[1].y + 1;
                    if cx < chunks[1].x + chunks[1].width {
                        frame.set_cursor_position((cx, cy));
                    }
                }
            } else if !approval_active && inner.width > 0 && inner.height > 0 {
                frame.set_cursor_position((inner.x + cur_x, inner.y + cur_y));
            }

            // 5. Bottom status bar
            let snap = StatusSnapshot {
                mode: state.mode,
                model: &state.model,
                thinking: state.thinking,
                git: state.git_status.as_ref(),
                max_ctx: state.max_ctx,
                est_tokens: state.estimated_tokens(),
                last_usage: state.last_usage.as_ref(),
                busy: state.is_busy(),
            };
            let bar = render_status_bar(&snap, chunks[4].width as usize);
            frame.render_widget(Paragraph::new(bar), chunks[4]);
        })
        .map_err(|e| format!("terminal draw failed: {e}"))?;

    Ok(total_lines_out)
}

fn build_activity_lines(state: &TuiState, scrolled_up: bool) -> Vec<Line<'static>> {
    let queue_span = state.queued_prompts.front().map(|first| {
        let preview = if first.len() > 28 {
            format!("{}…", &first[..first.floor_char_boundary(27)])
        } else {
            first.clone()
        };
        Span::styled(
            format!("  │ Queued ({}): \"{preview}\"", state.queued_prompts.len()),
            Style::default().fg(Color::Yellow),
        )
    });

    if let Some(shell) = state.active_shell.as_ref() {
        let spin = SPINNER_FRAMES[state.spinner_tick % SPINNER_FRAMES.len()];
        let elapsed = shell.started_at.elapsed().as_secs_f32();
        let mut spans = vec![
            Span::styled(format!(" {spin} "), Style::default().fg(Color::Green)),
            Span::styled(
                format!("$ {}", shell.command),
                Style::default()
                    .fg(Color::Green)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!(" ({elapsed:.1}s)"),
                Style::default().fg(Color::DarkGray),
            ),
        ];
        if let Some(q) = queue_span {
            spans.push(q);
        }
        return vec![Line::from(spans)];
    }

    if let Some(compact) = state.active_compact.as_ref() {
        let spin = SPINNER_FRAMES[state.spinner_tick % SPINNER_FRAMES.len()];
        let elapsed = compact.started_at.elapsed().as_secs_f32();
        let mut spans = vec![
            Span::styled(format!(" {spin} "), Style::default().fg(Color::Magenta)),
            Span::styled(
                "Compacting conversation...",
                Style::default().fg(Color::Magenta),
            ),
            Span::styled(
                format!(" ({elapsed:.1}s)"),
                Style::default().fg(Color::DarkGray),
            ),
        ];
        if let Some(q) = queue_span {
            spans.push(q);
        }
        return vec![Line::from(spans)];
    }

    if let Some(active) = state.active.as_ref() {
        if let Some(ap) = &active.approval {
            if ap.entering_note {
                return vec![
                    Line::from(vec![
                        Span::styled(
                            " ? ",
                            Style::default()
                                .fg(Color::Red)
                                .add_modifier(Modifier::BOLD),
                        ),
                        Span::styled(
                            format!("Deny — tell {} why:", state.model),
                            Style::default().add_modifier(Modifier::BOLD),
                        ),
                    ]),
                    Line::from(vec![
                        Span::styled("   Deny note: ", Style::default().fg(Color::Yellow)),
                        Span::raw(ap.deny_note.clone()),
                    ]),
                    Line::from(Span::styled(
                        "   Enter send feedback · Esc back to options",
                        Style::default().fg(Color::DarkGray),
                    )),
                ];
            }

            let opts = [
                "Allow once (y)".to_string(),
                ap.session_label.clone(),
                "Deny (n)".to_string(),
                "Deny w/ note (d)".to_string(),
            ];
            let mut row = vec![Span::raw(" ")];
            for (i, label) in opts.iter().enumerate() {
                if i == ap.selected {
                    let bg = if i >= 2 { Color::Red } else { Color::Green };
                    row.push(Span::styled(
                        format!(" ▸ {label} "),
                        Style::default()
                            .fg(Color::Black)
                            .bg(bg)
                            .add_modifier(Modifier::BOLD),
                    ));
                } else {
                    row.push(Span::styled(
                        format!("   {label} "),
                        Style::default().fg(Color::DarkGray),
                    ));
                }
                row.push(Span::raw(" "));
            }
            return vec![
                Line::from(vec![
                    Span::styled(
                        " ? ",
                        Style::default()
                            .fg(Color::Yellow)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        ap.label.clone(),
                        Style::default().add_modifier(Modifier::BOLD),
                    ),
                ]),
                Line::from(row),
                Line::from(Span::styled(
                    "   ←/→ choose · Enter confirm · y/a/n/d quick key",
                    Style::default().fg(Color::DarkGray),
                )),
            ];
        }

        let spin = SPINNER_FRAMES[state.spinner_tick % SPINNER_FRAMES.len()];
        let elapsed = active.started_at.elapsed().as_secs_f32();
        let phase_text = match &active.phase {
            AgentPhase::Connecting => "Waiting for model...".to_string(),
            AgentPhase::Thinking => "Thinking...".to_string(),
            AgentPhase::Generating => "Generating...".to_string(),
            AgentPhase::ToolRunning(s) => format!("Running {s}"),
            AgentPhase::WaitingApproval(s) => format!("Awaiting approval: {s}"),
        };
        let mut spans = vec![
            Span::styled(format!(" {spin} "), Style::default().fg(Color::Cyan)),
            Span::styled(phase_text, Style::default().fg(Color::Cyan)),
            Span::styled(
                format!(" ({elapsed:.1}s)"),
                Style::default().fg(Color::DarkGray),
            ),
        ];
        if let Some(q) = queue_span {
            spans.push(q);
        }
        if scrolled_up {
            spans.push(Span::styled(
                "  ↓ scrolled up (PageDown/Esc to jump to bottom)",
                Style::default().fg(Color::Yellow),
            ));
        }
        return vec![Line::from(spans)];
    }

    if scrolled_up {
        return vec![Line::from(Span::styled(
            " ↓ scrolled up — PageDown or Esc to jump to latest",
            Style::default().fg(Color::Yellow),
        ))];
    }

    if let Some((hint, _)) = &state.ephemeral_hint {
        return vec![Line::from(Span::styled(
            format!(" {hint}"),
            Style::default().fg(Color::DarkGray),
        ))];
    }

    vec![Line::raw("")]
}
