use crate::git::EditCheckpoint;
use crate::session::{SessionSummary, format_relative_age};
use crate::tools::safe_rel_path;
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use std::fs;
use unicode_width::UnicodeWidthStr;

#[derive(Debug, Clone, Copy)]
pub struct SlashCommand {
    pub name: &'static str,
    pub args_hint: &'static str,
    pub description: &'static str,
}

pub const SLASH_COMMANDS: &[SlashCommand] = &[
    SlashCommand {
        name: "/help",
        args_hint: "",
        description: "Show commands and keyboard shortcuts",
    },
    SlashCommand {
        name: "/model",
        args_hint: "[name]",
        description: "Pick or switch model from /v1/models",
    },
    SlashCommand {
        name: "/think",
        args_hint: "",
        description: "Toggle <think> reasoning mode",
    },
    SlashCommand {
        name: "/mode",
        args_hint: "[ask|auto|plan|yolo]",
        description: "Switch permission mode (or press Shift+Tab)",
    },
    SlashCommand {
        name: "/compact",
        args_hint: "[focus]",
        description: "Summarize older turns to free context space",
    },
    SlashCommand {
        name: "/autocompact",
        args_hint: "",
        description: "Toggle automatic compaction at 85% context usage",
    },
    SlashCommand {
        name: "/resume",
        args_hint: "[id]",
        description: "Resume a saved conversation session",
    },
    SlashCommand {
        name: "/diff",
        args_hint: "[path]",
        description: "Show colored git diff of workspace changes",
    },
    SlashCommand {
        name: "/undo",
        args_hint: "[last]",
        description: "Revert recent agent file edits via checkpoints",
    },
    SlashCommand {
        name: "/copy",
        args_hint: "",
        description: "Copy last assistant response to clipboard",
    },
    SlashCommand {
        name: "/mouse",
        args_hint: "",
        description: "Toggle TUI mouse capture (off = native terminal selection)",
    },
    SlashCommand {
        name: "/clear",
        args_hint: "",
        description: "Clear conversation history",
    },
    SlashCommand {
        name: "/stats",
        args_hint: "",
        description: "Show token usage, cache hits, and tok/s",
    },
    SlashCommand {
        name: "/exit",
        args_hint: "",
        description: "Quit kkama-agent",
    },
];

#[derive(Debug, Clone)]
pub struct UndoOption {
    pub stack_idx: usize,
    pub seq: usize,
    pub display_path: String,
    pub added: usize,
    pub removed: usize,
    pub created_at: u64,
    pub revert_count: usize,
}

#[derive(Debug, Clone)]
pub enum PickerKind {
    Slash {
        indices: Vec<usize>,
    },
    AtFile {
        start: usize,
        end: usize,
        matches: Vec<String>,
    },
    Model {
        models: Vec<String>,
        current: String,
    },
    Session {
        sessions: Vec<SessionSummary>,
    },
    Undo {
        items: Vec<UndoOption>,
    },
}

#[derive(Debug, Clone)]
pub struct PopupPicker {
    pub kind: PickerKind,
    pub selected: usize,
}

impl PopupPicker {
    pub fn slash(query: &str) -> Option<Self> {
        let q = query.to_ascii_lowercase();
        let mut indices: Vec<usize> = SLASH_COMMANDS
            .iter()
            .enumerate()
            .filter(|(_, cmd)| {
                let bare = cmd.name.trim_start_matches('/');
                q.is_empty() || bare.contains(&q) || fuzzy_score(bare, &q).is_some()
            })
            .map(|(i, _)| i)
            .collect();
        // Sort prefix matches first
        indices.sort_by_key(|&i| {
            let bare = SLASH_COMMANDS[i].name.trim_start_matches('/');
            if bare.starts_with(&q) { 0 } else { 1 }
        });
        if indices.is_empty() {
            return None;
        }
        Some(Self {
            kind: PickerKind::Slash { indices },
            selected: 0,
        })
    }

    pub fn at_file(start: usize, end: usize, query: &str, all_files: &[String]) -> Option<Self> {
        let mut scored: Vec<(i32, &String)> = all_files
            .iter()
            .filter_map(|path| fuzzy_score(path, query).map(|s| (s, path)))
            .collect();
        scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.len().cmp(&b.1.len())));
        let matches: Vec<String> = scored.into_iter().take(8).map(|(_, p)| p.clone()).collect();
        if matches.is_empty() {
            return None;
        }
        Some(Self {
            kind: PickerKind::AtFile {
                start,
                end,
                matches,
            },
            selected: 0,
        })
    }

    pub fn model(models: Vec<String>, current: String) -> Option<Self> {
        if models.is_empty() {
            return None;
        }
        let selected = models.iter().position(|m| m == &current).unwrap_or(0);
        Some(Self {
            kind: PickerKind::Model { models, current },
            selected,
        })
    }

    pub fn session(sessions: Vec<SessionSummary>) -> Option<Self> {
        if sessions.is_empty() {
            return None;
        }
        Some(Self {
            kind: PickerKind::Session { sessions },
            selected: 0,
        })
    }

    pub fn undo(checkpoints: &[EditCheckpoint]) -> Option<Self> {
        if checkpoints.is_empty() {
            return None;
        }
        let total = checkpoints.len();
        // Display newest-first so top option reverts just the latest edit
        let items: Vec<UndoOption> = checkpoints
            .iter()
            .enumerate()
            .rev()
            .map(|(idx, cp)| UndoOption {
                stack_idx: idx,
                seq: cp.seq,
                display_path: cp.display_path.clone(),
                added: cp.added,
                removed: cp.removed,
                created_at: cp.created_at,
                revert_count: total - idx,
            })
            .collect();
        Some(Self {
            kind: PickerKind::Undo { items },
            selected: 0,
        })
    }

    pub fn len(&self) -> usize {
        match &self.kind {
            PickerKind::Slash { indices } => indices.len(),
            PickerKind::AtFile { matches, .. } => matches.len(),
            PickerKind::Model { models, .. } => models.len(),
            PickerKind::Session { sessions } => sessions.len(),
            PickerKind::Undo { items } => items.len(),
        }
    }

    pub fn move_up(&mut self) {
        let n = self.len();
        if n > 0 {
            self.selected = if self.selected == 0 {
                n - 1
            } else {
                self.selected - 1
            };
        }
    }

    pub fn move_down(&mut self) {
        let n = self.len();
        if n > 0 {
            self.selected = (self.selected + 1) % n;
        }
    }

    pub fn title(&self) -> &'static str {
        match &self.kind {
            PickerKind::Slash { .. } => " Commands (↑/↓ select · Tab complete · Enter run) ",
            PickerKind::AtFile { .. } => " Files (↑/↓ select · Tab/Enter insert · Esc close) ",
            PickerKind::Model { .. } => " Models (↑/↓ select · Enter switch · Esc close) ",
            PickerKind::Session { .. } => " Saved Sessions (↑/↓ select · Enter resume · Esc close) ",
            PickerKind::Undo { .. } => " Undo Checkpoints (↑/↓ select · Enter revert · Esc close) ",
        }
    }

    pub fn box_height(&self) -> u16 {
        (self.len().min(8) as u16) + 2
    }

    pub fn render_lines(&self, inner_width: usize) -> Vec<Line<'static>> {
        let max_vis = 8usize;
        let total = self.len();
        let scroll = if self.selected >= max_vis {
            self.selected + 1 - max_vis
        } else {
            0
        };
        let end = (scroll + max_vis).min(total);
        let mut out = Vec::with_capacity(end - scroll);

        for idx in scroll..end {
            let is_sel = idx == self.selected;
            let row_bg = if is_sel { Color::DarkGray } else { Color::Reset };

            match &self.kind {
                PickerKind::Slash { indices } => {
                    let cmd = SLASH_COMMANDS[indices[idx]];
                    let label = if cmd.args_hint.is_empty() {
                        cmd.name.to_string()
                    } else {
                        format!("{} {}", cmd.name, cmd.args_hint)
                    };
                    let pad = 26usize.saturating_sub(label.width()).max(2);
                    let marker = if is_sel { "▸ " } else { "  " };
                    out.push(Line::from(vec![
                        Span::styled(
                            marker,
                            Style::default()
                                .fg(Color::Cyan)
                                .bg(row_bg)
                                .add_modifier(Modifier::BOLD),
                        ),
                        Span::styled(
                            label,
                            Style::default()
                                .fg(if is_sel { Color::White } else { Color::Cyan })
                                .bg(row_bg)
                                .add_modifier(Modifier::BOLD),
                        ),
                        Span::styled(" ".repeat(pad), Style::default().bg(row_bg)),
                        Span::styled(
                            truncate_display(cmd.description, inner_width.saturating_sub(30)),
                            Style::default()
                                .fg(if is_sel { Color::White } else { Color::DarkGray })
                                .bg(row_bg),
                        ),
                    ]));
                }
                PickerKind::AtFile { matches, .. } => {
                    let path = &matches[idx];
                    let marker = if is_sel { "▸ " } else { "  " };
                    out.push(Line::from(vec![
                        Span::styled(
                            marker,
                            Style::default()
                                .fg(Color::Cyan)
                                .bg(row_bg)
                                .add_modifier(Modifier::BOLD),
                        ),
                        Span::styled(
                            format!("@{}", truncate_display(path, inner_width.saturating_sub(4))),
                            Style::default()
                                .fg(if is_sel { Color::White } else { Color::Yellow })
                                .bg(row_bg)
                                .add_modifier(if is_sel {
                                    Modifier::BOLD
                                } else {
                                    Modifier::empty()
                                }),
                        ),
                    ]));
                }
                PickerKind::Model { models, current } => {
                    let m = &models[idx];
                    let is_cur = m == current;
                    let marker = if is_sel { "▸ " } else { "  " };
                    let dot = if is_cur { " ●" } else { "" };
                    out.push(Line::from(vec![
                        Span::styled(
                            marker,
                            Style::default()
                                .fg(Color::Cyan)
                                .bg(row_bg)
                                .add_modifier(Modifier::BOLD),
                        ),
                        Span::styled(
                            truncate_display(m, inner_width.saturating_sub(6)),
                            Style::default()
                                .fg(if is_sel { Color::White } else { Color::Cyan })
                                .bg(row_bg)
                                .add_modifier(if is_sel || is_cur {
                                    Modifier::BOLD
                                } else {
                                    Modifier::empty()
                                }),
                        ),
                        Span::styled(dot, Style::default().fg(Color::Green).bg(row_bg)),
                    ]));
                }
                PickerKind::Session { sessions } => {
                    let s = &sessions[idx];
                    let marker = if is_sel { "▸ " } else { "  " };
                    let age = format_relative_age(s.updated_at);
                    let meta = format!("{age:>8} · {:>2} msgs  ", s.message_count);
                    let title_w = inner_width.saturating_sub(meta.width() + 4);
                    out.push(Line::from(vec![
                        Span::styled(
                            marker,
                            Style::default()
                                .fg(Color::Cyan)
                                .bg(row_bg)
                                .add_modifier(Modifier::BOLD),
                        ),
                        Span::styled(
                            meta,
                            Style::default()
                                .fg(if is_sel { Color::Cyan } else { Color::DarkGray })
                                .bg(row_bg),
                        ),
                        Span::styled(
                            truncate_display(&s.title, title_w),
                            Style::default()
                                .fg(if is_sel { Color::White } else { Color::Reset })
                                .bg(row_bg)
                                .add_modifier(if is_sel {
                                    Modifier::BOLD
                                } else {
                                    Modifier::empty()
                                }),
                        ),
                    ]));
                }
                PickerKind::Undo { items } => {
                    let u = &items[idx];
                    let marker = if is_sel { "▸ " } else { "  " };
                    let age = format_relative_age(u.created_at);
                    let plural = if u.revert_count == 1 { "edit" } else { "edits" };
                    let tail = format!("  ({age}, reverts {} {plural})", u.revert_count);
                    let stats = format!(" +{} -{}", u.added, u.removed);
                    let path_w = inner_width
                        .saturating_sub(8 + stats.width() + tail.width())
                        .max(10);
                    out.push(Line::from(vec![
                        Span::styled(
                            marker,
                            Style::default()
                                .fg(Color::Yellow)
                                .bg(row_bg)
                                .add_modifier(Modifier::BOLD),
                        ),
                        Span::styled(
                            format!("#{:<2} ", u.seq),
                            Style::default().fg(Color::DarkGray).bg(row_bg),
                        ),
                        Span::styled(
                            truncate_display(&u.display_path, path_w),
                            Style::default()
                                .fg(if is_sel { Color::White } else { Color::Yellow })
                                .bg(row_bg)
                                .add_modifier(Modifier::BOLD),
                        ),
                        Span::styled(
                            format!(" +{}", u.added),
                            Style::default().fg(Color::Green).bg(row_bg),
                        ),
                        Span::styled(
                            format!(" -{}", u.removed),
                            Style::default().fg(Color::Red).bg(row_bg),
                        ),
                        Span::styled(
                            tail,
                            Style::default()
                                .fg(if is_sel { Color::White } else { Color::DarkGray })
                                .bg(row_bg),
                        ),
                    ]));
                }
            }
        }
        out
    }
}

/// Subsequence fuzzy scorer with strong preference for direct basename matches,
/// path boundary starts, and consecutive character runs.
pub fn fuzzy_score(candidate: &str, query: &str) -> Option<i32> {
    if query.is_empty() {
        return Some(0);
    }
    let cand_l = candidate.to_ascii_lowercase();
    let q_l = query.to_ascii_lowercase();
    let basename_start = cand_l.rfind('/').map(|i| i + 1).unwrap_or(0);
    let basename = &cand_l[basename_start..];

    let full_score = score_subseq(&cand_l, &q_l, basename_start);
    let base_score = score_subseq(basename, &q_l, 0).map(|s| {
        let mut bonus = s + 40;
        if basename.starts_with(&q_l) {
            bonus += 50;
        }
        bonus
    });

    let best = match (full_score, base_score) {
        (Some(f), Some(b)) => Some(f.max(b)),
        (Some(f), None) => Some(f),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    };

    best.map(|s| s - (candidate.len() as i32) / 4)
}

fn score_subseq(haystack: &str, needle: &str, basename_start: usize) -> Option<i32> {
    let h = haystack.as_bytes();
    let n = needle.as_bytes();
    let mut score = 0i32;
    let mut qi = 0usize;
    let mut prev_match: Option<usize> = None;

    for (ci, &cb) in h.iter().enumerate() {
        if qi < n.len() && cb == n[qi] {
            score += 10;
            if ci >= basename_start {
                score += 6;
            }
            if ci == 0
                || ci == basename_start
                || matches!(h[ci - 1], b'/' | b'_' | b'-' | b'.')
            {
                score += 8;
            }
            if let Some(pm) = prev_match {
                if pm + 1 == ci {
                    score += 12;
                }
            }
            prev_match = Some(ci);
            qi += 1;
        }
    }

    if qi == n.len() { Some(score) } else { None }
}

/// Find `@path` mentions in a submitted user prompt that point to real files in the workspace
/// and attach compact contents (capped for local-model context budgets).
pub fn expand_at_file_mentions(input: &str) -> (String, Vec<String>) {
    let mut attached_paths = Vec::new();
    let mut sections = Vec::new();

    for token in input.split_whitespace() {
        let Some(raw) = token.strip_prefix('@') else {
            continue;
        };
        let cleaned = raw.trim_end_matches([',', '.', ';', ':', ')', ']', '"', '\'']);
        if cleaned.is_empty() || attached_paths.iter().any(|p| p == cleaned) {
            continue;
        }
        let Ok(rel) = safe_rel_path(cleaned) else {
            continue;
        };
        if !rel.is_file() {
            continue;
        }
        let Ok(content) = fs::read_to_string(&rel) else {
            continue;
        };
        if attached_paths.len() >= 3 {
            break;
        }

        let mut snippet = String::new();
        let mut line_count = 0usize;
        for (i, line) in content.lines().enumerate() {
            if i >= 180 || snippet.len() >= 5500 {
                snippet.push_str("... (truncated)\n");
                break;
            }
            snippet.push_str(&format!("{:>4}: {line}\n", i + 1));
            line_count = i + 1;
        }
        let total = content.lines().count();
        sections.push(format!(
            "=== @{cleaned} (showing {line_count}/{total} lines) ===\n{snippet}"
        ));
        attached_paths.push(cleaned.to_string());
    }

    if sections.is_empty() {
        (input.to_string(), attached_paths)
    } else {
        let augmented = format!(
            "{input}\n\n<attached_files>\n{}\n</attached_files>",
            sections.join("\n")
        );
        (augmented, attached_paths)
    }
}

fn truncate_display(s: &str, max_w: usize) -> String {
    if max_w < 4 || s.width() <= max_w {
        return s.to_string();
    }
    let mut out = String::new();
    let mut w = 0usize;
    for ch in s.chars() {
        let cw = unicode_width::UnicodeWidthChar::width(ch).unwrap_or(0);
        if w + cw + 1 > max_w {
            out.push('…');
            break;
        }
        out.push(ch);
        w += cw;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fuzzy_prefers_basename_match() {
        let a = fuzzy_score("crates/kkama-agent/src/tui/mod.rs", "mod").unwrap();
        let b = fuzzy_score("models/Ternary-Bonsai/file.gguf", "mod").unwrap();
        assert!(a > b);
    }

    #[test]
    fn slash_picker_filters() {
        let p = PopupPicker::slash("mo").unwrap();
        assert!(p.len() >= 2); // /model and /mode
    }
}
