use crate::agent::PermissionMode;
use crate::client::UsageStats;
use crate::git::GitStatus;
use crate::tui::render::format_k;
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use unicode_width::UnicodeWidthStr;

pub struct StatusSnapshot<'a> {
    pub mode: PermissionMode,
    pub model: &'a str,
    pub thinking: bool,
    pub git: Option<&'a GitStatus>,
    pub max_ctx: usize,
    pub est_tokens: usize,
    pub last_usage: Option<&'a UsageStats>,
    pub busy: bool,
}

pub fn render_status_bar(snap: &StatusSnapshot<'_>, width: usize) -> Line<'static> {
    let mode_color = match snap.mode {
        PermissionMode::Ask => Color::Cyan,
        PermissionMode::AutoEdit => Color::Yellow,
        PermissionMode::Plan => Color::Magenta,
        PermissionMode::Yolo => Color::Red,
    };

    let mut left: Vec<Span<'static>> = vec![
        Span::styled(
            format!(" {} ", snap.mode.label()),
            Style::default()
                .fg(Color::Black)
                .bg(mode_color)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw(" "),
        Span::styled(
            snap.model.to_string(),
            Style::default().fg(Color::White).add_modifier(Modifier::BOLD),
        ),
    ];

    if snap.thinking {
        left.push(Span::styled(
            " · think",
            Style::default().fg(Color::Magenta),
        ));
    }

    if let Some(git) = snap.git {
        let marker = if git.dirty { "*" } else { "" };
        let color = if git.dirty {
            Color::Yellow
        } else {
            Color::Green
        };
        left.push(Span::styled(" · ", Style::default().fg(Color::DarkGray)));
        left.push(Span::styled(
            format!("⎇ {}{marker}", git.branch),
            Style::default().fg(color),
        ));
    }

    let (ctx_used, is_exact) = match snap.last_usage {
        Some(u) if u.total_tokens > 0 => (u.total_tokens, true),
        _ => (snap.est_tokens, false),
    };
    let pct = if snap.max_ctx > 0 {
        ((ctx_used as f64 / snap.max_ctx as f64) * 100.0).round() as usize
    } else {
        0
    };
    let ctx_color = if pct >= 85 {
        Color::Red
    } else if pct >= 65 {
        Color::Yellow
    } else {
        Color::Green
    };

    let mut right: Vec<Span<'static>> = Vec::new();
    let prefix = if is_exact { "ctx " } else { "ctx ~" };
    right.push(Span::styled(
        format!(
            "{prefix}{}/{} ({pct}%)",
            format_k(ctx_used),
            format_k(snap.max_ctx)
        ),
        Style::default().fg(ctx_color),
    ));

    if let Some(u) = snap.last_usage {
        if let Some(cached) = u.cached_tokens {
            if cached > 0 {
                right.push(Span::styled(
                    format!(" · cache {}", format_k(cached)),
                    Style::default().fg(Color::DarkGray),
                ));
            }
        }
        if let Some(tps) = u.decode_tps {
            if tps > 0.1 {
                right.push(Span::styled(
                    format!(" · {tps:.1} tok/s"),
                    Style::default().fg(Color::Cyan),
                ));
            }
        }
    }

    if snap.busy {
        right.push(Span::styled(
            " · Esc cancel",
            Style::default().fg(Color::DarkGray),
        ));
    } else {
        right.push(Span::styled(
            " · Shift+Tab mode",
            Style::default().fg(Color::DarkGray),
        ));
    }

    let left_w: usize = left.iter().map(|s| s.content.width()).sum();
    let right_w: usize = right.iter().map(|s| s.content.width()).sum();

    let mut spans = left;
    if left_w + right_w + 2 <= width {
        let gap = width - left_w - right_w;
        spans.push(Span::raw(" ".repeat(gap)));
        spans.extend(right);
    } else if left_w + 1 < width {
        spans.push(Span::raw(" "));
        spans.extend(right);
    }
    Line::from(spans)
}
