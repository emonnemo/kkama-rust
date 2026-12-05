use crate::client::ServerInfo;
use crate::tools::{ApprovalRequest, DiffLine, DiffSummary};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

pub fn render_banner(
    model: &str,
    base_url: &str,
    max_ctx: usize,
    thinking: bool,
    instructions_file: Option<&str>,
    info: &ServerInfo,
    width: usize,
) -> Vec<Line<'static>> {
    let inner_w = width.saturating_sub(2).max(20);
    let title = "─ kkama-agent ";
    let top_fill = "─".repeat(inner_w.saturating_sub(title.width() + 1));
    let bot_fill = "─".repeat(inner_w.saturating_sub(1));

    let conn = if info.reachable {
        Span::styled("connected", Style::default().fg(Color::Green))
    } else {
        Span::styled(
            "unreachable (will retry on send)",
            Style::default().fg(Color::Yellow),
        )
    };

    let mut meta = vec![
        Span::styled("│ ", Style::default().fg(Color::Cyan)),
        Span::styled("model: ", Style::default().fg(Color::DarkGray)),
        Span::styled(
            model.to_string(),
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!(" · ctx: {}", format_k(max_ctx)),
            Style::default().fg(Color::DarkGray),
        ),
    ];
    if let Some(dev) = &info.device {
        meta.push(Span::styled(
            format!(" · {dev}"),
            Style::default().fg(Color::DarkGray),
        ));
    }
    if thinking {
        meta.push(Span::styled(
            " · think: on",
            Style::default().fg(Color::Magenta),
        ));
    }
    if let Some(instr) = instructions_file {
        meta.push(Span::styled(
            format!(" · rules: {instr}"),
            Style::default().fg(Color::Green),
        ));
    }

    vec![
        Line::from(vec![
            Span::styled("╭", Style::default().fg(Color::Cyan)),
            Span::styled(
                title,
                Style::default()
                    .fg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(top_fill, Style::default().fg(Color::Cyan)),
        ]),
        Line::from(meta),
        Line::from(vec![
            Span::styled("│ ", Style::default().fg(Color::Cyan)),
            Span::styled("server: ", Style::default().fg(Color::DarkGray)),
            Span::raw(format!("{base_url} (")),
            conn,
            Span::raw(")"),
        ]),
        Line::from(vec![
            Span::styled("│ ", Style::default().fg(Color::Cyan)),
            Span::styled(
                "Enter send · Shift+Enter newline · Shift+Tab mode · / cmd · @file · !sh · Ctrl+V image · Ctrl+O details",
                Style::default().fg(Color::DarkGray),
            ),
        ]),
        Line::from(vec![
            Span::styled("╰", Style::default().fg(Color::Cyan)),
            Span::styled(bot_fill, Style::default().fg(Color::Cyan)),
        ]),
        Line::raw(""),
    ]
}

pub fn render_user_message(text: &str, width: usize) -> Vec<Line<'static>> {
    let mut out = Vec::new();
    let content_w = width.saturating_sub(2).max(10);
    let mut first = true;
    for raw_line in text.lines() {
        for wrapped in wrap_plain(raw_line, content_w) {
            if first {
                out.push(Line::from(vec![
                    Span::styled(
                        "❯ ",
                        Style::default()
                            .fg(Color::Cyan)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(wrapped, Style::default().add_modifier(Modifier::BOLD)),
                ]));
                first = false;
            } else {
                out.push(Line::from(vec![
                    Span::raw("  "),
                    Span::styled(wrapped, Style::default().add_modifier(Modifier::BOLD)),
                ]));
            }
        }
    }
    out.push(Line::raw(""));
    out
}

pub fn render_thinking_block(text: &str, width: usize, expanded: bool) -> Vec<Line<'static>> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let content_w = width.saturating_sub(4).max(10);
    let dim_italic = Style::default()
        .fg(Color::DarkGray)
        .add_modifier(Modifier::ITALIC);
    let rail = Style::default().fg(Color::DarkGray);

    let raw_lines: Vec<&str> = trimmed.lines().collect();
    let mut out = Vec::new();
    let toggle_hint = if expanded {
        "Ctrl+O to collapse"
    } else {
        "Ctrl+O to expand"
    };
    out.push(Line::from(vec![
        Span::styled("◇ ", Style::default().fg(Color::Magenta)),
        Span::styled(
            format!("Thought ({} lines · {toggle_hint})", raw_lines.len()),
            dim_italic,
        ),
    ]));

    if !expanded {
        out.push(Line::raw(""));
        return out;
    }

    let max_lines = 60usize;
    let mut emitted = 0usize;
    let mut truncated = false;
    for raw in raw_lines {
        for seg in wrap_plain(raw, content_w) {
            if emitted >= max_lines {
                truncated = true;
                break;
            }
            out.push(Line::from(vec![
                Span::styled("│ ", rail),
                Span::styled(seg, dim_italic),
            ]));
            emitted += 1;
        }
        if truncated {
            break;
        }
    }
    if truncated {
        out.push(Line::from(vec![
            Span::styled("│ ", rail),
            Span::styled("… (reasoning truncated)", dim_italic),
        ]));
    }
    out.push(Line::raw(""));
    out
}

pub fn render_markdown(text: &str, width: usize) -> Vec<Line<'static>> {
    let trimmed = text.trim_end();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let w = width.max(20);
    let mut out: Vec<Line<'static>> = Vec::new();
    let mut in_code = false;
    let mut code_lang = String::new();

    for raw in trimmed.lines() {
        let t = raw.trim_start();
        if let Some(rest) = t.strip_prefix("```") {
            if !in_code {
                in_code = true;
                code_lang = rest.trim().to_string();
                let label = if code_lang.is_empty() {
                    "─── code ".to_string()
                } else {
                    format!("─── {code_lang} ")
                };
                let fill = "─".repeat(w.saturating_sub(label.width() + 2).min(40));
                out.push(Line::from(vec![
                    Span::styled("┌", Style::default().fg(Color::DarkGray)),
                    Span::styled(label, Style::default().fg(Color::Cyan)),
                    Span::styled(fill, Style::default().fg(Color::DarkGray)),
                ]));
            } else {
                in_code = false;
                code_lang.clear();
                out.push(Line::from(Span::styled(
                    format!("└{}", "─".repeat(w.saturating_sub(2).min(48))),
                    Style::default().fg(Color::DarkGray),
                )));
            }
            continue;
        }

        if in_code {
            let code_w = w.saturating_sub(2).max(10);
            let spans = highlight_code_line(raw, &code_lang);
            for mut line_spans in wrap_spans(spans, code_w) {
                let mut full = Vec::with_capacity(line_spans.len() + 1);
                full.push(Span::styled("│ ", Style::default().fg(Color::DarkGray)));
                full.append(&mut line_spans);
                out.push(Line::from(full));
            }
            continue;
        }

        if raw.trim().is_empty() {
            out.push(Line::raw(""));
            continue;
        }

        if raw.trim() == "---" || raw.trim() == "***" {
            out.push(Line::from(Span::styled(
                "─".repeat(w.min(60)),
                Style::default().fg(Color::DarkGray),
            )));
            continue;
        }

        // Headings
        if let Some(h) = t
            .strip_prefix("### ")
            .or_else(|| t.strip_prefix("## "))
            .or_else(|| t.strip_prefix("# "))
        {
            for seg in wrap_plain(h.trim(), w) {
                out.push(Line::from(Span::styled(
                    seg,
                    Style::default()
                        .fg(Color::Cyan)
                        .add_modifier(Modifier::BOLD),
                )));
            }
            continue;
        }

        // Bullet points
        if let Some(item) = t.strip_prefix("- ").or_else(|| t.strip_prefix("* ")) {
            let indent = raw.len() - t.len();
            let prefix_len = indent + 2;
            let body_w = w.saturating_sub(prefix_len).max(10);
            let spans = parse_inline_markdown(item);
            let wrapped = wrap_spans(spans, body_w);
            for (idx, mut line_spans) in wrapped.into_iter().enumerate() {
                let mut full = Vec::with_capacity(line_spans.len() + 1);
                if idx == 0 {
                    full.push(Span::styled(
                        format!("{}• ", " ".repeat(indent)),
                        Style::default().fg(Color::Cyan),
                    ));
                } else {
                    full.push(Span::raw(" ".repeat(prefix_len)));
                }
                full.append(&mut line_spans);
                out.push(Line::from(full));
            }
            continue;
        }

        // Normal paragraph line with inline markdown
        let spans = parse_inline_markdown(raw);
        for line_spans in wrap_spans(spans, w) {
            out.push(Line::from(line_spans));
        }
    }

    if in_code {
        out.push(Line::from(Span::styled(
            format!("└{}", "─".repeat(w.saturating_sub(2).min(48))),
            Style::default().fg(Color::DarkGray),
        )));
    }
    out.push(Line::raw(""));
    out
}

pub fn render_tool_card(
    summary: &str,
    preview: &str,
    full_output: &str,
    ok: bool,
    width: usize,
    expanded: bool,
) -> Vec<Line<'static>> {
    let bullet_color = if ok { Color::Green } else { Color::Red };
    let header_w = width.saturating_sub(2).max(10);
    let preview_w = width.saturating_sub(4).max(10);

    let mut out = Vec::new();
    for (idx, seg) in wrap_plain(summary, header_w).into_iter().enumerate() {
        if idx == 0 {
            out.push(Line::from(vec![
                Span::styled("● ", Style::default().fg(bullet_color)),
                Span::styled(seg, Style::default().add_modifier(Modifier::BOLD)),
            ]));
        } else {
            out.push(Line::from(vec![Span::raw("  "), Span::raw(seg)]));
        }
    }

    if expanded && !full_output.trim().is_empty() {
        let lines: Vec<&str> = full_output.lines().collect();
        let max_lines = 35usize;
        for raw in lines.iter().take(max_lines) {
            for seg in wrap_plain(raw, preview_w) {
                out.push(Line::from(vec![
                    Span::styled("  │ ", Style::default().fg(Color::DarkGray)),
                    Span::styled(seg, Style::default().fg(Color::Gray)),
                ]));
            }
        }
        if lines.len() > max_lines {
            out.push(Line::from(Span::styled(
                format!(
                    "  └ … ({} more lines omitted · Ctrl+O to collapse)",
                    lines.len() - max_lines
                ),
                Style::default().fg(Color::DarkGray),
            )));
        }
    } else {
        for (idx, seg) in wrap_plain(preview, preview_w).into_iter().enumerate() {
            let prefix = if idx == 0 { "  └ " } else { "    " };
            out.push(Line::from(vec![
                Span::styled(prefix, Style::default().fg(Color::DarkGray)),
                Span::styled(seg, Style::default().fg(Color::DarkGray)),
            ]));
        }
    }
    out.push(Line::raw(""));
    out
}

pub fn render_diff_summary(diff: &DiffSummary, width: usize) -> Vec<Line<'static>> {
    let verb = if diff.is_create { "Create" } else { "Patch" };
    let text_w = width.saturating_sub(10).max(12);
    let mut out = Vec::new();

    out.push(Line::from(vec![
        Span::styled("◆ ", Style::default().fg(Color::Yellow)),
        Span::styled(
            format!("{verb} {} ", diff.path),
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!("+{}", diff.added),
            Style::default()
                .fg(Color::Green)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw(" "),
        Span::styled(
            format!("-{}", diff.removed),
            Style::default().fg(Color::Red).add_modifier(Modifier::BOLD),
        ),
    ]));

    let max_display = 60usize;
    let mut emitted = 0usize;
    for dl in &diff.lines {
        if emitted >= max_display {
            out.push(Line::from(Span::styled(
                format!(
                    "  … ({} more diff lines omitted)",
                    diff.lines.len().saturating_sub(emitted)
                ),
                Style::default().fg(Color::DarkGray),
            )));
            break;
        }
        match dl {
            DiffLine::HunkHeader(h) => {
                out.push(Line::from(Span::styled(
                    format!("  {h}"),
                    Style::default().fg(Color::Cyan),
                )));
                emitted += 1;
            }
            DiffLine::Context { old_line, text, .. } => {
                for (i, seg) in wrap_plain(text, text_w).into_iter().enumerate() {
                    let ln = if i == 0 {
                        format!("  {old_line:>4}   ")
                    } else {
                        "         ".to_string()
                    };
                    out.push(Line::from(vec![
                        Span::styled(ln, Style::default().fg(Color::DarkGray)),
                        Span::styled(seg, Style::default().fg(Color::DarkGray)),
                    ]));
                    emitted += 1;
                }
            }
            DiffLine::Delete { old_line, text } => {
                for (i, seg) in wrap_plain(text, text_w).into_iter().enumerate() {
                    let ln = if i == 0 {
                        format!("  {old_line:>4} - ")
                    } else {
                        "       - ".to_string()
                    };
                    out.push(Line::from(vec![
                        Span::styled(ln, Style::default().fg(Color::Red)),
                        Span::styled(seg, Style::default().fg(Color::Red)),
                    ]));
                    emitted += 1;
                }
            }
            DiffLine::Insert { new_line, text } => {
                for (i, seg) in wrap_plain(text, text_w).into_iter().enumerate() {
                    let ln = if i == 0 {
                        format!("  {new_line:>4} + ")
                    } else {
                        "       + ".to_string()
                    };
                    out.push(Line::from(vec![
                        Span::styled(ln, Style::default().fg(Color::Green)),
                        Span::styled(seg, Style::default().fg(Color::Green)),
                    ]));
                    emitted += 1;
                }
            }
        }
    }
    out.push(Line::raw(""));
    out
}

pub fn render_live_command_output(lines: &[String], width: usize) -> Vec<Line<'static>> {
    if lines.is_empty() {
        return Vec::new();
    }
    let w = width.saturating_sub(4).max(12);
    let tail_start = lines.len().saturating_sub(10);
    let mut out = Vec::new();
    out.push(Line::from(vec![
        Span::styled("┌─ ", Style::default().fg(Color::DarkGray)),
        Span::styled(
            format!("command output ({} lines)", lines.len()),
            Style::default().fg(Color::Cyan),
        ),
    ]));
    for raw in &lines[tail_start..] {
        for seg in wrap_plain(raw, w) {
            out.push(Line::from(vec![
                Span::styled("│ ", Style::default().fg(Color::DarkGray)),
                Span::styled(seg, Style::default().fg(Color::Gray)),
            ]));
        }
    }
    out.push(Line::raw(""));
    out
}

pub fn render_approval_preview(req: &ApprovalRequest, width: usize) -> Vec<Line<'static>> {
    let w = width.saturating_sub(4).max(10);
    match req {
        ApprovalRequest::EditFile { diff } => render_diff_summary(diff, width),
        ApprovalRequest::RunCommand { command, prefix } => {
            let mut out = vec![Line::from(vec![
                Span::styled("◆ ", Style::default().fg(Color::Yellow)),
                Span::styled(
                    "Run shell command",
                    Style::default()
                        .fg(Color::Yellow)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    format!("  (session scope: \"{prefix}\")"),
                    Style::default().fg(Color::DarkGray),
                ),
            ])];
            for seg in wrap_plain(command, w) {
                out.push(Line::from(vec![
                    Span::styled("  $ ", Style::default().fg(Color::Cyan)),
                    Span::styled(seg, Style::default().add_modifier(Modifier::BOLD)),
                ]));
            }
            out.push(Line::raw(""));
            out
        }
    }
}

pub fn render_git_diff(diff_text: &str, width: usize) -> Vec<Line<'static>> {
    let w = width.saturating_sub(2).max(12);
    let mut out = Vec::new();
    let max_lines = 180usize;
    let raw_lines: Vec<&str> = diff_text.lines().collect();

    for (idx, line) in raw_lines.iter().enumerate() {
        if idx >= max_lines {
            out.push(Line::from(Span::styled(
                format!(
                    "… ({} more lines omitted — pass a file path like `/diff src/main.rs`)",
                    raw_lines.len() - max_lines
                ),
                Style::default().fg(Color::DarkGray),
            )));
            break;
        }
        let style = if line.starts_with("diff --git")
            || line.starts_with("+++")
            || line.starts_with("---")
        {
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD)
        } else if line.starts_with("@@") {
            Style::default().fg(Color::Cyan)
        } else if line.starts_with('+') {
            Style::default().fg(Color::Green)
        } else if line.starts_with('-') {
            Style::default().fg(Color::Red)
        } else {
            Style::default().fg(Color::DarkGray)
        };
        for seg in wrap_plain(line, w) {
            out.push(Line::from(Span::styled(seg, style)));
        }
    }
    out.push(Line::raw(""));
    out
}

pub fn render_notice(msg: &str, width: usize) -> Vec<Line<'static>> {
    let w = width.saturating_sub(2).max(10);
    let mut out = Vec::new();
    for (idx, seg) in wrap_plain(msg, w).into_iter().enumerate() {
        let prefix = if idx == 0 { "ℹ " } else { "  " };
        out.push(Line::from(vec![
            Span::styled(prefix, Style::default().fg(Color::Cyan)),
            Span::styled(seg, Style::default().fg(Color::DarkGray)),
        ]));
    }
    out.push(Line::raw(""));
    out
}

pub fn render_error(msg: &str, width: usize) -> Vec<Line<'static>> {
    let w = width.saturating_sub(2).max(10);
    let mut out = Vec::new();
    for (idx, seg) in wrap_plain(msg, w).into_iter().enumerate() {
        let prefix = if idx == 0 { "✖ " } else { "  " };
        out.push(Line::from(vec![
            Span::styled(prefix, Style::default().fg(Color::Red)),
            Span::styled(seg, Style::default().fg(Color::Red)),
        ]));
    }
    out.push(Line::raw(""));
    out
}

pub fn format_k(n: usize) -> String {
    if n >= 1000 {
        format!("{:.1}k", n as f64 / 1000.0)
    } else {
        n.to_string()
    }
}

fn parse_inline_markdown(line: &str) -> Vec<Span<'static>> {
    let mut spans = Vec::new();
    let chars: Vec<char> = line.chars().collect();
    let mut i = 0;
    let mut buf = String::new();

    let flush = |buf: &mut String, spans: &mut Vec<Span<'static>>| {
        if !buf.is_empty() {
            spans.push(Span::raw(std::mem::take(buf)));
        }
    };

    while i < chars.len() {
        // Inline code: `...`
        if chars[i] == '`' {
            if let Some(end) = chars[i + 1..].iter().position(|&c| c == '`') {
                flush(&mut buf, &mut spans);
                let code: String = chars[i + 1..i + 1 + end].iter().collect();
                spans.push(Span::styled(
                    code,
                    Style::default()
                        .fg(Color::Yellow)
                        .add_modifier(Modifier::BOLD),
                ));
                i += end + 2;
                continue;
            }
        }
        // Bold: **...**
        if i + 1 < chars.len() && chars[i] == '*' && chars[i + 1] == '*' {
            let mut end = None;
            let mut j = i + 2;
            while j + 1 < chars.len() {
                if chars[j] == '*' && chars[j + 1] == '*' {
                    end = Some(j);
                    break;
                }
                j += 1;
            }
            if let Some(end_idx) = end {
                flush(&mut buf, &mut spans);
                let bold: String = chars[i + 2..end_idx].iter().collect();
                spans.push(Span::styled(
                    bold,
                    Style::default().add_modifier(Modifier::BOLD),
                ));
                i = end_idx + 2;
                continue;
            }
        }

        buf.push(chars[i]);
        i += 1;
    }
    flush(&mut buf, &mut spans);
    if spans.is_empty() {
        spans.push(Span::raw(""));
    }
    spans
}

pub fn wrap_plain(text: &str, max_width: usize) -> Vec<String> {
    if max_width == 0 {
        return vec![text.to_string()];
    }
    if text.is_empty() {
        return vec![String::new()];
    }
    let mut lines = Vec::new();
    let mut cur = String::new();
    let mut cur_w = 0usize;

    for ch in text.chars() {
        let cw = ch.width().unwrap_or(0);
        if cur_w + cw > max_width && !cur.is_empty() {
            // Try soft word break at last space
            if let Some(sp) = cur.rfind(' ') {
                if sp > 0 {
                    let tail = cur[sp + 1..].to_string();
                    cur.truncate(sp);
                    lines.push(cur);
                    cur = tail;
                    cur_w = cur.width();
                    if ch == ' ' && cur.is_empty() {
                        continue;
                    }
                    if cur_w + cw > max_width && !cur.is_empty() {
                        lines.push(std::mem::take(&mut cur));
                        cur_w = 0;
                    }
                    cur.push(ch);
                    cur_w += cw;
                    continue;
                }
            }
            lines.push(std::mem::take(&mut cur));
            cur_w = 0;
        }
        cur.push(ch);
        cur_w += cw;
    }
    if !cur.is_empty() || lines.is_empty() {
        lines.push(cur);
    }
    lines
}

fn highlight_code_line(line: &str, lang: &str) -> Vec<Span<'static>> {
    let l = lang.to_ascii_lowercase();
    let hash_comments = matches!(
        l.as_str(),
        "py" | "python" | "sh" | "bash" | "zsh" | "shell" | "toml" | "yaml" | "yml"
    );
    let slash_comments = matches!(
        l.as_str(),
        "rs" | "rust"
            | "js"
            | "ts"
            | "jsx"
            | "tsx"
            | "c"
            | "cpp"
            | "cc"
            | "h"
            | "hpp"
            | "metal"
            | "go"
            | "java"
            | "swift"
            | ""
    );

    let chars: Vec<char> = line.chars().collect();
    let mut spans: Vec<Span<'static>> = Vec::new();
    let mut i = 0usize;
    let mut plain = String::new();

    let flush_plain = |buf: &mut String, out: &mut Vec<Span<'static>>| {
        if !buf.is_empty() {
            out.push(Span::raw(std::mem::take(buf)));
        }
    };

    while i < chars.len() {
        let c = chars[i];

        // Line comments
        if (slash_comments && c == '/' && i + 1 < chars.len() && chars[i + 1] == '/')
            || (hash_comments && c == '#')
        {
            flush_plain(&mut plain, &mut spans);
            let rest: String = chars[i..].iter().collect();
            spans.push(Span::styled(
                rest,
                Style::default()
                    .fg(Color::DarkGray)
                    .add_modifier(Modifier::ITALIC),
            ));
            break;
        }

        // Rust attributes (#[...])
        if matches!(l.as_str(), "rs" | "rust")
            && c == '#'
            && i + 1 < chars.len()
            && (chars[i + 1] == '[' || chars[i + 1] == '!')
        {
            flush_plain(&mut plain, &mut spans);
            let rest: String = chars[i..].iter().collect();
            spans.push(Span::styled(rest, Style::default().fg(Color::Yellow)));
            break;
        }

        // Strings ("..." or '...' in scripting langs)
        if c == '"' || (c == '\'' && matches!(l.as_str(), "py" | "python" | "js" | "ts" | "jsx" | "tsx" | "sh" | "bash" | "zsh")) {
            flush_plain(&mut plain, &mut spans);
            let quote = c;
            let mut s = String::new();
            s.push(c);
            i += 1;
            while i < chars.len() {
                let sc = chars[i];
                s.push(sc);
                i += 1;
                if sc == '\\' && i < chars.len() {
                    s.push(chars[i]);
                    i += 1;
                } else if sc == quote {
                    break;
                }
            }
            spans.push(Span::styled(s, Style::default().fg(Color::Green)));
            continue;
        }

        // Numbers
        if c.is_ascii_digit()
            && (i == 0 || !(chars[i - 1].is_ascii_alphanumeric() || chars[i - 1] == '_'))
        {
            flush_plain(&mut plain, &mut spans);
            let mut num = String::new();
            while i < chars.len()
                && (chars[i].is_ascii_alphanumeric() || chars[i] == '.' || chars[i] == '_')
            {
                num.push(chars[i]);
                i += 1;
            }
            spans.push(Span::styled(num, Style::default().fg(Color::Yellow)));
            continue;
        }

        // Identifiers / keywords / types
        if c.is_ascii_alphabetic() || c == '_' {
            flush_plain(&mut plain, &mut spans);
            let mut ident = String::new();
            while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                ident.push(chars[i]);
                i += 1;
            }
            if is_code_keyword(&ident, &l) {
                spans.push(Span::styled(
                    ident,
                    Style::default()
                        .fg(Color::Magenta)
                        .add_modifier(Modifier::BOLD),
                ));
            } else if is_code_type(&ident) {
                spans.push(Span::styled(ident, Style::default().fg(Color::Cyan)));
            } else {
                plain.push_str(&ident);
            }
            continue;
        }

        plain.push(c);
        i += 1;
    }

    flush_plain(&mut plain, &mut spans);
    if spans.is_empty() {
        spans.push(Span::raw(""));
    }
    spans
}

fn is_code_keyword(word: &str, lang: &str) -> bool {
    match lang {
        "py" | "python" => matches!(
            word,
            "def" | "class" | "import" | "from" | "as" | "return" | "if" | "elif" | "else"
                | "for" | "while" | "in" | "not" | "and" | "or" | "with" | "try" | "except"
                | "finally" | "raise" | "async" | "await" | "yield" | "pass" | "break"
                | "continue" | "lambda" | "None" | "True" | "False"
        ),
        "sh" | "bash" | "zsh" | "shell" => matches!(
            word,
            "if" | "then" | "else" | "elif" | "fi" | "for" | "do" | "done" | "while" | "case"
                | "esac" | "in" | "export" | "local" | "function" | "return" | "exit"
        ),
        "json" | "toml" => matches!(word, "true" | "false" | "null"),
        _ => matches!(
            word,
            "fn" | "let" | "mut" | "pub" | "struct" | "enum" | "impl" | "trait" | "mod" | "use"
                | "crate" | "super" | "self" | "const" | "static" | "type" | "where" | "match"
                | "if" | "else" | "for" | "while" | "loop" | "in" | "break" | "continue"
                | "return" | "async" | "await" | "move" | "ref" | "unsafe" | "extern" | "as"
                | "true" | "false" | "function" | "var" | "class" | "import" | "export"
                | "from" | "interface" | "extends" | "new" | "try" | "catch" | "throw"
                | "switch" | "case" | "default" | "void" | "auto" | "kernel" | "device"
                | "constant" | "thread" | "threadgroup"
        ),
    }
}

fn is_code_type(word: &str) -> bool {
    if matches!(
        word,
        "u8" | "u16" | "u32" | "u64" | "usize" | "i8" | "i16" | "i32" | "i64" | "isize"
            | "f16" | "f32" | "f64" | "bool" | "char" | "str" | "Self" | "int" | "float"
            | "half" | "float4" | "half4" | "uint" | "uint2" | "uint3"
    ) {
        return true;
    }
    let mut chars = word.chars();
    matches!(chars.next(), Some(c) if c.is_ascii_uppercase())
        && word.chars().any(|c| c.is_ascii_lowercase())
}

fn wrap_spans(spans: Vec<Span<'static>>, max_width: usize) -> Vec<Vec<Span<'static>>> {
    if max_width == 0 {
        return vec![spans];
    }
    let mut lines: Vec<Vec<Span<'static>>> = Vec::new();
    let mut cur_line: Vec<Span<'static>> = Vec::new();
    let mut cur_w = 0usize;

    for span in spans {
        let style = span.style;
        let mut piece = String::new();
        for ch in span.content.chars() {
            let cw = ch.width().unwrap_or(0);
            if cur_w + cw > max_width && (cur_w > 0) {
                if !piece.is_empty() {
                    cur_line.push(Span::styled(std::mem::take(&mut piece), style));
                }
                lines.push(std::mem::take(&mut cur_line));
                cur_w = 0;
                if ch == ' ' {
                    continue;
                }
            }
            piece.push(ch);
            cur_w += cw;
        }
        if !piece.is_empty() {
            cur_line.push(Span::styled(piece, style));
        }
    }
    if !cur_line.is_empty() || lines.is_empty() {
        lines.push(cur_line);
    }
    lines
}
