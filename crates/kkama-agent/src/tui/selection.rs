use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use std::io::{self, Write};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};
use unicode_width::UnicodeWidthChar;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct TextPos {
    pub line: usize,
    pub col: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelectionMode {
    Char,
    Word,
    Line,
}

#[derive(Debug, Clone)]
pub struct TextSelection {
    pub anchor: TextPos,
    pub anchor_end: TextPos,
    pub focus: TextPos,
    pub mode: SelectionMode,
    pub dragging: bool,
    pub has_dragged: bool,
}

impl TextSelection {
    pub fn start_char(pos: TextPos) -> Self {
        Self {
            anchor: pos,
            anchor_end: pos,
            focus: pos,
            mode: SelectionMode::Char,
            dragging: true,
            has_dragged: false,
        }
    }

    pub fn start_word(line: usize, start_col: usize, end_col: usize) -> Self {
        Self {
            anchor: TextPos {
                line,
                col: start_col,
            },
            anchor_end: TextPos { line, col: end_col },
            focus: TextPos { line, col: end_col },
            mode: SelectionMode::Word,
            dragging: true,
            has_dragged: true,
        }
    }

    pub fn start_line(line: usize) -> Self {
        Self {
            anchor: TextPos { line, col: 0 },
            anchor_end: TextPos {
                line,
                col: usize::MAX,
            },
            focus: TextPos {
                line,
                col: usize::MAX,
            },
            mode: SelectionMode::Line,
            dragging: true,
            has_dragged: true,
        }
    }

    pub fn is_active_highlight(&self) -> bool {
        self.has_dragged || self.mode != SelectionMode::Char
    }

    pub fn ordered(&self) -> (TextPos, TextPos) {
        if self.focus < self.anchor {
            (self.focus, self.anchor_end)
        } else {
            (self.anchor, self.focus.max(self.anchor_end))
        }
    }

    /// Inclusive column range `(start_col, end_col)` selected on `line_idx`, if any.
    pub fn line_col_range(&self, line_idx: usize) -> Option<(usize, usize)> {
        if !self.is_active_highlight() {
            return None;
        }
        let (start, end) = self.ordered();
        if line_idx < start.line || line_idx > end.line {
            return None;
        }
        let c_start = if line_idx == start.line { start.col } else { 0 };
        let c_end = if line_idx == end.line {
            end.col
        } else {
            usize::MAX
        };
        Some((c_start, c_end))
    }
}

/// Tracks multi-click gestures (double-click = word, triple-click = line).
#[derive(Debug, Default)]
pub struct ClickTracker {
    last_time: Option<Instant>,
    last_pos: Option<TextPos>,
    count: u8,
}

impl ClickTracker {
    pub fn register(&mut self, pos: TextPos) -> u8 {
        let now = Instant::now();
        let is_repeat = self
            .last_time
            .map(|t| now.duration_since(t) <= Duration::from_millis(400))
            .unwrap_or(false)
            && self
                .last_pos
                .map(|p| p.line == pos.line && p.col.abs_diff(pos.col) <= 1)
                .unwrap_or(false);

        if is_repeat {
            self.count = if self.count >= 3 { 1 } else { self.count + 1 };
        } else {
            self.count = 1;
        }
        self.last_time = Some(now);
        self.last_pos = Some(pos);
        self.count
    }
}

fn is_word_char(ch: char) -> bool {
    ch.is_alphanumeric() || matches!(ch, '_' | '-' | '.' | '/' | ':' | '@')
}

/// Find the inclusive display-column range `(start_col, end_col)` of the word at `target_col`.
pub fn word_bounds_at_col(line: &Line<'_>, target_col: usize) -> Option<(usize, usize)> {
    let mut chars: Vec<(usize, usize, char)> = Vec::new();
    let mut cur_col = 0usize;
    for span in &line.spans {
        for ch in span.content.chars() {
            let cw = UnicodeWidthChar::width(ch).unwrap_or(0);
            if cw > 0 {
                chars.push((cur_col, cur_col + cw - 1, ch));
                cur_col += cw;
            }
        }
    }
    if chars.is_empty() {
        return None;
    }

    let hit_idx = chars
        .iter()
        .position(|&(s, e, _)| target_col >= s && target_col <= e)?;
    let hit_is_word = is_word_char(chars[hit_idx].2);
    let hit_is_space = chars[hit_idx].2.is_whitespace();

    let matches_class = |ch: char| {
        if hit_is_space {
            ch.is_whitespace()
        } else if hit_is_word {
            is_word_char(ch)
        } else {
            !ch.is_whitespace() && !is_word_char(ch)
        }
    };

    let mut lo = hit_idx;
    while lo > 0 && matches_class(chars[lo - 1].2) {
        lo -= 1;
    }
    let mut hi = hit_idx;
    while hi + 1 < chars.len() && matches_class(chars[hi + 1].2) {
        hi += 1;
    }
    Some((chars[lo].0, chars[hi].1))
}

fn char_selected(cur_col: usize, cw: usize, col_start: usize, col_end_inclusive: usize) -> bool {
    if cw > 0 {
        cur_col <= col_end_inclusive && (cur_col + cw - 1) >= col_start
    } else {
        cur_col > 0 && (cur_col - 1) >= col_start && (cur_col - 1) <= col_end_inclusive
    }
}

/// Return a cloned `Line` with characters in inclusive display-column range `[col_start, col_end]`
/// highlighted with a clear selection style.
pub fn highlight_line(
    line: &Line<'static>,
    col_start: usize,
    col_end_inclusive: usize,
) -> Line<'static> {
    let mut new_spans: Vec<Span<'static>> = Vec::with_capacity(line.spans.len() + 2);
    let mut cur_col = 0usize;

    for span in &line.spans {
        let mut buf = String::new();
        let mut buf_selected: Option<bool> = None;

        for ch in span.content.chars() {
            let cw = UnicodeWidthChar::width(ch).unwrap_or(0);
            let sel = char_selected(cur_col, cw, col_start, col_end_inclusive);
            cur_col += cw;

            if buf_selected == Some(sel) {
                buf.push(ch);
            } else {
                if !buf.is_empty() {
                    let st = style_for_selection(span.style, buf_selected.unwrap_or(false));
                    new_spans.push(Span::styled(std::mem::take(&mut buf), st));
                }
                buf.push(ch);
                buf_selected = Some(sel);
            }
        }

        if !buf.is_empty() {
            let st = style_for_selection(span.style, buf_selected.unwrap_or(false));
            new_spans.push(Span::styled(buf, st));
        }
    }

    Line::from(new_spans).style(line.style)
}

fn style_for_selection(base: Style, selected: bool) -> Style {
    if selected {
        let mut st = Style::default().fg(Color::White).bg(Color::Blue);
        if base.add_modifier.contains(Modifier::BOLD) {
            st = st.add_modifier(Modifier::BOLD);
        }
        if base.add_modifier.contains(Modifier::ITALIC) {
            st = st.add_modifier(Modifier::ITALIC);
        }
        st
    } else {
        base
    }
}

/// Extract plain text from a single `Line` within inclusive display-column range `[col_start, col_end]`.
pub fn extract_line_slice(line: &Line<'_>, col_start: usize, col_end_inclusive: usize) -> String {
    let mut out = String::new();
    let mut cur_col = 0usize;
    for span in &line.spans {
        for ch in span.content.chars() {
            let cw = UnicodeWidthChar::width(ch).unwrap_or(0);
            if char_selected(cur_col, cw, col_start, col_end_inclusive) {
                out.push(ch);
            }
            cur_col += cw;
        }
    }
    if col_end_inclusive == usize::MAX {
        out.trim_end_matches(' ').to_string()
    } else {
        out
    }
}

/// Extract plain text across `cached_lines` + `live_lines` for a `TextSelection`.
pub fn extract_selected_text(
    selection: &TextSelection,
    cached_lines: &[Line<'static>],
    live_lines: &[Line<'static>],
) -> String {
    if !selection.is_active_highlight() {
        return String::new();
    }
    let total = cached_lines.len() + live_lines.len();
    if total == 0 {
        return String::new();
    }
    let (start, end) = selection.ordered();
    let first_line = start.line.min(total - 1);
    let last_line = end.line.min(total - 1);
    let multiline = first_line != last_line;

    let mut parts: Vec<String> = Vec::with_capacity(last_line - first_line + 1);
    for idx in first_line..=last_line {
        let line = if idx < cached_lines.len() {
            &cached_lines[idx]
        } else {
            &live_lines[idx - cached_lines.len()]
        };
        let c_start = if idx == first_line { start.col } else { 0 };
        let c_end = if idx == last_line {
            end.col
        } else {
            usize::MAX
        };
        let mut slice = extract_line_slice(line, c_start, c_end);
        if multiline {
            slice = slice.trim_end_matches(' ').to_string();
        }
        parts.push(slice);
    }

    parts.join("\n")
}

/// Copy `text` to the system clipboard using:
/// 1. OSC 52 escape sequence directly to stdout (works locally in modern terminals AND over SSH,
///    including tmux/screen passthrough).
/// 2. Best-effort non-blocking native clipboard CLI (`pbcopy` / `wl-copy` / `xclip` / `xsel` / `clip`)
///    when not running inside an SSH session (ensures macOS Terminal.app and local X11/Wayland work too).
pub fn copy_to_clipboard(text: &str) -> Result<(), String> {
    if text.is_empty() {
        return Ok(());
    }

    let osc_res = write_osc52(text);

    // When local (not over SSH), also push to native OS clipboard in a detached thread so the TUI
    // never blocks even if xclip/pbcopy is slow or absent.
    let is_ssh = std::env::var_os("SSH_TTY").is_some() || std::env::var_os("SSH_CONNECTION").is_some();
    if !is_ssh {
        let owned = text.to_string();
        std::thread::spawn(move || {
            let _ = copy_via_native_tool(&owned);
        });
    }

    osc_res.map_err(|e| format!("clipboard write failed: {e}"))
}

fn write_osc52(text: &str) -> io::Result<()> {
    let encoded = base64_encode(text.as_bytes());
    let mut out = io::stdout();
    if std::env::var_os("TMUX").is_some() {
        write!(out, "\x1bPtmux;\x1b\x1b]52;c;{encoded}\x07\x1b\\")?;
    } else if std::env::var("TERM")
        .map(|t| t.starts_with("screen"))
        .unwrap_or(false)
    {
        write!(out, "\x1bP\x1b]52;c;{encoded}\x07\x1b\\")?;
    } else {
        write!(out, "\x1b]52;c;{encoded}\x07")?;
    }
    out.flush()
}

fn try_pipe_cmd(program: &str, args: &[&str], text: &str) -> bool {
    let Ok(mut child) = Command::new(program)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    else {
        return false;
    };
    if let Some(mut stdin) = child.stdin.take() {
        if stdin.write_all(text.as_bytes()).is_err() {
            let _ = child.wait();
            return false;
        }
    }
    child.wait().map(|s| s.success()).unwrap_or(false)
}

fn copy_via_native_tool(text: &str) -> bool {
    #[cfg(target_os = "macos")]
    {
        return try_pipe_cmd("pbcopy", &[], text);
    }
    #[cfg(target_os = "windows")]
    {
        return try_pipe_cmd("clip", &[], text);
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        if std::env::var_os("WAYLAND_DISPLAY").is_some() && try_pipe_cmd("wl-copy", &[], text) {
            return true;
        }
        if try_pipe_cmd("xclip", &["-selection", "clipboard"], text) {
            return true;
        }
        if try_pipe_cmd("xsel", &["--clipboard", "--input"], text) {
            return true;
        }
        false
    }
}

pub fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let mut i = 0usize;
    while i + 3 <= input.len() {
        let n = ((input[i] as u32) << 16) | ((input[i + 1] as u32) << 8) | (input[i + 2] as u32);
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(TABLE[((n >> 6) & 63) as usize] as char);
        out.push(TABLE[(n & 63) as usize] as char);
        i += 3;
    }
    match input.len() - i {
        1 => {
            let n = (input[i] as u32) << 16;
            out.push(TABLE[((n >> 18) & 63) as usize] as char);
            out.push(TABLE[((n >> 12) & 63) as usize] as char);
            out.push('=');
            out.push('=');
        }
        2 => {
            let n = ((input[i] as u32) << 16) | ((input[i + 1] as u32) << 8);
            out.push(TABLE[((n >> 18) & 63) as usize] as char);
            out.push(TABLE[((n >> 12) & 63) as usize] as char);
            out.push(TABLE[((n >> 6) & 63) as usize] as char);
            out.push('=');
        }
        _ => {}
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_encodes_rfc4648_vectors() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");
        assert_eq!(base64_encode("hello 🌍".as_bytes()), "aGVsbG8g8J+MjQ==");
    }

    #[test]
    fn extract_single_and_multiline_selection() {
        let lines = vec![
            Line::from(vec![Span::raw("hello "), Span::raw("world")]),
            Line::raw(""),
            Line::from(vec![Span::raw("rust "), Span::raw("tui")]),
        ];

        // Forward single-line drag: cols 0..=4 -> "hello"
        let mut sel = TextSelection::start_char(TextPos { line: 0, col: 0 });
        sel.focus = TextPos { line: 0, col: 4 };
        sel.has_dragged = true;
        sel.dragging = false;
        assert_eq!(extract_selected_text(&sel, &lines, &[]), "hello");

        // Backward multi-line drag: (2, 3) back to (0, 6)
        let mut sel_rev = TextSelection::start_char(TextPos { line: 2, col: 3 });
        sel_rev.focus = TextPos { line: 0, col: 6 };
        sel_rev.has_dragged = true;
        sel_rev.dragging = false;
        assert_eq!(extract_selected_text(&sel_rev, &lines, &[]), "world\n\nrust");

        // Backward word drag: double-click "world" (6..=10), drag left to "hello" (0)
        let mut sel_word = TextSelection::start_word(0, 6, 10);
        sel_word.focus = TextPos { line: 0, col: 0 };
        assert_eq!(extract_selected_text(&sel_word, &lines, &[]), "hello world");

        // Upward line drag: triple-click line 2, drag up to line 0
        let mut sel_line = TextSelection::start_line(2);
        sel_line.focus = TextPos { line: 0, col: 0 };
        assert_eq!(
            extract_selected_text(&sel_line, &lines, &[]),
            "hello world\n\nrust tui"
        );
    }

    #[test]
    fn extract_wide_unicode_chars() {
        // Each CJK char is 2 columns wide: '你'(0..=1) '好'(2..=3) '!'(4)
        let line = Line::raw("你好!");
        assert_eq!(extract_line_slice(&line, 0, 1), "你");
        assert_eq!(extract_line_slice(&line, 2, 4), "好!");
    }

    #[test]
    fn word_bounds_finds_paths_and_identifiers() {
        let line = Line::raw("edit crates/kkama-agent/src/tui/mod.rs now");
        let (s, e) = word_bounds_at_col(&line, 12).unwrap();
        assert_eq!(extract_line_slice(&line, s, e), "crates/kkama-agent/src/tui/mod.rs");
    }

    #[test]
    fn highlight_line_preserves_text_and_splits_spans() {
        let line = Line::from(vec![Span::styled(
            "abcdef",
            Style::default().fg(Color::Green),
        )]);
        let hi = highlight_line(&line, 2, 4);
        let text: String = hi.spans.iter().map(|s| s.content.as_ref()).collect();
        assert_eq!(text, "abcdef");
        assert_eq!(hi.spans.len(), 3);
        assert_eq!(hi.spans[0].content.as_ref(), "ab");
        assert_eq!(hi.spans[1].content.as_ref(), "cde");
        assert_eq!(hi.spans[1].style.bg, Some(Color::Blue));
        assert_eq!(hi.spans[2].content.as_ref(), "f");
    }
}
