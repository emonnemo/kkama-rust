use ratatui::style::{Color, Style};
use ratatui::text::{Line, Span};
use unicode_width::UnicodeWidthChar;

#[derive(Default)]
pub struct Composer {
    text: String,
    cursor: usize, // byte offset, always on a UTF-8 char boundary
    history: Vec<String>,
    history_idx: Option<usize>,
    draft: String,
}

impl Composer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    pub fn starts_with_bang(&self) -> bool {
        self.text.trim_start().starts_with('!')
    }

    pub fn set_text(&mut self, s: impl Into<String>) {
        self.text = s.into();
        self.cursor = self.text.len();
        self.history_idx = None;
    }

    pub fn replace_range(&mut self, start: usize, end: usize, replacement: &str) {
        if start <= end && end <= self.text.len() {
            self.text.replace_range(start..end, replacement);
            self.cursor = start + replacement.len();
            self.history_idx = None;
        }
    }

    /// Returns the slash command filter query when the composer holds `/prefix` (single line, no spaces yet).
    pub fn active_slash_query(&self) -> Option<&str> {
        if self.text.starts_with('/') && !self.text.contains('\n') && !self.text.contains(' ') {
            Some(&self.text[1..])
        } else {
            None
        }
    }

    /// Returns `(start_byte_of_at, cursor_byte, query)` if cursor is inside an `@path` mention token.
    pub fn active_at_query(&self) -> Option<(usize, usize, &str)> {
        let before = &self.text[..self.cursor];
        let mut scan = self.cursor;
        while scan > 0 {
            let prev = prev_char_boundary(before, scan);
            let ch = before[prev..scan].chars().next()?;
            if ch == '@' {
                // Must be at start or preceded by whitespace
                let valid_boundary = prev == 0
                    || before[..prev]
                        .chars()
                        .next_back()
                        .map(|c| c.is_whitespace())
                        .unwrap_or(true);
                if valid_boundary {
                    return Some((prev, self.cursor, &before[scan..self.cursor]));
                }
                return None;
            }
            if ch.is_whitespace() {
                return None;
            }
            scan = prev;
        }
        None
    }

    pub fn clear(&mut self) {
        self.text.clear();
        self.cursor = 0;
        self.history_idx = None;
    }

    pub fn insert_char(&mut self, c: char) {
        self.history_idx = None;
        self.text.insert(self.cursor, c);
        self.cursor += c.len_utf8();
    }

    pub fn insert_str(&mut self, s: &str) {
        self.history_idx = None;
        let normalized = s.replace("\r\n", "\n").replace('\r', "\n");
        self.text.insert_str(self.cursor, &normalized);
        self.cursor += normalized.len();
    }

    pub fn newline(&mut self) {
        self.insert_char('\n');
    }

    /// If the character immediately before the cursor is `\`, remove it and return true
    /// (supports `\` + Enter line continuation in terminals without Shift+Enter reporting).
    pub fn consume_backslash_before_cursor(&mut self) -> bool {
        if self.cursor > 0 && self.text.as_bytes()[self.cursor - 1] == b'\\' {
            self.backspace();
            true
        } else {
            false
        }
    }

    pub fn backspace(&mut self) {
        if self.cursor == 0 {
            return;
        }
        self.history_idx = None;
        let prev = prev_char_boundary(&self.text, self.cursor);
        self.text.drain(prev..self.cursor);
        self.cursor = prev;
    }

    pub fn delete(&mut self) {
        if self.cursor >= self.text.len() {
            return;
        }
        self.history_idx = None;
        let next = next_char_boundary(&self.text, self.cursor);
        self.text.drain(self.cursor..next);
    }

    pub fn delete_word_back(&mut self) {
        if self.cursor == 0 {
            return;
        }
        self.history_idx = None;
        let mut pos = self.cursor;
        while pos > 0 {
            let prev = prev_char_boundary(&self.text, pos);
            let ch = self.text[prev..pos].chars().next().unwrap();
            if !ch.is_whitespace() {
                break;
            }
            pos = prev;
        }
        while pos > 0 {
            let prev = prev_char_boundary(&self.text, pos);
            let ch = self.text[prev..pos].chars().next().unwrap();
            if ch.is_whitespace() {
                break;
            }
            pos = prev;
        }
        self.text.drain(pos..self.cursor);
        self.cursor = pos;
    }

    pub fn move_left(&mut self) {
        if self.cursor > 0 {
            self.cursor = prev_char_boundary(&self.text, self.cursor);
        }
    }

    pub fn move_right(&mut self) {
        if self.cursor < self.text.len() {
            self.cursor = next_char_boundary(&self.text, self.cursor);
        }
    }

    pub fn move_home(&mut self) {
        let before = &self.text[..self.cursor];
        self.cursor = before.rfind('\n').map(|i| i + 1).unwrap_or(0);
    }

    pub fn move_end(&mut self) {
        let after = &self.text[self.cursor..];
        self.cursor = after
            .find('\n')
            .map(|i| self.cursor + i)
            .unwrap_or(self.text.len());
    }

    pub fn move_up(&mut self) {
        let before = &self.text[..self.cursor];
        if let Some(cur_line_start) = before.rfind('\n') {
            let col = before[cur_line_start + 1..].chars().count();
            let prev_line_start = before[..cur_line_start]
                .rfind('\n')
                .map(|i| i + 1)
                .unwrap_or(0);
            let prev_line = &self.text[prev_line_start..cur_line_start];
            let offset = byte_offset_for_char_col(prev_line, col);
            self.cursor = prev_line_start + offset;
        } else {
            self.history_prev();
        }
    }

    pub fn move_down(&mut self) {
        let before = &self.text[..self.cursor];
        let after = &self.text[self.cursor..];
        if let Some(rel_nl) = after.find('\n') {
            let cur_line_start = before.rfind('\n').map(|i| i + 1).unwrap_or(0);
            let col = self.text[cur_line_start..self.cursor].chars().count();
            let next_line_start = self.cursor + rel_nl + 1;
            let next_line_end = self.text[next_line_start..]
                .find('\n')
                .map(|i| next_line_start + i)
                .unwrap_or(self.text.len());
            let next_line = &self.text[next_line_start..next_line_end];
            let offset = byte_offset_for_char_col(next_line, col);
            self.cursor = next_line_start + offset;
        } else {
            self.history_next();
        }
    }

    fn history_prev(&mut self) {
        if self.history.is_empty() {
            return;
        }
        let next_idx = match self.history_idx {
            None => {
                self.draft = self.text.clone();
                self.history.len() - 1
            }
            Some(0) => 0,
            Some(i) => i - 1,
        };
        self.history_idx = Some(next_idx);
        self.text = self.history[next_idx].clone();
        self.cursor = self.text.len();
    }

    fn history_next(&mut self) {
        let Some(idx) = self.history_idx else {
            return;
        };
        if idx + 1 >= self.history.len() {
            self.history_idx = None;
            self.text = std::mem::take(&mut self.draft);
        } else {
            let next_idx = idx + 1;
            self.history_idx = Some(next_idx);
            self.text = self.history[next_idx].clone();
        }
        self.cursor = self.text.len();
    }

    pub fn take_submit(&mut self) -> Option<String> {
        let trimmed = self.text.trim().to_string();
        if trimmed.is_empty() {
            self.clear();
            return None;
        }
        if self.history.last().map(String::as_str) != Some(trimmed.as_str()) {
            self.history.push(trimmed.clone());
        }
        self.clear();
        Some(trimmed)
    }

    /// Count how many visual wrapped rows the current input occupies inside `inner_width`.
    pub fn visual_row_count(&self, inner_width: usize) -> usize {
        if self.text.is_empty() {
            return 1;
        }
        let text_w = inner_width.saturating_sub(2).max(4);
        let mut rows = 1usize;
        let mut cur_w = 0usize;
        for ch in self.text.chars() {
            if ch == '\n' {
                rows += 1;
                cur_w = 0;
                continue;
            }
            let cw = ch.width().unwrap_or(0);
            if cur_w + cw > text_w && cur_w > 0 {
                rows += 1;
                cur_w = 0;
            }
            cur_w += cw;
        }
        rows
    }

    /// Build visual wrapped lines for the composer inner area (excluding the 2-char `❯ ` prompt)
    /// and return `(visible_lines, cursor_col, cursor_row)` scrolled so the cursor is always visible.
    pub fn render_view(
        &self,
        inner_width: usize,
        visible_rows: usize,
        placeholder: &str,
    ) -> (Vec<Line<'static>>, u16, u16) {
        let prompt_w = 2usize; // "❯ " or "  "
        let text_w = inner_width.saturating_sub(prompt_w).max(4);

        if self.text.is_empty() {
            let line = Line::from(vec![
                Span::styled("❯ ", Style::default().fg(Color::Cyan)),
                Span::styled(
                    placeholder.to_string(),
                    Style::default().fg(Color::DarkGray),
                ),
            ]);
            return (vec![line], prompt_w as u16, 0);
        }

        let mut visual_rows: Vec<String> = Vec::new();
        let mut cur_row = String::new();
        let mut cur_w = 0usize;
        let mut cursor_row = 0usize;
        let mut cursor_col = 0usize;
        let mut cursor_set = false;

        for (byte_idx, ch) in self.text.char_indices() {
            if byte_idx == self.cursor {
                cursor_row = visual_rows.len();
                cursor_col = cur_w;
                cursor_set = true;
            }
            if ch == '\n' {
                visual_rows.push(std::mem::take(&mut cur_row));
                cur_w = 0;
                continue;
            }
            let cw = ch.width().unwrap_or(0);
            if cur_w + cw > text_w && cur_w > 0 {
                visual_rows.push(std::mem::take(&mut cur_row));
                cur_w = 0;
            }
            cur_row.push(ch);
            cur_w += cw;
        }
        if !cursor_set {
            cursor_row = visual_rows.len();
            cursor_col = cur_w;
        }
        visual_rows.push(cur_row);

        let vis = visible_rows.max(1);
        let scroll_top = if cursor_row >= vis {
            cursor_row + 1 - vis
        } else {
            0
        };
        let scroll_end = (scroll_top + vis).min(visual_rows.len());

        let mut lines = Vec::with_capacity(scroll_end - scroll_top);
        for (i, row) in visual_rows[scroll_top..scroll_end].iter().enumerate() {
            let global_row = scroll_top + i;
            let prefix = if global_row == 0 {
                Span::styled("❯ ", Style::default().fg(Color::Cyan))
            } else {
                Span::raw("  ")
            };
            lines.push(Line::from(vec![prefix, Span::raw(row.clone())]));
        }

        let rel_cursor_row = (cursor_row - scroll_top) as u16;
        let rel_cursor_col = (prompt_w + cursor_col).min(inner_width.saturating_sub(1)) as u16;
        (lines, rel_cursor_col, rel_cursor_row)
    }
}

fn prev_char_boundary(s: &str, idx: usize) -> usize {
    let mut i = idx.saturating_sub(1);
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

fn next_char_boundary(s: &str, idx: usize) -> usize {
    let mut i = (idx + 1).min(s.len());
    while i < s.len() && !s.is_char_boundary(i) {
        i += 1;
    }
    i
}

fn byte_offset_for_char_col(line: &str, target_col: usize) -> usize {
    for (idx, (byte_i, _)) in line.char_indices().enumerate() {
        if idx == target_col {
            return byte_i;
        }
    }
    line.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn composer_editing_multiline_and_history() {
        let mut c = Composer::new();
        c.insert_str("hello world");
        c.delete_word_back();
        assert_eq!(c.text, "hello ");
        c.insert_str("kkama");
        c.newline();
        c.insert_str("line two");
        let submitted = c.take_submit().unwrap();
        assert_eq!(submitted, "hello kkama\nline two");
        assert!(c.is_empty());

        c.move_up();
        assert_eq!(c.text, "hello kkama\nline two");
        let (lines, cur_x, cur_y) = c.render_view(40, 3, "placeholder");
        assert_eq!(lines.len(), 2);
        assert_eq!(cur_y, 1);
        assert_eq!(cur_x, 2 + "line two".len() as u16);
    }
}
