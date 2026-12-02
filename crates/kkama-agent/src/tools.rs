use crate::git::EditCheckpoint;
use ignore::WalkBuilder;
use serde_json::{Value, json};
use similar::{ChangeTag, TextDiff};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::Command;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

#[derive(Debug, Clone)]
pub enum DiffLine {
    HunkHeader(String),
    Context {
        old_line: usize,
        text: String,
    },
    Delete {
        old_line: usize,
        text: String,
    },
    Insert {
        new_line: usize,
        text: String,
    },
}

#[derive(Debug, Clone)]
pub struct DiffSummary {
    pub path: String,
    pub is_create: bool,
    pub added: usize,
    pub removed: usize,
    pub lines: Vec<DiffLine>,
}

#[derive(Debug, Clone)]
pub enum ApprovalRequest {
    EditFile {
        diff: DiffSummary,
    },
    RunCommand {
        command: String,
        prefix: String,
    },
}

#[derive(Debug, Clone)]
pub enum ApprovalDecision {
    AllowOnce,
    AllowSessionScope,
    Deny(Option<String>),
}

pub fn tool_schemas() -> Vec<Value> {
    vec![
        json!({
            "type": "function",
            "function": {
                "name": "list_files",
                "description": "List files and directories under a relative path in the workspace (respects .gitignore).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "Relative directory path (default: '.')" },
                        "max_depth": { "type": "integer", "description": "Max directory depth (default: 3)" }
                    }
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read lines from a file with 1-based line numbers (max 250 lines per call).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "Relative file path" },
                        "start_line": { "type": "integer", "description": "Start line (1-based, default: 1)" },
                        "end_line": { "type": "integer", "description": "End line inclusive (default: start_line + 249)" }
                    },
                    "required": ["path"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "grep",
                "description": "Search for a substring pattern recursively in workspace files (respects .gitignore).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": { "type": "string", "description": "Substring to search for" },
                        "path": { "type": "string", "description": "Relative file or directory (default: '.')" }
                    },
                    "required": ["pattern"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "edit_file",
                "description": "Edit an existing file by replacing exact target text with replacement, or create a new file if target is empty.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "Relative file path" },
                        "target": { "type": "string", "description": "Exact existing text to replace (empty string to create/overwrite file)" },
                        "replacement": { "type": "string", "description": "Replacement text" }
                    },
                    "required": ["path", "target", "replacement"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "run_command",
                "description": "Run a shell command in the workspace root and return exit code, stdout, and stderr.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": { "type": "string", "description": "Shell command to execute" }
                    },
                    "required": ["command"]
                }
            }
        }),
    ]
}

/// Resilient parser for tool arguments produced by smaller local models.
/// Strips markdown code fences, handles double-encoded JSON strings, and removes simple trailing commas.
pub fn parse_tool_args(raw: &str) -> Result<Value, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(json!({}));
    }
    if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
        if let Value::String(inner) = &v {
            if let Ok(parsed_inner) = serde_json::from_str::<Value>(inner.trim()) {
                if parsed_inner.is_object() {
                    return Ok(parsed_inner);
                }
            }
        }
        return Ok(v);
    }

    // Strip optional ```json ... ``` wrapper
    let unwrapped = if trimmed.starts_with("```") {
        let mut lines = trimmed.lines();
        lines.next();
        let body: Vec<&str> = lines.collect();
        let end = body
            .iter()
            .rposition(|l| l.trim() == "```")
            .unwrap_or(body.len());
        body[..end].join("\n")
    } else {
        trimmed.to_string()
    };

    if let Ok(v) = serde_json::from_str::<Value>(unwrapped.trim()) {
        return Ok(v);
    }

    // Try removing trailing comma before `}`
    let cleaned = unwrapped.replace(",}", "}").replace(",\n}", "\n}");
    serde_json::from_str::<Value>(cleaned.trim())
        .map_err(|e| format!("invalid JSON tool arguments: {e}"))
}

fn arg_str<'a>(args: &'a Value, keys: &[&str]) -> Option<&'a str> {
    for key in keys {
        if let Some(s) = args.get(*key).and_then(|v| v.as_str()) {
            return Some(s);
        }
    }
    None
}

fn arg_usize(args: &Value, keys: &[&str]) -> Option<usize> {
    for key in keys {
        if let Some(v) = args.get(*key) {
            if let Some(n) = v.as_u64() {
                return Some(n as usize);
            }
            if let Some(s) = v.as_str() {
                if let Ok(n) = s.trim().parse::<usize>() {
                    return Some(n);
                }
            }
        }
    }
    None
}

/// Extract a conservative command prefix for session-scoped approval.
/// Compound shell commands (pipes, redirects, chaining) fall back to the full command.
pub fn command_prefix(cmd: &str) -> String {
    let trimmed = cmd.trim();
    let has_shell_meta = ["&&", "||", ";", "|", ">", "<", "$(", "`", "\n"]
        .iter()
        .any(|tok| trimmed.contains(tok));
    if has_shell_meta {
        return trimmed.to_string();
    }

    let tokens: Vec<&str> = trimmed.split_whitespace().collect();
    if tokens.is_empty() {
        return String::new();
    }
    let first = tokens[0];
    let two_word_tools = [
        "cargo", "git", "npm", "pnpm", "yarn", "bun", "pytest", "python", "python3", "pip",
        "pip3", "uv", "go", "docker", "kubectl", "make", "just",
    ];
    if tokens.len() >= 2
        && two_word_tools.contains(&first)
        && !tokens[1].starts_with('-')
    {
        format!("{first} {}", tokens[1])
    } else {
        first.to_string()
    }
}

pub fn format_tool_summary(name: &str, args: &Value) -> String {
    match name {
        "list_files" => {
            let p = arg_str(args, &["path", "dir", "directory"]).unwrap_or(".");
            format!("list_files({p})")
        }
        "read_file" => {
            let p = arg_str(args, &["path", "file_path", "file"]).unwrap_or("?");
            match (
                arg_usize(args, &["start_line", "start"]),
                arg_usize(args, &["end_line", "end"]),
            ) {
                (Some(s), Some(e)) => format!("read_file({p} L{s}-{e})"),
                (Some(s), None) => format!("read_file({p} L{s}+)"),
                _ => format!("read_file({p})"),
            }
        }
        "grep" => {
            let pat = arg_str(args, &["pattern", "query", "text"]).unwrap_or("?");
            let p = arg_str(args, &["path", "dir"]).unwrap_or(".");
            format!("grep({pat:?} in {p})")
        }
        "edit_file" => {
            let p = arg_str(args, &["path", "file_path", "file"]).unwrap_or("?");
            let is_create = arg_str(args, &["target", "old_text", "old_str"])
                .unwrap_or("")
                .is_empty();
            if is_create {
                format!("edit_file(create {p})")
            } else {
                format!("edit_file(patch {p})")
            }
        }
        "run_command" => {
            let cmd = arg_str(args, &["command", "cmd"]).unwrap_or("?");
            let short = if cmd.len() > 60 {
                format!("{}...", &cmd[..cmd.floor_char_boundary(57)])
            } else {
                cmd.to_string()
            };
            format!("run_command({short})")
        }
        other => format!("{other}(...)"),
    }
}

pub fn safe_rel_path(raw: &str) -> Result<PathBuf, String> {
    let p = Path::new(raw);
    if p.is_absolute() {
        return Err(format!("absolute path not allowed: {raw}"));
    }
    for comp in p.components() {
        if matches!(comp, Component::ParentDir) {
            return Err(format!("parent traversal '..' not allowed: {raw}"));
        }
    }
    Ok(if raw.is_empty() {
        PathBuf::from(".")
    } else {
        p.to_path_buf()
    })
}

fn should_skip_dir(name: &str) -> bool {
    matches!(
        name,
        ".git" | "target" | "models" | "node_modules" | ".cache" | ".venv" | "__pycache__"
    )
}

fn build_walker(root: &Path, max_depth: Option<usize>) -> WalkBuilder {
    let mut b = WalkBuilder::new(root);
    b.hidden(false)
        .git_ignore(true)
        .git_global(true)
        .git_exclude(true)
        .ignore(true)
        .sort_by_file_name(|a, b| a.cmp(b))
        .filter_entry(|entry| {
            if entry.depth() == 0 {
                return true;
            }
            if entry.file_type().map(|ft| ft.is_dir()).unwrap_or(false) {
                let name = entry.file_name().to_string_lossy();
                return !should_skip_dir(&name);
            }
            true
        });
    if let Some(d) = max_depth {
        b.max_depth(Some(d));
    }
    b
}

/// Collect workspace relative file paths (respecting `.gitignore`) for `@file` autocomplete.
pub fn collect_workspace_files(max_files: usize) -> Vec<String> {
    let mut files = Vec::new();
    for entry in build_walker(Path::new("."), Some(8)).build().flatten() {
        if entry.depth() == 0 {
            continue;
        }
        if entry.file_type().map(|ft| ft.is_file()).unwrap_or(false) {
            let disp = entry
                .path()
                .to_string_lossy()
                .trim_start_matches("./")
                .to_string();
            files.push(disp);
            if files.len() >= max_files {
                break;
            }
        }
    }
    files
}

pub fn tool_list_files(args: &Value) -> Result<String, String> {
    let raw = arg_str(args, &["path", "dir", "directory"]).unwrap_or(".");
    let max_depth = arg_usize(args, &["max_depth", "depth"]).unwrap_or(3).max(1);
    let root = safe_rel_path(raw)?;

    let mut out = Vec::new();
    for entry in build_walker(&root, Some(max_depth)).build().flatten() {
        if entry.depth() == 0 {
            continue;
        }
        let path = entry.path();
        let disp = path.to_string_lossy().trim_start_matches("./").to_string();
        if entry.file_type().map(|ft| ft.is_dir()).unwrap_or(false) {
            out.push(format!("{disp}/"));
        } else {
            out.push(disp);
        }
        if out.len() >= 200 {
            out.push("... (truncated at 200 entries)".to_string());
            break;
        }
    }

    if out.is_empty() {
        Ok("(no files found)".to_string())
    } else {
        Ok(out.join("\n"))
    }
}

pub fn tool_read_file(args: &Value) -> Result<String, String> {
    let raw = arg_str(args, &["path", "file_path", "file"])
        .ok_or_else(|| "missing required 'path'".to_string())?;
    let path = safe_rel_path(raw)?;
    let text = fs::read_to_string(&path).map_err(|e| format!("reading {raw}: {e}"))?;
    let lines: Vec<&str> = text.lines().collect();
    let total = lines.len();
    let start = arg_usize(args, &["start_line", "start"]).unwrap_or(1).max(1);
    let end = arg_usize(args, &["end_line", "end"])
        .unwrap_or(start + 249)
        .min(start + 249)
        .min(total);

    if start > total && total > 0 {
        return Ok(format!(
            "File {raw} has {total} lines (start_line {start} out of range)."
        ));
    }
    if total == 0 {
        return Ok(format!("=== {raw} (empty file) ==="));
    }
    let mut out = format!("=== {raw} (lines {start}-{end} of {total}) ===\n");
    for (idx, line) in lines[start - 1..end].iter().enumerate() {
        out.push_str(&format!("{:>4}: {line}\n", start + idx));
    }
    Ok(out)
}

pub fn tool_grep(args: &Value) -> Result<String, String> {
    let pattern = arg_str(args, &["pattern", "query", "text"])
        .ok_or_else(|| "missing required 'pattern'".to_string())?;
    let raw = arg_str(args, &["path", "dir"]).unwrap_or(".");
    let root = safe_rel_path(raw)?;

    let mut hits = Vec::new();
    for entry in build_walker(&root, None).build().flatten() {
        if hits.len() >= 50 {
            break;
        }
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        // Skip very large files (>2MB) to keep grep snappy
        if let Ok(meta) = entry.metadata() {
            if meta.len() > 2 * 1024 * 1024 {
                continue;
            }
        }
        if let Ok(content) = fs::read_to_string(path) {
            let disp = path.to_string_lossy().trim_start_matches("./").to_string();
            for (i, line) in content.lines().enumerate() {
                if line.contains(pattern) {
                    hits.push(format!("{disp}:{}: {}", i + 1, line.trim()));
                    if hits.len() >= 50 {
                        break;
                    }
                }
            }
        }
    }

    if hits.is_empty() {
        Ok(format!("No matches for {pattern:?} in {raw}."))
    } else {
        Ok(hits.join("\n"))
    }
}

pub struct PreparedEdit {
    pub raw_path: String,
    pub path: PathBuf,
    pub is_create: bool,
    pub previous_bytes: Option<Vec<u8>>,
    pub updated_content: String,
    pub diff: DiffSummary,
}

impl PreparedEdit {
    pub fn to_checkpoint(&self) -> EditCheckpoint {
        EditCheckpoint::new(
            self.path.clone(),
            self.raw_path.clone(),
            self.previous_bytes.clone(),
            self.diff.added,
            self.diff.removed,
        )
    }
}

pub fn build_diff_summary(path: &str, old: &str, new: &str, is_create: bool) -> DiffSummary {
    let mut lines = Vec::new();
    let mut added = 0usize;
    let mut removed = 0usize;

    if is_create && old.is_empty() {
        for (i, line) in new.lines().enumerate() {
            added += 1;
            if lines.len() < 80 {
                lines.push(DiffLine::Insert {
                    new_line: i + 1,
                    text: line.to_string(),
                });
            }
        }
        return DiffSummary {
            path: path.to_string(),
            is_create: true,
            added,
            removed: 0,
            lines,
        };
    }

    let diff = TextDiff::from_lines(old, new);
    for group in diff.grouped_ops(3) {
        if let (Some(first), Some(last)) = (group.first(), group.last()) {
            let old_start = first.old_range().start + 1;
            let old_len = last.old_range().end - first.old_range().start;
            let new_start = first.new_range().start + 1;
            let new_len = last.new_range().end - first.new_range().start;
            lines.push(DiffLine::HunkHeader(format!(
                "@@ -{old_start},{old_len} +{new_start},{new_len} @@"
            )));
        }

        for op in group {
            for change in diff.iter_changes(&op) {
                let text = change.value().trim_end_matches(['\r', '\n']).to_string();
                match change.tag() {
                    ChangeTag::Delete => {
                        removed += 1;
                        if lines.len() < 120 {
                            lines.push(DiffLine::Delete {
                                old_line: change.old_index().map(|i| i + 1).unwrap_or(0),
                                text,
                            });
                        }
                    }
                    ChangeTag::Insert => {
                        added += 1;
                        if lines.len() < 120 {
                            lines.push(DiffLine::Insert {
                                new_line: change.new_index().map(|i| i + 1).unwrap_or(0),
                                text,
                            });
                        }
                    }
                    ChangeTag::Equal => {
                        if lines.len() < 120 {
                            lines.push(DiffLine::Context {
                                old_line: change.old_index().map(|i| i + 1).unwrap_or(0),
                                text,
                            });
                        }
                    }
                }
            }
        }
    }

    DiffSummary {
        path: path.to_string(),
        is_create,
        added,
        removed,
        lines,
    }
}

pub fn prepare_edit_file(args: &Value) -> Result<PreparedEdit, String> {
    let raw = arg_str(args, &["path", "file_path", "file"])
        .ok_or_else(|| "missing required 'path'".to_string())?;
    let target = arg_str(args, &["target", "old_text", "old_str"]).unwrap_or("");
    let replacement = arg_str(args, &["replacement", "new_text", "new_str", "content"])
        .ok_or_else(|| "missing required 'replacement'".to_string())?;
    let path = safe_rel_path(raw)?;

    if target.is_empty() {
        let existed = path.exists();
        let previous_bytes = if existed { fs::read(&path).ok() } else { None };
        let existing = previous_bytes
            .as_deref()
            .map(|b| String::from_utf8_lossy(b).into_owned())
            .unwrap_or_default();
        let is_create = !existed;
        let diff = build_diff_summary(raw, &existing, replacement, is_create);
        return Ok(PreparedEdit {
            raw_path: raw.to_string(),
            path,
            is_create,
            previous_bytes,
            updated_content: replacement.to_string(),
            diff,
        });
    }

    let content = fs::read_to_string(&path).map_err(|e| format!("reading {raw}: {e}"))?;
    let updated = apply_exact_or_fuzzy_replace(&content, target, replacement, raw)?;
    let diff = build_diff_summary(raw, &content, &updated, false);

    Ok(PreparedEdit {
        raw_path: raw.to_string(),
        path,
        is_create: false,
        previous_bytes: Some(content.into_bytes()),
        updated_content: updated,
        diff,
    })
}

/// Replace `target` in `content` using exact match first; if not found, fall back to a
/// unique line-by-line trimmed-whitespace match while preserving uniform indentation shifts.
fn apply_exact_or_fuzzy_replace(
    content: &str,
    target: &str,
    replacement: &str,
    raw_path: &str,
) -> Result<String, String> {
    let count = content.matches(target).count();
    if count == 1 {
        return Ok(content.replacen(target, replacement, 1));
    }
    if count > 1 {
        return Err(format!(
            "target text matched {count} times in {raw_path}. Provide more surrounding context."
        ));
    }

    // Fallback: line-by-line trimmed-whitespace matching
    let target_lines: Vec<&str> = target.lines().collect();
    if target_lines.is_empty() {
        return Err(format!(
            "target text not found in {raw_path}. Re-read the file first."
        ));
    }

    // Record each line with its exact byte range in `content` (excluding trailing \r\n / \n)
    let mut file_lines: Vec<(usize, usize, &str)> = Vec::new();
    let mut offset = 0usize;
    for chunk in content.split_inclusive('\n') {
        let line_no_nl = chunk.trim_end_matches(['\r', '\n']);
        file_lines.push((offset, offset + line_no_nl.len(), line_no_nl));
        offset += chunk.len();
    }
    if offset < content.len() {
        let rest = &content[offset..];
        file_lines.push((offset, content.len(), rest.trim_end_matches('\r')));
    }

    if target_lines.len() > file_lines.len() {
        return Err(format!(
            "target text not found in {raw_path}. Re-read the file first."
        ));
    }

    let mut match_starts = Vec::new();
    let window = target_lines.len();
    for start in 0..=file_lines.len() - window {
        let all_match = (0..window).all(|i| {
            file_lines[start + i].2.trim() == target_lines[i].trim()
        });
        if all_match {
            match_starts.push(start);
        }
    }

    if match_starts.is_empty() {
        return Err(format!(
            "target text not found in {raw_path}. Re-read the file first."
        ));
    }
    if match_starts.len() > 1 {
        return Err(format!(
            "target text matched {} locations (ignoring whitespace) in {raw_path}. Provide more surrounding context.",
            match_starts.len()
        ));
    }

    let start = match_starts[0];
    let span_start = file_lines[start].0;
    let span_end = file_lines[start + window - 1].1;

    // Detect if the file lines have a uniform leading-space delta vs `target_lines`
    let mut indent_delta: Option<isize> = None;
    let mut uniform = true;
    for i in 0..window {
        let f_line = file_lines[start + i].2;
        let t_line = target_lines[i];
        if f_line.trim().is_empty() && t_line.trim().is_empty() {
            continue;
        }
        let f_ind = leading_spaces(f_line) as isize;
        let t_ind = leading_spaces(t_line) as isize;
        let delta = f_ind - t_ind;
        match indent_delta {
            None => indent_delta = Some(delta),
            Some(prev) if prev != delta => {
                uniform = false;
                break;
            }
            _ => {}
        }
    }

    let adjusted_repl = match (uniform, indent_delta) {
        (true, Some(delta)) if delta != 0 => shift_indentation(replacement, delta),
        _ => replacement.trim_end_matches(['\r', '\n']).to_string(),
    };

    let mut out = String::with_capacity(content.len() + adjusted_repl.len());
    out.push_str(&content[..span_start]);
    out.push_str(&adjusted_repl);
    out.push_str(&content[span_end..]);
    Ok(out)
}

fn leading_spaces(line: &str) -> usize {
    line.bytes().take_while(|&b| b == b' ').count()
}

fn shift_indentation(text: &str, delta: isize) -> String {
    let trimmed_end = text.trim_end_matches(['\r', '\n']);
    trimmed_end
        .lines()
        .map(|line| {
            if line.trim().is_empty() {
                String::new()
            } else if delta > 0 {
                format!("{}{line}", " ".repeat(delta as usize))
            } else {
                let remove = (-delta) as usize;
                let lead = leading_spaces(line).min(remove);
                line[lead..].to_string()
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

pub fn apply_prepared_edit(edit: &PreparedEdit) -> Result<String, String> {
    if let Some(parent) = edit.path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    fs::write(&edit.path, &edit.updated_content)
        .map_err(|e| format!("writing {}: {e}", edit.raw_path))?;
    if edit.is_create {
        Ok(format!(
            "Wrote {} ({} bytes, +{} lines).",
            edit.raw_path,
            edit.updated_content.len(),
            edit.diff.added
        ))
    } else {
        Ok(format!(
            "Successfully patched {} (+{} -{}).",
            edit.raw_path, edit.diff.added, edit.diff.removed
        ))
    }
}

pub async fn run_command_streaming(
    cmd: &str,
    line_tx: Option<mpsc::UnboundedSender<String>>,
    cancel: CancellationToken,
) -> Result<String, String> {
    let mut child = Command::new("sh")
        .arg("-c")
        .arg(cmd)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .map_err(|e| format!("spawning command: {e}"))?;

    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();

    let tx_out = line_tx.clone();
    let out_task = tokio::spawn(async move {
        let mut collected = String::new();
        if let Some(p) = stdout_pipe {
            let mut reader = BufReader::new(p).lines();
            while let Ok(Some(line)) = reader.next_line().await {
                if let Some(tx) = &tx_out {
                    let _ = tx.send(line.clone());
                }
                collected.push_str(&line);
                collected.push('\n');
            }
        }
        collected
    });

    let tx_err = line_tx;
    let err_task = tokio::spawn(async move {
        let mut collected = String::new();
        if let Some(p) = stderr_pipe {
            let mut reader = BufReader::new(p).lines();
            while let Ok(Some(line)) = reader.next_line().await {
                if let Some(tx) = &tx_err {
                    let _ = tx.send(line.clone());
                }
                collected.push_str(&line);
                collected.push('\n');
            }
        }
        collected
    });

    let timeout = Duration::from_secs(60);
    let status = tokio::select! {
        _ = cancel.cancelled() => {
            let _ = child.kill().await;
            return Err("Command cancelled by user.".to_string());
        }
        res = tokio::time::timeout(timeout, child.wait()) => {
            match res {
                Err(_) => {
                    let _ = child.kill().await;
                    return Err(format!("Command timed out after {}s.", timeout.as_secs()));
                }
                Ok(Err(e)) => return Err(format!("executing command: {e}")),
                Ok(Ok(st)) => st,
            }
        }
    };

    let stdout = out_task.await.unwrap_or_default();
    let stderr = err_task.await.unwrap_or_default();
    let code = status.code().unwrap_or(-1);

    let mut combined = format!("exit_code: {code}\n");
    if !stdout.is_empty() {
        combined.push_str("stdout:\n");
        combined.push_str(&stdout);
    }
    if !stderr.is_empty() {
        combined.push_str("stderr:\n");
        combined.push_str(&stderr);
    }
    if combined.len() > 4000 {
        let mut cut = 4000;
        while cut > 0 && !combined.is_char_boundary(cut) {
            cut -= 1;
        }
        combined.truncate(cut);
        combined.push_str("\n... (output truncated)");
    }
    Ok(combined)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_prefix_scopes_safely() {
        assert_eq!(command_prefix("cargo test --workspace"), "cargo test");
        assert_eq!(command_prefix("git status -s"), "git status");
        assert_eq!(command_prefix("ls -la"), "ls");
        assert_eq!(
            command_prefix("cargo check && rm -rf tmp"),
            "cargo check && rm -rf tmp"
        );
    }

    #[test]
    fn parse_tool_args_recovers_fences_and_trailing_comma() {
        let raw = "```json\n{\"path\": \"Cargo.toml\", \"start_line\": \"5\",}\n```";
        let v = parse_tool_args(raw).unwrap();
        assert_eq!(arg_str(&v, &["path"]), Some("Cargo.toml"));
        assert_eq!(arg_usize(&v, &["start_line"]), Some(5));
    }

    #[test]
    fn diff_summary_computes_unified_hunks() {
        let old = "a\nb\nc\nd\n";
        let new = "a\nB\nc\nd\ne\n";
        let d = build_diff_summary("test.txt", old, new, false);
        assert_eq!(d.added, 2);
        assert_eq!(d.removed, 1);
        assert!(d.lines.iter().any(|l| matches!(l, DiffLine::HunkHeader(_))));
    }

    #[test]
    fn fuzzy_edit_recovers_indentation_shift_and_rejects_ambiguous() {
        let src = "fn demo() {\n    let x = 1;\n    let y = 2;\n}\n";
        // Model forgot 2 spaces of indentation
        let target = "  let x = 1;\n  let y = 2;";
        let repl = "  let x = 10;\n  let y = 20;";
        let updated = apply_exact_or_fuzzy_replace(src, target, repl, "demo.rs").unwrap();
        assert_eq!(
            updated,
            "fn demo() {\n    let x = 10;\n    let y = 20;\n}\n"
        );

        // Ambiguous whitespace-normalized target (0 exact matches, 2 fuzzy matches) must fail safely
        let dup = "    let a = 1;\n    let b = 2;\n  let a = 1;\n  let b = 2;\n";
        let err = apply_exact_or_fuzzy_replace(
            dup,
            "let a = 1;\nlet b = 2;",
            "let a = 9;\nlet b = 8;",
            "dup.rs",
        )
        .unwrap_err();
        assert!(err.contains("matched 2 locations"));
    }
}
