use serde_json::{Value, json};
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone)]
pub struct SessionSummary {
    pub id: String,
    pub path: PathBuf,
    pub model: String,
    pub max_ctx: Option<usize>,
    pub title: String,
    pub updated_at: u64,
    pub message_count: usize,
}

#[derive(Debug, Clone)]
pub struct LoadedSession {
    pub summary: SessionSummary,
    pub messages: Vec<Value>,
}

#[derive(Debug, Clone)]
pub struct SessionStore {
    pub id: String,
    pub path: PathBuf,
    pub cwd: String,
    pub model: String,
    pub max_ctx: Option<usize>,
    initialized: bool,
    persisted_len: usize,
}

impl SessionStore {
    pub fn new_for_cwd(model: &str, max_ctx: Option<usize>) -> Result<Self, String> {
        let cwd_path = std::env::current_dir().map_err(|e| format!("current_dir: {e}"))?;
        let dir = sessions_dir_for(&cwd_path)?;
        let now = unix_now();
        let pid_hash = fnv1a64(&format!("{now}-{}", std::process::id())) & 0xffff;
        let id = format!("{now}-{pid_hash:04x}");
        let path = dir.join(format!("{id}.jsonl"));
        Ok(Self {
            id,
            path,
            cwd: cwd_path.to_string_lossy().to_string(),
            model: model.to_string(),
            max_ctx,
            initialized: false,
            persisted_len: 1, // system message at index 0 is regenerated on load
        })
    }

    pub fn from_loaded(loaded: &LoadedSession) -> Self {
        let cwd = std::env::current_dir()
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_else(|_| ".".to_string());
        Self {
            id: loaded.summary.id.clone(),
            path: loaded.summary.path.clone(),
            cwd,
            model: loaded.summary.model.clone(),
            max_ctx: loaded.summary.max_ctx,
            initialized: true,
            persisted_len: loaded.messages.len().max(1),
        }
    }

    pub fn is_saved(&self) -> bool {
        self.initialized
    }

    fn ensure_initialized(&mut self) -> Result<(), String> {
        if self.initialized {
            return Ok(());
        }
        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("create sessions dir: {e}"))?;
        }
        let mut meta = json!({
            "type": "meta",
            "id": self.id,
            "created_at": unix_now(),
            "cwd": self.cwd,
            "model": self.model,
        });
        if let Some(ctx) = self.max_ctx {
            meta["max_ctx"] = json!(ctx);
        }
        append_jsonl_line(&self.path, &meta)?;
        self.initialized = true;
        Ok(())
    }

    /// Persist any newly appended messages since the last sync.
    pub fn sync_new_messages(&mut self, messages: &[Value]) -> Result<(), String> {
        if messages.len() <= 1 {
            return Ok(());
        }
        if messages.len() < self.persisted_len {
            return self.record_replace("reset", messages);
        }
        if messages.len() == self.persisted_len {
            return Ok(());
        }
        self.ensure_initialized()?;
        let ts = unix_now();
        for msg in &messages[self.persisted_len..] {
            let rec = json!({
                "type": "msg",
                "ts": ts,
                "message": msg,
            });
            append_jsonl_line(&self.path, &rec)?;
        }
        self.persisted_len = messages.len();
        Ok(())
    }

    /// Record a full message replacement (used on `/compact` or `/clear`).
    pub fn record_replace(&mut self, reason: &str, messages: &[Value]) -> Result<(), String> {
        if !self.initialized && messages.len() <= 1 {
            self.persisted_len = messages.len().max(1);
            return Ok(());
        }
        self.ensure_initialized()?;
        let body: Vec<Value> = if messages.len() > 1 {
            messages[1..].to_vec()
        } else {
            Vec::new()
        };
        let rec = json!({
            "type": "replace",
            "ts": unix_now(),
            "reason": reason,
            "messages": body,
        });
        append_jsonl_line(&self.path, &rec)?;
        self.persisted_len = messages.len().max(1);
        Ok(())
    }
}

pub fn list_sessions_for_cwd(limit: usize) -> Vec<SessionSummary> {
    let Ok(cwd) = std::env::current_dir() else {
        return Vec::new();
    };
    let Ok(dir) = sessions_dir_for(&cwd) else {
        return Vec::new();
    };
    list_sessions_in_dir(&dir, limit)
}

pub fn list_sessions_in_dir(dir: &Path, limit: usize) -> Vec<SessionSummary> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if p.extension().and_then(|e| e.to_str()) != Some("jsonl") {
            continue;
        }
        if let Ok(loaded) = load_session_from_path(&p, "") {
            // Skip completely empty sessions
            if loaded.summary.message_count > 0 {
                out.push(loaded.summary);
            }
        }
    }
    out.sort_by(|a, b| b.updated_at.cmp(&a.updated_at));
    out.truncate(limit);
    out
}

pub fn load_latest_session(system_prompt: &str) -> Result<Option<LoadedSession>, String> {
    let sessions = list_sessions_for_cwd(1);
    let Some(first) = sessions.into_iter().next() else {
        return Ok(None);
    };
    load_session_from_path(&first.path, system_prompt).map(Some)
}

pub fn load_session_by_id_prefix(
    prefix: &str,
    system_prompt: &str,
) -> Result<LoadedSession, String> {
    let sessions = list_sessions_for_cwd(100);
    let matches: Vec<&SessionSummary> = sessions
        .iter()
        .filter(|s| s.id.starts_with(prefix) || s.id.contains(prefix))
        .collect();
    match matches.len() {
        0 => Err(format!("No session matching '{prefix}' in this workspace.")),
        1 => load_session_from_path(&matches[0].path, system_prompt),
        _ => {
            // Exact match wins if present
            if let Some(exact) = matches.iter().find(|s| s.id == prefix) {
                return load_session_from_path(&exact.path, system_prompt);
            }
            let ids = matches
                .iter()
                .take(5)
                .map(|s| s.id.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            Err(format!("Ambiguous session '{prefix}'. Matches: {ids}"))
        }
    }
}

pub fn load_session_from_path(
    path: &Path,
    system_prompt: &str,
) -> Result<LoadedSession, String> {
    let file = fs::File::open(path).map_err(|e| format!("open session {}: {e}", path.display()))?;
    let reader = BufReader::new(file);

    let mut id = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("session")
        .to_string();
    let mut model = String::new();
    let mut max_ctx: Option<usize> = None;
    let mut updated_at = 0u64;
    let mut title = String::new();
    let mut body_messages: Vec<Value> = Vec::new();

    for line in reader.lines().map_while(Result::ok) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(v) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };
        let kind = v.get("type").and_then(|x| x.as_str()).unwrap_or("");
        match kind {
            "meta" => {
                if let Some(i) = v.get("id").and_then(|x| x.as_str()) {
                    id = i.to_string();
                }
                if let Some(m) = v.get("model").and_then(|x| x.as_str()) {
                    model = m.to_string();
                }
                if let Some(c) = v.get("max_ctx").and_then(|x| x.as_u64()) {
                    if c > 0 {
                        max_ctx = Some(c as usize);
                    }
                }
                if let Some(ts) = v.get("created_at").and_then(|x| x.as_u64()) {
                    updated_at = updated_at.max(ts);
                }
            }
            "msg" => {
                if let Some(ts) = v.get("ts").and_then(|x| x.as_u64()) {
                    updated_at = updated_at.max(ts);
                }
                if let Some(msg) = v.get("message") {
                    if title.is_empty()
                        && msg.get("role").and_then(|r| r.as_str()) == Some("user")
                    {
                        if let Some(c) = msg.get("content").and_then(|x| x.as_str()) {
                            title = extract_title(c);
                        }
                    }
                    body_messages.push(msg.clone());
                }
            }
            "replace" => {
                if let Some(ts) = v.get("ts").and_then(|x| x.as_u64()) {
                    updated_at = updated_at.max(ts);
                }
                body_messages.clear();
                if let Some(arr) = v.get("messages").and_then(|x| x.as_array()) {
                    body_messages.extend(arr.iter().cloned());
                }
            }
            _ => {}
        }
    }

    if title.is_empty() {
        for m in &body_messages {
            if m.get("role").and_then(|r| r.as_str()) == Some("user") {
                if let Some(c) = m.get("content").and_then(|x| x.as_str()) {
                    title = extract_title(c);
                    break;
                }
            }
        }
    }
    if title.is_empty() {
        title = "(untitled session)".to_string();
    }

    let message_count = body_messages.len();
    let mut messages = Vec::with_capacity(body_messages.len() + 1);
    messages.push(json!({ "role": "system", "content": system_prompt }));
    messages.extend(body_messages);

    Ok(LoadedSession {
        summary: SessionSummary {
            id,
            path: path.to_path_buf(),
            model,
            max_ctx,
            title,
            updated_at,
            message_count,
        },
        messages,
    })
}

pub fn format_relative_age(unix_secs: u64) -> String {
    let now = unix_now();
    let diff = now.saturating_sub(unix_secs);
    if diff < 60 {
        "just now".to_string()
    } else if diff < 3600 {
        format!("{}m ago", diff / 60)
    } else if diff < 86400 {
        format!("{}h ago", diff / 3600)
    } else {
        format!("{}d ago", diff / 86400)
    }
}

fn extract_title(content: &str) -> String {
    let first_line = content
        .lines()
        .find(|l| !l.trim().is_empty())
        .unwrap_or("")
        .trim();
    if first_line.len() > 54 {
        let cut = first_line.floor_char_boundary(51);
        format!("{}...", &first_line[..cut])
    } else {
        first_line.to_string()
    }
}

fn sessions_dir_for(cwd: &Path) -> Result<PathBuf, String> {
    let base = if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
        if !xdg.trim().is_empty() {
            PathBuf::from(xdg)
        } else {
            default_local_share()?
        }
    } else {
        default_local_share()?
    };
    let canonical = fs::canonicalize(cwd).unwrap_or_else(|_| cwd.to_path_buf());
    let slug = workspace_slug(&canonical);
    Ok(base.join("kkama-agent").join("sessions").join(slug))
}

fn default_local_share() -> Result<PathBuf, String> {
    let home = std::env::var("HOME").map_err(|_| "HOME environment variable not set".to_string())?;
    Ok(PathBuf::from(home).join(".local").join("share"))
}

fn workspace_slug(path: &Path) -> String {
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("workspace");
    let clean: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '-'
            }
        })
        .collect();
    let hash = fnv1a64(&path.to_string_lossy()) & 0xffff_ffff;
    format!("{clean}-{hash:08x}")
}

fn fnv1a64(s: &str) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.as_bytes() {
        hash ^= *b as u64;
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn append_jsonl_line(path: &Path, value: &Value) -> Result<(), String> {
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| format!("open {}: {e}", path.display()))?;
    let line = serde_json::to_string(value).map_err(|e| e.to_string())?;
    writeln!(file, "{line}").map_err(|e| format!("write {}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn session_roundtrip_and_compact_replace() {
        let dir = std::env::temp_dir().join(format!("kkama_sess_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("test-0001.jsonl");

        let mut store = SessionStore {
            id: "test-0001".into(),
            path: path.clone(),
            cwd: "/tmp/demo".into(),
            model: "Ternary-Bonsai-8B".into(),
            max_ctx: Some(131072),
            initialized: false,
            persisted_len: 1,
        };

        let msgs = vec![
            json!({"role": "system", "content": "sys"}),
            json!({"role": "user", "content": "hello world"}),
            json!({"role": "assistant", "content": "hi there"}),
        ];
        store.sync_new_messages(&msgs).unwrap();

        let loaded = load_session_from_path(&path, "new_sys").unwrap();
        assert_eq!(loaded.messages.len(), 3);
        assert_eq!(loaded.summary.title, "hello world");
        assert_eq!(loaded.summary.max_ctx, Some(131072));
        assert_eq!(loaded.messages[0]["content"], "new_sys");

        // Now simulate compaction replacement
        let compacted = vec![
            json!({"role": "system", "content": "new_sys"}),
            json!({"role": "user", "content": "[Compacted conversation summary]\nSummary here"}),
        ];
        store.record_replace("compact", &compacted).unwrap();

        let reloaded = load_session_from_path(&path, "new_sys").unwrap();
        assert_eq!(reloaded.messages.len(), 2);
        assert_eq!(reloaded.summary.title, "hello world");

        let listed = list_sessions_in_dir(&dir, 10);
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].id, "test-0001");

        let _ = fs::remove_dir_all(&dir);
    }
}
