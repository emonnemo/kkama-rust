use std::fs;
use std::path::PathBuf;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::process::Command;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GitStatus {
    pub branch: String,
    pub dirty: bool,
}

#[derive(Debug, Clone)]
pub struct EditCheckpoint {
    pub seq: usize,
    pub path: PathBuf,
    pub display_path: String,
    /// `None` means the file did not exist before this edit (undo deletes it).
    pub previous_bytes: Option<Vec<u8>>,
    pub added: usize,
    pub removed: usize,
    pub created_at: u64,
}

impl EditCheckpoint {
    pub fn new(
        path: PathBuf,
        display_path: String,
        previous_bytes: Option<Vec<u8>>,
        added: usize,
        removed: usize,
    ) -> Self {
        let created_at = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        Self {
            seq: 0,
            path,
            display_path,
            previous_bytes,
            added,
            removed,
            created_at,
        }
    }

    pub fn restore(&self) -> Result<String, String> {
        match &self.previous_bytes {
            Some(bytes) => {
                if let Some(parent) = self.path.parent() {
                    if !parent.as_os_str().is_empty() {
                        let _ = fs::create_dir_all(parent);
                    }
                }
                fs::write(&self.path, bytes)
                    .map_err(|e| format!("restoring {}: {e}", self.display_path))?;
                Ok(format!("Restored {}", self.display_path))
            }
            None => {
                if self.path.exists() {
                    fs::remove_file(&self.path)
                        .map_err(|e| format!("removing created file {}: {e}", self.display_path))?;
                    Ok(format!("Removed created file {}", self.display_path))
                } else {
                    Ok(format!("{} already absent", self.display_path))
                }
            }
        }
    }
}

/// Probe current git branch and dirty state without blocking the UI thread.
pub async fn probe_git_status() -> Option<GitStatus> {
    let branch_out = tokio::time::timeout(
        Duration::from_secs(2),
        Command::new("git")
            .args(["rev-parse", "--abbrev-ref", "HEAD"])
            .output(),
    )
    .await
    .ok()?
    .ok()?;

    if !branch_out.status.success() {
        return None;
    }

    let mut branch = String::from_utf8_lossy(&branch_out.stdout)
        .trim()
        .to_string();
    if branch == "HEAD" {
        // Detached HEAD — fall back to short SHA
        if let Ok(Ok(sha)) = tokio::time::timeout(
            Duration::from_secs(2),
            Command::new("git")
                .args(["rev-parse", "--short", "HEAD"])
                .output(),
        )
        .await
        {
            if sha.status.success() {
                let s = String::from_utf8_lossy(&sha.stdout).trim().to_string();
                if !s.is_empty() {
                    branch = format!("@{s}");
                }
            }
        }
    }
    if branch.is_empty() {
        return None;
    }

    let dirty = match tokio::time::timeout(
        Duration::from_secs(2),
        Command::new("git").args(["status", "--porcelain"]).output(),
    )
    .await
    {
        Ok(Ok(out)) if out.status.success() => !out.stdout.is_empty(),
        _ => false,
    };

    Some(GitStatus { branch, dirty })
}

/// Fetch unified `git diff` (against `HEAD`, falling back to unstaged `git diff` for unborn repos).
pub async fn run_git_diff(path_filter: Option<&str>) -> Result<String, String> {
    let mut args = vec!["diff", "--no-color", "HEAD"];
    if let Some(p) = path_filter {
        args.push("--");
        args.push(p);
    }

    let out = tokio::time::timeout(
        Duration::from_secs(5),
        Command::new("git").args(&args).output(),
    )
    .await
    .map_err(|_| "git diff timed out".to_string())?
    .map_err(|e| format!("failed to run git diff: {e}"))?;

    if out.status.success() {
        let txt = String::from_utf8_lossy(&out.stdout).into_owned();
        if !txt.trim().is_empty() {
            return Ok(txt);
        }
        // Check if there are only untracked files
        if let Ok(Ok(st)) = tokio::time::timeout(
            Duration::from_secs(2),
            Command::new("git").args(["status", "--short"]).output(),
        )
        .await
        {
            let short = String::from_utf8_lossy(&st.stdout).trim().to_string();
            if !short.is_empty() {
                return Ok(format!("(No tracked diff; git status --short:)\n{short}"));
            }
        }
        return Ok(String::new());
    }

    // Fallback when HEAD doesn't exist yet (brand new repo with no commits)
    let mut fb_args = vec!["diff", "--no-color"];
    if let Some(p) = path_filter {
        fb_args.push("--");
        fb_args.push(p);
    }
    let fb = tokio::time::timeout(
        Duration::from_secs(5),
        Command::new("git").args(&fb_args).output(),
    )
    .await
    .map_err(|_| "git diff timed out".to_string())?
    .map_err(|e| format!("failed to run git diff: {e}"))?;

    if fb.status.success() {
        Ok(String::from_utf8_lossy(&fb.stdout).into_owned())
    } else {
        let stderr = String::from_utf8_lossy(&fb.stderr).trim().to_string();
        Err(if stderr.is_empty() {
            "Not a git repository or git diff failed.".to_string()
        } else {
            stderr
        })
    }
}

/// Roll back checkpoints from the top of the stack down to (and including) `target_idx`.
pub fn rollback_checkpoints(
    stack: &mut Vec<EditCheckpoint>,
    target_idx: usize,
) -> Result<Vec<String>, String> {
    if target_idx >= stack.len() {
        return Err("Checkpoint index out of range.".to_string());
    }
    let mut notes = Vec::new();
    while stack.len() > target_idx {
        if let Some(cp) = stack.pop() {
            notes.push(cp.restore()?);
        }
    }
    Ok(notes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_rollback_restores_modified_and_deletes_created() {
        let dir = std::env::temp_dir().join(format!("kkama_git_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let existing = dir.join("a.txt");
        let created = dir.join("b.txt");
        fs::write(&existing, "v1\n").unwrap();

        let mut stack = Vec::new();

        // Edit 1: modify a.txt -> v2
        stack.push(EditCheckpoint::new(
            existing.clone(),
            "a.txt".into(),
            Some(b"v1\n".to_vec()),
            1,
            1,
        ));
        fs::write(&existing, "v2\n").unwrap();

        // Edit 2: create b.txt
        stack.push(EditCheckpoint::new(
            created.clone(),
            "b.txt".into(),
            None,
            1,
            0,
        ));
        fs::write(&created, "new\n").unwrap();

        // Edit 3: modify a.txt -> v3
        stack.push(EditCheckpoint::new(
            existing.clone(),
            "a.txt".into(),
            Some(b"v2\n".to_vec()),
            1,
            1,
        ));
        fs::write(&existing, "v3\n").unwrap();

        // Roll back to index 1 (undoes Edit 3 and Edit 2, keeping Edit 1)
        let notes = rollback_checkpoints(&mut stack, 1).unwrap();
        assert_eq!(notes.len(), 2);
        assert_eq!(fs::read_to_string(&existing).unwrap(), "v2\n");
        assert!(!created.exists());
        assert_eq!(stack.len(), 1);

        // Roll back remaining Edit 1
        rollback_checkpoints(&mut stack, 0).unwrap();
        assert_eq!(fs::read_to_string(&existing).unwrap(), "v1\n");
        assert!(stack.is_empty());

        let _ = fs::remove_dir_all(&dir);
    }
}
