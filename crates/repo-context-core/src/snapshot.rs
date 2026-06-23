use crate::fs_layout::ContextHome;
use crate::registry::RepositoryRecord;
use crate::repo::git_head;
use crate::{ContextError, Result};
use serde_json::json;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone)]
pub struct SnapshotRecord {
    pub snapshot_id: String,
    pub repo_id: String,
    pub source_commit_sha: Option<String>,
    pub snapshot_git_commit_sha: Option<String>,
    pub reason: String,
    pub index_path: PathBuf,
    pub manifest_path: PathBuf,
    pub created_at_epoch: u64,
}

pub fn ensure_snapshot_store(home: &ContextHome) -> Result<bool> {
    let snapshot_dir = home.snapshots_dir();
    if snapshot_dir.exists() {
        if !snapshot_dir.join(".git").exists() {
            run_git(&snapshot_dir, &["init"])?;
        }
        return Ok(false);
    }
    fs::create_dir_all(&snapshot_dir)?;
    run_git(&snapshot_dir, &["init"])?;
    Ok(true)
}

pub fn create_index_snapshot(
    home: &ContextHome,
    repo: &RepositoryRecord,
    reason: &str,
) -> Result<SnapshotRecord> {
    ensure_snapshot_store(home)?;
    let index_file = home.repo_index_file(&repo.repo_id);
    if !index_file.exists() {
        return Err(ContextError::NotFound(format!(
            "index db not found for repo {}",
            repo.repo_id
        )));
    }
    let created_at_epoch = now_epoch();
    let source_commit_sha = git_head(&repo.canonical_path).ok().flatten();
    let short_head = source_commit_sha
        .as_deref()
        .unwrap_or("dirty")
        .chars()
        .take(12)
        .collect::<String>();
    let snapshot_id = format!("{}-{}-{}", repo.repo_id, created_at_epoch, short_head);
    let snapshot_dir = home
        .snapshots_dir()
        .join("repos")
        .join(&repo.repo_id)
        .join(&snapshot_id);
    fs::create_dir_all(&snapshot_dir)?;
    let snapshot_index = snapshot_dir.join("index.db");
    let manifest_path = snapshot_dir.join("manifest.json");
    fs::copy(&index_file, &snapshot_index)?;
    let manifest = json!({
        "snapshot_id": snapshot_id,
        "repo_id": repo.repo_id,
        "canonical_path": repo.canonical_path,
        "source_commit_sha": source_commit_sha,
        "reason": reason,
        "created_at_epoch": created_at_epoch,
        "index_path": snapshot_index
    });
    fs::write(&manifest_path, serde_json::to_string_pretty(&manifest)?)?;
    run_git(&home.snapshots_dir(), &["add", "."])?;
    run_git(
        &home.snapshots_dir(),
        &[
            "-c",
            "user.name=repo-context",
            "-c",
            "user.email=repo-context@local",
            "commit",
            "--allow-empty",
            "-m",
            &format!("snapshot {} {}", repo.repo_id, snapshot_id),
        ],
    )?;
    let snapshot_git_commit_sha = run_git(&home.snapshots_dir(), &["rev-parse", "HEAD"])
        .ok()
        .map(|value| value.trim().to_string());
    Ok(SnapshotRecord {
        snapshot_id,
        repo_id: repo.repo_id.clone(),
        source_commit_sha,
        snapshot_git_commit_sha,
        reason: reason.to_string(),
        index_path: snapshot_index,
        manifest_path,
        created_at_epoch,
    })
}

pub fn list_index_snapshots(
    home: &ContextHome,
    repo_id: Option<&str>,
) -> Result<Vec<SnapshotRecord>> {
    ensure_snapshot_store(home)?;
    let root = home.snapshots_dir().join("repos");
    if !root.exists() {
        return Ok(Vec::new());
    }
    let mut records = Vec::new();
    for repo_entry in fs::read_dir(root)? {
        let repo_entry = repo_entry?;
        if !repo_entry.file_type()?.is_dir() {
            continue;
        }
        let current_repo_id = repo_entry.file_name().to_string_lossy().to_string();
        if repo_id.is_some_and(|expected| expected != current_repo_id) {
            continue;
        }
        for snapshot_entry in fs::read_dir(repo_entry.path())? {
            let snapshot_entry = snapshot_entry?;
            if !snapshot_entry.file_type()?.is_dir() {
                continue;
            }
            let manifest_path = snapshot_entry.path().join("manifest.json");
            let index_path = snapshot_entry.path().join("index.db");
            if !manifest_path.exists() || !index_path.exists() {
                continue;
            }
            let manifest: serde_json::Value =
                serde_json::from_str(&fs::read_to_string(&manifest_path)?)?;
            records.push(SnapshotRecord {
                snapshot_id: manifest
                    .get("snapshot_id")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or_default()
                    .to_string(),
                repo_id: current_repo_id.clone(),
                source_commit_sha: manifest
                    .get("source_commit_sha")
                    .and_then(serde_json::Value::as_str)
                    .map(str::to_string),
                snapshot_git_commit_sha: None,
                reason: manifest
                    .get("reason")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or_default()
                    .to_string(),
                index_path,
                manifest_path,
                created_at_epoch: manifest
                    .get("created_at_epoch")
                    .and_then(serde_json::Value::as_u64)
                    .unwrap_or_default(),
            });
        }
    }
    records.sort_by(|left, right| right.created_at_epoch.cmp(&left.created_at_epoch));
    Ok(records)
}

pub fn restore_index_snapshot(
    home: &ContextHome,
    repo_id: &str,
    snapshot_id: &str,
) -> Result<SnapshotRecord> {
    let snapshots = list_index_snapshots(home, Some(repo_id))?;
    let snapshot = snapshots
        .into_iter()
        .find(|snapshot| snapshot.snapshot_id == snapshot_id)
        .ok_or_else(|| ContextError::NotFound(format!("snapshot not found: {snapshot_id}")))?;
    let target = home.repo_index_file(repo_id);
    if let Some(parent) = target.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::copy(&snapshot.index_path, target)?;
    Ok(snapshot)
}

fn now_epoch() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or_default()
}

fn run_git(path: &std::path::Path, args: &[&str]) -> Result<String> {
    let output = Command::new("git").current_dir(path).args(args).output()?;
    if output.status.success() {
        Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
    } else {
        Err(ContextError::CommandFailed {
            command: format!("git -C {} {}", path.display(), args.join(" ")),
            status: output.status.code(),
            stderr: String::from_utf8_lossy(&output.stderr).to_string(),
        })
    }
}
