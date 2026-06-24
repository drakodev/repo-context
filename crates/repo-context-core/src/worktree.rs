use crate::registry::{list_repositories, RepositoryRecord};
use crate::{ContextError, Result};
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, Clone)]
pub struct WorktreeInfo {
    pub path: PathBuf,
    pub head: Option<String>,
    pub branch: Option<String>,
    pub detached: bool,
    pub prunable: bool,
    pub registered_repo_id: Option<String>,
}

#[derive(Debug, Clone)]
pub struct WorktreeStatus {
    pub repo_id: String,
    pub repo_family_id: String,
    pub git_common_dir: Option<PathBuf>,
    pub git_dir: Option<PathBuf>,
    pub current_branch: Option<String>,
    pub current_head: Option<String>,
    pub registered_siblings: usize,
    pub discovered_unregistered: usize,
    pub worktrees: Vec<WorktreeInfo>,
}

pub fn worktree_status(
    home: &crate::fs_layout::ContextHome,
    repo: &RepositoryRecord,
) -> Result<WorktreeStatus> {
    let registered = list_repositories(home)?;
    let git_common_dir = git_path(&repo.canonical_path, &["rev-parse", "--git-common-dir"]).ok();
    let git_dir = git_path(&repo.canonical_path, &["rev-parse", "--git-dir"]).ok();
    let current_branch = git_output(&repo.canonical_path, &["branch", "--show-current"])
        .ok()
        .and_then(non_empty);
    let current_head = git_output(&repo.canonical_path, &["rev-parse", "HEAD"])
        .ok()
        .and_then(non_empty);
    let mut worktrees = git_worktree_list(&repo.canonical_path)?;
    for worktree in &mut worktrees {
        worktree.registered_repo_id = registered
            .iter()
            .find(|candidate| candidate.canonical_path == worktree.path)
            .map(|candidate| candidate.repo_id.clone());
    }
    let registered_siblings = worktrees
        .iter()
        .filter(|worktree| worktree.registered_repo_id.is_some())
        .count();
    let discovered_unregistered = worktrees.len().saturating_sub(registered_siblings);
    let family_seed = git_common_dir
        .as_ref()
        .map(|path| path.to_string_lossy().to_string())
        .or_else(|| repo.git_remote.clone())
        .unwrap_or_else(|| repo.canonical_path.to_string_lossy().to_string());
    Ok(WorktreeStatus {
        repo_id: repo.repo_id.clone(),
        repo_family_id: format!("family-{}", stable_hash(&family_seed)),
        git_common_dir,
        git_dir,
        current_branch,
        current_head,
        registered_siblings,
        discovered_unregistered,
        worktrees,
    })
}

pub fn git_worktree_list(repo_path: &Path) -> Result<Vec<WorktreeInfo>> {
    let output = git_output(repo_path, &["worktree", "list", "--porcelain"])?;
    let mut worktrees = Vec::new();
    let mut current: Option<WorktreeInfo> = None;
    for line in output.lines() {
        if line.trim().is_empty() {
            if let Some(worktree) = current.take() {
                worktrees.push(worktree);
            }
            continue;
        }
        if let Some(path) = line.strip_prefix("worktree ") {
            if let Some(worktree) = current.take() {
                worktrees.push(worktree);
            }
            current = Some(WorktreeInfo {
                path: PathBuf::from(path),
                head: None,
                branch: None,
                detached: false,
                prunable: false,
                registered_repo_id: None,
            });
        } else if let Some(head) = line.strip_prefix("HEAD ") {
            if let Some(worktree) = &mut current {
                worktree.head = non_empty(head.to_string());
            }
        } else if let Some(branch) = line.strip_prefix("branch ") {
            if let Some(worktree) = &mut current {
                worktree.branch = non_empty(branch.trim_start_matches("refs/heads/").to_string());
            }
        } else if line == "detached" {
            if let Some(worktree) = &mut current {
                worktree.detached = true;
            }
        } else if line == "prunable" {
            if let Some(worktree) = &mut current {
                worktree.prunable = true;
            }
        }
    }
    if let Some(worktree) = current.take() {
        worktrees.push(worktree);
    }
    Ok(worktrees)
}

fn git_path(repo_path: &Path, args: &[&str]) -> Result<PathBuf> {
    let output = git_output(repo_path, args)?;
    let value = output.trim();
    if value.is_empty() {
        return Err(ContextError::InvalidArgument(
            "git path was empty".to_string(),
        ));
    }
    let path = PathBuf::from(value);
    if path.is_absolute() {
        Ok(path)
    } else {
        Ok(repo_path.join(path))
    }
}

fn git_output(repo_path: &Path, args: &[&str]) -> Result<String> {
    let output = Command::new("git")
        .arg("-C")
        .arg(repo_path)
        .args(args)
        .output()?;
    if !output.status.success() {
        return Err(ContextError::CommandFailed {
            command: format!("git -C {} {}", repo_path.display(), args.join(" ")),
            status: output.status.code(),
            stderr: String::from_utf8_lossy(&output.stderr).trim().to_string(),
        });
    }
    Ok(String::from_utf8_lossy(&output.stdout).to_string())
}

fn non_empty(value: String) -> Option<String> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn stable_hash(input: &str) -> String {
    let mut hash = 0xcbf29ce484222325u64;
    for byte in input.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    format!("{hash:016x}")
}

#[cfg(test)]
mod tests {
    use super::git_worktree_list;
    use std::path::PathBuf;

    #[test]
    fn parser_handles_empty_repo_path_error() {
        assert!(git_worktree_list(&PathBuf::from("/definitely/not/a/repo")).is_err());
    }
}
