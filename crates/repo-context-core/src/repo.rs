use crate::{ContextError, Result};
use std::path::Path;
use std::process::Command;

pub fn is_git_repo(path: &Path) -> bool {
    path.join(".git").exists() || git_rev_parse(path).unwrap_or(false)
}

pub fn git_head(path: &Path) -> Result<Option<String>> {
    let output = run_git(path, &["rev-parse", "HEAD"])?;
    Ok(Some(output.trim().to_string()).filter(|value| !value.is_empty()))
}

pub fn git_remote_origin(path: &Path) -> Result<Option<String>> {
    let output = run_git(path, &["remote", "get-url", "origin"])?;
    Ok(Some(output.trim().to_string()).filter(|value| !value.is_empty()))
}

pub fn git_ls_files(path: &Path) -> Result<Vec<String>> {
    let output = run_git(path, &["ls-files"])?;
    Ok(output
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(ToString::to_string)
        .collect())
}

pub fn git_blob_sha(path: &Path, relative_path: &str) -> Result<Option<String>> {
    let spec = format!("HEAD:{relative_path}");
    match run_git(path, &["rev-parse", &spec]) {
        Ok(output) => Ok(Some(output.trim().to_string()).filter(|value| !value.is_empty())),
        Err(ContextError::CommandFailed { .. }) => Ok(None),
        Err(err) => Err(err),
    }
}

pub fn git_status_porcelain(path: &Path) -> Result<String> {
    run_git(path, &["status", "--porcelain"])
}

pub fn git_untracked_files(path: &Path) -> Result<Vec<String>> {
    let output = run_git(path, &["ls-files", "--others", "--exclude-standard"])?;
    Ok(output
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(ToString::to_string)
        .collect())
}

pub fn git_diff_unified(path: &Path, base_ref: &str, context_lines: usize) -> Result<String> {
    let unified = format!("--unified={context_lines}");
    run_git(path, &["diff", &unified, base_ref, "--"])
}

fn git_rev_parse(path: &Path) -> Result<bool> {
    let output = Command::new("git")
        .arg("-C")
        .arg(path)
        .args(["rev-parse", "--is-inside-work-tree"])
        .output()?;
    Ok(output.status.success() && String::from_utf8_lossy(&output.stdout).trim() == "true")
}

fn run_git(path: &Path, args: &[&str]) -> Result<String> {
    let output = Command::new("git")
        .arg("-C")
        .arg(path)
        .args(args)
        .output()?;

    if !output.status.success() {
        return Err(ContextError::CommandFailed {
            command: format!("git -C {} {}", path.display(), args.join(" ")),
            status: output.status.code(),
            stderr: String::from_utf8_lossy(&output.stderr).trim().to_string(),
        });
    }

    Ok(String::from_utf8_lossy(&output.stdout).to_string())
}
