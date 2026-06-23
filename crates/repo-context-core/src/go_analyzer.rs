use crate::fs_layout::ContextHome;
use crate::registry::RepositoryRecord;
use crate::{ContextError, Result};
use std::fs;
use std::process::Command;

const GO_ANALYZER_SOURCE: &str = include_str!("go_analyzer_tool.go");

#[derive(Debug, Clone)]
pub struct GoAnalyzerOptions {
    pub symbol: Option<String>,
    pub limit: usize,
}

pub fn run_go_analyzer(
    home: &ContextHome,
    repo: &RepositoryRecord,
    options: &GoAnalyzerOptions,
) -> Result<String> {
    let tool_dir = home.cache_dir().join("go-analyzer");
    fs::create_dir_all(&tool_dir)?;
    let tool_path = tool_dir.join("main.go");
    fs::write(&tool_path, GO_ANALYZER_SOURCE)?;

    let mut command = Command::new("go");
    command
        .arg("run")
        .arg(&tool_path)
        .arg("--repo")
        .arg(&repo.canonical_path)
        .arg("--limit")
        .arg(options.limit.to_string());
    if let Some(symbol) = &options.symbol {
        command.arg("--symbol").arg(symbol);
    }

    let output = command.output().map_err(|err| {
        ContextError::InvalidArgument(format!("failed to launch embedded Go analyzer: {err}"))
    })?;
    if !output.status.success() {
        return Err(ContextError::InvalidArgument(format!(
            "embedded Go analyzer exited with {}: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        )));
    }

    String::from_utf8(output.stdout).map_err(|err| {
        ContextError::InvalidArgument(format!("Go analyzer emitted non-UTF8 JSON: {err}"))
    })
}
