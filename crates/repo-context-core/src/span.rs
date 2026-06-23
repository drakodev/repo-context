use crate::registry::RepositoryRecord;
use crate::{ContextError, Result};
use std::fs;

#[derive(Debug, Clone)]
pub struct SourceSpan {
    pub repo_id: String,
    pub path: String,
    pub line_start: usize,
    pub line_end: usize,
    pub file_line_count: usize,
    pub truncated: bool,
    pub remaining_lines: usize,
    pub content: String,
}

pub fn get_source_span(
    repo: &RepositoryRecord,
    path: &str,
    line_start: usize,
    line_end: usize,
) -> Result<SourceSpan> {
    if path.contains("..") {
        return Err(ContextError::InvalidArgument(
            "path must not contain '..'".to_string(),
        ));
    }

    let absolute_path = repo.canonical_path.join(path);
    let canonical_file = absolute_path.canonicalize()?;
    if !canonical_file.starts_with(&repo.canonical_path) {
        return Err(ContextError::InvalidArgument(format!(
            "path escapes repository: {path}"
        )));
    }

    let content = fs::read_to_string(canonical_file)?;
    let lines = content.lines().collect::<Vec<_>>();
    let start = usize::max(line_start, 1);
    let end = if line_end == 0 {
        lines.len()
    } else {
        usize::min(line_end, lines.len())
    };

    if start > end && !lines.is_empty() {
        return Err(ContextError::InvalidArgument(format!(
            "invalid line range: {line_start}-{line_end}"
        )));
    }

    let selected = if lines.is_empty() {
        String::new()
    } else {
        lines[start - 1..end].join("\n")
    };
    let file_line_count = lines.len();
    let truncated = end < file_line_count;
    let remaining_lines = file_line_count.saturating_sub(end);

    Ok(SourceSpan {
        repo_id: repo.repo_id.clone(),
        path: path.to_string(),
        line_start: start,
        line_end: end,
        file_line_count,
        truncated,
        remaining_lines,
        content: selected,
    })
}
