use crate::error::ContextError;
use crate::registry::RepositoryRecord;
use crate::repo::git_ls_files;
use crate::Result;
use ast_grep_core::Pattern;
use ast_grep_language::{Language, LanguageExt, SupportLang};
use std::fs;

#[derive(Debug, Clone)]
pub struct AstSearchOptions {
    pub pattern: String,
    pub language: Option<String>,
    pub path_prefix: Option<String>,
    pub limit: usize,
    pub max_excerpt_chars: usize,
}

#[derive(Debug, Clone)]
pub struct AstSearchMatch {
    pub path: String,
    pub language: String,
    pub node_kind: String,
    pub line_start: usize,
    pub line_end: usize,
    pub byte_start: usize,
    pub byte_end: usize,
    pub excerpt: String,
}

#[derive(Debug, Clone)]
pub struct AstSearchResult {
    pub repo_id: String,
    pub pattern: String,
    pub backend: String,
    pub files_scanned: usize,
    pub unsupported_files: usize,
    pub matches: Vec<AstSearchMatch>,
}

pub fn grep_ast(repo: &RepositoryRecord, options: &AstSearchOptions) -> Result<AstSearchResult> {
    let requested_language = match &options.language {
        Some(language) => Some(parse_language(language)?),
        None => None,
    };
    let mut files_scanned = 0;
    let mut unsupported_files = 0;
    let mut matches = Vec::new();

    for path in git_ls_files(&repo.canonical_path)? {
        if options
            .path_prefix
            .as_deref()
            .is_some_and(|prefix| !path.starts_with(prefix))
        {
            continue;
        }

        let language = match requested_language {
            Some(language) => {
                if !requested_language_matches_path(language, &path) {
                    unsupported_files += 1;
                    continue;
                }
                language
            }
            None => match SupportLang::from_path(&path) {
                Some(language) => language,
                None => {
                    unsupported_files += 1;
                    continue;
                }
            },
        };

        let absolute_path = repo.canonical_path.join(&path);
        let Ok(source) = fs::read_to_string(&absolute_path) else {
            unsupported_files += 1;
            continue;
        };
        if source.bytes().take(8192).any(|byte| byte == 0) {
            unsupported_files += 1;
            continue;
        }

        files_scanned += 1;
        let pattern = Pattern::try_new(&options.pattern, language).map_err(|err| {
            ContextError::InvalidArgument(format!("invalid ast-grep pattern: {err}"))
        })?;
        let root = language.ast_grep(&source);
        for node_match in root.root().find_all(pattern) {
            let node = node_match.get_node();
            let range = node.range();
            let excerpt = truncate_excerpt(node.text().as_ref(), options.max_excerpt_chars);
            matches.push(AstSearchMatch {
                path: path.clone(),
                language: language.to_string(),
                node_kind: node.kind().to_string(),
                line_start: node.start_pos().line() + 1,
                line_end: node.end_pos().line() + 1,
                byte_start: range.start,
                byte_end: range.end,
                excerpt,
            });
            if matches.len() >= options.limit {
                return Ok(AstSearchResult {
                    repo_id: repo.repo_id.clone(),
                    pattern: options.pattern.clone(),
                    backend: "ast-grep-core".to_string(),
                    files_scanned,
                    unsupported_files,
                    matches,
                });
            }
        }
    }

    Ok(AstSearchResult {
        repo_id: repo.repo_id.clone(),
        pattern: options.pattern.clone(),
        backend: "ast-grep-core".to_string(),
        files_scanned,
        unsupported_files,
        matches,
    })
}

fn parse_language(language: &str) -> Result<SupportLang> {
    language
        .parse::<SupportLang>()
        .map_err(|err| ContextError::InvalidArgument(err.to_string()))
}

fn requested_language_matches_path(language: SupportLang, path: &str) -> bool {
    let Some(extension) = std::path::Path::new(path)
        .extension()
        .and_then(|value| value.to_str())
    else {
        return false;
    };
    match language.to_string().to_ascii_lowercase().as_str() {
        "go" => extension == "go",
        "rust" => extension == "rs",
        "python" => extension == "py",
        "java" => extension == "java",
        "javascript" => matches!(extension, "js" | "jsx" | "mjs" | "cjs"),
        "typescript" => matches!(extension, "ts" | "tsx"),
        "c" => matches!(extension, "c" | "h"),
        "cpp" | "c++" => matches!(extension, "cc" | "cpp" | "cxx" | "hpp" | "hh" | "hxx"),
        _ => SupportLang::from_path(path).is_some_and(|detected| detected == language),
    }
}

fn truncate_excerpt(text: &str, max_chars: usize) -> String {
    let mut excerpt = text.trim().chars().take(max_chars).collect::<String>();
    if text.trim().chars().count() > max_chars {
        excerpt.push_str("...");
    }
    excerpt
}
