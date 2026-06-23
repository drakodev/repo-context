use crate::fs_layout::ContextHome;
use crate::index::migrate_index;
use crate::registry::RepositoryRecord;
use crate::repo::{git_head, git_status_porcelain};
use crate::Result;
use rusqlite::{params, Connection};
use std::collections::BTreeMap;

#[derive(Debug, Clone)]
pub struct RepoMap {
    pub repo_id: String,
    pub indexed_head: Option<String>,
    pub current_head: Option<String>,
    pub stale: bool,
    pub dirty: bool,
    pub files: Vec<FileMapEntry>,
    pub symbols: Vec<SymbolEntry>,
    pub role_counts: BTreeMap<String, usize>,
    pub symbol_counts: BTreeMap<String, usize>,
}

#[derive(Debug, Clone)]
pub struct RepoMapOptions {
    pub symbol_limit: usize,
    pub roles: Vec<String>,
    pub focus: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct FileMapEntry {
    pub path: String,
    pub language: Option<String>,
    pub line_count: usize,
    pub size_bytes: u64,
    pub role: String,
    pub symbol_count: usize,
}

#[derive(Debug, Clone)]
pub struct SymbolEntry {
    pub path: String,
    pub language: Option<String>,
    pub symbol_kind: String,
    pub name: String,
    pub signature: Option<String>,
    pub line_start: usize,
    pub line_end: usize,
}

#[derive(Debug, Clone)]
pub struct IndexStatus {
    pub repo_id: String,
    pub indexed_head: Option<String>,
    pub current_head: Option<String>,
    pub stale: bool,
    pub dirty: bool,
    pub dirty_files: usize,
    pub dirty_paths: Vec<String>,
    pub last_full_index_at: Option<u64>,
    pub files_indexed: usize,
    pub chunks_indexed: usize,
    pub symbols_indexed: usize,
    pub edges_indexed: usize,
}

pub fn repo_map(
    home: &ContextHome,
    repo: &RepositoryRecord,
    options: &RepoMapOptions,
) -> Result<RepoMap> {
    let connection = Connection::open(home.repo_index_file(&repo.repo_id))?;
    migrate_index(&connection)?;

    let status = index_status_from_connection(&connection, repo)?;
    let mut files = Vec::new();
    let mut file_statement = connection.prepare(
        "
        SELECT
            f.path,
            f.language,
            f.line_count,
            f.size_bytes,
            COUNT(s.symbol_id) AS symbol_count
        FROM files f
        LEFT JOIN symbols s ON s.file_id = f.file_id
        GROUP BY f.file_id
        ORDER BY f.path
        ",
    )?;
    let file_rows = file_statement.query_map([], |row| {
        let path: String = row.get(0)?;
        Ok(FileMapEntry {
            role: role_for_path(&path).to_string(),
            path,
            language: row.get(1)?,
            line_count: row.get(2)?,
            size_bytes: row.get(3)?,
            symbol_count: row.get(4)?,
        })
    })?;
    for row in file_rows {
        let file = row?;
        if !options.roles.is_empty() && !options.roles.iter().any(|role| role == &file.role) {
            continue;
        }
        if !options.focus.is_empty() && !matches_focus(&file.path, &options.focus) {
            continue;
        }
        files.push(file);
    }

    let mut symbols = Vec::new();
    let mut symbol_statement = connection.prepare(
        "
        SELECT path, language, symbol_kind, name, signature, line_start, line_end
        FROM symbols
        ORDER BY path, line_start
        ",
    )?;
    let symbol_rows = symbol_statement.query_map([], |row| {
        Ok(SymbolEntry {
            path: row.get(0)?,
            language: row.get(1)?,
            symbol_kind: row.get(2)?,
            name: row.get(3)?,
            signature: row.get(4)?,
            line_start: row.get(5)?,
            line_end: row.get(6)?,
        })
    })?;
    for row in symbol_rows {
        let symbol = row?;
        if !options.roles.is_empty() {
            let role = role_for_path(&symbol.path);
            if !options.roles.iter().any(|item| item == role) {
                continue;
            }
        }
        if !options.focus.is_empty()
            && !matches_focus(&symbol.path, &options.focus)
            && !matches_focus(&symbol.name, &options.focus)
        {
            continue;
        }
        symbols.push(symbol);
        if symbols.len() >= options.symbol_limit {
            break;
        }
    }

    let mut role_counts = BTreeMap::new();
    for file in &files {
        *role_counts.entry(file.role.clone()).or_insert(0) += 1;
    }

    let mut symbol_counts = BTreeMap::new();
    for symbol in &symbols {
        *symbol_counts.entry(symbol.symbol_kind.clone()).or_insert(0) += 1;
    }

    Ok(RepoMap {
        repo_id: repo.repo_id.clone(),
        indexed_head: status.indexed_head,
        current_head: status.current_head,
        stale: status.stale,
        dirty: status.dirty,
        files,
        symbols,
        role_counts,
        symbol_counts,
    })
}

pub fn index_status(home: &ContextHome, repo: &RepositoryRecord) -> Result<IndexStatus> {
    let connection = Connection::open(home.repo_index_file(&repo.repo_id))?;
    migrate_index(&connection)?;
    index_status_from_connection(&connection, repo)
}

pub fn find_symbols(
    home: &ContextHome,
    repo: &RepositoryRecord,
    query: &str,
    limit: usize,
) -> Result<Vec<SymbolEntry>> {
    let connection = Connection::open(home.repo_index_file(&repo.repo_id))?;
    migrate_index(&connection)?;
    let normalized_query = normalize_for_match(query);
    let mut ranked = Vec::<(u8, SymbolEntry)>::new();
    let mut statement = connection.prepare(
        "
        SELECT path, language, symbol_kind, name, signature, line_start, line_end
        FROM symbols
        ORDER BY path, line_start
        ",
    )?;
    let rows = statement.query_map([], |row| {
        Ok(SymbolEntry {
            path: row.get(0)?,
            language: row.get(1)?,
            symbol_kind: row.get(2)?,
            name: row.get(3)?,
            signature: row.get(4)?,
            line_start: row.get(5)?,
            line_end: row.get(6)?,
        })
    })?;
    for row in rows {
        let symbol = row?;
        let searchable = format!(
            "{} {} {}",
            symbol.path,
            symbol.name,
            symbol.signature.as_deref().unwrap_or("")
        );
        let normalized_name = normalize_for_match(&symbol.name);
        let rank = if normalized_name == normalized_query {
            Some(0)
        } else if normalized_name.contains(&normalized_query) {
            Some(1)
        } else if normalize_for_match(symbol.signature.as_deref().unwrap_or(""))
            .contains(&normalized_query)
        {
            Some(2)
        } else if normalize_for_match(&symbol.path).contains(&normalized_query) {
            Some(3)
        } else if normalize_for_match(&searchable).contains(&normalized_query) {
            Some(4)
        } else {
            None
        };
        if let Some(rank) = rank {
            ranked.push((rank, symbol));
        }
    }
    ranked.sort_by(|left, right| {
        left.0
            .cmp(&right.0)
            .then_with(|| left.1.path.cmp(&right.1.path))
            .then_with(|| left.1.line_start.cmp(&right.1.line_start))
    });
    Ok(ranked
        .into_iter()
        .map(|(_, symbol)| symbol)
        .take(limit)
        .collect())
}

pub fn symbols_for_file(
    home: &ContextHome,
    repo: &RepositoryRecord,
    path: &str,
    limit: usize,
) -> Result<Vec<SymbolEntry>> {
    let connection = Connection::open(home.repo_index_file(&repo.repo_id))?;
    migrate_index(&connection)?;
    let mut statement = connection.prepare(
        "
        SELECT path, language, symbol_kind, name, signature, line_start, line_end
        FROM symbols
        WHERE path = ?1
        ORDER BY line_start
        LIMIT ?2
        ",
    )?;
    let rows = statement.query_map(params![path, limit], |row| {
        Ok(SymbolEntry {
            path: row.get(0)?,
            language: row.get(1)?,
            symbol_kind: row.get(2)?,
            name: row.get(3)?,
            signature: row.get(4)?,
            line_start: row.get(5)?,
            line_end: row.get(6)?,
        })
    })?;
    let mut symbols = Vec::new();
    for row in rows {
        symbols.push(row?);
    }
    Ok(symbols)
}

fn index_status_from_connection(
    connection: &Connection,
    repo: &RepositoryRecord,
) -> Result<IndexStatus> {
    let indexed_head =
        index_state_value(connection, "last_source_commit_sha")?.filter(|value| !value.is_empty());
    let current_head = git_head(&repo.canonical_path).ok().flatten();
    let dirty_output = git_status_porcelain(&repo.canonical_path).unwrap_or_default();
    let dirty_paths = dirty_output
        .lines()
        .filter_map(parse_dirty_path)
        .collect::<Vec<_>>();
    let dirty_files = dirty_paths.len();

    Ok(IndexStatus {
        repo_id: repo.repo_id.clone(),
        stale: indexed_head != current_head,
        dirty: dirty_files > 0,
        dirty_files,
        dirty_paths,
        indexed_head,
        current_head,
        last_full_index_at: index_state_value(connection, "last_full_index_at")?
            .and_then(|value| value.parse::<u64>().ok()),
        files_indexed: count_rows(connection, "files")?,
        chunks_indexed: count_rows(connection, "chunks")?,
        symbols_indexed: count_rows(connection, "symbols")?,
        edges_indexed: count_rows(connection, "file_edges")?,
    })
}

fn parse_dirty_path(line: &str) -> Option<String> {
    if line.trim().is_empty() {
        return None;
    }
    let path = line.get(3..).unwrap_or(line).trim();
    if let Some((_, new_path)) = path.split_once(" -> ") {
        return Some(new_path.trim().to_string());
    }
    Some(path.to_string())
}

fn index_state_value(connection: &Connection, key: &str) -> Result<Option<String>> {
    let mut statement = connection.prepare("SELECT value FROM index_state WHERE key = ?1")?;
    let mut rows = statement.query(params![key])?;
    if let Some(row) = rows.next()? {
        Ok(Some(row.get(0)?))
    } else {
        Ok(None)
    }
}

fn count_rows(connection: &Connection, table: &str) -> Result<usize> {
    let sql = format!("SELECT COUNT(*) FROM {table}");
    Ok(connection.query_row(&sql, [], |row| row.get(0))?)
}

pub fn role_for_path(path: &str) -> &'static str {
    let file_name = path.rsplit('/').next().unwrap_or(path);
    if path.contains("apps/portal/src/routes/") || path.contains("/pages/") {
        "page"
    } else if path.contains("apps/gateway/src/routes/")
        || path.contains("/routes/")
        || path.contains("/app/api/")
        || path.contains(".routes.")
        || path.contains(".router.")
        || path.contains(".controller.")
        || matches!(
            file_name,
            "route.ts" | "route.js" | "route.tsx" | "route.jsx"
        )
    {
        "route"
    } else if path.contains("/models/") || path.contains(".model.") {
        "model"
    } else if path.contains("/schemas/") || path.contains(".schema.") || path.contains(".dto.") {
        "schema"
    } else if path.contains("/hooks/")
        || file_name.starts_with("use-")
        || file_name.starts_with("use_")
    {
        "hook"
    } else if path.contains("/components/") {
        "component"
    } else if path.contains("/tests/") || path.contains(".test.") || path.contains(".spec.") {
        "test"
    } else if matches!(
        file_name,
        "package.json" | "turbo.json" | "tsconfig.json" | "vite.config.ts"
    ) {
        "config"
    } else {
        "source"
    }
}

fn matches_focus(value: &str, focus: &[String]) -> bool {
    let normalized_value = normalize_for_match(value);
    focus
        .iter()
        .map(|item| normalize_for_match(item))
        .any(|item| !item.is_empty() && normalized_value.contains(&item))
}

fn normalize_for_match(value: &str) -> String {
    value
        .chars()
        .filter(|ch| ch.is_ascii_alphanumeric())
        .flat_map(|ch| ch.to_lowercase())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dirty_path_parser_preserves_first_character() {
        assert_eq!(
            parse_dirty_path(" A Cargo.toml"),
            Some("Cargo.toml".to_string())
        );
        assert_eq!(
            parse_dirty_path("?? .gitignore"),
            Some(".gitignore".to_string())
        );
        assert_eq!(
            parse_dirty_path("R  old.rs -> crates/new.rs"),
            Some("crates/new.rs".to_string())
        );
    }

    #[test]
    fn role_for_path_recognizes_common_framework_routes() {
        assert_eq!(role_for_path("src/routes/users.ts"), "route");
        assert_eq!(role_for_path("src/users.controller.ts"), "route");
        assert_eq!(role_for_path("src/users.router.js"), "route");
        assert_eq!(role_for_path("app/api/users/route.ts"), "route");
        assert_eq!(role_for_path("src/users.dto.ts"), "schema");
        assert_eq!(
            role_for_path("apps/portal/src/routes/_auth/users/index.tsx"),
            "page"
        );
    }
}
