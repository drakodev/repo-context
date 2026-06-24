use crate::fs_layout::ContextHome;
use crate::parser::{
    extract_edges_for_file, extract_symbols_for_file, language_for_path, ParsedEdge, ParsedSymbol,
};
use crate::registry::RepositoryRecord;
use crate::repo::{git_blob_sha, git_head, git_ls_files};
use crate::Result;
use rusqlite::{params, Connection};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

const SMALL_FILE_LINE_LIMIT: usize = 240;
const CHUNK_LINE_LIMIT: usize = 160;
const CHUNK_OVERLAP: usize = 20;
const MAX_TEXT_FILE_BYTES: u64 = 1_500_000;

#[derive(Debug, Clone)]
pub struct IndexStats {
    pub repo_id: String,
    pub files_seen: usize,
    pub files_indexed: usize,
    pub files_skipped: usize,
    pub chunks_indexed: usize,
    pub symbols_indexed: usize,
    pub edges_indexed: usize,
    pub index_file: PathBuf,
}

#[derive(Debug, Clone)]
struct FileRecord {
    file_id: String,
    repo_id: String,
    path: String,
    language: Option<String>,
    commit_sha: Option<String>,
    blob_sha: Option<String>,
    content_sha256: String,
    size_bytes: u64,
    line_count: usize,
    indexed_at_epoch: u64,
}

#[derive(Debug, Clone)]
struct ChunkRecord {
    chunk_id: String,
    file_id: String,
    repo_id: String,
    path: String,
    chunk_kind: String,
    line_start: usize,
    line_end: usize,
    content: String,
    content_sha256: String,
}

#[derive(Debug, Clone)]
struct SymbolRecord {
    symbol_id: String,
    file_id: String,
    repo_id: String,
    path: String,
    language: Option<String>,
    symbol_kind: String,
    name: String,
    qualified_name: Option<String>,
    signature: Option<String>,
    line_start: usize,
    line_end: usize,
}

#[derive(Debug, Clone)]
struct EdgeRecord {
    edge_id: String,
    file_id: String,
    repo_id: String,
    path: String,
    language: Option<String>,
    edge_kind: String,
    source_name: Option<String>,
    target_module: String,
    target_path: Option<String>,
    line_start: usize,
    line_end: usize,
}

#[derive(Debug, Clone)]
struct SymbolChunkRange<'a> {
    line_start: usize,
    line_end: usize,
    symbol_kind: &'a str,
    symbol_name: &'a str,
}

#[derive(Debug, Clone)]
struct ReferenceCandidate {
    target_module: String,
    target_path: Option<String>,
    definition_line: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct GoPackageIndexStatus {
    pub available: bool,
    pub packages: usize,
    pub resolved_import_edges: usize,
    pub error: Option<String>,
}

pub fn index_repository(home: &ContextHome, repo: &RepositoryRecord) -> Result<IndexStats> {
    let repo_dir = home.repo_dir(&repo.repo_id);
    fs::create_dir_all(&repo_dir)?;

    let index_file = home.repo_index_file(&repo.repo_id);
    let mut connection = Connection::open(&index_file)?;
    migrate_index(&connection)?;

    let files = git_ls_files(&repo.canonical_path)?;
    let head_commit = git_head(&repo.canonical_path).ok().flatten();
    let indexed_at_epoch = now_epoch();

    let transaction = connection.transaction()?;
    transaction.execute("DELETE FROM chunk_text_fts", [])?;
    transaction.execute("DELETE FROM file_edges", [])?;
    transaction.execute("DELETE FROM symbols", [])?;
    transaction.execute("DELETE FROM chunks", [])?;
    transaction.execute("DELETE FROM files", [])?;

    let mut files_indexed = 0;
    let mut files_skipped = 0;
    let mut chunks_indexed = 0;
    let mut symbols_indexed = 0;
    let mut edges_indexed = 0;

    for relative_path in &files {
        let absolute_path = repo.canonical_path.join(relative_path);
        let metadata = match fs::metadata(&absolute_path) {
            Ok(metadata) => metadata,
            Err(_) => {
                files_skipped += 1;
                continue;
            }
        };

        if !metadata.is_file() || metadata.len() > MAX_TEXT_FILE_BYTES {
            files_skipped += 1;
            continue;
        }

        let bytes = match fs::read(&absolute_path) {
            Ok(bytes) => bytes,
            Err(_) => {
                files_skipped += 1;
                continue;
            }
        };

        if is_probably_binary(&bytes) {
            files_skipped += 1;
            continue;
        }

        let content = match String::from_utf8(bytes) {
            Ok(content) => content,
            Err(_) => {
                files_skipped += 1;
                continue;
            }
        };

        let line_count = count_lines(&content);
        let content_sha256 = sha256_hex(content.as_bytes());
        let file_id = stable_id(&format!(
            "{}:{}:{}",
            repo.repo_id, relative_path, content_sha256
        ));

        let file = FileRecord {
            file_id,
            repo_id: repo.repo_id.clone(),
            path: relative_path.clone(),
            language: language_for_path(relative_path),
            commit_sha: head_commit.clone(),
            blob_sha: git_blob_sha(&repo.canonical_path, relative_path)
                .ok()
                .flatten(),
            content_sha256,
            size_bytes: metadata.len(),
            line_count,
            indexed_at_epoch,
        };

        let symbols = extract_symbols(&file, &content);
        insert_file(&transaction, &file)?;
        let chunks = chunk_file(&file, &content, &symbols);
        for chunk in chunks {
            insert_chunk(&transaction, &chunk)?;
            chunks_indexed += 1;
        }
        for symbol in &symbols {
            insert_symbol(&transaction, &symbol)?;
            symbols_indexed += 1;
        }
        let mut edges = extract_edges(&file, &content, &files);
        edges.extend(extract_reference_edges(&file, &content, &symbols, &edges));
        for edge in edges {
            insert_edge(&transaction, &edge)?;
            edges_indexed += 1;
        }
        files_indexed += 1;
    }

    resolve_workspace_package_edges(&transaction)?;
    resolve_go_package_import_edges(&transaction, repo, indexed_at_epoch)?;
    edges_indexed += insert_go_inferred_method_edges(&transaction, repo)?;

    transaction.execute(
        "INSERT OR REPLACE INTO index_state (key, value, updated_at_epoch)
         VALUES ('last_full_index_at', ?1, ?1)",
        params![indexed_at_epoch],
    )?;
    transaction.execute(
        "INSERT OR REPLACE INTO index_state (key, value, updated_at_epoch)
         VALUES ('last_source_commit_sha', ?1, ?2)",
        params![head_commit.unwrap_or_default(), indexed_at_epoch],
    )?;
    transaction.commit()?;

    Ok(IndexStats {
        repo_id: repo.repo_id.clone(),
        files_seen: files.len(),
        files_indexed,
        files_skipped,
        chunks_indexed,
        symbols_indexed,
        edges_indexed,
        index_file,
    })
}

pub fn index_repository_paths(
    home: &ContextHome,
    repo: &RepositoryRecord,
    paths: &[String],
) -> Result<IndexStats> {
    let repo_dir = home.repo_dir(&repo.repo_id);
    fs::create_dir_all(&repo_dir)?;

    let index_file = home.repo_index_file(&repo.repo_id);
    let mut connection = Connection::open(&index_file)?;
    migrate_index(&connection)?;

    let repo_files = git_ls_files(&repo.canonical_path)?;
    let repo_file_set = repo_files.iter().cloned().collect::<BTreeSet<_>>();
    let head_commit = git_head(&repo.canonical_path).ok().flatten();
    let indexed_at_epoch = now_epoch();
    let mut unique_paths = paths.to_vec();
    unique_paths.sort();
    unique_paths.dedup();

    let transaction = connection.transaction()?;
    let mut files_indexed = 0;
    let mut files_skipped = 0;
    let mut chunks_indexed = 0;
    let mut symbols_indexed = 0;
    let mut edges_indexed = 0;

    for relative_path in &unique_paths {
        if !repo_file_set.contains(relative_path) {
            delete_file_records(&transaction, &repo.repo_id, relative_path)?;
            files_skipped += 1;
            continue;
        }

        match build_file_record(repo, relative_path, head_commit.clone(), indexed_at_epoch)? {
            Some((file, content)) => {
                if existing_file_hash(&transaction, &repo.repo_id, relative_path)?
                    .is_some_and(|hash| hash == file.content_sha256)
                {
                    files_skipped += 1;
                    continue;
                }

                delete_file_records(&transaction, &repo.repo_id, relative_path)?;
                let symbols = extract_symbols(&file, &content);
                insert_file(&transaction, &file)?;
                let chunks = chunk_file(&file, &content, &symbols);
                for chunk in chunks {
                    insert_chunk(&transaction, &chunk)?;
                    chunks_indexed += 1;
                }
                for symbol in &symbols {
                    insert_symbol(&transaction, symbol)?;
                    symbols_indexed += 1;
                }
                let mut edges = extract_edges(&file, &content, &repo_files);
                edges.extend(extract_reference_edges(&file, &content, &symbols, &edges));
                for edge in edges {
                    insert_edge(&transaction, &edge)?;
                    edges_indexed += 1;
                }
                files_indexed += 1;
            }
            None => {
                files_skipped += 1;
            }
        }
    }

    resolve_workspace_package_edges(&transaction)?;
    resolve_go_package_import_edges(&transaction, repo, indexed_at_epoch)?;
    edges_indexed += insert_go_inferred_method_edges(&transaction, repo)?;
    transaction.execute(
        "INSERT OR REPLACE INTO index_state (key, value, updated_at_epoch)
         VALUES ('last_delta_index_at', ?1, ?1)",
        params![indexed_at_epoch],
    )?;
    transaction.commit()?;

    Ok(IndexStats {
        repo_id: repo.repo_id.clone(),
        files_seen: unique_paths.len(),
        files_indexed,
        files_skipped,
        chunks_indexed,
        symbols_indexed,
        edges_indexed,
        index_file,
    })
}

pub fn migrate_index(connection: &Connection) -> Result<()> {
    connection.execute_batch(
        "
        PRAGMA journal_mode = WAL;

        CREATE TABLE IF NOT EXISTS files (
            file_id TEXT PRIMARY KEY,
            repo_id TEXT NOT NULL,
            path TEXT NOT NULL,
            language TEXT,
            commit_sha TEXT,
            blob_sha TEXT,
            content_sha256 TEXT NOT NULL,
            size_bytes INTEGER NOT NULL,
            line_count INTEGER NOT NULL,
            indexed_at_epoch INTEGER NOT NULL
        );

        CREATE TABLE IF NOT EXISTS chunks (
            chunk_id TEXT PRIMARY KEY,
            file_id TEXT NOT NULL,
            repo_id TEXT NOT NULL,
            path TEXT NOT NULL,
            chunk_kind TEXT NOT NULL,
            line_start INTEGER NOT NULL,
            line_end INTEGER NOT NULL,
            content_sha256 TEXT NOT NULL,
            FOREIGN KEY (file_id) REFERENCES files(file_id)
        );

        CREATE TABLE IF NOT EXISTS symbols (
            symbol_id TEXT PRIMARY KEY,
            file_id TEXT NOT NULL,
            repo_id TEXT NOT NULL,
            path TEXT NOT NULL,
            language TEXT,
            symbol_kind TEXT NOT NULL,
            name TEXT NOT NULL,
            qualified_name TEXT,
            signature TEXT,
            line_start INTEGER NOT NULL,
            line_end INTEGER NOT NULL,
            FOREIGN KEY (file_id) REFERENCES files(file_id)
        );

        CREATE TABLE IF NOT EXISTS file_edges (
            edge_id TEXT PRIMARY KEY,
            file_id TEXT NOT NULL,
            repo_id TEXT NOT NULL,
            path TEXT NOT NULL,
            language TEXT,
            edge_kind TEXT NOT NULL,
            source_name TEXT,
            target_module TEXT NOT NULL,
            target_path TEXT,
            line_start INTEGER NOT NULL,
            line_end INTEGER NOT NULL,
            FOREIGN KEY (file_id) REFERENCES files(file_id)
        );

        CREATE VIRTUAL TABLE IF NOT EXISTS chunk_text_fts USING fts5(
            chunk_id UNINDEXED,
            repo_id UNINDEXED,
            path,
            content,
            tokenize = 'unicode61'
        );

        CREATE TABLE IF NOT EXISTS index_state (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL,
            updated_at_epoch INTEGER NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_files_path ON files(path);
        CREATE INDEX IF NOT EXISTS idx_chunks_file_id ON chunks(file_id);
        CREATE INDEX IF NOT EXISTS idx_chunks_path ON chunks(path);
        CREATE INDEX IF NOT EXISTS idx_symbols_path ON symbols(path);
        CREATE INDEX IF NOT EXISTS idx_symbols_name ON symbols(name);
        CREATE INDEX IF NOT EXISTS idx_symbols_kind ON symbols(symbol_kind);
        CREATE INDEX IF NOT EXISTS idx_file_edges_path ON file_edges(path);
        CREATE INDEX IF NOT EXISTS idx_file_edges_target_module ON file_edges(target_module);
        CREATE INDEX IF NOT EXISTS idx_file_edges_target_path ON file_edges(target_path);
        CREATE INDEX IF NOT EXISTS idx_file_edges_source_name ON file_edges(source_name);
        ",
    )?;
    Ok(())
}

fn insert_file(connection: &Connection, file: &FileRecord) -> Result<()> {
    connection.execute(
        "INSERT INTO files (
            file_id, repo_id, path, language, commit_sha, blob_sha, content_sha256,
            size_bytes, line_count, indexed_at_epoch
         ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
        params![
            file.file_id,
            file.repo_id,
            file.path,
            file.language,
            file.commit_sha,
            file.blob_sha,
            file.content_sha256,
            file.size_bytes,
            file.line_count,
            file.indexed_at_epoch
        ],
    )?;
    Ok(())
}

fn build_file_record(
    repo: &RepositoryRecord,
    relative_path: &str,
    head_commit: Option<String>,
    indexed_at_epoch: u64,
) -> Result<Option<(FileRecord, String)>> {
    let absolute_path = repo.canonical_path.join(relative_path);
    let metadata = match fs::metadata(&absolute_path) {
        Ok(metadata) => metadata,
        Err(_) => return Ok(None),
    };

    if !metadata.is_file() || metadata.len() > MAX_TEXT_FILE_BYTES {
        return Ok(None);
    }

    let bytes = match fs::read(&absolute_path) {
        Ok(bytes) => bytes,
        Err(_) => return Ok(None),
    };

    if is_probably_binary(&bytes) {
        return Ok(None);
    }

    let content = match String::from_utf8(bytes) {
        Ok(content) => content,
        Err(_) => return Ok(None),
    };

    let line_count = count_lines(&content);
    let content_sha256 = sha256_hex(content.as_bytes());
    let file_id = stable_id(&format!(
        "{}:{}:{}",
        repo.repo_id, relative_path, content_sha256
    ));

    Ok(Some((
        FileRecord {
            file_id,
            repo_id: repo.repo_id.clone(),
            path: relative_path.to_string(),
            language: language_for_path(relative_path),
            commit_sha: head_commit,
            blob_sha: git_blob_sha(&repo.canonical_path, relative_path)
                .ok()
                .flatten(),
            content_sha256,
            size_bytes: metadata.len(),
            line_count,
            indexed_at_epoch,
        },
        content,
    )))
}

fn delete_file_records(connection: &Connection, repo_id: &str, path: &str) -> Result<()> {
    connection.execute(
        "DELETE FROM chunk_text_fts WHERE repo_id = ?1 AND path = ?2",
        params![repo_id, path],
    )?;
    connection.execute(
        "DELETE FROM file_edges WHERE repo_id = ?1 AND path = ?2",
        params![repo_id, path],
    )?;
    connection.execute(
        "DELETE FROM symbols WHERE repo_id = ?1 AND path = ?2",
        params![repo_id, path],
    )?;
    connection.execute(
        "DELETE FROM chunks WHERE repo_id = ?1 AND path = ?2",
        params![repo_id, path],
    )?;
    connection.execute(
        "DELETE FROM files WHERE repo_id = ?1 AND path = ?2",
        params![repo_id, path],
    )?;
    Ok(())
}

fn existing_file_hash(
    connection: &Connection,
    repo_id: &str,
    path: &str,
) -> Result<Option<String>> {
    let mut statement = connection
        .prepare("SELECT content_sha256 FROM files WHERE repo_id = ?1 AND path = ?2 LIMIT 1")?;
    let mut rows = statement.query(params![repo_id, path])?;
    if let Some(row) = rows.next()? {
        return Ok(Some(row.get(0)?));
    }
    Ok(None)
}

fn insert_chunk(connection: &Connection, chunk: &ChunkRecord) -> Result<()> {
    connection.execute(
        "INSERT OR REPLACE INTO chunks (
            chunk_id, file_id, repo_id, path, chunk_kind, line_start, line_end, content_sha256
         ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
        params![
            chunk.chunk_id,
            chunk.file_id,
            chunk.repo_id,
            chunk.path,
            chunk.chunk_kind,
            chunk.line_start,
            chunk.line_end,
            chunk.content_sha256
        ],
    )?;
    connection.execute(
        "DELETE FROM chunk_text_fts WHERE chunk_id = ?1",
        params![chunk.chunk_id],
    )?;
    connection.execute(
        "INSERT INTO chunk_text_fts (chunk_id, repo_id, path, content)
         VALUES (?1, ?2, ?3, ?4)",
        params![
            chunk.chunk_id,
            chunk.repo_id,
            chunk.path,
            expanded_search_text(&chunk.path, &chunk.content)
        ],
    )?;
    Ok(())
}

fn insert_symbol(connection: &Connection, symbol: &SymbolRecord) -> Result<()> {
    connection.execute(
        "INSERT INTO symbols (
            symbol_id, file_id, repo_id, path, language, symbol_kind, name,
            qualified_name, signature, line_start, line_end
         ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
        params![
            symbol.symbol_id,
            symbol.file_id,
            symbol.repo_id,
            symbol.path,
            symbol.language,
            symbol.symbol_kind,
            symbol.name,
            symbol.qualified_name,
            symbol.signature,
            symbol.line_start,
            symbol.line_end
        ],
    )?;
    Ok(())
}

fn insert_edge(connection: &Connection, edge: &EdgeRecord) -> Result<()> {
    connection.execute(
        "INSERT INTO file_edges (
            edge_id, file_id, repo_id, path, language, edge_kind, source_name,
            target_module, target_path, line_start, line_end
         ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
        params![
            edge.edge_id,
            edge.file_id,
            edge.repo_id,
            edge.path,
            edge.language,
            edge.edge_kind,
            edge.source_name,
            edge.target_module,
            edge.target_path,
            edge.line_start,
            edge.line_end
        ],
    )?;
    Ok(())
}

fn chunk_file(file: &FileRecord, content: &str, symbols: &[SymbolRecord]) -> Vec<ChunkRecord> {
    let lines = content.lines().collect::<Vec<_>>();
    if lines.is_empty() {
        return vec![make_chunk(file, "file", 1, 1, "")];
    }

    let symbol_chunks = symbol_chunks_for_file(file, &lines, symbols);
    if !symbol_chunks.is_empty() {
        return symbol_chunks;
    }

    if lines.len() <= SMALL_FILE_LINE_LIMIT {
        return vec![make_chunk(file, "file", 1, lines.len(), content)];
    }

    line_window_chunks(file, &lines, "line_window", 1, lines.len())
}

fn symbol_chunks_for_file(
    file: &FileRecord,
    lines: &[&str],
    symbols: &[SymbolRecord],
) -> Vec<ChunkRecord> {
    let route_starts = symbols
        .iter()
        .filter(|symbol| symbol.symbol_kind == "route" && symbol.line_start > 0)
        .map(|symbol| symbol.line_start)
        .collect::<Vec<_>>();
    let mut ranges = symbols
        .iter()
        .filter(|symbol| is_chunkable_symbol(symbol))
        .filter(|symbol| {
            symbol.line_start > 0
                && symbol.line_start <= symbol.line_end
                && symbol.line_start <= lines.len()
        })
        .map(|symbol| {
            let line_end = if symbol.symbol_kind == "route" && symbol.line_start == symbol.line_end
            {
                expanded_route_end(symbol.line_start, &route_starts, lines.len())
            } else {
                symbol.line_end
            };
            SymbolChunkRange {
                line_start: symbol.line_start,
                line_end: usize::min(line_end, lines.len()),
                symbol_kind: symbol.symbol_kind.as_str(),
                symbol_name: symbol.name.as_str(),
            }
        })
        .collect::<Vec<_>>();

    let structural_ranges = ranges
        .iter()
        .filter(|range| is_structural_chunk_kind(range.symbol_kind))
        .map(|range| (range.line_start, range.line_end))
        .collect::<Vec<_>>();

    ranges.retain(|range| {
        is_structural_chunk_kind(range.symbol_kind)
            || !range_is_contained_by_any(range.line_start, range.line_end, &structural_ranges)
    });

    ranges.sort_by(|left, right| {
        left.line_start
            .cmp(&right.line_start)
            .then(right.line_end.cmp(&left.line_end))
            .then(left.symbol_kind.cmp(right.symbol_kind))
            .then(left.symbol_name.cmp(right.symbol_name))
    });

    let mut chunks = Vec::new();
    let mut seen = BTreeSet::<(usize, usize, String)>::new();

    if let Some(first_range) = ranges.first() {
        if first_range.line_start > 1 {
            let header_end = usize::min(first_range.line_start - 1, 80);
            let header = lines[0..header_end].join("\n");
            chunks.push(make_chunk(file, "file_header", 1, header_end, &header));
        }
    }

    for range in ranges {
        let chunk_kind = semantic_chunk_kind(range.symbol_kind);
        let line_start = range.line_start;
        let line_end = range.line_end;
        if !seen.insert((line_start, line_end, chunk_kind.to_string())) {
            continue;
        }

        let line_count = line_end.saturating_sub(line_start) + 1;
        if line_count > CHUNK_LINE_LIMIT {
            chunks.extend(line_window_chunks(
                file,
                lines,
                &format!("{chunk_kind}_window"),
                line_start,
                line_end,
            ));
            continue;
        }

        let content = lines[line_start - 1..line_end].join("\n");
        chunks.push(make_chunk(
            file,
            &format!("{chunk_kind}:{}", range.symbol_name),
            line_start,
            line_end,
            &content,
        ));
    }

    chunks
}

fn is_structural_chunk_kind(symbol_kind: &str) -> bool {
    matches!(
        symbol_kind,
        "class"
            | "interface"
            | "struct"
            | "enum"
            | "trait"
            | "method"
            | "function"
            | "route"
            | "test"
    )
}

fn range_is_contained_by_any(
    line_start: usize,
    line_end: usize,
    ranges: &[(usize, usize)],
) -> bool {
    ranges
        .iter()
        .any(|(outer_start, outer_end)| *outer_start <= line_start && line_end <= *outer_end)
}

fn is_chunkable_symbol(symbol: &SymbolRecord) -> bool {
    match symbol.symbol_kind.as_str() {
        "class" | "interface" | "struct" | "enum" | "trait" | "method" | "function" | "route"
        | "test" => true,
        "constant" | "variable" | "type" => {
            symbol.line_end > symbol.line_start
                || symbol.name.ends_with("Schema")
                || symbol.name.ends_with("Model")
                || symbol.name.ends_with("Fields")
                || symbol.name.ends_with("Config")
        }
        _ => false,
    }
}

fn expanded_route_end(line_start: usize, route_starts: &[usize], file_line_count: usize) -> usize {
    route_starts
        .iter()
        .copied()
        .filter(|next_start| *next_start > line_start)
        .min()
        .map(|next_start| next_start.saturating_sub(1))
        .unwrap_or(file_line_count)
}

fn semantic_chunk_kind(symbol_kind: &str) -> &str {
    match symbol_kind {
        "class" | "interface" | "struct" | "enum" | "trait" => "type",
        "method" | "function" | "route" | "test" => symbol_kind,
        "constant" | "variable" | "type" => "declaration",
        _ => "symbol",
    }
}

fn line_window_chunks(
    file: &FileRecord,
    lines: &[&str],
    chunk_kind: &str,
    line_start: usize,
    line_end: usize,
) -> Vec<ChunkRecord> {
    let mut chunks = Vec::new();
    let mut start = line_start.saturating_sub(1);
    let final_end = usize::min(line_end, lines.len());
    while start < final_end {
        let end = usize::min(start + CHUNK_LINE_LIMIT, final_end);
        let chunk_content = lines[start..end].join("\n");
        chunks.push(make_chunk(file, chunk_kind, start + 1, end, &chunk_content));

        if end == final_end {
            break;
        }
        start = end.saturating_sub(CHUNK_OVERLAP);
    }
    chunks
}

fn make_chunk(
    file: &FileRecord,
    chunk_kind: &str,
    line_start: usize,
    line_end: usize,
    content: &str,
) -> ChunkRecord {
    let content_sha256 = sha256_hex(content.as_bytes());
    let chunk_id = stable_id(&format!(
        "{}:{}:{}:{}:{}:{}",
        file.repo_id, file.path, chunk_kind, line_start, line_end, content_sha256
    ));

    ChunkRecord {
        chunk_id,
        file_id: file.file_id.clone(),
        repo_id: file.repo_id.clone(),
        path: file.path.clone(),
        chunk_kind: chunk_kind.to_string(),
        line_start,
        line_end,
        content: content.to_string(),
        content_sha256,
    }
}

fn expanded_search_text(path: &str, content: &str) -> String {
    let mut expanded = String::with_capacity(content.len() + path.len() + 256);
    expanded.push_str(content);
    expanded.push('\n');
    expanded.push_str(path);

    for token in path
        .split(|ch: char| !ch.is_ascii_alphanumeric() && ch != '_')
        .chain(content.split(|ch: char| !ch.is_ascii_alphanumeric() && ch != '_'))
    {
        append_identifier_parts(&mut expanded, token);
    }

    expanded
}

fn append_identifier_parts(output: &mut String, token: &str) {
    if token.len() < 4 {
        return;
    }

    let mut current = String::new();
    let chars = token.chars().collect::<Vec<_>>();
    for (index, ch) in chars.iter().enumerate() {
        let previous = index.checked_sub(1).and_then(|idx| chars.get(idx));
        let next = chars.get(index + 1);
        let boundary = previous.is_some_and(|prev| {
            (*ch == '_' || *ch == '-')
                || (prev.is_ascii_lowercase() && ch.is_ascii_uppercase())
                || (prev.is_ascii_alphabetic() && ch.is_ascii_digit())
                || (prev.is_ascii_digit() && ch.is_ascii_alphabetic())
                || (prev.is_ascii_uppercase()
                    && ch.is_ascii_uppercase()
                    && next.is_some_and(|next| next.is_ascii_lowercase()))
        });

        if boundary && !current.is_empty() {
            push_identifier_part(output, &current);
            current.clear();
        }

        if *ch != '_' && *ch != '-' {
            current.push(ch.to_ascii_lowercase());
        }
    }

    push_identifier_part(output, &current);
}

fn push_identifier_part(output: &mut String, part: &str) {
    if part.len() >= 2 {
        output.push(' ');
        output.push_str(part);
    }
}

fn extract_symbols(file: &FileRecord, content: &str) -> Vec<SymbolRecord> {
    extract_symbols_for_file(&file.path, content)
        .into_iter()
        .map(|symbol| make_symbol(file, symbol))
        .collect()
}

fn make_symbol(file: &FileRecord, symbol: ParsedSymbol) -> SymbolRecord {
    let symbol_id = stable_id(&format!(
        "{}:{}:{}:{}:{}",
        file.repo_id, file.path, symbol.symbol_kind, symbol.name, symbol.line_start
    ));

    let qualified_name = format!("{}::{}", file.path, symbol.name);
    SymbolRecord {
        symbol_id,
        file_id: file.file_id.clone(),
        repo_id: file.repo_id.clone(),
        path: file.path.clone(),
        language: file.language.clone(),
        symbol_kind: symbol.symbol_kind,
        name: symbol.name,
        qualified_name: Some(qualified_name),
        signature: symbol.signature,
        line_start: symbol.line_start,
        line_end: symbol.line_end,
    }
}

fn extract_edges(file: &FileRecord, content: &str, repo_files: &[String]) -> Vec<EdgeRecord> {
    extract_edges_for_file(&file.path, content)
        .into_iter()
        .map(|edge| make_edge(file, edge, repo_files))
        .collect()
}

fn extract_reference_edges(
    file: &FileRecord,
    content: &str,
    symbols: &[SymbolRecord],
    import_export_edges: &[EdgeRecord],
) -> Vec<EdgeRecord> {
    if !matches!(
        file.language.as_deref(),
        Some("typescript" | "javascript" | "go")
    ) {
        return Vec::new();
    }

    let mut candidates = BTreeMap::<String, ReferenceCandidate>::new();
    for edge in import_export_edges {
        if edge.edge_kind != "import" {
            continue;
        }
        let Some(name) = edge.source_name.as_deref() else {
            continue;
        };
        if !is_reference_candidate(name) {
            continue;
        }
        candidates
            .entry(name.to_string())
            .or_insert(ReferenceCandidate {
                target_module: edge.target_module.clone(),
                target_path: edge.target_path.clone(),
                definition_line: None,
            });
    }

    for symbol in symbols {
        if file.language.as_deref() == Some("go") {
            if let Some((_, method_name)) = symbol.name.rsplit_once('.') {
                if is_reference_candidate(method_name) {
                    candidates
                        .entry(method_name.to_string())
                        .or_insert(ReferenceCandidate {
                            target_module: ".".to_string(),
                            target_path: Some(file.path.clone()),
                            definition_line: Some(symbol.line_start),
                        });
                }
            }
        }
        if !is_reference_candidate(&symbol.name) {
            continue;
        }
        candidates.insert(
            symbol.name.clone(),
            ReferenceCandidate {
                target_module: ".".to_string(),
                target_path: Some(file.path.clone()),
                definition_line: Some(symbol.line_start),
            },
        );
    }

    let mut seen = BTreeSet::<String>::new();
    let mut references = Vec::new();
    for (line_index, line) in content.lines().enumerate() {
        let line_number = line_index + 1;
        let trimmed = line.trim_start();
        if trimmed.starts_with("import ")
            || trimmed.starts_with("export ")
            || trimmed.starts_with("package ")
            || trimmed.starts_with("//")
        {
            continue;
        }

        for (name, candidate) in &candidates {
            if candidate.definition_line == Some(line_number) {
                continue;
            }
            if !line_contains_identifier(line, name) {
                continue;
            }

            let dedupe_key = format!("{name}:{line_number}");
            if !seen.insert(dedupe_key) {
                continue;
            }

            references.push(EdgeRecord {
                edge_id: stable_id(&format!(
                    "{}:{}:reference:{}:{}",
                    file.repo_id, file.path, name, line_number
                )),
                file_id: file.file_id.clone(),
                repo_id: file.repo_id.clone(),
                path: file.path.clone(),
                language: file.language.clone(),
                edge_kind: "reference".to_string(),
                source_name: Some(name.clone()),
                target_module: candidate.target_module.clone(),
                target_path: candidate.target_path.clone(),
                line_start: line_number,
                line_end: line_number,
            });
        }
    }

    references
}

fn is_reference_candidate(name: &str) -> bool {
    name != "default"
        && name.len() >= 3
        && name
            .chars()
            .all(|ch| ch == '_' || ch == '$' || ch.is_ascii_alphanumeric())
}

fn line_contains_identifier(line: &str, identifier: &str) -> bool {
    let bytes = line.as_bytes();
    let needle = identifier.as_bytes();
    if needle.is_empty() || bytes.len() < needle.len() {
        return false;
    }

    bytes
        .windows(needle.len())
        .enumerate()
        .any(|(index, window)| {
            window == needle
                && !is_identifier_byte(bytes.get(index.wrapping_sub(1)).copied())
                && !is_identifier_byte(bytes.get(index + needle.len()).copied())
        })
}

fn is_identifier_byte(byte: Option<u8>) -> bool {
    byte.is_some_and(|value| value == b'_' || value == b'$' || value.is_ascii_alphanumeric())
}

fn make_edge(file: &FileRecord, edge: ParsedEdge, repo_files: &[String]) -> EdgeRecord {
    let target_path = resolve_import_target(&file.path, &edge.target_module, repo_files);
    let edge_id = stable_id(&format!(
        "{}:{}:{}:{}:{}:{}",
        file.repo_id,
        file.path,
        edge.edge_kind,
        edge.source_name.as_deref().unwrap_or(""),
        edge.target_module,
        edge.line_start
    ));

    EdgeRecord {
        edge_id,
        file_id: file.file_id.clone(),
        repo_id: file.repo_id.clone(),
        path: file.path.clone(),
        language: file.language.clone(),
        edge_kind: edge.edge_kind,
        source_name: edge.source_name,
        target_module: edge.target_module,
        target_path,
        line_start: edge.line_start,
        line_end: edge.line_end,
    }
}

fn resolve_import_target(
    source_path: &str,
    target_module: &str,
    repo_files: &[String],
) -> Option<String> {
    if target_module == "." {
        return Some(source_path.to_string());
    }

    if !(target_module.starts_with("./") || target_module.starts_with("../")) {
        return None;
    }

    let source_dir = source_path
        .rsplit_once('/')
        .map(|(dir, _)| dir)
        .unwrap_or("");
    let mut parts = source_dir
        .split('/')
        .filter(|part| !part.is_empty())
        .map(ToString::to_string)
        .collect::<Vec<_>>();
    for part in target_module.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            value => parts.push(value.to_string()),
        }
    }
    let base = parts.join("/");
    let candidates = [
        base.clone(),
        format!("{base}.ts"),
        format!("{base}.tsx"),
        format!("{base}.js"),
        format!("{base}.jsx"),
        format!("{base}.mjs"),
        format!("{base}.cjs"),
        format!("{base}/index.ts"),
        format!("{base}/index.tsx"),
        format!("{base}/index.js"),
        format!("{base}/index.jsx"),
    ];
    candidates
        .into_iter()
        .find(|candidate| repo_files.iter().any(|path| path == candidate))
}

fn resolve_workspace_package_edges(connection: &Connection) -> Result<()> {
    let unresolved = {
        let mut statement = connection.prepare(
            "
            SELECT edge_id, source_name, target_module
            FROM file_edges
            WHERE target_path IS NULL
              AND source_name IS NOT NULL
              AND (target_module LIKE '@%' OR target_module NOT LIKE '.%' )
            ",
        )?;
        let rows = statement.query_map([], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
            ))
        })?;
        let mut edges = Vec::new();
        for row in rows {
            edges.push(row?);
        }
        edges
    };

    for (edge_id, source_name, target_module) in unresolved {
        let Some(target_path) = resolve_workspace_symbol(connection, &target_module, &source_name)?
        else {
            continue;
        };
        connection.execute(
            "UPDATE file_edges SET target_path = ?1 WHERE edge_id = ?2",
            params![target_path, edge_id],
        )?;
    }
    Ok(())
}

fn resolve_workspace_symbol(
    connection: &Connection,
    target_module: &str,
    source_name: &str,
) -> Result<Option<String>> {
    let package_hint = workspace_package_path_hint(target_module);
    let mut statement = connection.prepare(
        "
        SELECT path
        FROM symbols
        WHERE name = ?1
        ORDER BY path
        ",
    )?;
    let rows = statement.query_map(params![source_name], |row| row.get::<_, String>(0))?;
    let mut candidates = Vec::new();
    for row in rows {
        candidates.push(row?);
    }

    if let Some(hint) = package_hint {
        if let Some(path) = candidates
            .iter()
            .find(|path| path.starts_with(&hint) || path.contains(&format!("/{hint}")))
        {
            return Ok(Some(path.clone()));
        }
    }

    Ok(candidates
        .into_iter()
        .find(|path| path.starts_with("packages/")))
}

fn workspace_package_path_hint(target_module: &str) -> Option<String> {
    let package_name = target_module
        .split('/')
        .filter(|part| !part.is_empty() && !part.starts_with('@'))
        .next()?;
    Some(format!("packages/{package_name}/"))
}

pub fn go_package_index_status(
    home: &ContextHome,
    repo: &RepositoryRecord,
) -> Result<GoPackageIndexStatus> {
    let connection = Connection::open(home.repo_index_file(&repo.repo_id))?;
    migrate_index(&connection)?;
    let status = index_state_value(&connection, "go_packages_status")?
        .unwrap_or_else(|| "unavailable".to_string());
    let packages = index_state_value(&connection, "go_packages_count")?
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(0);
    let resolved_import_edges = index_state_value(&connection, "go_resolved_import_edges")?
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(0);
    let error =
        index_state_value(&connection, "go_packages_error")?.filter(|value| !value.is_empty());
    Ok(GoPackageIndexStatus {
        available: status == "available",
        packages,
        resolved_import_edges,
        error,
    })
}

fn resolve_go_package_import_edges(
    connection: &Connection,
    repo: &RepositoryRecord,
    indexed_at_epoch: u64,
) -> Result<usize> {
    let package_map = match go_package_representative_files(repo) {
        Ok(package_map) => package_map,
        Err(err) => {
            write_index_state(
                connection,
                "go_packages_status",
                "unavailable",
                indexed_at_epoch,
            )?;
            write_index_state(connection, "go_packages_count", "0", indexed_at_epoch)?;
            write_index_state(
                connection,
                "go_resolved_import_edges",
                "0",
                indexed_at_epoch,
            )?;
            write_index_state(
                connection,
                "go_packages_error",
                &truncate_state_value(&err.to_string(), 500),
                indexed_at_epoch,
            )?;
            return Ok(0);
        }
    };

    let mut resolved = 0usize;
    for (import_path, target_path) in &package_map {
        let changed = connection.execute(
            "
            UPDATE file_edges
            SET target_path = ?1
            WHERE repo_id = ?2
              AND language = 'go'
              AND edge_kind = 'import'
              AND target_module = ?3
              AND target_path IS NULL
            ",
            params![target_path, repo.repo_id, import_path],
        )?;
        resolved += changed;
    }

    write_index_state(
        connection,
        "go_packages_status",
        "available",
        indexed_at_epoch,
    )?;
    write_index_state(
        connection,
        "go_packages_count",
        &package_map.len().to_string(),
        indexed_at_epoch,
    )?;
    write_index_state(
        connection,
        "go_resolved_import_edges",
        &resolved.to_string(),
        indexed_at_epoch,
    )?;
    write_index_state(connection, "go_packages_error", "", indexed_at_epoch)?;
    Ok(resolved)
}

fn go_package_representative_files(repo: &RepositoryRecord) -> Result<BTreeMap<String, String>> {
    let output = Command::new("go")
        .args(["list", "-json", "./..."])
        .current_dir(&repo.canonical_path)
        .output()
        .map_err(|err| {
            crate::ContextError::InvalidArgument(format!("go list -json ./... failed: {err}"))
        })?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(crate::ContextError::InvalidArgument(format!(
            "go list -json ./... exited with {}: {}",
            output.status,
            stderr.trim()
        )));
    }

    let stream = serde_json::Deserializer::from_slice(&output.stdout).into_iter::<Value>();
    let mut packages = BTreeMap::new();
    for value in stream {
        let value = value.map_err(|err| {
            crate::ContextError::InvalidArgument(format!("go list JSON parse failed: {err}"))
        })?;
        let Some(import_path) = value.get("ImportPath").and_then(Value::as_str) else {
            continue;
        };
        let Some(dir) = value.get("Dir").and_then(Value::as_str) else {
            continue;
        };
        let Some(go_files) = value.get("GoFiles").and_then(Value::as_array) else {
            continue;
        };
        let Some(first_go_file) = go_files.iter().filter_map(Value::as_str).next() else {
            continue;
        };
        let package_file = Path::new(dir).join(first_go_file);
        let Ok(relative_path) = package_file.strip_prefix(&repo.canonical_path) else {
            continue;
        };
        let relative_path = relative_path.to_string_lossy().replace('\\', "/");
        packages.insert(import_path.to_string(), relative_path);
    }
    Ok(packages)
}

fn write_index_state(
    connection: &Connection,
    key: &str,
    value: &str,
    updated_at_epoch: u64,
) -> Result<()> {
    connection.execute(
        "INSERT OR REPLACE INTO index_state (key, value, updated_at_epoch)
         VALUES (?1, ?2, ?3)",
        params![key, value, updated_at_epoch],
    )?;
    Ok(())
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

fn truncate_state_value(value: &str, max_chars: usize) -> String {
    value.chars().take(max_chars).collect()
}

fn insert_go_inferred_method_edges(
    connection: &Connection,
    repo: &RepositoryRecord,
) -> Result<usize> {
    connection.execute(
        "DELETE FROM file_edges WHERE repo_id = ?1 AND edge_kind = 'reference' AND target_module = 'go:inferred-method'",
        params![repo.repo_id],
    )?;

    let methods = go_method_symbols(connection, &repo.repo_id)?;
    if methods.is_empty() {
        return Ok(0);
    }

    let mut inserted = 0usize;
    for file in go_file_records(connection, &repo.repo_id)? {
        let absolute_path = repo.canonical_path.join(&file.path);
        let Ok(content) = fs::read_to_string(absolute_path) else {
            continue;
        };
        let inferred_types = infer_go_local_types(&content, &methods);
        if inferred_types.is_empty() {
            continue;
        }
        for (line_index, line) in content.lines().enumerate() {
            let line_number = line_index + 1;
            for (variable, type_name) in &inferred_types {
                let Some(method_name) = go_selector_method_call(line, variable) else {
                    continue;
                };
                let qualified_method = format!("{type_name}.{method_name}");
                let Some(target) = methods.get(&qualified_method) else {
                    continue;
                };
                if target.line_start == line_number && target.path == file.path {
                    continue;
                }
                let edge = EdgeRecord {
                    edge_id: stable_id(&format!(
                        "{}:{}:reference:go:inferred-method:{}:{}",
                        file.repo_id, file.path, qualified_method, line_number
                    )),
                    file_id: file.file_id.clone(),
                    repo_id: file.repo_id.clone(),
                    path: file.path.clone(),
                    language: file.language.clone(),
                    edge_kind: "reference".to_string(),
                    source_name: Some(qualified_method),
                    target_module: "go:inferred-method".to_string(),
                    target_path: Some(target.path.clone()),
                    line_start: line_number,
                    line_end: line_number,
                };
                insert_edge(connection, &edge)?;
                inserted += 1;
            }
        }
    }
    Ok(inserted)
}

#[derive(Debug, Clone)]
struct GoMethodTarget {
    path: String,
    line_start: usize,
}

fn go_method_symbols(
    connection: &Connection,
    repo_id: &str,
) -> Result<BTreeMap<String, GoMethodTarget>> {
    let mut statement = connection.prepare(
        "
        SELECT name, path, line_start
        FROM symbols
        WHERE repo_id = ?1
          AND language = 'go'
          AND symbol_kind = 'function'
          AND name LIKE '%.%'
        ORDER BY path, line_start
        ",
    )?;
    let rows = statement.query_map(params![repo_id], |row| {
        Ok((
            row.get::<_, String>(0)?,
            GoMethodTarget {
                path: row.get::<_, String>(1)?,
                line_start: row.get::<_, usize>(2)?,
            },
        ))
    })?;
    let mut methods = BTreeMap::new();
    for row in rows {
        let (name, target) = row?;
        methods.entry(name).or_insert(target);
    }
    Ok(methods)
}

fn go_file_records(connection: &Connection, repo_id: &str) -> Result<Vec<FileRecord>> {
    let mut statement = connection.prepare(
        "
        SELECT file_id, repo_id, path, language, commit_sha, blob_sha, content_sha256,
               size_bytes, line_count, indexed_at_epoch
        FROM files
        WHERE repo_id = ?1
          AND language = 'go'
        ORDER BY path
        ",
    )?;
    let rows = statement.query_map(params![repo_id], |row| {
        Ok(FileRecord {
            file_id: row.get(0)?,
            repo_id: row.get(1)?,
            path: row.get(2)?,
            language: row.get(3)?,
            commit_sha: row.get(4)?,
            blob_sha: row.get(5)?,
            content_sha256: row.get(6)?,
            size_bytes: row.get(7)?,
            line_count: row.get(8)?,
            indexed_at_epoch: row.get(9)?,
        })
    })?;
    let mut files = Vec::new();
    for row in rows {
        files.push(row?);
    }
    Ok(files)
}

fn infer_go_local_types(
    content: &str,
    methods: &BTreeMap<String, GoMethodTarget>,
) -> BTreeMap<String, String> {
    let receiver_types = methods
        .keys()
        .filter_map(|name| {
            name.split_once('.')
                .map(|(receiver, _)| receiver.to_string())
        })
        .collect::<BTreeSet<_>>();
    let mut inferred = BTreeMap::new();
    for line in content.lines() {
        let clean = line.split("//").next().unwrap_or("").trim();
        if clean.is_empty() {
            continue;
        }
        infer_go_function_params(clean, &receiver_types, &mut inferred);
        infer_go_short_assignment(clean, &receiver_types, &mut inferred);
        infer_go_var_declaration(clean, &receiver_types, &mut inferred);
    }
    inferred
}

fn infer_go_function_params(
    line: &str,
    receiver_types: &BTreeSet<String>,
    inferred: &mut BTreeMap<String, String>,
) {
    let Some(rest) = line.strip_prefix("func ") else {
        return;
    };
    for params in go_parenthesized_groups(rest).into_iter().take(2) {
        for part in params.split(',') {
            infer_go_param_part(part, receiver_types, inferred);
        }
    }
}

fn infer_go_param_part(
    part: &str,
    receiver_types: &BTreeSet<String>,
    inferred: &mut BTreeMap<String, String>,
) {
    let mut tokens = part.split_whitespace().collect::<Vec<_>>();
    if tokens.len() < 2 {
        return;
    }
    let type_token = tokens.pop().unwrap_or_default();
    let type_name = go_clean_type_name(type_token);
    if !receiver_types.contains(&type_name) {
        return;
    }
    for name in tokens.join(" ").split(',') {
        let variable = name.trim();
        if is_go_identifier(variable) {
            inferred.insert(variable.to_string(), type_name.clone());
        }
    }
}

fn infer_go_short_assignment(
    line: &str,
    receiver_types: &BTreeSet<String>,
    inferred: &mut BTreeMap<String, String>,
) {
    let Some((left, right)) = line.split_once(":=") else {
        return;
    };
    let Some(variable) = left
        .split(',')
        .next()
        .map(str::trim)
        .filter(|value| is_go_identifier(value))
    else {
        return;
    };
    if let Some(type_name) = go_type_from_expression(right, receiver_types) {
        inferred.insert(variable.to_string(), type_name);
    }
}

fn infer_go_var_declaration(
    line: &str,
    receiver_types: &BTreeSet<String>,
    inferred: &mut BTreeMap<String, String>,
) {
    let Some(rest) = line.strip_prefix("var ") else {
        return;
    };
    let tokens = rest.split_whitespace().collect::<Vec<_>>();
    if tokens.len() < 2 || !is_go_identifier(tokens[0]) {
        return;
    }
    let type_name = go_clean_type_name(tokens[1]);
    if receiver_types.contains(&type_name) {
        inferred.insert(tokens[0].to_string(), type_name);
    }
}

fn go_parenthesized_groups(value: &str) -> Vec<String> {
    let mut groups = Vec::new();
    let mut depth = 0usize;
    let mut start = None::<usize>;
    for (index, ch) in value.char_indices() {
        match ch {
            '(' => {
                if depth == 0 {
                    start = Some(index + 1);
                }
                depth += 1;
            }
            ')' if depth > 0 => {
                depth -= 1;
                if depth == 0 {
                    if let Some(start_index) = start.take() {
                        groups.push(value[start_index..index].to_string());
                    }
                }
            }
            _ => {}
        }
    }
    groups
}

fn go_type_from_expression(expression: &str, receiver_types: &BTreeSet<String>) -> Option<String> {
    let expression = expression.trim();
    for type_name in receiver_types {
        if expression.starts_with(&format!("{type_name}{{"))
            || expression.starts_with(&format!("&{type_name}{{"))
            || expression.contains(&format!(".New{type_name}("))
            || expression.starts_with(&format!("New{type_name}("))
        {
            return Some(type_name.clone());
        }
    }
    None
}

fn go_selector_method_call(line: &str, variable: &str) -> Option<String> {
    let needle = format!("{variable}.");
    let start = line.find(&needle)? + needle.len();
    let rest = &line[start..];
    let method = rest
        .chars()
        .take_while(|ch| *ch == '_' || ch.is_ascii_alphanumeric())
        .collect::<String>();
    if method.is_empty() {
        return None;
    }
    let after_method = &rest[method.len()..];
    if after_method.trim_start().starts_with('(') {
        Some(method)
    } else {
        None
    }
}

fn go_clean_type_name(value: &str) -> String {
    value
        .trim()
        .trim_start_matches('*')
        .trim_start_matches("[]")
        .trim_start_matches("...")
        .rsplit('.')
        .next()
        .unwrap_or(value)
        .trim_matches(|ch: char| !ch.is_ascii_alphanumeric() && ch != '_')
        .to_string()
}

fn is_go_identifier(value: &str) -> bool {
    let mut chars = value.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first == '_' || first.is_ascii_alphabetic())
        && chars.all(|ch| ch == '_' || ch.is_ascii_alphanumeric())
}

fn is_probably_binary(bytes: &[u8]) -> bool {
    bytes.iter().take(8192).any(|byte| *byte == 0)
}

fn count_lines(content: &str) -> usize {
    if content.is_empty() {
        0
    } else {
        content.lines().count()
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    format!("{:x}", hasher.finalize())
}

fn stable_id(input: &str) -> String {
    let digest = sha256_hex(input.as_bytes());
    digest[..24].to_string()
}

fn now_epoch() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_file(path: &str, line_count: usize) -> FileRecord {
        FileRecord {
            file_id: "file-1".to_string(),
            repo_id: "repo-1".to_string(),
            path: path.to_string(),
            language: language_for_path(path),
            commit_sha: Some("head".to_string()),
            blob_sha: Some("blob".to_string()),
            content_sha256: "content".to_string(),
            size_bytes: 128,
            line_count,
            indexed_at_epoch: 1,
        }
    }

    fn test_symbol(
        file: &FileRecord,
        symbol_kind: &str,
        name: &str,
        line_start: usize,
        line_end: usize,
    ) -> SymbolRecord {
        SymbolRecord {
            symbol_id: format!("{symbol_kind}-{name}"),
            file_id: file.file_id.clone(),
            repo_id: file.repo_id.clone(),
            path: file.path.clone(),
            language: file.language.clone(),
            symbol_kind: symbol_kind.to_string(),
            name: name.to_string(),
            qualified_name: Some(format!("{}::{name}", file.path)),
            signature: None,
            line_start,
            line_end,
        }
    }

    #[test]
    fn chunk_file_prefers_symbol_ranges_over_whole_file() {
        let content = [
            "import { Hono } from 'hono';",
            "",
            "export function createInvoice() {",
            "  return true;",
            "}",
            "",
            "export class InvoiceService {",
            "  save() {}",
            "}",
        ]
        .join("\n");
        let file = test_file("apps/gateway/src/routes/invoice.routes.ts", 9);
        let symbols = vec![
            test_symbol(&file, "function", "createInvoice", 3, 5),
            test_symbol(&file, "class", "InvoiceService", 7, 9),
        ];

        let chunks = chunk_file(&file, &content, &symbols);
        let kinds = chunks
            .iter()
            .map(|chunk| chunk.chunk_kind.as_str())
            .collect::<Vec<_>>();

        assert_eq!(
            kinds,
            vec![
                "file_header",
                "function:createInvoice",
                "type:InvoiceService"
            ]
        );
        assert_eq!((chunks[1].line_start, chunks[1].line_end), (3, 5));
        assert_eq!((chunks[2].line_start, chunks[2].line_end), (7, 9));
    }

    #[test]
    fn existing_file_hash_detects_unchanged_delta_candidate() {
        let connection = Connection::open_in_memory().unwrap();
        migrate_index(&connection).unwrap();
        let file = test_file("src/lib.rs", 1);

        insert_file(&connection, &file).unwrap();

        assert_eq!(
            existing_file_hash(&connection, &file.repo_id, &file.path).unwrap(),
            Some(file.content_sha256)
        );
        assert_eq!(
            existing_file_hash(&connection, &file.repo_id, "src/missing.rs").unwrap(),
            None
        );
    }

    #[test]
    fn chunk_file_filters_one_line_locals_and_expands_routes() {
        let content = [
            "const invoices = new Hono();",
            "",
            "invoices.get('/', async (c) => {",
            "  const filter = c.req.query('filter');",
            "  const parsed = dateRangeQuerySchema.safeParse({ filter });",
            "  return c.json({ parsed });",
            "});",
            "",
            "invoices.post('/', async (c) => {",
            "  const body = await c.req.json();",
            "  return c.json(body);",
            "});",
        ]
        .join("\n");
        let file = test_file("apps/gateway/src/routes/invoice.routes.ts", 12);
        let symbols = vec![
            test_symbol(&file, "variable", "invoices", 1, 1),
            test_symbol(&file, "route", "/", 3, 3),
            test_symbol(&file, "variable", "filter", 4, 4),
            test_symbol(&file, "variable", "parsed", 5, 5),
            test_symbol(&file, "route", "/", 9, 9),
            test_symbol(&file, "variable", "body", 10, 10),
        ];

        let chunks = chunk_file(&file, &content, &symbols);
        let route_chunks = chunks
            .iter()
            .filter(|chunk| chunk.chunk_kind == "route:/")
            .map(|chunk| (chunk.line_start, chunk.line_end))
            .collect::<Vec<_>>();

        assert_eq!(route_chunks, vec![(3, 8), (9, 12)]);
        assert!(!chunks
            .iter()
            .any(|chunk| chunk.chunk_kind.starts_with("declaration:filter")));
        assert!(!chunks
            .iter()
            .any(|chunk| chunk.chunk_kind.starts_with("declaration:body")));
    }

    #[test]
    fn go_reference_edges_include_symbols_and_receiver_method_short_names() {
        let content = [
            "package oauth",
            "",
            "type RateLimiter struct {}",
            "",
            "func NewRateLimiter() *RateLimiter {",
            "  return &RateLimiter{}",
            "}",
            "",
            "func (rl *RateLimiter) Limit(next http.HandlerFunc) http.HandlerFunc {",
            "  return next",
            "}",
            "",
            "func wire(rl *RateLimiter, next http.HandlerFunc) http.HandlerFunc {",
            "  return rl.Limit(next)",
            "}",
        ]
        .join("\n");
        let file = test_file("internal/mcpserver/oauth/ratelimit.go", 15);
        let symbols = vec![
            test_symbol(&file, "struct", "RateLimiter", 3, 3),
            test_symbol(&file, "function", "NewRateLimiter", 5, 5),
            test_symbol(&file, "function", "RateLimiter.Limit", 9, 9),
            test_symbol(&file, "function", "wire", 13, 13),
        ];

        let references = extract_reference_edges(&file, &content, &symbols, &[]);
        let matches = references
            .iter()
            .map(|edge| (edge.source_name.as_deref().unwrap_or(""), edge.line_start))
            .collect::<Vec<_>>();

        assert!(matches.contains(&("RateLimiter", 5)));
        assert!(matches.contains(&("RateLimiter", 6)));
        assert!(matches.contains(&("RateLimiter", 9)));
        assert!(matches.contains(&("Limit", 14)));
        assert!(!matches.contains(&("RateLimiter", 3)));
        assert!(!matches.contains(&("RateLimiter.Limit", 9)));
    }

    #[test]
    fn go_local_type_inference_finds_constructor_params_and_method_calls() {
        let mut methods = BTreeMap::new();
        methods.insert(
            "RateLimiter.Limit".to_string(),
            GoMethodTarget {
                path: "internal/mcpserver/oauth/ratelimit.go".to_string(),
                line_start: 26,
            },
        );
        let content = [
            "func wire(rl *RateLimiter, next http.HandlerFunc) http.HandlerFunc {",
            "  local := oauth.NewRateLimiter(redis, logger)",
            "  direct := &RateLimiter{}",
            "  _ = direct.Limit(next)",
            "  return rl.Limit(local.Limit(next))",
            "  mux.HandleFunc(\"/oauth/callback\", local.Limit(20, 1*time.Minute, next))",
            "}",
        ]
        .join("\n");

        let inferred = infer_go_local_types(&content, &methods);
        assert_eq!(inferred.get("rl").map(String::as_str), Some("RateLimiter"));
        assert_eq!(
            inferred.get("local").map(String::as_str),
            Some("RateLimiter")
        );
        assert_eq!(
            inferred.get("direct").map(String::as_str),
            Some("RateLimiter")
        );
        assert_eq!(
            go_selector_method_call("return rl.Limit(next)", "rl").as_deref(),
            Some("Limit")
        );
        assert_eq!(
            go_selector_method_call(
                "mux.HandleFunc(\"/oauth/callback\", local.Limit(20, 1*time.Minute, next))",
                "local"
            )
            .as_deref(),
            Some("Limit")
        );
    }
}
