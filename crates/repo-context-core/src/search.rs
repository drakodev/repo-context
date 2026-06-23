use crate::fs_layout::ContextHome;
use crate::index::migrate_index;
use crate::registry::RepositoryRecord;
use crate::Result;
use rusqlite::{params, Connection};

#[derive(Debug, Clone)]
pub struct SearchResult {
    pub repo_id: String,
    pub path: String,
    pub line_start: usize,
    pub line_end: usize,
    pub score: f64,
    pub snippet: String,
}

#[derive(Debug, Clone)]
pub struct QuerySearchResult {
    pub retrieval_query: String,
    pub result: SearchResult,
}

pub fn search_repository(
    home: &ContextHome,
    repo: &RepositoryRecord,
    query: &str,
    limit: usize,
) -> Result<Vec<SearchResult>> {
    let connection = Connection::open(home.repo_index_file(&repo.repo_id))?;
    migrate_index(&connection)?;
    search_repository_with_connection(&connection, query, limit)
}

pub fn search_repository_many(
    home: &ContextHome,
    repo: &RepositoryRecord,
    queries: &[String],
    limit_per_query: usize,
) -> Result<Vec<QuerySearchResult>> {
    let connection = Connection::open(home.repo_index_file(&repo.repo_id))?;
    migrate_index(&connection)?;

    let mut results = Vec::new();
    for query in queries {
        for result in search_repository_with_connection(&connection, query, limit_per_query)? {
            results.push(QuerySearchResult {
                retrieval_query: query.clone(),
                result,
            });
        }
    }
    Ok(results)
}

fn search_repository_with_connection(
    connection: &Connection,
    query: &str,
    limit: usize,
) -> Result<Vec<SearchResult>> {
    let fts_query = build_fts_query(query);
    let mut statement = connection.prepare(
        "
        SELECT
            c.repo_id,
            c.path,
            c.line_start,
            c.line_end,
            bm25(chunk_text_fts) AS score,
            snippet(chunk_text_fts, 3, '[', ']', '...', 24) AS snippet
        FROM chunk_text_fts
        JOIN chunks c ON c.chunk_id = chunk_text_fts.chunk_id
        WHERE chunk_text_fts MATCH ?1
        ORDER BY score
        LIMIT ?2
        ",
    )?;

    let rows = statement.query_map(params![fts_query, limit], |row| {
        Ok(SearchResult {
            repo_id: row.get(0)?,
            path: row.get(1)?,
            line_start: row.get(2)?,
            line_end: row.get(3)?,
            score: row.get(4)?,
            snippet: row.get(5)?,
        })
    })?;

    let mut results = Vec::new();
    for row in rows {
        results.push(row?);
    }
    Ok(results)
}

fn build_fts_query(query: &str) -> String {
    let terms = query
        .split_whitespace()
        .map(|term| {
            term.chars()
                .filter(|ch| ch.is_ascii_alphanumeric() || *ch == '_' || *ch == '-')
                .collect::<String>()
        })
        .filter(|term| !term.is_empty())
        .map(|term| format!("\"{term}\""))
        .collect::<Vec<_>>();

    if terms.is_empty() {
        "\"\"".to_string()
    } else {
        terms.join(" OR ")
    }
}
