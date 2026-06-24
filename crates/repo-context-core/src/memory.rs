use crate::fs_layout::ContextHome;
use crate::{ContextError, Result};
use rusqlite::{params, Connection};
use sha2::{Digest, Sha256};
use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone)]
pub struct MemoryInput {
    pub repo_id: Option<String>,
    pub memory_kind: String,
    pub title: String,
    pub body: String,
    pub path: Option<String>,
    pub symbol: Option<String>,
    pub query: Option<String>,
    pub tool: Option<String>,
    pub rating: Option<String>,
    pub status: Option<String>,
    pub confidence: Option<String>,
    pub source: Option<String>,
    pub tags: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct MemorySearchOptions {
    pub repo_id: Option<String>,
    pub memory_kind: Option<String>,
    pub status: Option<String>,
    pub query: Option<String>,
    pub path: Option<String>,
    pub symbol: Option<String>,
    pub limit: usize,
}

#[derive(Debug, Clone)]
pub struct MemoryRecord {
    pub id: String,
    pub repo_id: Option<String>,
    pub memory_kind: String,
    pub title: String,
    pub body: String,
    pub path: Option<String>,
    pub symbol: Option<String>,
    pub query: Option<String>,
    pub tool: Option<String>,
    pub rating: Option<String>,
    pub status: String,
    pub confidence: Option<String>,
    pub source: Option<String>,
    pub tags: Vec<String>,
    pub created_at_epoch: i64,
    pub updated_at_epoch: i64,
}

#[derive(Debug, Clone)]
pub struct MemoryStats {
    pub total: usize,
    pub observations: usize,
    pub decisions: usize,
    pub feedback: usize,
    pub canonical_decisions: usize,
    pub candidate_decisions: usize,
}

pub fn record_memory(home: &ContextHome, input: MemoryInput) -> Result<MemoryRecord> {
    validate_memory_input(&input)?;
    let conn = open_memory_db(home)?;
    let now = epoch_seconds();
    let status = input
        .status
        .clone()
        .unwrap_or_else(|| default_status(&input.memory_kind));
    let tags = normalize_tags(&input.tags);
    let id = memory_id(&input, &status, now);
    conn.execute(
        "INSERT INTO memories (
            id, repo_id, memory_kind, title, body, path, symbol, query, tool, rating,
            status, confidence, source, tags, created_at_epoch, updated_at_epoch
         ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16)",
        params![
            id,
            empty_to_none(input.repo_id),
            input.memory_kind,
            input.title,
            input.body,
            empty_to_none(input.path),
            empty_to_none(input.symbol),
            empty_to_none(input.query),
            empty_to_none(input.tool),
            empty_to_none(input.rating),
            status,
            empty_to_none(input.confidence),
            empty_to_none(input.source),
            tags.join(","),
            now,
            now
        ],
    )?;
    memory_by_id(&conn, &id)
}

pub fn search_memory(
    home: &ContextHome,
    options: MemorySearchOptions,
) -> Result<Vec<MemoryRecord>> {
    let conn = open_memory_db(home)?;
    let mut records = Vec::new();
    let limit = options.limit.clamp(1, 200);
    let mut stmt = conn.prepare(
        "SELECT id, repo_id, memory_kind, title, body, path, symbol, query, tool, rating,
                status, confidence, source, tags, created_at_epoch, updated_at_epoch
         FROM memories
         ORDER BY updated_at_epoch DESC, created_at_epoch DESC
         LIMIT 1000",
    )?;
    let rows = stmt.query_map([], memory_from_row)?;
    for row in rows {
        let record = row?;
        if !matches_memory(&record, &options) {
            continue;
        }
        records.push(record);
        if records.len() >= limit {
            break;
        }
    }
    Ok(records)
}

pub fn set_memory_status(home: &ContextHome, id: &str, status: &str) -> Result<MemoryRecord> {
    validate_status(status)?;
    let conn = open_memory_db(home)?;
    let updated_at = epoch_seconds();
    let changed = conn.execute(
        "UPDATE memories SET status = ?1, updated_at_epoch = ?2 WHERE id = ?3",
        params![status, updated_at, id],
    )?;
    if changed == 0 {
        return Err(ContextError::NotFound(format!("memory {id}")));
    }
    memory_by_id(&conn, id)
}

pub fn memory_stats(home: &ContextHome) -> Result<MemoryStats> {
    let conn = open_memory_db(home)?;
    let total = count_where(&conn, "1 = 1")?;
    Ok(MemoryStats {
        total,
        observations: count_where(&conn, "memory_kind = 'observation'")?,
        decisions: count_where(&conn, "memory_kind = 'decision'")?,
        feedback: count_where(&conn, "memory_kind = 'feedback'")?,
        canonical_decisions: count_where(
            &conn,
            "memory_kind = 'decision' AND status = 'canonical'",
        )?,
        candidate_decisions: count_where(
            &conn,
            "memory_kind = 'decision' AND status = 'candidate'",
        )?,
    })
}

fn open_memory_db(home: &ContextHome) -> Result<Connection> {
    let path = home.memory_db_file();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let conn = Connection::open(path)?;
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS memories (
            id TEXT PRIMARY KEY,
            repo_id TEXT,
            memory_kind TEXT NOT NULL,
            title TEXT NOT NULL,
            body TEXT NOT NULL,
            path TEXT,
            symbol TEXT,
            query TEXT,
            tool TEXT,
            rating TEXT,
            status TEXT NOT NULL,
            confidence TEXT,
            source TEXT,
            tags TEXT,
            created_at_epoch INTEGER NOT NULL,
            updated_at_epoch INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_memories_repo_kind ON memories(repo_id, memory_kind);
        CREATE INDEX IF NOT EXISTS idx_memories_status ON memories(status);
        CREATE INDEX IF NOT EXISTS idx_memories_path ON memories(path);
        CREATE INDEX IF NOT EXISTS idx_memories_symbol ON memories(symbol);",
    )?;
    Ok(conn)
}

fn validate_memory_input(input: &MemoryInput) -> Result<()> {
    match input.memory_kind.as_str() {
        "observation" | "decision" | "feedback" => {}
        other => {
            return Err(ContextError::InvalidArgument(format!(
                "unsupported memory kind: {other}"
            )))
        }
    }
    if input.title.trim().is_empty() {
        return Err(ContextError::InvalidArgument(
            "title is required".to_string(),
        ));
    }
    if input.body.trim().is_empty() {
        return Err(ContextError::InvalidArgument(
            "body is required".to_string(),
        ));
    }
    if let Some(status) = input.status.as_deref() {
        validate_status(status)?;
    }
    Ok(())
}

fn validate_status(status: &str) -> Result<()> {
    match status {
        "active" | "candidate" | "canonical" | "rejected" | "superseded" | "archived" => Ok(()),
        other => Err(ContextError::InvalidArgument(format!(
            "unsupported memory status: {other}"
        ))),
    }
}

fn default_status(memory_kind: &str) -> String {
    if memory_kind == "decision" {
        "candidate".to_string()
    } else {
        "active".to_string()
    }
}

fn memory_by_id(conn: &Connection, id: &str) -> Result<MemoryRecord> {
    let mut stmt = conn.prepare(
        "SELECT id, repo_id, memory_kind, title, body, path, symbol, query, tool, rating,
                status, confidence, source, tags, created_at_epoch, updated_at_epoch
         FROM memories
         WHERE id = ?1",
    )?;
    stmt.query_row(params![id], memory_from_row)
        .map_err(ContextError::from)
}

fn memory_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<MemoryRecord> {
    let tags: Option<String> = row.get(13)?;
    Ok(MemoryRecord {
        id: row.get(0)?,
        repo_id: row.get(1)?,
        memory_kind: row.get(2)?,
        title: row.get(3)?,
        body: row.get(4)?,
        path: row.get(5)?,
        symbol: row.get(6)?,
        query: row.get(7)?,
        tool: row.get(8)?,
        rating: row.get(9)?,
        status: row.get(10)?,
        confidence: row.get(11)?,
        source: row.get(12)?,
        tags: tags
            .unwrap_or_default()
            .split(',')
            .filter(|tag| !tag.trim().is_empty())
            .map(|tag| tag.trim().to_string())
            .collect(),
        created_at_epoch: row.get(14)?,
        updated_at_epoch: row.get(15)?,
    })
}

fn matches_memory(record: &MemoryRecord, options: &MemorySearchOptions) -> bool {
    if let Some(repo_id) = options.repo_id.as_deref() {
        if record.repo_id.as_deref() != Some(repo_id) {
            return false;
        }
    }
    if let Some(kind) = options.memory_kind.as_deref() {
        if record.memory_kind != kind {
            return false;
        }
    }
    if let Some(status) = options.status.as_deref() {
        if record.status != status {
            return false;
        }
    }
    if let Some(path) = options.path.as_deref() {
        if record.path.as_deref() != Some(path) {
            return false;
        }
    }
    if let Some(symbol) = options.symbol.as_deref() {
        if record.symbol.as_deref() != Some(symbol) {
            return false;
        }
    }
    if let Some(query) = options.query.as_deref() {
        let needle = query.to_ascii_lowercase();
        let haystack = format!(
            "{}\n{}\n{}\n{}\n{}\n{}",
            record.title,
            record.body,
            record.path.as_deref().unwrap_or_default(),
            record.symbol.as_deref().unwrap_or_default(),
            record.query.as_deref().unwrap_or_default(),
            record.tags.join(" ")
        )
        .to_ascii_lowercase();
        if !haystack.contains(&needle) {
            return false;
        }
    }
    true
}

fn count_where(conn: &Connection, clause: &str) -> Result<usize> {
    let sql = format!("SELECT COUNT(*) FROM memories WHERE {clause}");
    Ok(conn.query_row(&sql, [], |row| row.get::<_, i64>(0))? as usize)
}

fn normalize_tags(tags: &[String]) -> Vec<String> {
    let mut normalized = tags
        .iter()
        .map(|tag| tag.trim().to_ascii_lowercase())
        .filter(|tag| !tag.is_empty())
        .collect::<Vec<_>>();
    normalized.sort();
    normalized.dedup();
    normalized
}

fn empty_to_none(value: Option<String>) -> Option<String> {
    value.and_then(|value| {
        let trimmed = value.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        }
    })
}

fn memory_id(input: &MemoryInput, status: &str, now: i64) -> String {
    let mut hasher = Sha256::new();
    hasher.update(input.memory_kind.as_bytes());
    hasher.update(b"\0");
    hasher.update(input.repo_id.as_deref().unwrap_or_default().as_bytes());
    hasher.update(b"\0");
    hasher.update(input.title.as_bytes());
    hasher.update(b"\0");
    hasher.update(input.body.as_bytes());
    hasher.update(b"\0");
    hasher.update(status.as_bytes());
    hasher.update(b"\0");
    hasher.update(now.to_string().as_bytes());
    let digest = hasher.finalize();
    digest[..12]
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn epoch_seconds() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs() as i64)
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn records_searches_and_promotes_memory() {
        let home = ContextHome::resolve(Some(temp_home("memory")));
        let record = record_memory(
            &home,
            MemoryInput {
                repo_id: Some("repo-a".to_string()),
                memory_kind: "decision".to_string(),
                title: "Use graph first".to_string(),
                body: "Prefer graph activation before broad source fetches.".to_string(),
                path: Some("src/lib.rs".to_string()),
                symbol: None,
                query: Some("retrieval".to_string()),
                tool: Some("graph_activation".to_string()),
                rating: None,
                status: None,
                confidence: Some("high".to_string()),
                source: Some("test".to_string()),
                tags: vec!["Retrieval".to_string(), "graph".to_string()],
            },
        )
        .unwrap();
        assert_eq!(record.status, "candidate");

        let matches = search_memory(
            &home,
            MemorySearchOptions {
                repo_id: Some("repo-a".to_string()),
                memory_kind: Some("decision".to_string()),
                status: Some("candidate".to_string()),
                query: Some("graph".to_string()),
                path: None,
                symbol: None,
                limit: 10,
            },
        )
        .unwrap();
        assert_eq!(matches.len(), 1);

        let promoted = set_memory_status(&home, &record.id, "canonical").unwrap();
        assert_eq!(promoted.status, "canonical");
        let stats = memory_stats(&home).unwrap();
        assert_eq!(stats.decisions, 1);
        assert_eq!(stats.canonical_decisions, 1);
    }

    fn temp_home(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "repo-context-{name}-{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ))
    }
}
