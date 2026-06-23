use crate::fs_layout::ContextHome;
use crate::repo::{git_head, git_remote_origin, is_git_repo};
use crate::{ContextError, Result};
use rusqlite::{params, Connection};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone)]
pub struct RepositoryRecord {
    pub repo_id: String,
    pub canonical_path: PathBuf,
    pub git_remote: Option<String>,
    pub head_commit: Option<String>,
    pub created_at_epoch: u64,
}

impl RepositoryRecord {
    fn canonical_path_string(&self) -> String {
        self.canonical_path.to_string_lossy().to_string()
    }
}

pub fn ensure_registry(home: &ContextHome) -> Result<bool> {
    let registry_file = home.registry_file();
    if let Some(parent) = registry_file.parent() {
        fs::create_dir_all(parent)?;
    }

    let created = !registry_file.exists();
    let connection = Connection::open(registry_file)?;
    migrate_registry(&connection)?;
    if created {
        migrate_legacy_registry(home, &connection)?;
    }
    Ok(created)
}

pub fn list_repositories(home: &ContextHome) -> Result<Vec<RepositoryRecord>> {
    ensure_registry(home)?;
    let connection = Connection::open(home.registry_file())?;
    let mut statement = connection.prepare(
        "SELECT repo_id, canonical_path, git_remote, head_commit, created_at_epoch
         FROM repositories
         ORDER BY canonical_path",
    )?;
    let rows = statement.query_map([], |row| {
        Ok(RepositoryRecord {
            repo_id: row.get(0)?,
            canonical_path: PathBuf::from(row.get::<_, String>(1)?),
            git_remote: row.get(2)?,
            head_commit: row.get(3)?,
            created_at_epoch: row.get(4)?,
        })
    })?;

    let mut repositories = Vec::new();
    for row in rows {
        repositories.push(row?);
    }
    Ok(repositories)
}

pub fn add_repository(home: &ContextHome, path: &Path) -> Result<RepositoryRecord> {
    ensure_registry(home)?;
    let canonical_path = path.canonicalize()?;
    if !is_git_repo(&canonical_path) {
        return Err(ContextError::InvalidArgument(format!(
            "{} is not a Git repository",
            canonical_path.display()
        )));
    }

    let connection = Connection::open(home.registry_file())?;
    migrate_registry(&connection)?;

    if let Some(existing) = find_repository_by_path(&connection, &canonical_path)? {
        return Ok(existing.clone());
    }

    let repo_id = stable_repo_id(&canonical_path);
    let record = RepositoryRecord {
        repo_id,
        git_remote: git_remote_origin(&canonical_path).ok().flatten(),
        head_commit: git_head(&canonical_path).ok().flatten(),
        canonical_path,
        created_at_epoch: now_epoch(),
    };

    connection.execute(
        "INSERT INTO repositories (
            repo_id, canonical_path, git_remote, head_commit, created_at_epoch, updated_at_epoch
         ) VALUES (?1, ?2, ?3, ?4, ?5, ?5)",
        params![
            record.repo_id,
            record.canonical_path_string(),
            record.git_remote,
            record.head_commit,
            record.created_at_epoch
        ],
    )?;

    Ok(record)
}

pub fn refresh_repository(home: &ContextHome, repo_id: &str) -> Result<RepositoryRecord> {
    ensure_registry(home)?;
    let connection = Connection::open(home.registry_file())?;
    migrate_registry(&connection)?;
    let record = find_repository_by_id(&connection, repo_id)?
        .ok_or_else(|| ContextError::NotFound(format!("repository not found: {repo_id}")))?;
    let git_remote = git_remote_origin(&record.canonical_path).ok().flatten();
    let head_commit = git_head(&record.canonical_path).ok().flatten();
    let updated_at_epoch = now_epoch();
    connection.execute(
        "UPDATE repositories
         SET git_remote = ?1, head_commit = ?2, updated_at_epoch = ?3
         WHERE repo_id = ?4",
        params![git_remote, head_commit, updated_at_epoch, repo_id],
    )?;
    find_repository_by_id(&connection, repo_id)?.ok_or_else(|| {
        ContextError::NotFound(format!("repository not found after refresh: {repo_id}"))
    })
}

pub fn remove_repository(home: &ContextHome, repo_id: &str) -> Result<Option<RepositoryRecord>> {
    ensure_registry(home)?;
    let connection = Connection::open(home.registry_file())?;
    migrate_registry(&connection)?;
    let record = find_repository_by_id(&connection, repo_id)?;
    if record.is_some() {
        connection.execute(
            "DELETE FROM repositories WHERE repo_id = ?1",
            params![repo_id],
        )?;
    }
    Ok(record)
}

fn migrate_registry(connection: &Connection) -> Result<()> {
    connection.execute_batch(
        "
        PRAGMA journal_mode = WAL;
        CREATE TABLE IF NOT EXISTS repositories (
            repo_id TEXT PRIMARY KEY,
            canonical_path TEXT NOT NULL UNIQUE,
            git_remote TEXT,
            head_commit TEXT,
            created_at_epoch INTEGER NOT NULL,
            updated_at_epoch INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_repositories_remote ON repositories(git_remote);
        ",
    )?;
    Ok(())
}

fn find_repository_by_id(
    connection: &Connection,
    repo_id: &str,
) -> Result<Option<RepositoryRecord>> {
    let mut statement = connection.prepare(
        "SELECT repo_id, canonical_path, git_remote, head_commit, created_at_epoch
         FROM repositories
         WHERE repo_id = ?1",
    )?;
    let mut rows = statement.query(params![repo_id])?;

    if let Some(row) = rows.next()? {
        return Ok(Some(RepositoryRecord {
            repo_id: row.get(0)?,
            canonical_path: PathBuf::from(row.get::<_, String>(1)?),
            git_remote: row.get(2)?,
            head_commit: row.get(3)?,
            created_at_epoch: row.get(4)?,
        }));
    }

    Ok(None)
}

fn find_repository_by_path(
    connection: &Connection,
    canonical_path: &Path,
) -> Result<Option<RepositoryRecord>> {
    let mut statement = connection.prepare(
        "SELECT repo_id, canonical_path, git_remote, head_commit, created_at_epoch
         FROM repositories
         WHERE canonical_path = ?1",
    )?;
    let mut rows = statement.query(params![canonical_path.to_string_lossy().to_string()])?;

    if let Some(row) = rows.next()? {
        return Ok(Some(RepositoryRecord {
            repo_id: row.get(0)?,
            canonical_path: PathBuf::from(row.get::<_, String>(1)?),
            git_remote: row.get(2)?,
            head_commit: row.get(3)?,
            created_at_epoch: row.get(4)?,
        }));
    }

    Ok(None)
}

fn migrate_legacy_registry(home: &ContextHome, connection: &Connection) -> Result<()> {
    let legacy_file = home.legacy_registry_file();
    if !legacy_file.exists() {
        return Ok(());
    }

    let contents = fs::read_to_string(legacy_file)?;
    for line in contents.lines() {
        let parts: Vec<&str> = line.split('\t').collect();
        if parts.len() != 5 {
            continue;
        }

        connection.execute(
            "INSERT OR IGNORE INTO repositories (
                repo_id, canonical_path, git_remote, head_commit, created_at_epoch, updated_at_epoch
             ) VALUES (?1, ?2, NULLIF(?3, ''), NULLIF(?4, ''), ?5, ?5)",
            params![
                parts[0],
                parts[1],
                parts[2],
                parts[3],
                parts[4].parse::<u64>().unwrap_or_default(),
            ],
        )?;
    }

    Ok(())
}

fn stable_repo_id(path: &Path) -> String {
    let input = path.to_string_lossy();
    let mut hash = 0xcbf29ce484222325u64;
    for byte in input.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }

    let name = path
        .file_name()
        .and_then(|value| value.to_str())
        .unwrap_or("repo")
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
                ch
            } else {
                '-'
            }
        })
        .collect::<String>();

    format!("{name}-{hash:016x}")
}

fn now_epoch() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}
