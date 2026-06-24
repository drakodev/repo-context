use std::env;
use std::fs;
use std::path::PathBuf;

#[derive(Debug, Clone)]
pub struct ContextHome {
    root: PathBuf,
}

impl ContextHome {
    pub fn resolve(explicit_home: Option<PathBuf>) -> Self {
        if let Some(root) = explicit_home {
            return Self { root };
        }

        if let Ok(root) = env::var("REPO_CONTEXT_HOME") {
            return Self {
                root: PathBuf::from(root),
            };
        }

        if let Some(root) = remembered_home() {
            return Self { root };
        }

        Self {
            root: default_home_root(),
        }
    }

    pub fn remember_as_default(&self) -> std::io::Result<()> {
        let path = remembered_home_file();
        fs::write(path, self.root.to_string_lossy().as_bytes())
    }

    pub fn remembered_home_file() -> PathBuf {
        remembered_home_file()
    }

    pub fn default_root() -> PathBuf {
        default_home_root()
    }

    pub fn root(&self) -> PathBuf {
        self.root.clone()
    }

    pub fn config_file(&self) -> PathBuf {
        self.root.join("config.toml")
    }

    pub fn registry_file(&self) -> PathBuf {
        self.root.join("registry.db")
    }

    pub fn legacy_registry_file(&self) -> PathBuf {
        self.root.join("registry.tsv")
    }

    pub fn live_dir(&self) -> PathBuf {
        self.root.join("live")
    }

    pub fn repos_dir(&self) -> PathBuf {
        self.live_dir().join("repos")
    }

    pub fn repo_dir(&self, repo_id: &str) -> PathBuf {
        self.repos_dir().join(repo_id)
    }

    pub fn repo_index_file(&self, repo_id: &str) -> PathBuf {
        self.repo_dir(repo_id).join("index.db")
    }

    pub fn snapshots_dir(&self) -> PathBuf {
        self.root.join("snapshots.git")
    }

    pub fn logs_dir(&self) -> PathBuf {
        self.root.join("logs")
    }

    pub fn cache_dir(&self) -> PathBuf {
        self.root.join("cache")
    }

    pub fn memory_db_file(&self) -> PathBuf {
        self.cache_dir().join("memory.db")
    }

    pub fn qdrant_dir(&self) -> PathBuf {
        self.root.join("qdrant")
    }

    pub fn models_dir(&self) -> PathBuf {
        self.root.join("models")
    }
}

fn default_home_root() -> PathBuf {
    let home = env::var("HOME").unwrap_or_else(|_| ".".to_string());
    PathBuf::from(home).join(".repo-context")
}

fn remembered_home_file() -> PathBuf {
    let home = env::var("HOME").unwrap_or_else(|_| ".".to_string());
    PathBuf::from(home).join(".repo-context-home")
}

fn remembered_home() -> Option<PathBuf> {
    let content = fs::read_to_string(remembered_home_file()).ok()?;
    let value = content.trim();
    if value.is_empty() {
        return None;
    }
    Some(PathBuf::from(value))
}

#[cfg(test)]
mod tests {
    use super::ContextHome;
    use std::env;
    use std::path::PathBuf;

    #[test]
    fn explicit_home_wins_over_defaults() {
        let home = ContextHome::resolve(Some(PathBuf::from("/tmp/repo-context-test")));
        assert_eq!(home.root(), PathBuf::from("/tmp/repo-context-test"));
    }

    #[test]
    fn default_root_uses_repo_context_dir() {
        let home = env::var("HOME").unwrap_or_else(|_| ".".to_string());
        assert_eq!(
            ContextHome::default_root(),
            PathBuf::from(home).join(".repo-context")
        );
    }
}
