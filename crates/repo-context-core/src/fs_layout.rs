use std::env;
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

        let home = env::var("HOME").unwrap_or_else(|_| ".".to_string());
        Self {
            root: PathBuf::from(home).join(".repo-context"),
        }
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

    pub fn qdrant_dir(&self) -> PathBuf {
        self.root.join("qdrant")
    }

    pub fn models_dir(&self) -> PathBuf {
        self.root.join("models")
    }
}
