use crate::fs_layout::ContextHome;
use crate::Result;
use std::fs;

pub const DEFAULT_CONFIG: &str = r#"# repo-context local configuration

[qdrant]
mode = "managed"
url = "http://127.0.0.1:6333"
collection_prefix = "repo_context"
distance = "Cosine"
dense_vector_size = 768
sparse_vectors = true
collections = ["chunks", "symbols", "summaries", "docs"]

[embedding]
provider = "deterministic"
model = "deterministic-hashing"
url = ""
dimension = 768
query_prefix = ""
document_prefix = ""
cache_by_merkle = true
timeout_ms = 10000

[features]
vector_search = true
http_server = false
local_model = false

[local_model]
enabled = false
provider = "ollama"
url = "http://127.0.0.1:11434"
model = "gemma-coder"
usage = ["summaries", "context_rerank", "semantic_labels"]
max_tokens = 4096
timeout_ms = 30000
"#;

pub fn ensure_default_config(home: &ContextHome) -> Result<bool> {
    let config_file = home.config_file();
    if config_file.exists() {
        return Ok(false);
    }

    if let Some(parent) = config_file.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(config_file, DEFAULT_CONFIG)?;
    Ok(true)
}
