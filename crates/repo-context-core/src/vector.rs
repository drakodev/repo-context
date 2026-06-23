use crate::fs_layout::ContextHome;
use crate::{ContextError, Result};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fs;
use std::io::{ErrorKind, Read, Write};
use std::net::TcpStream;
use std::time::Duration;

#[derive(Debug, Clone)]
pub struct QdrantConfig {
    pub mode: String,
    pub url: String,
    pub collection_prefix: String,
    pub distance: String,
    pub dense_vector_size: usize,
    pub sparse_vectors: bool,
    pub collections: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct VectorConfig {
    pub enabled: bool,
    pub qdrant: QdrantConfig,
    pub embedding: EmbeddingConfig,
}

#[derive(Debug, Clone)]
pub struct EmbeddingConfig {
    pub provider: String,
    pub model: String,
    pub url: Option<String>,
    pub dimension: usize,
    pub query_prefix: String,
    pub document_prefix: String,
    pub cache_by_merkle: bool,
    pub timeout_ms: u64,
}

#[derive(Debug, Clone)]
pub struct LocalModelConfig {
    pub enabled: bool,
    pub provider: String,
    pub url: String,
    pub model: String,
    pub usage: Vec<String>,
    pub max_tokens: usize,
    pub timeout_ms: u64,
}

#[derive(Debug, Clone)]
pub struct LocalModelStatus {
    pub enabled: bool,
    pub provider: String,
    pub url: String,
    pub model: String,
    pub usage: Vec<String>,
    pub max_tokens: usize,
    pub configured: bool,
    pub probe_attempted: bool,
    pub probe_ok: bool,
    pub response_chars: Option<usize>,
    pub fallback: String,
    pub error: Option<String>,
}

#[derive(Debug, Clone)]
pub struct EmbeddingProviderStatus {
    pub provider: String,
    pub model: String,
    pub url: Option<String>,
    pub dimension: usize,
    pub active_kind: String,
    pub fallback: String,
    pub configured: bool,
    pub probe_attempted: bool,
    pub probe_ok: bool,
    pub probe_dimensions: Option<usize>,
    pub compatible_with_qdrant: bool,
    pub error: Option<String>,
}

#[derive(Debug, Clone)]
pub struct QdrantStatus {
    pub configured: bool,
    pub reachable: bool,
    pub url: String,
    pub http_status: Option<u16>,
    pub error: Option<String>,
}

#[derive(Debug, Clone)]
pub struct CollectionPlan {
    pub name: String,
    pub dense_vector_size: usize,
    pub distance: String,
    pub sparse_vectors: bool,
    pub payload_indexes: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct CollectionEnsureResult {
    pub name: String,
    pub action: String,
    pub http_status: Option<u16>,
    pub error: Option<String>,
}

#[derive(Debug, Clone)]
pub struct PayloadIndexEnsureResult {
    pub collection: String,
    pub field: String,
    pub schema: String,
    pub action: String,
    pub http_status: Option<u16>,
    pub error: Option<String>,
}

#[derive(Debug, Clone)]
pub struct VectorPoint {
    pub id: String,
    pub vector: Vec<f32>,
    pub payload: Value,
}

#[derive(Debug, Clone)]
pub struct VectorUpsertResult {
    pub collection: String,
    pub points: usize,
    pub http_status: Option<u16>,
    pub error: Option<String>,
}

#[derive(Debug, Clone)]
pub struct VectorDeleteResult {
    pub collection: String,
    pub matched_filter: Value,
    pub http_status: Option<u16>,
    pub error: Option<String>,
}

#[derive(Debug, Clone)]
pub struct VectorSearchHit {
    pub id: String,
    pub score: f64,
    pub payload: Value,
}

pub fn load_vector_config(home: &ContextHome) -> Result<VectorConfig> {
    let content = fs::read_to_string(home.config_file()).unwrap_or_default();
    let qdrant = QdrantConfig {
        mode: config_value(&content, "qdrant", "mode").unwrap_or_else(|| "managed".to_string()),
        url: config_value(&content, "qdrant", "url")
            .unwrap_or_else(|| "http://127.0.0.1:6333".to_string()),
        collection_prefix: config_value(&content, "qdrant", "collection_prefix")
            .unwrap_or_else(|| "repo_context".to_string()),
        distance: config_value(&content, "qdrant", "distance")
            .unwrap_or_else(|| "Cosine".to_string()),
        dense_vector_size: config_value(&content, "qdrant", "dense_vector_size")
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(768),
        sparse_vectors: config_value(&content, "qdrant", "sparse_vectors")
            .map(|value| value == "true")
            .unwrap_or(true),
        collections: config_array(&content, "qdrant", "collections").unwrap_or_else(|| {
            vec![
                "chunks".to_string(),
                "symbols".to_string(),
                "summaries".to_string(),
                "docs".to_string(),
            ]
        }),
    };
    let enabled = config_value(&content, "features", "vector_search")
        .map(|value| value == "true")
        .unwrap_or(true);
    let embedding = EmbeddingConfig {
        provider: config_value(&content, "embedding", "provider")
            .unwrap_or_else(|| "deterministic".to_string()),
        model: config_value(&content, "embedding", "model")
            .unwrap_or_else(|| "deterministic-hashing".to_string()),
        url: config_value(&content, "embedding", "url").filter(|value| !value.trim().is_empty()),
        dimension: config_value(&content, "embedding", "dimension")
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(qdrant.dense_vector_size),
        query_prefix: config_value(&content, "embedding", "query_prefix").unwrap_or_default(),
        document_prefix: config_value(&content, "embedding", "document_prefix").unwrap_or_default(),
        cache_by_merkle: config_value(&content, "embedding", "cache_by_merkle")
            .map(|value| value == "true")
            .unwrap_or(true),
        timeout_ms: config_value(&content, "embedding", "timeout_ms")
            .and_then(|value| value.parse::<u64>().ok())
            .unwrap_or(10_000),
    };
    Ok(VectorConfig {
        enabled,
        qdrant,
        embedding,
    })
}

pub fn load_local_model_config(home: &ContextHome) -> Result<LocalModelConfig> {
    let content = fs::read_to_string(home.config_file()).unwrap_or_default();
    Ok(LocalModelConfig {
        enabled: config_value(&content, "local_model", "enabled")
            .or_else(|| config_value(&content, "features", "local_model"))
            .map(|value| value == "true")
            .unwrap_or(false),
        provider: config_value(&content, "local_model", "provider")
            .unwrap_or_else(|| "ollama".to_string()),
        url: config_value(&content, "local_model", "url")
            .filter(|value| !value.trim().is_empty())
            .unwrap_or_else(|| "http://127.0.0.1:11434".to_string()),
        model: config_value(&content, "local_model", "model")
            .unwrap_or_else(|| "gemma-coder".to_string()),
        usage: config_array(&content, "local_model", "usage").unwrap_or_else(|| {
            vec![
                "summaries".to_string(),
                "context_rerank".to_string(),
                "semantic_labels".to_string(),
            ]
        }),
        max_tokens: config_value(&content, "local_model", "max_tokens")
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(4096),
        timeout_ms: config_value(&content, "local_model", "timeout_ms")
            .and_then(|value| value.parse::<u64>().ok())
            .unwrap_or(30_000),
    })
}

pub fn local_model_status(
    config: &LocalModelConfig,
    probe_prompt: Option<&str>,
) -> LocalModelStatus {
    let configured = !config.provider.trim().is_empty() && !config.model.trim().is_empty();
    if !config.enabled {
        return LocalModelStatus {
            enabled: false,
            provider: config.provider.clone(),
            url: config.url.clone(),
            model: config.model.clone(),
            usage: config.usage.clone(),
            max_tokens: config.max_tokens,
            configured,
            probe_attempted: false,
            probe_ok: false,
            response_chars: None,
            fallback: "extractive_summaries_and_rule_based_rerank".to_string(),
            error: Some("local_model.enabled is false".to_string()),
        };
    }
    if !configured {
        return LocalModelStatus {
            enabled: true,
            provider: config.provider.clone(),
            url: config.url.clone(),
            model: config.model.clone(),
            usage: config.usage.clone(),
            max_tokens: config.max_tokens,
            configured: false,
            probe_attempted: false,
            probe_ok: false,
            response_chars: None,
            fallback: "extractive_summaries_and_rule_based_rerank".to_string(),
            error: Some("local_model.provider and local_model.model are required".to_string()),
        };
    }

    let prompt = probe_prompt.unwrap_or("Reply with: repo-context coder layer ready");
    match local_model_generate(config, prompt) {
        Ok(response) => LocalModelStatus {
            enabled: true,
            provider: config.provider.clone(),
            url: config.url.clone(),
            model: config.model.clone(),
            usage: config.usage.clone(),
            max_tokens: config.max_tokens,
            configured: true,
            probe_attempted: true,
            probe_ok: true,
            response_chars: Some(response.chars().count()),
            fallback: "extractive_summaries_and_rule_based_rerank".to_string(),
            error: None,
        },
        Err(err) => LocalModelStatus {
            enabled: true,
            provider: config.provider.clone(),
            url: config.url.clone(),
            model: config.model.clone(),
            usage: config.usage.clone(),
            max_tokens: config.max_tokens,
            configured: true,
            probe_attempted: true,
            probe_ok: false,
            response_chars: None,
            fallback: "extractive_summaries_and_rule_based_rerank".to_string(),
            error: Some(err.to_string()),
        },
    }
}

pub fn embedding_provider_status(
    config: &VectorConfig,
    probe_text: Option<&str>,
) -> EmbeddingProviderStatus {
    let provider = config.embedding.provider.as_str();
    if provider == "deterministic" {
        return EmbeddingProviderStatus {
            provider: config.embedding.provider.clone(),
            model: config.embedding.model.clone(),
            url: config.embedding.url.clone(),
            dimension: config.embedding.dimension,
            active_kind: "deterministic_hashing_vector".to_string(),
            fallback: "deterministic_hashing_vector".to_string(),
            configured: true,
            probe_attempted: false,
            probe_ok: true,
            probe_dimensions: Some(config.embedding.dimension),
            compatible_with_qdrant: config.embedding.dimension == config.qdrant.dense_vector_size,
            error: None,
        };
    }

    let Some(url) = config.embedding.url.as_deref() else {
        return EmbeddingProviderStatus {
            provider: config.embedding.provider.clone(),
            model: config.embedding.model.clone(),
            url: config.embedding.url.clone(),
            dimension: config.embedding.dimension,
            active_kind: "external_embedding_provider".to_string(),
            fallback: "deterministic_hashing_vector".to_string(),
            configured: false,
            probe_attempted: false,
            probe_ok: false,
            probe_dimensions: None,
            compatible_with_qdrant: false,
            error: Some("embedding.url is required for non-deterministic providers".to_string()),
        };
    };

    let text = probe_text.unwrap_or("repo-context embedding probe");
    match local_embedding_probe(provider, url, &config.embedding.model, text) {
        Ok(values) => EmbeddingProviderStatus {
            provider: config.embedding.provider.clone(),
            model: config.embedding.model.clone(),
            url: config.embedding.url.clone(),
            dimension: config.embedding.dimension,
            active_kind: "external_embedding_provider".to_string(),
            fallback: "deterministic_hashing_vector".to_string(),
            configured: true,
            probe_attempted: true,
            probe_ok: true,
            probe_dimensions: Some(values.len()),
            compatible_with_qdrant: values.len() == config.qdrant.dense_vector_size,
            error: None,
        },
        Err(err) => EmbeddingProviderStatus {
            provider: config.embedding.provider.clone(),
            model: config.embedding.model.clone(),
            url: config.embedding.url.clone(),
            dimension: config.embedding.dimension,
            active_kind: "external_embedding_provider".to_string(),
            fallback: "deterministic_hashing_vector".to_string(),
            configured: true,
            probe_attempted: true,
            probe_ok: false,
            probe_dimensions: None,
            compatible_with_qdrant: false,
            error: Some(err.to_string()),
        },
    }
}

pub fn local_model_generate(config: &LocalModelConfig, prompt: &str) -> Result<String> {
    let (path, body) = match config.provider.as_str() {
        "ollama" => (
            "/api/generate".to_string(),
            json!({
                "model": config.model,
                "prompt": prompt,
                "stream": false,
                "options": {
                    "num_predict": config.max_tokens
                }
            }),
        ),
        other => {
            return Err(ContextError::InvalidArgument(format!(
                "unsupported local model provider: {other}"
            )))
        }
    };
    let response = http_request_with_body("POST", &config.url, &path, Some(&body.to_string()))?;
    if !(200..300).contains(&response.status) {
        return Err(ContextError::InvalidArgument(format!(
            "local model failed with status {}: {}",
            response.status, response.body
        )));
    }
    let value: Value = serde_json::from_str(&response.body).map_err(|err| {
        ContextError::InvalidArgument(format!("invalid local model response: {err}"))
    })?;
    value
        .get("response")
        .and_then(Value::as_str)
        .map(|value| value.to_string())
        .ok_or_else(|| {
            ContextError::InvalidArgument(
                "local model response did not contain a response string".to_string(),
            )
        })
}

pub fn qdrant_status(config: &QdrantConfig) -> QdrantStatus {
    match http_get(&config.url, "/collections") {
        Ok(status) => QdrantStatus {
            configured: true,
            reachable: (200..300).contains(&status),
            url: config.url.clone(),
            http_status: Some(status),
            error: None,
        },
        Err(err) => QdrantStatus {
            configured: true,
            reachable: false,
            url: config.url.clone(),
            http_status: None,
            error: Some(err.to_string()),
        },
    }
}

pub fn qdrant_collection_plan(config: &QdrantConfig) -> Vec<CollectionPlan> {
    config
        .collections
        .iter()
        .map(|suffix| CollectionPlan {
            name: format!("{}_{}", config.collection_prefix, suffix),
            dense_vector_size: config.dense_vector_size,
            distance: config.distance.clone(),
            sparse_vectors: config.sparse_vectors,
            payload_indexes: vec![
                "repo_id".to_string(),
                "path".to_string(),
                "language".to_string(),
                "role".to_string(),
                "symbol_kind".to_string(),
                "file_hash".to_string(),
                "root_hash".to_string(),
            ],
        })
        .collect()
}

pub fn qdrant_ensure_collections(config: &QdrantConfig) -> Vec<CollectionEnsureResult> {
    qdrant_collection_plan(config)
        .into_iter()
        .map(|collection| ensure_collection(config, &collection))
        .collect()
}

pub fn qdrant_ensure_payload_indexes(config: &QdrantConfig) -> Vec<PayloadIndexEnsureResult> {
    qdrant_collection_plan(config)
        .into_iter()
        .flat_map(|collection| {
            collection
                .payload_indexes
                .iter()
                .map(|field| ensure_payload_index(config, &collection.name, field))
                .collect::<Vec<_>>()
        })
        .collect()
}

pub fn deterministic_embedding(text: &str, dimensions: usize) -> Vec<f32> {
    let mut vector = vec![0.0f32; dimensions.max(1)];
    for token in text
        .split(|ch: char| !ch.is_ascii_alphanumeric() && ch != '_' && ch != '-')
        .filter(|token| !token.is_empty())
    {
        let mut hasher = Sha256::new();
        hasher.update(token.to_ascii_lowercase().as_bytes());
        let digest = hasher.finalize();
        let mut first = [0u8; 8];
        first.copy_from_slice(&digest[..8]);
        let mut second = [0u8; 8];
        second.copy_from_slice(&digest[8..16]);
        let index = (u64::from_le_bytes(first) as usize) % vector.len();
        let sign = if second[0] & 1 == 0 { 1.0 } else { -1.0 };
        vector[index] += sign;
    }
    let norm = vector.iter().map(|value| value * value).sum::<f32>().sqrt();
    if norm > 0.0 {
        for value in &mut vector {
            *value /= norm;
        }
    }
    vector
}

pub fn deterministic_point_id(key: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(key.as_bytes());
    let hex = format!("{:x}", hasher.finalize());
    format!(
        "{}-{}-{}-{}-{}",
        &hex[0..8],
        &hex[8..12],
        &hex[12..16],
        &hex[16..20],
        &hex[20..32]
    )
}

pub fn qdrant_upsert_points(
    config: &QdrantConfig,
    collection_suffix: &str,
    points: &[VectorPoint],
) -> VectorUpsertResult {
    let collection = format!("{}_{}", config.collection_prefix, collection_suffix);
    if points.is_empty() {
        return VectorUpsertResult {
            collection,
            points: 0,
            http_status: None,
            error: None,
        };
    }
    let path = format!("/collections/{collection}/points?wait=true");
    let body = json!({
        "points": points.iter().map(|point| {
            json!({
                "id": point.id,
                "vector": point.vector,
                "payload": point.payload
            })
        }).collect::<Vec<_>>()
    })
    .to_string();
    match http_request("PUT", &config.url, &path, Some(&body)) {
        Ok(status) if (200..300).contains(&status) => VectorUpsertResult {
            collection,
            points: points.len(),
            http_status: Some(status),
            error: None,
        },
        Ok(status) => VectorUpsertResult {
            collection,
            points: points.len(),
            http_status: Some(status),
            error: Some(format!("unexpected PUT status {status}")),
        },
        Err(err) => VectorUpsertResult {
            collection,
            points: points.len(),
            http_status: None,
            error: Some(err.to_string()),
        },
    }
}

pub fn qdrant_search(
    config: &QdrantConfig,
    collection_suffix: &str,
    vector: &[f32],
    limit: usize,
    filter: Option<Value>,
) -> Result<Vec<VectorSearchHit>> {
    let collection = format!("{}_{}", config.collection_prefix, collection_suffix);
    let path = format!("/collections/{collection}/points/search");
    let mut body = json!({
        "vector": vector,
        "limit": limit,
        "with_payload": true
    });
    if let Some(filter) = filter {
        body["filter"] = filter;
    }
    let response = http_request_with_body("POST", &config.url, &path, Some(&body.to_string()))?;
    if !(200..300).contains(&response.status) {
        return Err(ContextError::InvalidArgument(format!(
            "qdrant search failed with status {}: {}",
            response.status, response.body
        )));
    }
    let value: Value = serde_json::from_str(&response.body).map_err(|err| {
        ContextError::InvalidArgument(format!("invalid qdrant search response: {err}"))
    })?;
    let hits = value
        .get("result")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .map(|item| VectorSearchHit {
                    id: item
                        .get("id")
                        .map(|id| id.to_string().trim_matches('"').to_string())
                        .unwrap_or_default(),
                    score: item
                        .get("score")
                        .and_then(Value::as_f64)
                        .unwrap_or_default(),
                    payload: item.get("payload").cloned().unwrap_or_else(|| json!({})),
                })
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    Ok(hits)
}

pub fn qdrant_delete_by_filter(
    config: &QdrantConfig,
    collection_suffix: &str,
    filter: Value,
) -> VectorDeleteResult {
    let collection = format!("{}_{}", config.collection_prefix, collection_suffix);
    let path = format!("/collections/{collection}/points/delete?wait=true");
    let body = json!({ "filter": filter }).to_string();
    match http_request("POST", &config.url, &path, Some(&body)) {
        Ok(status) if (200..300).contains(&status) => VectorDeleteResult {
            collection,
            matched_filter: serde_json::from_str(&body).unwrap_or_else(|_| json!({})),
            http_status: Some(status),
            error: None,
        },
        Ok(status) => VectorDeleteResult {
            collection,
            matched_filter: serde_json::from_str(&body).unwrap_or_else(|_| json!({})),
            http_status: Some(status),
            error: Some(format!("unexpected DELETE status {status}")),
        },
        Err(err) => VectorDeleteResult {
            collection,
            matched_filter: serde_json::from_str(&body).unwrap_or_else(|_| json!({})),
            http_status: None,
            error: Some(err.to_string()),
        },
    }
}

pub fn local_embedding_probe(
    provider: &str,
    url: &str,
    model: &str,
    text: &str,
) -> Result<Vec<f32>> {
    let (path, body) = match provider {
        "ollama" => (
            "/api/embeddings".to_string(),
            json!({
                "model": model,
                "prompt": text
            }),
        ),
        "openai_compatible" => (
            "/v1/embeddings".to_string(),
            json!({
                "model": model,
                "input": text
            }),
        ),
        other => {
            return Err(ContextError::InvalidArgument(format!(
                "unsupported embedding provider: {other}"
            )))
        }
    };
    let response = http_request_with_body("POST", url, &path, Some(&body.to_string()))?;
    if !(200..300).contains(&response.status) {
        return Err(ContextError::InvalidArgument(format!(
            "embedding provider failed with status {}: {}",
            response.status, response.body
        )));
    }
    let value: Value = serde_json::from_str(&response.body).map_err(|err| {
        ContextError::InvalidArgument(format!("invalid embedding response: {err}"))
    })?;
    let embedding = if provider == "ollama" {
        value.get("embedding").and_then(Value::as_array)
    } else {
        value.pointer("/data/0/embedding").and_then(Value::as_array)
    };
    let Some(values) = embedding else {
        return Err(ContextError::InvalidArgument(
            "embedding response did not contain an embedding vector".to_string(),
        ));
    };
    Ok(values
        .iter()
        .filter_map(Value::as_f64)
        .map(|value| value as f32)
        .collect())
}

pub fn local_embedding_batch(
    provider: &str,
    url: &str,
    model: &str,
    texts: &[String],
) -> Result<Vec<Vec<f32>>> {
    if texts.is_empty() {
        return Ok(Vec::new());
    }
    if provider != "openai_compatible" {
        return Err(ContextError::InvalidArgument(format!(
            "batch embeddings are not supported for provider: {provider}"
        )));
    }
    let body = json!({
        "model": model,
        "input": texts
    });
    let response = http_request_with_body("POST", url, "/v1/embeddings", Some(&body.to_string()))?;
    if !(200..300).contains(&response.status) {
        return Err(ContextError::InvalidArgument(format!(
            "embedding provider batch failed with status {}: {}",
            response.status, response.body
        )));
    }
    let value: Value = serde_json::from_str(&response.body).map_err(|err| {
        ContextError::InvalidArgument(format!("invalid embedding batch response: {err}"))
    })?;
    let Some(items) = value.get("data").and_then(Value::as_array) else {
        return Err(ContextError::InvalidArgument(
            "embedding batch response did not contain a data array".to_string(),
        ));
    };
    if items.len() != texts.len() {
        return Err(ContextError::InvalidArgument(format!(
            "embedding batch returned {} vectors for {} inputs",
            items.len(),
            texts.len()
        )));
    }
    let mut indexed = items
        .iter()
        .enumerate()
        .map(|(position, item)| {
            let index = item
                .get("index")
                .and_then(Value::as_u64)
                .map(|value| value as usize)
                .unwrap_or(position);
            let Some(values) = item.get("embedding").and_then(Value::as_array) else {
                return Err(ContextError::InvalidArgument(
                    "embedding batch item did not contain an embedding vector".to_string(),
                ));
            };
            let vector = values
                .iter()
                .filter_map(Value::as_f64)
                .map(|value| value as f32)
                .collect::<Vec<_>>();
            Ok((index, vector))
        })
        .collect::<Result<Vec<_>>>()?;
    indexed.sort_by_key(|(index, _)| *index);
    Ok(indexed.into_iter().map(|(_, vector)| vector).collect())
}

fn ensure_collection(config: &QdrantConfig, collection: &CollectionPlan) -> CollectionEnsureResult {
    let path = format!("/collections/{}", collection.name);
    match http_request("GET", &config.url, &path, None) {
        Ok(200) => {
            return CollectionEnsureResult {
                name: collection.name.clone(),
                action: "exists".to_string(),
                http_status: Some(200),
                error: None,
            }
        }
        Ok(404) => {}
        Ok(status) => {
            return CollectionEnsureResult {
                name: collection.name.clone(),
                action: "check_failed".to_string(),
                http_status: Some(status),
                error: Some(format!("unexpected GET status {status}")),
            }
        }
        Err(err) => {
            return CollectionEnsureResult {
                name: collection.name.clone(),
                action: "check_failed".to_string(),
                http_status: None,
                error: Some(err.to_string()),
            }
        }
    }

    let sparse = if collection.sparse_vectors {
        r#","sparse_vectors":{"text":{}}"#
    } else {
        ""
    };
    let body = format!(
        r#"{{"vectors":{{"size":{},"distance":"{}"}}{sparse}}}"#,
        collection.dense_vector_size, collection.distance
    );
    match http_request("PUT", &config.url, &path, Some(&body)) {
        Ok(status) if (200..300).contains(&status) => CollectionEnsureResult {
            name: collection.name.clone(),
            action: "created".to_string(),
            http_status: Some(status),
            error: None,
        },
        Ok(status) => CollectionEnsureResult {
            name: collection.name.clone(),
            action: "create_failed".to_string(),
            http_status: Some(status),
            error: Some(format!("unexpected PUT status {status}")),
        },
        Err(err) => CollectionEnsureResult {
            name: collection.name.clone(),
            action: "create_failed".to_string(),
            http_status: None,
            error: Some(err.to_string()),
        },
    }
}

fn ensure_payload_index(
    config: &QdrantConfig,
    collection: &str,
    field: &str,
) -> PayloadIndexEnsureResult {
    let schema = payload_index_schema(field).to_string();
    let path = format!("/collections/{collection}/index");
    let body = format!(r#"{{"field_name":"{field}","field_schema":"{schema}"}}"#);
    match http_request("PUT", &config.url, &path, Some(&body)) {
        Ok(status) if (200..300).contains(&status) => PayloadIndexEnsureResult {
            collection: collection.to_string(),
            field: field.to_string(),
            schema,
            action: "ensured".to_string(),
            http_status: Some(status),
            error: None,
        },
        Ok(status) => PayloadIndexEnsureResult {
            collection: collection.to_string(),
            field: field.to_string(),
            schema,
            action: "ensure_failed".to_string(),
            http_status: Some(status),
            error: Some(format!("unexpected PUT status {status}")),
        },
        Err(err) => PayloadIndexEnsureResult {
            collection: collection.to_string(),
            field: field.to_string(),
            schema,
            action: "ensure_failed".to_string(),
            http_status: None,
            error: Some(err.to_string()),
        },
    }
}

fn payload_index_schema(field: &str) -> &'static str {
    match field {
        "line_start" | "line_end" | "token_estimate" => "integer",
        _ => "keyword",
    }
}

fn http_get(url: &str, path: &str) -> Result<u16> {
    http_request("GET", url, path, None)
}

fn http_request(method: &str, url: &str, path: &str, body: Option<&str>) -> Result<u16> {
    Ok(http_request_with_body(method, url, path, body)?.status)
}

#[derive(Debug, Clone)]
struct HttpResponse {
    status: u16,
    body: String,
}

fn http_request_with_body(
    method: &str,
    url: &str,
    path: &str,
    body: Option<&str>,
) -> Result<HttpResponse> {
    let (host, port) = parse_http_url(url)?;
    let mut stream = TcpStream::connect((host.as_str(), port))?;
    stream.set_read_timeout(Some(Duration::from_millis(1200)))?;
    stream.set_write_timeout(Some(Duration::from_millis(1200)))?;
    let request = if let Some(body) = body {
        format!(
            "{method} {path} HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\nAccept: application/json\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        )
    } else {
        format!(
            "{method} {path} HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\nAccept: application/json\r\n\r\n"
        )
    };
    stream.write_all(request.as_bytes())?;
    let mut response_bytes = Vec::new();
    let mut buffer = [0u8; 4096];
    loop {
        match stream.read(&mut buffer) {
            Ok(0) => break,
            Ok(count) => response_bytes.extend_from_slice(&buffer[..count]),
            Err(err)
                if matches!(
                    err.kind(),
                    ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted
                ) && !response_bytes.is_empty() =>
            {
                break;
            }
            Err(err) => return Err(err.into()),
        }
    }
    let response = String::from_utf8_lossy(&response_bytes);
    let status = response
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| code.parse::<u16>().ok())
        .ok_or_else(|| ContextError::InvalidArgument("invalid qdrant HTTP response".to_string()))?;
    let body = response
        .split_once("\r\n\r\n")
        .map(|(_, body)| body.to_string())
        .unwrap_or_default();
    Ok(HttpResponse { status, body })
}

fn parse_http_url(url: &str) -> Result<(String, u16)> {
    let without_scheme = url.strip_prefix("http://").ok_or_else(|| {
        ContextError::InvalidArgument(
            "only http:// qdrant urls are supported in the lightweight status client".to_string(),
        )
    })?;
    let host_port = without_scheme.split('/').next().unwrap_or(without_scheme);
    let (host, port) = if let Some((host, port)) = host_port.rsplit_once(':') {
        let port = port
            .parse::<u16>()
            .map_err(|_| ContextError::InvalidArgument(format!("invalid qdrant port: {port}")))?;
        (host.to_string(), port)
    } else {
        (host_port.to_string(), 6333)
    };
    Ok((host, port))
}

fn config_value(content: &str, section: &str, key: &str) -> Option<String> {
    let mut in_section = false;
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            in_section = trimmed == format!("[{section}]");
            continue;
        }
        if !in_section {
            continue;
        }
        let (left, right) = trimmed.split_once('=')?;
        if left.trim() != key {
            continue;
        }
        return Some(right.trim().trim_matches('"').to_string());
    }
    None
}

fn config_array(content: &str, section: &str, key: &str) -> Option<Vec<String>> {
    let value = config_value(content, section, key)?;
    let inner = value.trim().trim_start_matches('[').trim_end_matches(']');
    let values = inner
        .split(',')
        .map(|item| item.trim().trim_matches('"').to_string())
        .filter(|item| !item.is_empty())
        .collect::<Vec<_>>();
    Some(values)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_config(provider: &str, dimension: usize, qdrant_dimension: usize) -> VectorConfig {
        VectorConfig {
            enabled: true,
            qdrant: QdrantConfig {
                mode: "managed".to_string(),
                url: "http://127.0.0.1:6333".to_string(),
                collection_prefix: "repo_context".to_string(),
                distance: "Cosine".to_string(),
                dense_vector_size: qdrant_dimension,
                sparse_vectors: true,
                collections: vec![
                    "chunks".to_string(),
                    "symbols".to_string(),
                    "summaries".to_string(),
                ],
            },
            embedding: EmbeddingConfig {
                provider: provider.to_string(),
                model: "test-model".to_string(),
                url: None,
                dimension,
                query_prefix: String::new(),
                document_prefix: String::new(),
                cache_by_merkle: true,
                timeout_ms: 10_000,
            },
        }
    }

    #[test]
    fn deterministic_embedding_status_is_qdrant_compatible() {
        let config = test_config("deterministic", 768, 768);
        let status = embedding_provider_status(&config, None);

        assert!(status.configured);
        assert!(status.probe_ok);
        assert!(!status.probe_attempted);
        assert!(status.compatible_with_qdrant);
        assert_eq!(status.active_kind, "deterministic_hashing_vector");
        assert_eq!(status.fallback, "deterministic_hashing_vector");
        assert_eq!(status.probe_dimensions, Some(768));
    }

    #[test]
    fn deterministic_embedding_status_detects_dimension_mismatch() {
        let config = test_config("deterministic", 1024, 768);
        let status = embedding_provider_status(&config, None);

        assert!(status.configured);
        assert!(status.probe_ok);
        assert!(!status.compatible_with_qdrant);
        assert_eq!(status.probe_dimensions, Some(1024));
    }

    #[test]
    fn external_embedding_without_url_is_not_configured() {
        let config = test_config("openai_compatible", 768, 768);
        let status = embedding_provider_status(&config, None);

        assert!(!status.configured);
        assert!(!status.probe_ok);
        assert!(!status.probe_attempted);
        assert_eq!(status.fallback, "deterministic_hashing_vector");
        assert!(status
            .error
            .as_deref()
            .unwrap_or_default()
            .contains("embedding.url"));
    }

    #[test]
    fn disabled_local_model_status_uses_rule_based_fallback() {
        let config = LocalModelConfig {
            enabled: false,
            provider: "ollama".to_string(),
            url: "http://127.0.0.1:11434".to_string(),
            model: "gemma-coder".to_string(),
            usage: vec!["summaries".to_string()],
            max_tokens: 4096,
            timeout_ms: 30_000,
        };
        let status = local_model_status(&config, None);

        assert!(!status.enabled);
        assert!(!status.probe_attempted);
        assert!(!status.probe_ok);
        assert_eq!(
            status.fallback,
            "extractive_summaries_and_rule_based_rerank"
        );
        assert!(status
            .error
            .as_deref()
            .unwrap_or_default()
            .contains("local_model.enabled"));
    }

    #[test]
    fn unsupported_local_model_provider_is_reported() {
        let config = LocalModelConfig {
            enabled: true,
            provider: "vibethinker".to_string(),
            url: "http://127.0.0.1:11434".to_string(),
            model: "vibethinker".to_string(),
            usage: vec!["reasoning".to_string()],
            max_tokens: 4096,
            timeout_ms: 30_000,
        };
        let status = local_model_status(&config, Some("probe"));

        assert!(status.enabled);
        assert!(status.probe_attempted);
        assert!(!status.probe_ok);
        assert!(status
            .error
            .as_deref()
            .unwrap_or_default()
            .contains("unsupported local model provider"));
    }

    #[test]
    fn embedding_batch_rejects_non_batch_provider() {
        let result = local_embedding_batch(
            "ollama",
            "http://127.0.0.1:11434",
            "model",
            &["one".to_string(), "two".to_string()],
        );
        assert!(result.is_err());
        assert!(result
            .unwrap_err()
            .to_string()
            .contains("batch embeddings are not supported"));
    }
}
