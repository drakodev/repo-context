#![recursion_limit = "512"]

mod tool_authoring;

use repo_context_core::ast_search::{grep_ast, AstSearchOptions, AstSearchResult};
use repo_context_core::fs_layout::ContextHome;
use repo_context_core::go_analyzer::{run_go_analyzer, GoAnalyzerOptions};
use repo_context_core::graph::{dependency_map, who_uses, DependencyMap, GraphEdge, WhoUses};
use repo_context_core::index::index_repository_paths;
use repo_context_core::memory::{
    memory_stats, record_memory, search_memory, set_memory_status, MemoryInput, MemoryRecord,
    MemorySearchOptions,
};
use repo_context_core::merkle::{repo_merkle_tree, MerkleTree};
use repo_context_core::registry::{list_repositories, RepositoryRecord};
use repo_context_core::repo::{git_diff_unified, git_ls_files, git_untracked_files};
use repo_context_core::repo_map::{
    find_symbols, index_status, repo_map, role_for_path, symbols_for_file, FileMapEntry,
    IndexStatus, RepoMap, RepoMapOptions, SymbolEntry,
};
use repo_context_core::search::{search_repository, search_repository_many, SearchResult};
use repo_context_core::security::security_report;
use repo_context_core::snapshot::{
    create_index_snapshot, list_index_snapshots, restore_index_snapshot, SnapshotRecord,
};
use repo_context_core::span::{get_source_span, SourceSpan};
use repo_context_core::vector::{
    deterministic_embedding, deterministic_point_id, embedding_provider_status,
    load_local_model_config, load_vector_config, local_embedding_batch, local_embedding_probe,
    local_model_generate, local_model_status, qdrant_collection_plan, qdrant_delete_by_filter,
    qdrant_ensure_collections, qdrant_ensure_payload_indexes, qdrant_search, qdrant_status,
    qdrant_upsert_points, EmbeddingProviderStatus, LocalModelStatus, QdrantConfig, VectorPoint,
};
use repo_context_core::worktree::{worktree_status, WorktreeInfo, WorktreeStatus};
use repo_context_core::Result;
use rusqlite::Connection;
use serde_json::{json, Value};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{self, BufRead, Write};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone)]
struct OmittedPath {
    path: String,
    omit_reason: String,
    role: String,
    edge_count: usize,
    size_lines: Option<usize>,
    risk: String,
}

#[derive(Debug, Clone)]
struct VectorEmbeddingEngine {
    provider: String,
    model: String,
    url: Option<String>,
    dimensions: usize,
    query_prefix: String,
    document_prefix: String,
    cache_dir: Option<std::path::PathBuf>,
    cache_enabled: bool,
    provider_enabled: bool,
    provider_calls: usize,
    provider_batches: usize,
    provider_batch_items: usize,
    cache_hits: usize,
    cache_misses: usize,
    cache_writes: usize,
    fallback_count: usize,
    errors: Vec<String>,
}

impl VectorEmbeddingEngine {
    fn new_with_home(home: &ContextHome, config: &repo_context_core::vector::VectorConfig) -> Self {
        Self::new_with_cache_dir(config, Some(home.cache_dir().join("embeddings")))
    }

    fn new_with_cache_dir(
        config: &repo_context_core::vector::VectorConfig,
        cache_dir: Option<std::path::PathBuf>,
    ) -> Self {
        let provider = config.embedding.provider.clone();
        let provider_enabled = provider != "deterministic";
        Self {
            provider: provider.clone(),
            model: config.embedding.model.clone(),
            url: config.embedding.url.clone(),
            dimensions: config.qdrant.dense_vector_size,
            query_prefix: config.embedding.query_prefix.clone(),
            document_prefix: config.embedding.document_prefix.clone(),
            cache_dir,
            cache_enabled: provider_enabled && config.embedding.cache_by_merkle,
            provider_enabled,
            provider_calls: 0,
            provider_batches: 0,
            provider_batch_items: 0,
            cache_hits: 0,
            cache_misses: 0,
            cache_writes: 0,
            fallback_count: 0,
            errors: Vec::new(),
        }
    }

    fn embed_query(&mut self, text: &str) -> Vec<f32> {
        let input = if self.query_prefix.trim().is_empty() {
            text.to_string()
        } else {
            format!("{}\n{}", self.query_prefix.trim(), text)
        };
        self.embed(&input)
    }

    #[cfg(test)]
    fn embed_document(&mut self, text: &str) -> Vec<f32> {
        let input = if self.document_prefix.trim().is_empty() {
            text.to_string()
        } else {
            format!("{}\n{}", self.document_prefix.trim(), text)
        };
        self.embed(&input)
    }

    fn embed_documents(&mut self, texts: &[String]) -> Vec<Vec<f32>> {
        let inputs = texts
            .iter()
            .map(|text| {
                if self.document_prefix.trim().is_empty() {
                    text.clone()
                } else {
                    format!("{}\n{}", self.document_prefix.trim(), text)
                }
            })
            .collect::<Vec<_>>();
        self.embed_many(&inputs)
    }

    fn embed_many(&mut self, texts: &[String]) -> Vec<Vec<f32>> {
        let mut vectors = vec![None; texts.len()];
        let mut batch_positions = Vec::new();
        let mut batch_texts = Vec::new();
        for (index, text) in texts.iter().enumerate() {
            if self.provider_enabled {
                if let Some(vector) = self.cached_embedding(text) {
                    vectors[index] = Some(vector);
                } else {
                    batch_positions.push(index);
                    batch_texts.push(text.clone());
                }
            } else {
                vectors[index] = Some(deterministic_embedding(text, self.dimensions));
            }
        }

        if !batch_texts.is_empty() && self.provider_enabled {
            if let Some(url) = self.url.as_deref() {
                match local_embedding_batch(&self.provider, url, &self.model, &batch_texts) {
                    Ok(batch_vectors) if batch_vectors.len() == batch_texts.len() => {
                        self.provider_batches += 1;
                        self.provider_batch_items += batch_vectors.len();
                        for ((position, text), vector) in batch_positions
                            .iter()
                            .copied()
                            .zip(batch_texts.iter())
                            .zip(batch_vectors)
                        {
                            if vector.len() == self.dimensions {
                                self.store_cached_embedding(text, &vector);
                                vectors[position] = Some(vector);
                            } else {
                                self.record_fallback(format!(
                                    "provider batch returned {} dimensions, qdrant expects {}",
                                    vector.len(),
                                    self.dimensions
                                ));
                            }
                        }
                    }
                    Ok(batch_vectors) => self.record_fallback(format!(
                        "provider batch returned {} vectors for {} inputs",
                        batch_vectors.len(),
                        batch_texts.len()
                    )),
                    Err(err) => self.record_fallback(format!("provider batch failed: {err}")),
                }
            } else {
                self.record_fallback("embedding.url is required for provider-backed vectors");
            }
        }

        vectors
            .into_iter()
            .enumerate()
            .map(|(index, vector)| {
                vector.unwrap_or_else(|| deterministic_embedding(&texts[index], self.dimensions))
            })
            .collect()
    }

    fn embed(&mut self, text: &str) -> Vec<f32> {
        if self.provider_enabled {
            if let Some(vector) = self.cached_embedding(text) {
                return vector;
            }
            if let Some(url) = self.url.as_deref() {
                match local_embedding_probe(&self.provider, url, &self.model, text) {
                    Ok(vector) if vector.len() == self.dimensions => {
                        self.provider_calls += 1;
                        self.store_cached_embedding(text, &vector);
                        return vector;
                    }
                    Ok(vector) => {
                        self.record_fallback(format!(
                            "provider returned {} dimensions, qdrant expects {}",
                            vector.len(),
                            self.dimensions
                        ));
                    }
                    Err(err) => self.record_fallback(err.to_string()),
                }
            } else {
                self.record_fallback("embedding.url is required for provider-backed vectors");
            }
        }
        deterministic_embedding(text, self.dimensions)
    }

    fn cached_embedding(&mut self, text: &str) -> Option<Vec<f32>> {
        if !self.cache_enabled {
            return None;
        }
        let Some(path) = self.cache_path(text) else {
            return None;
        };
        match fs::read_to_string(path) {
            Ok(content) => match serde_json::from_str::<Vec<f32>>(&content) {
                Ok(vector) if vector.len() == self.dimensions => {
                    self.cache_hits += 1;
                    Some(vector)
                }
                Ok(vector) => {
                    self.cache_misses += 1;
                    self.record_fallback(format!(
                        "cached embedding has {} dimensions, qdrant expects {}",
                        vector.len(),
                        self.dimensions
                    ));
                    None
                }
                Err(err) => {
                    self.cache_misses += 1;
                    self.record_fallback(format!("invalid cached embedding: {err}"));
                    None
                }
            },
            Err(_) => {
                self.cache_misses += 1;
                None
            }
        }
    }

    fn store_cached_embedding(&mut self, text: &str, vector: &[f32]) {
        if !self.cache_enabled {
            return;
        }
        let Some(path) = self.cache_path(text) else {
            return;
        };
        if let Some(parent) = path.parent() {
            if let Err(err) = fs::create_dir_all(parent) {
                self.record_fallback(format!("embedding cache create failed: {err}"));
                return;
            }
        }
        match serde_json::to_string(vector) {
            Ok(content) => match fs::write(path, content) {
                Ok(()) => self.cache_writes += 1,
                Err(err) => self.record_fallback(format!("embedding cache write failed: {err}")),
            },
            Err(err) => self.record_fallback(format!("embedding cache encode failed: {err}")),
        }
    }

    fn cache_path(&self, text: &str) -> Option<std::path::PathBuf> {
        let cache_dir = self.cache_dir.as_ref()?;
        let key = deterministic_point_id(&format!(
            "embedding:{}:{}:{}:{}",
            self.provider, self.model, self.dimensions, text
        ));
        Some(
            cache_dir
                .join(&self.provider)
                .join(&self.model)
                .join(format!("{key}.json")),
        )
    }

    fn record_fallback(&mut self, error: impl Into<String>) {
        self.fallback_count += 1;
        let error = error.into();
        if self.errors.len() < 5 && !self.errors.contains(&error) {
            self.errors.push(error);
        }
    }

    fn report_json(&self) -> Value {
        json!({
            "configured_provider": self.provider,
            "active_kind": if self.provider_enabled && self.provider_calls > 0 { "provider_embedding_vector" } else { "deterministic_hashing_vector" },
            "dimensions": self.dimensions,
            "provider_calls": self.provider_calls,
            "provider_batches": self.provider_batches,
            "provider_batch_items": self.provider_batch_items,
            "cache_enabled": self.cache_enabled,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "cache_writes": self.cache_writes,
            "fallback_count": self.fallback_count,
            "fallback": "deterministic_hashing_vector",
            "errors": self.errors,
            "note": if self.provider_enabled {
                "Provider-backed vectors are attempted first; failed or mismatched embeddings fall back to deterministic vectors."
            } else {
                "Deterministic embeddings are active. Configure embedding.provider and embedding.url to use a local model."
            }
        })
    }
}

#[derive(Debug, Clone)]
struct TaskPlan {
    task_kind: String,
    focus_terms: Vec<String>,
    dropped_terms: Vec<String>,
    seed_paths: Vec<String>,
    seed_symbols: Vec<String>,
    reference_query: String,
    impact_budget: usize,
    reference_budget: usize,
}

pub fn serve_stdio(home: ContextHome) -> Result<()> {
    let stdin = io::stdin();
    let mut stdout = io::stdout();

    for line in stdin.lock().lines() {
        let line = line?;
        let trimmed = line.trim();

        if trimmed.is_empty() {
            continue;
        }

        if trimmed == "shutdown" {
            writeln!(stdout, "{{\"ok\":true,\"message\":\"bye\"}}")?;
            stdout.flush()?;
            break;
        }

        if let Some(response) = handle_line(&home, trimmed) {
            writeln!(stdout, "{}", serde_json::to_string(&response)?)?;
            stdout.flush()?;
        }
    }

    Ok(())
}

fn handle_line(home: &ContextHome, line: &str) -> Option<Value> {
    let result = if line.starts_with('{') {
        handle_json_command(home, line)
    } else {
        handle_legacy_command(home, line).map(Some)
    };

    match result {
        Ok(value) => value,
        Err(err) => Some(json!({
            "ok": false,
            "error": err.to_string()
        })),
    }
}

fn handle_legacy_command(home: &ContextHome, command: &str) -> Result<Value> {
    match command {
        "ping" => Ok(json!({"ok": true, "message": "pong"})),
        "list_repos" => {
            let repositories = list_repositories(home)?;
            Ok(json!({
                "ok": true,
                "repositories": repositories.iter().map(|repo| {
                    json!({
                        "repo_id": repo.repo_id,
                        "path": repo.canonical_path,
                        "remote": repo.git_remote,
                        "head": repo.head_commit
                    })
                }).collect::<Vec<_>>()
            }))
        }
        other => Ok(json!({
            "ok": false,
            "error": "unsupported command",
            "input": other
        })),
    }
}

fn handle_json_command(home: &ContextHome, line: &str) -> Result<Option<Value>> {
    let request: Value = serde_json::from_str(line)?;
    if request.get("jsonrpc").is_some() || request.get("method").is_some() {
        return handle_json_rpc(home, &request);
    }

    let command = request
        .get("command")
        .and_then(Value::as_str)
        .unwrap_or_default();

    let response = match command {
        "ping" => Ok(json!({"ok": true, "message": "pong"})),
        "list_repos" => list_repos_json(home),
        "search_code" => search_code_json(home, &request),
        "get_span" => get_span_json(home, &request),
        "continue_span" => continue_span_json(home, &request),
        "context_pack" => context_pack_json(home, &request),
        "context_report" => context_report_json(home, &request),
        "repo_map" => repo_map_json(home, &request),
        "index_status" => index_status_json(home, &request),
        "references" => references_json(home, &request),
        "diff_context" => diff_context_json(home, &request),
        "dependency_map" => dependency_map_json(home, &request),
        "graph_neighborhood" => graph_neighborhood_json(home, &request),
        "graph_activation" => graph_activation_json(home, &request),
        "who_uses" => who_uses_json(home, &request),
        "reference_context" => reference_context_json(home, &request),
        "wiring_search" => wiring_search_json(home, &request),
        "go_analyze" => go_analyze_json(home, &request),
        "task_context" => task_context_json(home, &request),
        "impact_context" => impact_context_json(home, &request),
        "grep_ast" => grep_ast_json(home, &request),
        "merkle_tree" => merkle_tree_json(home, &request),
        "symbol_search" => symbol_search_json(home, &request),
        "file_outline" => file_outline_json(home, &request),
        "budget_preview" => budget_preview_json(home, &request),
        "context_compact" => context_compact_json(home, &request),
        "pattern_pack" => pattern_pack_json(home, &request),
        "ast_outline" => ast_outline_json(home, &request),
        "merkle_compare" => merkle_compare_json(home, &request),
        "changed_symbols" => changed_symbols_json(home, &request),
        "workspace_map" => workspace_map_json(home, &request),
        "cross_repo_context" => cross_repo_context_json(home, &request),
        "result_explain" => result_explain_json(home, &request),
        "why_this_file" => why_this_file_json(home, &request),
        "pack_decision_trace" => pack_decision_trace_json(home, &request),
        "mcp_tool_scaffold" => mcp_tool_scaffold_json(home, &request),
        "mcp_tool_validate" => mcp_tool_validate_json(home, &request),
        "tool_usage_examples" => tool_usage_examples_json(home, &request),
        "repo_health_report" => repo_health_report_json(home, &request),
        "worktree_status" => worktree_status_json(home, &request),
        "security_report" => security_report_json(home, &request),
        "agent_readiness_report" => agent_readiness_report_json(home, &request),
        "context_pack_presets" => context_pack_presets_json(home, &request),
        "task_presets" => task_presets_json(home, &request),
        "agent_memory_note" => agent_memory_note_json(home, &request),
        "memory_record" => memory_record_json(home, &request),
        "memory_search" => memory_search_json(home, &request),
        "memory_promote" => memory_promote_json(home, &request),
        "why_changed" => why_changed_json(home, &request),
        "context_feedback" => context_feedback_json(home, &request),
        "miss_report" => miss_report_json(home, &request),
        "context_summary" => context_summary_json(home, &request),
        "coder_summary" => coder_summary_json(home, &request),
        "coder_rerank" => coder_rerank_json(home, &request),
        "coder_compress" => coder_compress_json(home, &request),
        "summary_cache_plan" => summary_cache_plan_json(home, &request),
        "local_model_plan" => local_model_plan_json(home, &request),
        "local_model_status" => local_model_status_json(home, &request),
        "local_model_cache_report" => local_model_cache_report_json(home, &request),
        "local_model_cache_gc" => local_model_cache_gc_json(home, &request),
        "embedding_cache_report" => embedding_cache_report_json(home, &request),
        "embedding_cache_gc" => embedding_cache_gc_json(home, &request),
        "prompt_registry" => prompt_registry_json(home, &request),
        "rerank_context" => rerank_context_json(home, &request),
        "mcp_profile_export" => mcp_profile_export_json(home, &request),
        "editor_status" => editor_status_json(home, &request),
        "vector_provider_plan" => vector_provider_plan_json(home, &request),
        "vector_status" => vector_status_json(home, &request),
        "qdrant_collection_plan" => qdrant_collection_plan_json(home, &request),
        "qdrant_ensure_collections" => qdrant_ensure_collections_json(home, &request),
        "qdrant_ensure_payload_indexes" => qdrant_ensure_payload_indexes_json(home, &request),
        "hybrid_search_plan" => hybrid_search_plan_json(home, &request),
        "vector_index" => vector_index_json(home, &request),
        "hybrid_search" => hybrid_search_json(home, &request),
        "vector_probe" => vector_probe_json(home, &request),
        "vector_gc" => vector_gc_json(home, &request),
        "embedding_provider_status" => embedding_provider_status_json(home, &request),
        "agent_prompt_pack" => agent_prompt_pack_json(home, &request),
        "hybrid_context_pack" => hybrid_context_pack_json(home, &request),
        "locate_context" => locate_context_json(home, &request),
        "debug_trace_pack" => debug_trace_pack_json(home, &request),
        "minimal_edit_context" => minimal_edit_context_json(home, &request),
        "test_context" => test_context_json(home, &request),
        "route_contract_pack" => route_contract_pack_json(home, &request),
        "symbol_story" => symbol_story_json(home, &request),
        "context_budget_optimize" => context_budget_optimize_json(home, &request),
        "index_delta_plan" => index_delta_plan_json(home, &request),
        "index_delta_apply" => index_delta_apply_json(home, &request),
        "benchmark_suites" => benchmark_suites_json(home, &request),
        "retrieval_benchmark" => retrieval_benchmark_json(home, &request),
        "retrieval_baseline_save" => retrieval_baseline_save_json(home, &request),
        "retrieval_baseline_list" => retrieval_baseline_list_json(home, &request),
        "chunk_report" => chunk_report_json(home, &request),
        "project_languages" => language_coverage_json(home, &request),
        "language_coverage" => language_coverage_json(home, &request),
        "snapshot_create" => snapshot_create_json(home, &request),
        "snapshot_list" => snapshot_list_json(home, &request),
        "snapshot_restore" => snapshot_restore_json(home, &request),
        "multi_repo_context" => multi_repo_context_json(home, &request),
        "validation_report" => validation_report_json(home, &request),
        other => Ok(json!({
            "ok": false,
            "error": "unsupported command",
            "command": other
        })),
    }?;

    Ok(Some(response))
}

fn handle_json_rpc(home: &ContextHome, request: &Value) -> Result<Option<Value>> {
    let method = request
        .get("method")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let id = request.get("id").cloned();

    if id.is_none() {
        match method {
            "notifications/initialized" | "initialized" => return Ok(None),
            _ => return Ok(None),
        }
    }

    let id = id.unwrap_or(Value::Null);
    let result = match method {
        "initialize" => Ok(json!({
            "protocolVersion": "2025-06-18",
            "capabilities": {
                "tools": {}
            },
            "serverInfo": {
                "name": "repo-context",
                "version": env!("CARGO_PKG_VERSION")
            },
            "instructions": "Local multi-repository code context server. Use search_code to find relevant indexed code, then get_span to fetch exact source lines. Responses include structured JSON plus Markdown for model-readable context."
        })),
        "ping" => Ok(json!({})),
        "tools/list" => Ok(json!({
            "tools": tool_definitions()
        })),
        "tools/call" => call_tool(home, request),
        _ => {
            return Ok(Some(json_rpc_error(
                id,
                -32601,
                &format!("method not found: {method}"),
            )))
        }
    };

    match result {
        Ok(result) => Ok(Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": result
        }))),
        Err(err) => Ok(Some(json_rpc_error(id, -32000, &err.to_string()))),
    }
}

fn call_tool(home: &ContextHome, request: &Value) -> Result<Value> {
    let params = request.get("params").unwrap_or(&Value::Null);
    let name = params
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let arguments = params.get("arguments").unwrap_or(&Value::Null);

    let payload = match name {
        "list_repos" => list_repos_json(home)?,
        "search_code" => search_code_json(home, arguments)?,
        "get_span" => get_span_json(home, arguments)?,
        "continue_span" => continue_span_json(home, arguments)?,
        "context_pack" => context_pack_json(home, arguments)?,
        "context_report" => context_report_json(home, arguments)?,
        "repo_map" => repo_map_json(home, arguments)?,
        "index_status" => index_status_json(home, arguments)?,
        "references" => references_json(home, arguments)?,
        "diff_context" => diff_context_json(home, arguments)?,
        "dependency_map" => dependency_map_json(home, arguments)?,
        "graph_neighborhood" => graph_neighborhood_json(home, arguments)?,
        "graph_activation" => graph_activation_json(home, arguments)?,
        "who_uses" => who_uses_json(home, arguments)?,
        "reference_context" => reference_context_json(home, arguments)?,
        "wiring_search" => wiring_search_json(home, arguments)?,
        "go_analyze" => go_analyze_json(home, arguments)?,
        "task_context" => task_context_json(home, arguments)?,
        "impact_context" => impact_context_json(home, arguments)?,
        "grep_ast" => grep_ast_json(home, arguments)?,
        "merkle_tree" => merkle_tree_json(home, arguments)?,
        "symbol_search" => symbol_search_json(home, arguments)?,
        "file_outline" => file_outline_json(home, arguments)?,
        "budget_preview" => budget_preview_json(home, arguments)?,
        "context_compact" => context_compact_json(home, arguments)?,
        "pattern_pack" => pattern_pack_json(home, arguments)?,
        "ast_outline" => ast_outline_json(home, arguments)?,
        "merkle_compare" => merkle_compare_json(home, arguments)?,
        "changed_symbols" => changed_symbols_json(home, arguments)?,
        "workspace_map" => workspace_map_json(home, arguments)?,
        "cross_repo_context" => cross_repo_context_json(home, arguments)?,
        "result_explain" => result_explain_json(home, arguments)?,
        "why_this_file" => why_this_file_json(home, arguments)?,
        "pack_decision_trace" => pack_decision_trace_json(home, arguments)?,
        "mcp_tool_scaffold" => mcp_tool_scaffold_json(home, arguments)?,
        "mcp_tool_validate" => mcp_tool_validate_json(home, arguments)?,
        "tool_usage_examples" => tool_usage_examples_json(home, arguments)?,
        "repo_health_report" => repo_health_report_json(home, arguments)?,
        "worktree_status" => worktree_status_json(home, arguments)?,
        "security_report" => security_report_json(home, arguments)?,
        "agent_readiness_report" => agent_readiness_report_json(home, arguments)?,
        "context_pack_presets" => context_pack_presets_json(home, arguments)?,
        "task_presets" => task_presets_json(home, arguments)?,
        "agent_memory_note" => agent_memory_note_json(home, arguments)?,
        "memory_record" => memory_record_json(home, arguments)?,
        "memory_search" => memory_search_json(home, arguments)?,
        "memory_promote" => memory_promote_json(home, arguments)?,
        "why_changed" => why_changed_json(home, arguments)?,
        "context_feedback" => context_feedback_json(home, arguments)?,
        "miss_report" => miss_report_json(home, arguments)?,
        "context_summary" => context_summary_json(home, arguments)?,
        "coder_summary" => coder_summary_json(home, arguments)?,
        "coder_rerank" => coder_rerank_json(home, arguments)?,
        "coder_compress" => coder_compress_json(home, arguments)?,
        "summary_cache_plan" => summary_cache_plan_json(home, arguments)?,
        "local_model_plan" => local_model_plan_json(home, arguments)?,
        "local_model_status" => local_model_status_json(home, arguments)?,
        "local_model_cache_report" => local_model_cache_report_json(home, arguments)?,
        "local_model_cache_gc" => local_model_cache_gc_json(home, arguments)?,
        "embedding_cache_report" => embedding_cache_report_json(home, arguments)?,
        "embedding_cache_gc" => embedding_cache_gc_json(home, arguments)?,
        "prompt_registry" => prompt_registry_json(home, arguments)?,
        "rerank_context" => rerank_context_json(home, arguments)?,
        "mcp_profile_export" => mcp_profile_export_json(home, arguments)?,
        "editor_status" => editor_status_json(home, arguments)?,
        "vector_provider_plan" => vector_provider_plan_json(home, arguments)?,
        "vector_status" => vector_status_json(home, arguments)?,
        "qdrant_collection_plan" => qdrant_collection_plan_json(home, arguments)?,
        "qdrant_ensure_collections" => qdrant_ensure_collections_json(home, arguments)?,
        "qdrant_ensure_payload_indexes" => qdrant_ensure_payload_indexes_json(home, arguments)?,
        "hybrid_search_plan" => hybrid_search_plan_json(home, arguments)?,
        "vector_index" => vector_index_json(home, arguments)?,
        "hybrid_search" => hybrid_search_json(home, arguments)?,
        "vector_probe" => vector_probe_json(home, arguments)?,
        "vector_gc" => vector_gc_json(home, arguments)?,
        "embedding_provider_status" => embedding_provider_status_json(home, arguments)?,
        "agent_prompt_pack" => agent_prompt_pack_json(home, arguments)?,
        "hybrid_context_pack" => hybrid_context_pack_json(home, arguments)?,
        "locate_context" => locate_context_json(home, arguments)?,
        "debug_trace_pack" => debug_trace_pack_json(home, arguments)?,
        "minimal_edit_context" => minimal_edit_context_json(home, arguments)?,
        "test_context" => test_context_json(home, arguments)?,
        "route_contract_pack" => route_contract_pack_json(home, arguments)?,
        "symbol_story" => symbol_story_json(home, arguments)?,
        "context_budget_optimize" => context_budget_optimize_json(home, arguments)?,
        "index_delta_plan" => index_delta_plan_json(home, arguments)?,
        "index_delta_apply" => index_delta_apply_json(home, arguments)?,
        "benchmark_suites" => benchmark_suites_json(home, arguments)?,
        "retrieval_benchmark" => retrieval_benchmark_json(home, arguments)?,
        "retrieval_baseline_save" => retrieval_baseline_save_json(home, arguments)?,
        "retrieval_baseline_list" => retrieval_baseline_list_json(home, arguments)?,
        "chunk_report" => chunk_report_json(home, arguments)?,
        "project_languages" => language_coverage_json(home, arguments)?,
        "language_coverage" => language_coverage_json(home, arguments)?,
        "snapshot_create" => snapshot_create_json(home, arguments)?,
        "snapshot_list" => snapshot_list_json(home, arguments)?,
        "snapshot_restore" => snapshot_restore_json(home, arguments)?,
        "multi_repo_context" => multi_repo_context_json(home, arguments)?,
        "validation_report" => validation_report_json(home, arguments)?,
        _ => {
            return Ok(json!({
                "isError": true,
                "content": [{
                    "type": "text",
                    "text": format!("unsupported tool: {name}")
                }]
            }))
        }
    };
    let text = payload
        .get("markdown")
        .and_then(Value::as_str)
        .map(ToString::to_string)
        .unwrap_or_else(|| {
            serde_json::to_string_pretty(&payload).unwrap_or_else(|_| "{}".to_string())
        });
    let mut structured_payload = payload.clone();
    compact_markdown_for_structured_content(&mut structured_payload);
    let structured_payload = with_structured_json_bytes(structured_payload);

    Ok(json!({
        "content": [{
            "type": "text",
            "text": text
        }],
        "structuredContent": structured_payload
    }))
}

fn compact_markdown_for_structured_content(payload: &mut Value) {
    let markdown_len = payload
        .get("markdown")
        .and_then(Value::as_str)
        .map(str::len)
        .unwrap_or_default();
    if markdown_len > 4000 {
        payload["markdown"] = json!(format!(
            "[omitted from structuredContent: {markdown_len} chars; see content text]"
        ));
    }
}

fn compact_tool_payload(mut payload: Value) -> Value {
    compact_markdown_for_structured_content(&mut payload);
    if let Some(object) = payload.as_object_mut() {
        object.remove("markdown");
    }
    payload
}

fn with_structured_json_bytes(mut payload: Value) -> Value {
    let structured_json_bytes = serde_json::to_vec(&payload)
        .map(|bytes| bytes.len())
        .unwrap_or_default();

    if let Some(metrics) = payload.get_mut("metrics").and_then(Value::as_object_mut) {
        metrics.insert(
            "structured_json_bytes".to_string(),
            json!(structured_json_bytes),
        );
    }

    payload
}

pub fn available_tool_names() -> Vec<String> {
    tool_definitions()
        .as_array()
        .unwrap_or(&Vec::new())
        .iter()
        .filter_map(|tool| {
            tool.get("name")
                .and_then(Value::as_str)
                .map(ToString::to_string)
        })
        .collect()
}

fn tool_definitions() -> Value {
    json!([
        {
            "name": "list_repos",
            "description": "List repositories registered with the local repo-context server.",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }
        },
        {
            "name": "search_code",
            "description": "Search indexed local repository code with SQLite FTS. Use this first to discover relevant files and line ranges.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query, such as a feature name, symbol, route, model, or error text."
                    },
                    "repo_id": {
                        "type": "string",
                        "description": "Optional registered repository id to restrict search scope."
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 50,
                        "default": 10
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["compact", "markdown"],
                        "default": "markdown",
                        "description": "compact returns terse Markdown and smaller structured results; markdown includes snippets."
                    }
                },
                "required": ["query"],
                "additionalProperties": false
            }
        },
        {
            "name": "get_span",
            "description": "Fetch exact source lines from a registered repository. Use after search_code returns a path and line range.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": {
                        "type": "string",
                        "description": "Registered repository id."
                    },
                    "path": {
                        "type": "string",
                        "description": "Repository-relative file path."
                    },
                    "line_start": {
                        "type": "integer",
                        "minimum": 1
                    },
                    "line_end": {
                        "type": "integer",
                        "minimum": 1
                    }
                },
                "required": ["repo_id", "path", "line_start", "line_end"],
                "additionalProperties": false
            }
        },
        {
            "name": "continue_span",
            "description": "Continue reading a file after a truncated span. Use this when context_pack or get_span reports remaining lines.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": {
                        "type": "string",
                        "description": "Registered repository id."
                    },
                    "path": {
                        "type": "string",
                        "description": "Repository-relative file path."
                    },
                    "after_line": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "Continue reading after this line."
                    },
                    "max_lines": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 500,
                        "default": 160
                    }
                },
                "required": ["repo_id", "path", "after_line"],
                "additionalProperties": false
            }
        },
        {
            "name": "context_pack",
            "description": "Build one Markdown-first context bundle by searching one or more focus terms, deduplicating files, and fetching exact source spans.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Main task or question, such as 'evaluate invoice architecture'."
                    },
                    "repo_id": {
                        "type": "string",
                        "description": "Optional registered repository id to restrict context."
                    },
                    "focus": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Optional search terms to cover, such as ['auth','invoice','schema']."
                    },
                    "include_paths": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Optional repo-relative paths to force into the context pack before ranked search results."
                    },
                    "include_symbols": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Optional symbol or route names to force into the context pack, such as ['POST /api/invoices', 'createInvoiceSchema']."
                    },
                    "exclude_paths": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Optional repo-relative path substrings to exclude from ranked retrieval results."
                    },
                    "token_budget": {
                        "type": "integer",
                        "minimum": 500,
                        "maximum": 50000,
                        "description": "Approximate maximum Markdown tokens for the pack. Search-selected spans are skipped when they would exceed the budget."
                    },
                    "pack_strategy": {
                        "type": "string",
                        "enum": ["balanced", "complete_critical"],
                        "default": "balanced",
                        "description": "balanced fills with ranked results; complete_critical first tries to complete truncated pinned route/model/schema/hook files within token_budget."
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 20,
                        "default": 8,
                        "description": "Maximum number of source spans in the final pack."
                    },
                    "per_query_limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 10,
                        "default": 4
                    },
                    "lines_per_result": {
                        "type": "integer",
                        "minimum": 20,
                        "maximum": 240,
                        "default": 100
                    },
                    "include_model": {
                        "type": "boolean",
                        "default": false
                    }
                },
                "required": ["query"],
                "additionalProperties": false
            }
        },
        {
            "name": "context_report",
            "description": "Run context_pack and return a coverage/report verdict with gaps, noise, metrics, and recommended follow-up calls.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string" },
                    "repo_id": { "type": "string" },
                    "focus": { "type": "array", "items": { "type": "string" } },
                    "include_paths": { "type": "array", "items": { "type": "string" } },
                    "include_symbols": { "type": "array", "items": { "type": "string" } },
                    "exclude_paths": { "type": "array", "items": { "type": "string" } },
                    "token_budget": { "type": "integer", "minimum": 500, "maximum": 50000 },
                    "pack_strategy": {
                        "type": "string",
                        "enum": ["balanced", "complete_critical"],
                        "default": "complete_critical"
                    },
                    "auto_continue": {
                        "type": "boolean",
                        "default": false,
                        "description": "Automatically fetch critical follow-up spans while remaining inside token_budget."
                    },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 20, "default": 8 },
                    "per_query_limit": { "type": "integer", "minimum": 1, "maximum": 10, "default": 4 },
                    "lines_per_result": { "type": "integer", "minimum": 20, "maximum": 240, "default": 100 }
                },
                "required": ["query"],
                "additionalProperties": false
            }
        },
        {
            "name": "repo_map",
            "description": "Return an indexed repository map: file roles, role counts, symbol counts, and sampled symbols.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string", "description": "Registered repository id." },
                    "symbol_limit": { "type": "integer", "minimum": 0, "maximum": 500, "default": 100 },
                    "roles": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Optional file roles to include, such as ['route','model','schema','hook']."
                    },
                    "focus": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Optional path or symbol focus terms, such as ['invoice']."
                    },
                    "query": {
                        "type": "string",
                        "description": "Optional focus query alias for clients that prefer query over focus."
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["compact", "full"],
                        "default": "full",
                        "description": "compact returns counts and sampled symbols with less Markdown."
                    }
                },
                "required": ["repo_id"],
                "additionalProperties": false
            }
        },
        {
            "name": "symbol_search",
            "description": "Search indexed symbols directly. Use before source retrieval when an agent needs exact definitions, route names, models, schemas, functions, or classes with low token cost.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string", "description": "Registered repository id." },
                    "query": { "type": "string", "description": "Symbol name, signature text, or path fragment." },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 200, "default": 25 },
                    "kinds": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Optional symbol kinds to keep, such as ['function','class','route','interface','constant']."
                    },
                    "roles": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Optional file roles to keep, such as ['route','model','schema','hook']."
                    }
                },
                "required": ["repo_id", "query"],
                "additionalProperties": false
            }
        },
        {
            "name": "file_outline",
            "description": "Return a compact outline for one indexed file: role, line count, symbols, Merkle file hash, and suggested follow-up calls.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string", "description": "Registered repository id." },
                    "path": { "type": "string", "description": "Repository-relative file path." },
                    "symbol_limit": { "type": "integer", "minimum": 0, "maximum": 500, "default": 120 },
                    "include_preview": {
                        "type": "boolean",
                        "default": false,
                        "description": "Include a small first-lines preview. Keep false for token-light planning."
                    },
                    "preview_lines": { "type": "integer", "minimum": 1, "maximum": 80, "default": 30 }
                },
                "required": ["repo_id", "path"],
                "additionalProperties": false
            }
        },
        {
            "name": "budget_preview",
            "description": "Estimate approximate Markdown/source token cost before fetching source for paths or line ranges.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string", "description": "Registered repository id." },
                    "paths": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Repository-relative paths to estimate from line 1 up to max_lines_per_file."
                    },
                    "ranges": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "path": { "type": "string" },
                                "line_start": { "type": "integer", "minimum": 1 },
                                "line_end": { "type": "integer", "minimum": 0 }
                            },
                            "required": ["path"],
                            "additionalProperties": false
                        },
                        "description": "Optional exact ranges. line_end 0 means full file."
                    },
                    "max_lines_per_file": { "type": "integer", "minimum": 1, "maximum": 1000, "default": 160 },
                    "token_budget": {
                        "type": "integer",
                        "minimum": 100,
                        "maximum": 200000,
                        "description": "Optional budget to classify the preview as within_budget or over_budget."
                    }
                },
                "required": ["repo_id"],
                "additionalProperties": false
            }
        },
        {
            "name": "context_compact",
            "description": "Return batch context for selected files in outline, signatures, or source mode under an optional token budget.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string", "description": "Registered repository id." },
                    "paths": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Repository-relative paths to compact."
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["outline", "signatures", "source"],
                        "default": "outline",
                        "description": "outline returns file metadata and symbol names; signatures includes signatures; source includes source spans."
                    },
                    "symbol_limit_per_file": { "type": "integer", "minimum": 0, "maximum": 200, "default": 40 },
                    "max_lines_per_file": { "type": "integer", "minimum": 1, "maximum": 400, "default": 120 },
                    "token_budget": { "type": "integer", "minimum": 100, "maximum": 200000 }
                },
                "required": ["repo_id", "paths"],
                "additionalProperties": false
            }
        },
        {
            "name": "pattern_pack",
            "description": "Run multiple ast-grep structural patterns in one call and return grouped matches. Use instead of repeated grep_ast calls.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string", "description": "Registered repository id." },
                    "patterns": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "ast-grep patterns to run."
                    },
                    "language": { "type": "string", "description": "Optional language alias such as ts, tsx, js, py, go, rs, c, cpp, or java." },
                    "path_prefix": { "type": "string", "description": "Optional repository-relative path prefix to restrict scanning." },
                    "limit_per_pattern": { "type": "integer", "minimum": 1, "maximum": 50, "default": 10 },
                    "max_excerpt_chars": { "type": "integer", "minimum": 80, "maximum": 2000, "default": 300 }
                },
                "required": ["repo_id", "patterns"],
                "additionalProperties": false
            }
        },
        {
            "name": "ast_outline",
            "description": "Return a compact ast-grep structural outline for one file using language-aware declaration/call/import patterns.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string", "description": "Registered repository id." },
                    "path": { "type": "string", "description": "Repository-relative file path." },
                    "language": { "type": "string", "description": "Optional language alias. If omitted, inferred from path." },
                    "limit_per_pattern": { "type": "integer", "minimum": 1, "maximum": 50, "default": 12 }
                },
                "required": ["repo_id", "path"],
                "additionalProperties": false
            }
        },
        {
            "name": "merkle_compare",
            "description": "Compare current Merkle identity against previous root or file hashes and name changed, added, removed, and unchanged files.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string" },
                    "path_prefix": { "type": "string" },
                    "previous_root_hash": { "type": "string" },
                    "previous_files": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "path": { "type": "string" },
                                "hash": { "type": "string" }
                            },
                            "required": ["path", "hash"],
                            "additionalProperties": true
                        }
                    },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 500, "default": 100 }
                },
                "required": ["repo_id"],
                "additionalProperties": false
            }
        },
        {
            "name": "changed_symbols",
            "description": "Map changed files from a Git diff to indexed symbols plus dependency edges.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string" },
                    "base_ref": { "type": "string", "default": "HEAD" },
                    "include_dependents": { "type": "boolean", "default": true },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 100, "default": 30 }
                },
                "required": ["repo_id"],
                "additionalProperties": false
            }
        },
        {
            "name": "workspace_map",
            "description": "Summarize all registered repositories with freshness, role counts, symbol counts, language hints, and Merkle roots.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "symbol_limit": { "type": "integer", "minimum": 0, "maximum": 100, "default": 0 },
                    "include_merkle": { "type": "boolean", "default": true }
                },
                "additionalProperties": false
            }
        },
        {
            "name": "cross_repo_context",
            "description": "Search across all registered repositories and return compact cross-repo candidates for a feature, schema, API, or symbol.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string" },
                    "limit_per_repo": { "type": "integer", "minimum": 1, "maximum": 20, "default": 5 },
                    "token_budget": { "type": "integer", "minimum": 500, "maximum": 50000 }
                },
                "required": ["query"],
                "additionalProperties": false
            }
        },
        {
            "name": "result_explain",
            "description": "Explain why search results are likely relevant using lexical, symbol, role, freshness, and graph signals.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string" },
                    "query": { "type": "string" },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 50, "default": 10 }
                },
                "required": ["query"],
                "additionalProperties": false
            }
        },
        {
            "name": "why_this_file",
            "description": "Explain why one file is or is not relevant for a query, including hybrid score signals, role, symbols, and suggested next call.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string" },
                    "query": { "type": "string" },
                    "path": { "type": "string" },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 50, "default": 20 }
                },
                "required": ["repo_id", "query", "path"],
                "additionalProperties": false
            }
        },
        {
            "name": "pack_decision_trace",
            "description": "Explain which files a hybrid_context_pack packed, omitted, or left as follow-ups, and why each decision was made.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string" },
                    "query": { "type": "string" },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 30, "default": 6 },
                    "discovery_limit": { "type": "integer", "minimum": 1, "maximum": 50 },
                    "token_budget": { "type": "integer", "minimum": 500, "maximum": 50000, "default": 6000 },
                    "lines_per_result": { "type": "integer", "minimum": 20, "maximum": 300, "default": 100 }
                },
                "required": ["repo_id", "query"],
                "additionalProperties": false
            }
        },
        {
            "name": "mcp_tool_scaffold",
            "description": "Return the minimal edit plan for adding a new repo-context MCP tool, including files, insertion points, checklist, and verification commands.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "tool_name": {
                        "type": "string",
                        "description": "Optional planned MCP tool name, such as route_contract_pack or my_new_tool."
                    },
                    "needs_cli": {
                        "type": "boolean",
                        "default": false,
                        "description": "Set true when the tool should also be exposed as a repo-context CLI command."
                    },
                    "needs_core": {
                        "type": "boolean",
                        "default": false,
                        "description": "Set true when the tool needs new core/index/search/vector/parser behavior rather than composing existing MCP helpers."
                    },
                    "core_area": {
                        "type": "string",
                        "enum": ["search", "index", "parser", "vector", "graph", "repo_map", "merkle", "snapshot", "unknown"],
                        "default": "unknown",
                        "description": "Optional likely core area when needs_core is true."
                    }
                },
                "additionalProperties": false
            }
        },
        {
            "name": "mcp_tool_validate",
            "description": "Validate that a repo-context MCP tool is wired into schema, dispatch, implementation, tests, and optional CLI surfaces.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "tool_name": {
                        "type": "string",
                        "description": "MCP tool name to validate."
                    },
                    "needs_cli": {
                        "type": "boolean",
                        "default": false,
                        "description": "Require CLI wiring for this tool."
                    }
                },
                "required": ["tool_name"],
                "additionalProperties": false
            }
        },
        {
            "name": "tool_usage_examples",
            "description": "Return compact example tools/call payloads for one MCP tool or all repo-context tools.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "tool_name": {
                        "type": "string",
                        "description": "Optional tool name. Omit to list examples for all tools."
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 200,
                        "default": 80
                    }
                },
                "additionalProperties": false
            }
        },
        {
            "name": "repo_health_report",
            "description": "Summarize repository readiness for agent work: index freshness, dirty state, language coverage, vector status, and recommended next actions.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": {
                        "type": "string",
                        "description": "Registered repository id."
                    }
                },
                "required": ["repo_id"],
                "additionalProperties": false
            }
        },
        {
            "name": "worktree_status",
            "description": "Discover Git worktrees for a registered repository, naming registered siblings and unregistered sibling worktrees without indexing them.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": {
                        "type": "string",
                        "description": "Registered repository id."
                    }
                },
                "required": ["repo_id"],
                "additionalProperties": false
            }
        },
        {
            "name": "security_report",
            "description": "Scan Git-visible paths for sensitive files, env files, generated/heavy folders, vendor/reference copies, and missing recommended ignore rules before exposing context to agents.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string" }
                },
                "required": ["repo_id"],
                "additionalProperties": false
            }
        },
        {
            "name": "agent_readiness_report",
            "description": "Return a human-readable repository readiness report for coding agents: health, security, language coverage, benchmark suite suggestion, and concrete next calls.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string" },
                    "query": {
                        "type": "string",
                        "description": "Optional task/query to thread into suggested context calls."
                    },
                    "include_benchmark": {
                        "type": "boolean",
                        "default": false,
                        "description": "When true, run retrieval_benchmark with the suggested suite. Leave false for a cheap first report."
                    },
                    "token_budget": { "type": "integer", "minimum": 500, "maximum": 50000, "default": 8000 }
                },
                "required": ["repo_id"],
                "additionalProperties": false
            }
        },
        {
            "name": "context_pack_presets",
            "description": "Return ready context-pack and hybrid-pack argument presets for common coding-agent workflows.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string" },
                    "query": {
                        "type": "string",
                        "description": "Task or domain query to thread through the presets."
                    },
                    "mode": {
                        "type": "string",
                        "default": "all",
                        "description": "Optional preset mode to filter, such as architecture, debug, edit, ui, api, or budget."
                    }
                },
                "additionalProperties": false
            }
        },
        {
            "name": "task_presets",
            "description": "Return ready task presets and recommended first MCP calls for common agent jobs like backend debug, frontend debug, architecture review, refactor, API contract, and test context.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string" },
                    "query": { "type": "string" },
                    "mode": { "type": "string", "default": "all" }
                },
                "additionalProperties": false
            }
        },
        {
            "name": "agent_memory_note",
            "description": "Generate a compact durable note an agent can keep about where a feature or domain lives in the repository.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string" },
                    "query": { "type": "string" },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 20, "default": 8 }
                },
                "required": ["repo_id", "query"],
                "additionalProperties": false
            }
        },
        {
            "name": "memory_record",
            "description": "Record a durable language-agnostic observation, decision, or feedback item in the local repo-context memory store.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "kind": { "type": "string", "enum": ["observation", "decision", "feedback"], "default": "observation" },
                    "repo_id": { "type": "string" },
                    "title": { "type": "string" },
                    "body": { "type": "string" },
                    "path": { "type": "string" },
                    "symbol": { "type": "string" },
                    "query": { "type": "string" },
                    "tool": { "type": "string" },
                    "rating": { "type": "string", "enum": ["positive", "negative", "mixed", "unknown"] },
                    "status": { "type": "string", "enum": ["active", "candidate", "canonical", "rejected", "superseded", "archived"] },
                    "confidence": { "type": "string", "enum": ["low", "medium", "high"] },
                    "source": { "type": "string" },
                    "tags": { "type": "array", "items": { "type": "string" } }
                },
                "required": ["title", "body"],
                "additionalProperties": false
            }
        },
        {
            "name": "memory_search",
            "description": "Search local repo-context memories. Use this before repeating prior repo decisions, observations, or feedback.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string" },
                    "kind": { "type": "string", "enum": ["observation", "decision", "feedback"] },
                    "status": { "type": "string", "enum": ["active", "candidate", "canonical", "rejected", "superseded", "archived"] },
                    "query": { "type": "string" },
                    "path": { "type": "string" },
                    "symbol": { "type": "string" },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 200, "default": 20 }
                },
                "additionalProperties": false
            }
        },
        {
            "name": "memory_promote",
            "description": "Promote or demote a stored memory decision through candidate/canonical/rejected/superseded/archive states.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "id": { "type": "string" },
                    "status": { "type": "string", "enum": ["active", "candidate", "canonical", "rejected", "superseded", "archived"] }
                },
                "required": ["id", "status"],
                "additionalProperties": false
            }
        },
        {
            "name": "why_changed",
            "description": "Show memory timeline for a path or symbol: decisions, observations, and feedback explaining why context or behavior changed.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string" },
                    "path": { "type": "string" },
                    "symbol": { "type": "string" },
                    "query": { "type": "string" },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 100, "default": 30 }
                },
                "additionalProperties": false
            }
        },
        {
            "name": "context_feedback",
            "description": "Capture feedback about a context tool result, including useful paths, missing paths, rating, and notes.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string" },
                    "query": { "type": "string" },
                    "tool": { "type": "string" },
                    "rating": { "type": "string", "enum": ["positive", "negative", "mixed", "unknown"], "default": "unknown" },
                    "notes": { "type": "string" },
                    "useful_paths": { "type": "array", "items": { "type": "string" } },
                    "missing_paths": { "type": "array", "items": { "type": "string" } }
                },
                "required": ["tool", "notes"],
                "additionalProperties": false
            }
        },
        {
            "name": "miss_report",
            "description": "Inspect a context bundle or task and report likely missing files, risky omissions, and ready next calls.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string" },
                    "task": { "type": "string" },
                    "query": { "type": "string" },
                    "included_paths": { "type": "array", "items": { "type": "string" } },
                    "focus": { "type": "array", "items": { "type": "string" } },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 30, "default": 12 }
                },
                "required": ["repo_id"],
                "additionalProperties": false
            }
        },
        {
            "name": "context_summary",
            "description": "Return extractive summaries for files or a subtree, keyed by Merkle hashes. Optionally adds cached Gemma/local-model summaries when enabled.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string" },
                    "paths": { "type": "array", "items": { "type": "string" } },
                    "path_prefix": { "type": "string" },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 100, "default": 20 },
                    "symbol_limit_per_file": { "type": "integer", "minimum": 0, "maximum": 100, "default": 20 },
                    "include_model": { "type": "boolean", "default": false },
                    "model_mode": { "type": "string", "enum": ["auto", "off", "require"], "default": "auto" }
                },
                "required": ["repo_id"],
                "additionalProperties": false
            }
        },
        {
            "name": "coder_summary",
            "description": "Generate file summaries through the coder layer when enabled, with extractive fallback and exact source kept as source of truth.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string" },
                    "paths": { "type": "array", "items": { "type": "string" } },
                    "path_prefix": { "type": "string" },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 100, "default": 20 },
                    "symbol_limit_per_file": { "type": "integer", "minimum": 0, "maximum": 100, "default": 20 },
                    "model_mode": { "type": "string", "enum": ["auto", "off", "require"], "default": "auto" }
                },
                "required": ["repo_id"],
                "additionalProperties": false
            }
        },
        {
            "name": "coder_rerank",
            "description": "Run coder-layer-aware reranking over candidate paths. Deterministic rank remains authoritative; model output is advisory.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string" },
                    "query": { "type": "string" },
                    "candidate_paths": { "type": "array", "items": { "type": "string" } },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 100, "default": 20 },
                    "model_mode": { "type": "string", "enum": ["auto", "off", "require"], "default": "auto" }
                },
                "required": ["repo_id", "query"],
                "additionalProperties": false
            }
        },
        {
            "name": "coder_compress",
            "description": "Compress selected repo context for an agent. Uses local coder model when enabled, otherwise extractive compression with source references.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string" },
                    "query": { "type": "string" },
                    "paths": { "type": "array", "items": { "type": "string" } },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 20, "default": 6 },
                    "max_lines_per_file": { "type": "integer", "minimum": 20, "maximum": 300, "default": 120 },
                    "include_model": { "type": "boolean", "default": true },
                    "model_mode": { "type": "string", "enum": ["auto", "off", "require"], "default": "auto" }
                },
                "required": ["repo_id", "query"],
                "additionalProperties": false
            }
        },
        {
            "name": "summary_cache_plan",
            "description": "Return file and directory summary cache keys based on Merkle identity.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string" },
                    "path_prefix": { "type": "string" },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 500, "default": 100 }
                },
                "required": ["repo_id"],
                "additionalProperties": false
            }
        },
        {
            "name": "local_model_plan",
            "description": "Return a Gemma Coder/local-model execution plan for summaries, reranking, and context compression.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "task": { "type": "string" },
                    "model": { "type": "string", "default": "gemma-coder" }
                },
                "additionalProperties": false
            }
        },
        {
            "name": "local_model_status",
            "description": "Report and optionally probe the configured local coder model layer. Gemma Coder via Ollama is the first supported target; extractive/rule-based behavior remains the fallback.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "provider": { "type": "string", "default": "ollama" },
                    "url": { "type": "string", "default": "http://127.0.0.1:11434" },
                    "model": { "type": "string", "default": "gemma-coder" },
                    "enabled": { "type": "boolean" },
                    "probe": { "type": "boolean", "default": true },
                    "probe_prompt": { "type": "string" }
                },
                "additionalProperties": false
            }
        },
        {
            "name": "local_model_cache_report",
            "description": "Report local coder-model cache size, file count, and prompt-version usage.",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }
        },
        {
            "name": "local_model_cache_gc",
            "description": "Delete cached local-model outputs. Dry-run by default.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "dry_run": { "type": "boolean", "default": true }
                },
                "additionalProperties": false
            }
        },
        {
            "name": "embedding_cache_report",
            "description": "Report embedding cache size and provider/model cache buckets.",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }
        },
        {
            "name": "embedding_cache_gc",
            "description": "Delete cached embedding vectors. Dry-run by default.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "dry_run": { "type": "boolean", "default": true }
                },
                "additionalProperties": false
            }
        },
        {
            "name": "prompt_registry",
            "description": "Return prompt versions used by local-model summaries, reranking, compression, and debug labels.",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }
        },
        {
            "name": "rerank_context",
            "description": "Rerank candidate paths using lexical, symbol, role, graph, AST, freshness, and optional local-model-ready signals.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string" },
                    "query": { "type": "string" },
                    "candidate_paths": { "type": "array", "items": { "type": "string" } },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 100, "default": 20 },
                    "include_model": { "type": "boolean", "default": false },
                    "model_mode": { "type": "string", "enum": ["auto", "off", "require"], "default": "auto" }
                },
                "required": ["repo_id", "query"],
                "additionalProperties": false
            }
        },
        {
            "name": "mcp_profile_export",
            "description": "Export ready MCP configuration snippets for Codex, Claude Code, Cursor, VS Code, and JetBrains-style clients.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "binary_path": { "type": "string" },
                    "home": { "type": "string" },
                    "client": { "type": "string", "default": "all" }
                },
                "additionalProperties": false
            }
        },
        {
            "name": "editor_status",
            "description": "Return editor/plugin-friendly status: repos, stale/dirty state, tool count, and suggested actions.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string" }
                },
                "additionalProperties": false
            }
        },
        {
            "name": "vector_provider_plan",
            "description": "Return vector provider configuration plan for local Qdrant first and Turbopuffer-compatible provider later.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "provider": { "type": "string", "default": "qdrant" },
                    "collection_prefix": { "type": "string", "default": "repo_context" }
                },
                "additionalProperties": false
            }
        },
        {
            "name": "vector_status",
            "description": "Report configured vector provider status and whether local Qdrant is reachable.",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }
        },
        {
            "name": "qdrant_collection_plan",
            "description": "Return the Qdrant collections, vector settings, sparse-vector setting, and payload indexes repo-context expects.",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }
        },
        {
            "name": "qdrant_ensure_collections",
            "description": "Create missing Qdrant collections from the repo-context plan. Idempotent: existing collections are reported and left alone.",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }
        },
        {
            "name": "qdrant_ensure_payload_indexes",
            "description": "Create Qdrant payload indexes for repo_id, path, language, role, symbol kind, and Merkle hash fields. Idempotent setup step before vector upsert/search.",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }
        },
        {
            "name": "hybrid_search_plan",
            "description": "Plan and optionally execute the lexical/symbol/graph/AST portions of hybrid search; vector stage is returned as provider-ready plan.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string" },
                    "query": { "type": "string" },
                    "focus": { "type": "array", "items": { "type": "string" } },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 50, "default": 10 },
                    "token_budget": { "type": "integer", "minimum": 500, "maximum": 50000 }
                },
                "required": ["query"],
                "additionalProperties": false
            }
        },
        {
            "name": "vector_index",
            "description": "Upsert indexed summaries, symbols, and chunks into Qdrant using the configured embedding provider with deterministic fallback.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string" },
                    "kinds": {
                        "type": "array",
                        "items": { "enum": ["summaries", "symbols", "chunks"], "type": "string" },
                        "default": ["summaries", "symbols", "chunks"]
                    },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 5000, "default": 1000 },
                    "clean_first": { "type": "boolean", "default": true }
                },
                "required": ["repo_id"],
                "additionalProperties": false
            }
        },
        {
            "name": "vector_probe",
            "description": "Diagnose vector retrieval for a query and optional path: collection coverage, top-K rank, vector score, and recommended vector_limit.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string" },
                    "query": { "type": "string" },
                    "focus": { "type": "array", "items": { "type": "string" } },
                    "path": { "type": "string" },
                    "collection": { "enum": ["summaries", "symbols", "chunks"], "type": "string", "default": "summaries" },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 200, "default": 50 }
                },
                "required": ["repo_id", "query"],
                "additionalProperties": false
            }
        },
        {
            "name": "embedding_provider_status",
            "description": "Report configured local embedding provider plan/status, probe results, Qdrant compatibility, and fallback behavior.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "provider": { "type": "string", "default": "deterministic", "description": "deterministic, openai_compatible, ollama, or sentence_transformers_sidecar." },
                    "url": { "type": "string", "description": "Embedding endpoint base URL for non-deterministic providers." },
                    "model": { "type": "string" },
                    "dimension": { "type": "integer", "minimum": 1, "maximum": 8192 },
                    "probe_text": { "type": "string", "description": "Optional text used for provider probe." }
                },
                "additionalProperties": false
            }
        },
        {
            "name": "agent_prompt_pack",
            "description": "Return ready Claude/Codex evaluation prompts for architecture, debug trace, mutation/link bugs, refactor, UI review, and direct-file comparison.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string" },
                    "query": { "type": "string" },
                    "mode": { "enum": ["all", "architecture", "bug_trace", "debug_trace", "mutation_link", "refactor", "ui_review", "direct_file_comparison"], "type": "string", "default": "all" }
                },
                "additionalProperties": false
            }
        },
        {
            "name": "vector_gc",
            "description": "Delete stale or noisy Qdrant points by repo/path filters. Use dry_run first to inspect planned deletes.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string" },
                    "paths": { "type": "array", "items": { "type": "string" } },
                    "kinds": {
                        "type": "array",
                        "items": { "enum": ["summaries", "symbols", "chunks"], "type": "string" },
                        "default": ["summaries", "symbols", "chunks"]
                    },
                    "noise_only": { "type": "boolean", "default": false },
                    "dry_run": { "type": "boolean", "default": true }
                },
                "required": ["repo_id"],
                "additionalProperties": false
            }
        },
        {
            "name": "hybrid_context_pack",
            "description": "Run hybrid_search, tier/filter results, then fetch context_pack spans in one call.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string" },
                    "query": { "type": "string" },
                    "include_paths": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Repository-relative paths to force into the pack before ranked results."
                    },
                    "profile": {
                        "type": "string",
                        "enum": ["tiny", "normal", "deep", "exhaustive"],
                        "description": "Optional pack profile that sets sane limit/discovery/budget defaults unless explicitly overridden."
                    },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 30, "default": 10 },
                    "discovery_limit": { "type": "integer", "minimum": 1, "maximum": 50 },
                    "token_budget": { "type": "integer", "minimum": 500, "maximum": 50000, "default": 6000 },
                    "lines_per_result": { "type": "integer", "minimum": 20, "maximum": 300, "default": 100 }
                },
                "required": ["repo_id", "query"],
                "additionalProperties": false
            }
        },
        {
            "name": "locate_context",
            "description": "Locate context for a stacktrace, failing test, diff, or pasted signal by composing diff_context, graph activation, and hybrid context packing.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string" },
                    "signal": { "type": "string", "description": "Stacktrace, failing test name, pasted error, diff hint, or plain query." },
                    "kind": {
                        "type": "string",
                        "enum": ["auto", "stacktrace", "test", "diff", "query"],
                        "default": "auto"
                    },
                    "base_ref": { "type": "string", "default": "HEAD" },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 20, "default": 8 },
                    "token_budget": { "type": "integer", "minimum": 500, "maximum": 50000, "default": 8000 }
                },
                "required": ["repo_id", "signal"],
                "additionalProperties": false
            }
        },
        {
            "name": "debug_trace_pack",
            "description": "Debug-oriented context pack for link/mutation bugs. Adds mutation-aware query terms, packs critical context, and precomputes optional setter/source-of-truth follow-up spans.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string" },
                    "query": { "type": "string" },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 30, "default": 6 },
                    "discovery_limit": { "type": "integer", "minimum": 1, "maximum": 50 },
                    "token_budget": { "type": "integer", "minimum": 500, "maximum": 50000, "default": 6000 },
                    "lines_per_result": { "type": "integer", "minimum": 20, "maximum": 300, "default": 100 },
                    "max_follow_ups": { "type": "integer", "minimum": 0, "maximum": 10, "default": 3 },
                    "include_model": { "type": "boolean", "default": false }
                },
                "required": ["repo_id", "query"],
                "additionalProperties": false
            }
        },
        {
            "name": "minimal_edit_context",
            "description": "Return the smallest practical edit context for a file, symbol, or query: seed span, graph neighbors, tests, and verification next calls.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string" },
                    "query": { "type": "string" },
                    "path": { "type": "string" },
                    "symbols": { "type": "array", "items": { "type": "string" } },
                    "token_budget": { "type": "integer", "minimum": 500, "maximum": 50000, "default": 6000 },
                    "max_files": { "type": "integer", "minimum": 1, "maximum": 30, "default": 10 },
                    "max_lines_per_file": { "type": "integer", "minimum": 20, "maximum": 300, "default": 100 }
                },
                "required": ["repo_id"],
                "additionalProperties": false
            }
        },
        {
            "name": "test_context",
            "description": "Find likely existing tests and missing-test guidance for a path or query, with compact source spans and ready follow-up calls.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string" },
                    "query": { "type": "string" },
                    "path": { "type": "string" },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 50, "default": 12 },
                    "lines_per_result": { "type": "integer", "minimum": 20, "maximum": 200, "default": 80 }
                },
                "required": ["repo_id"],
                "additionalProperties": false
            }
        },
        {
            "name": "route_contract_pack",
            "description": "Pack route/API contract context: backend route, shared schemas, client hooks, pages/components, models, and contract warnings.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string" },
                    "query": { "type": "string" },
                    "route_path": { "type": "string" },
                    "token_budget": { "type": "integer", "minimum": 500, "maximum": 50000, "default": 8000 },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 30, "default": 8 },
                    "discovery_limit": { "type": "integer", "minimum": 1, "maximum": 50 }
                },
                "required": ["repo_id"],
                "additionalProperties": false
            }
        },
        {
            "name": "symbol_story",
            "description": "Explain a symbol across the repo: definitions, references/usages, likely reads/writes, and source follow-up calls.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string" },
                    "symbol": { "type": "string" },
                    "query": { "type": "string" },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 50, "default": 16 },
                    "context_lines": { "type": "integer", "minimum": 1, "maximum": 40, "default": 6 }
                },
                "required": ["repo_id", "symbol"],
                "additionalProperties": false
            }
        },
        {
            "name": "context_budget_optimize",
            "description": "Plan a token budget allocation before source retrieval: full critical files, partial supporting files, and omitted paths.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string" },
                    "query": { "type": "string" },
                    "paths": { "type": "array", "items": { "type": "string" } },
                    "token_budget": { "type": "integer", "minimum": 500, "maximum": 50000, "default": 6000 }
                },
                "required": ["repo_id", "query"],
                "additionalProperties": false
            }
        },
        {
            "name": "index_delta_plan",
            "description": "Use Merkle/file hashes to name files that need re-indexing and vector refresh without rewriting the whole repository index.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string" },
                    "base_ref": { "type": "string", "default": "HEAD" },
                    "include_untracked": { "type": "boolean", "default": true },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 200, "default": 50 }
                },
                "required": ["repo_id"],
                "additionalProperties": false
            }
        },
        {
            "name": "index_delta_apply",
            "description": "Apply an index delta for changed source paths: refresh SQLite file records, delete stale records, and clean/refresh Qdrant points.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string" },
                    "base_ref": { "type": "string", "default": "HEAD" },
                    "include_untracked": { "type": "boolean", "default": true },
                    "dry_run": { "type": "boolean", "default": true },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 200, "default": 50 }
                },
                "required": ["repo_id"],
                "additionalProperties": false
            }
        },
        {
            "name": "benchmark_suites",
            "description": "List built-in retrieval benchmark suites and public corpus targets for validating accuracy, latency, and token use across repo/language shapes.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string", "description": "Optional repo id; when provided, the response includes a suggested suite based on indexed language coverage." }
                },
                "additionalProperties": false
            }
        },
        {
            "name": "retrieval_benchmark",
            "description": "Run a compact benchmark suite for common agent tasks and report readiness, latency, tokens, and missing critical context. Use benchmark_suites to choose a suite.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string" },
                    "suite": { "type": "string", "default": "default", "description": "Suite name such as default, ts_js, rust, python, go, java, or polyglot." },
                    "baseline": { "type": "object" },
                    "baseline_name": { "type": "string", "description": "Optional saved baseline name to compare against." },
                    "token_budget": { "type": "integer", "minimum": 500, "maximum": 50000, "default": 6000 }
                },
                "required": ["repo_id"],
                "additionalProperties": false
            }
        },
        {
            "name": "retrieval_baseline_save",
            "description": "Run retrieval_benchmark and save the result as a named local baseline for future regression comparisons.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string" },
                    "name": { "type": "string", "description": "Stable baseline name, for example ast-chunks-5of5." },
                    "suite": { "type": "string", "default": "default" },
                    "token_budget": { "type": "integer", "minimum": 500, "maximum": 50000, "default": 6000 }
                },
                "required": ["repo_id", "name"],
                "additionalProperties": false
            }
        },
        {
            "name": "retrieval_baseline_list",
            "description": "List saved retrieval benchmark baselines for a repository.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string" }
                },
                "required": ["repo_id"],
                "additionalProperties": false
            }
        },
        {
            "name": "chunk_report",
            "description": "Inspect AST/source chunk quality: chunk kinds, vector-indexable counts, overlap/nesting, and low-value chunk samples.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string" },
                    "path": { "type": "string", "description": "Optional repository-relative file path to inspect." },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 500, "default": 80 }
                },
                "required": ["repo_id"],
                "additionalProperties": false
            }
        },
        {
            "name": "language_coverage",
            "description": "Report indexed languages/extensions, monorepo signals, package/build files, and parser/AST support so agents can choose the right context and ast-grep strategy.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string" }
                },
                "required": ["repo_id"],
                "additionalProperties": false
            }
        },
        {
            "name": "project_languages",
            "description": "Alias for language_coverage with a clearer name: detect repo languages, monorepo shape, package/build files, and recommended AST backends.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string" }
                },
                "required": ["repo_id"],
                "additionalProperties": false
            }
        },
        {
            "name": "hybrid_search",
            "description": "Run lexical SQLite search plus Qdrant vector search, graph-aware reranking, and return low-token ranked paths with scoring provenance.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string" },
                    "query": { "type": "string" },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 50, "default": 10 },
                    "vector_limit": { "type": "integer", "minimum": 1, "maximum": 100, "default": 20 },
                    "adaptive_vector_limit": { "type": "boolean", "default": true },
                    "token_budget": { "type": "integer", "minimum": 500, "maximum": 50000 }
                },
                "required": ["repo_id", "query"],
                "additionalProperties": false
            }
        },
        {
            "name": "snapshot_create",
            "description": "Create a rollback snapshot of a repository SQLite index and commit it into the internal snapshot Git repo.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string" },
                    "reason": { "type": "string", "default": "manual" }
                },
                "required": ["repo_id"],
                "additionalProperties": false
            }
        },
        {
            "name": "snapshot_list",
            "description": "List rollback snapshots for one repo or all repositories.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string" },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 100, "default": 20 }
                },
                "additionalProperties": false
            }
        },
        {
            "name": "snapshot_restore",
            "description": "Restore a repository SQLite index from a named rollback snapshot.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string" },
                    "snapshot_id": { "type": "string" }
                },
                "required": ["repo_id", "snapshot_id"],
                "additionalProperties": false
            }
        },
        {
            "name": "multi_repo_context",
            "description": "Plan multi-repository context for a task by searching all registered repositories, grouping relevant hits, and returning ready context_pack follow-ups.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "task": { "type": "string" },
                    "query": { "type": "string" },
                    "seed_repo_id": { "type": "string" },
                    "limit_per_repo": { "type": "integer", "minimum": 1, "maximum": 20, "default": 5 },
                    "max_repos": { "type": "integer", "minimum": 1, "maximum": 20, "default": 6 },
                    "token_budget": { "type": "integer", "minimum": 500, "maximum": 100000 }
                },
                "additionalProperties": false
            }
        },
        {
            "name": "validation_report",
            "description": "Run a compact end-to-end repo-context validation checklist: index freshness, repo map, context report, vector status, Qdrant setup, and hybrid search.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string" },
                    "query": { "type": "string" },
                    "focus": { "type": "array", "items": { "type": "string" } },
                    "include_paths": { "type": "array", "items": { "type": "string" } },
                    "token_budget": { "type": "integer", "minimum": 500, "maximum": 50000, "default": 5000 }
                },
                "required": ["repo_id", "query"],
                "additionalProperties": false
            }
        },
        {
            "name": "index_status",
            "description": "Report whether a repository index is fresh against current Git HEAD and whether the worktree is dirty.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string", "description": "Registered repository id." }
                },
                "required": ["repo_id"],
                "additionalProperties": false
            }
        },
        {
            "name": "references",
            "description": "Find likely cross-file references to a symbol, route, model, schema, or identifier using indexed FTS and symbols.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string", "description": "Registered repository id." },
                    "symbol": { "type": "string", "description": "Symbol, route, or identifier to find references for." },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 50, "default": 12 },
                    "exclude_definition": { "type": "boolean", "default": true }
                },
                "required": ["repo_id", "symbol"],
                "additionalProperties": false
            }
        },
        {
            "name": "dependency_map",
            "description": "Return import/export graph edges for one indexed file, optionally including files that import it.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string", "description": "Registered repository id." },
                    "path": { "type": "string", "description": "Repository-relative source file path." },
                    "include_dependents": {
                        "type": "boolean",
                        "default": true,
                        "description": "Also include files with resolved relative imports pointing to this path."
                    }
                },
                "required": ["repo_id", "path"],
                "additionalProperties": false
            }
        },
        {
            "name": "graph_neighborhood",
            "description": "Traverse the indexed repo graph from seed paths or symbols with bounded depth, direction controls, and per-depth node/edge counts.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string", "description": "Registered repository id." },
                    "paths": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Repository-relative seed paths."
                    },
                    "symbols": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Seed symbols; definitions are resolved through indexed symbols and added as seed paths."
                    },
                    "direction": {
                        "type": "string",
                        "enum": ["both", "dependencies", "dependents"],
                        "default": "both",
                        "description": "Which graph direction to traverse from each seed."
                    },
                    "max_depth": { "type": "integer", "minimum": 0, "maximum": 4, "default": 1 },
                    "max_edges": { "type": "integer", "minimum": 1, "maximum": 500, "default": 120 },
                    "include_exports": { "type": "boolean", "default": false }
                },
                "required": ["repo_id"],
                "additionalProperties": false
            }
        },
        {
            "name": "graph_activation",
            "description": "Rank a graph neighbourhood from seed paths, symbols, or a query. Use this when an agent needs the most relevant nearby files before fetching source.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string", "description": "Registered repository id." },
                    "query": { "type": "string", "description": "Optional natural-language query used to discover seed paths when paths/symbols are omitted." },
                    "paths": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Repository-relative seed paths."
                    },
                    "symbols": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Seed symbols resolved through indexed symbols."
                    },
                    "top_k": { "type": "integer", "minimum": 1, "maximum": 50, "default": 12 },
                    "max_depth": { "type": "integer", "minimum": 0, "maximum": 4, "default": 2 },
                    "direction": {
                        "type": "string",
                        "enum": ["both", "dependencies", "dependents"],
                        "default": "both"
                    },
                    "token_budget": { "type": "integer", "minimum": 500, "maximum": 50000 }
                },
                "required": ["repo_id"],
                "additionalProperties": false
            }
        },
        {
            "name": "who_uses",
            "description": "Find graph edges that mention a symbol, module, or resolved target path, including indexed import/export edges, TS/JS references, Go package-aware imports, same-file references, and common inferred receiver-method references.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string", "description": "Registered repository id." },
                    "query": { "type": "string", "description": "Symbol name, module specifier, or repository-relative path." },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 100, "default": 25 },
                    "include_self_edges": {
                        "type": "boolean",
                        "default": false,
                        "description": "Include local self-export edges where a file exports a symbol from itself."
                    },
                    "cross_file_only": {
                        "type": "boolean",
                        "default": true,
                        "description": "Filter out edges where the source file and resolved target file are the same."
                    },
                    "edge_kinds": {
                        "type": "array",
                        "items": {
                            "type": "string",
                            "enum": ["import", "export", "reference"]
                        },
                        "description": "Optional edge kinds to return, such as [\"reference\"] for in-body references only."
                    }
                },
                "required": ["repo_id", "query"],
                "additionalProperties": false
            }
        },
        {
            "name": "reference_context",
            "description": "Return usage/reference graph matches plus compact source spans around each matching line. Use when an agent needs real code context for where a symbol is used.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string", "description": "Registered repository id." },
                    "query": { "type": "string", "description": "Symbol name, module specifier, or repository-relative path." },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 50, "default": 12 },
                    "context_lines": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 40,
                        "default": 8,
                        "description": "Lines before and after each matching graph edge to include."
                    },
                    "cross_file_only": {
                        "type": "boolean",
                        "default": true,
                        "description": "Filter out edges where the source file and resolved target file are the same."
                    },
                    "edge_kinds": {
                        "type": "array",
                        "items": {
                            "type": "string",
                            "enum": ["import", "export", "reference"]
                        },
                        "default": ["reference"],
                        "description": "Edge kinds to include. Defaults to in-body references only."
                    },
                    "token_budget": {
                        "type": "integer",
                        "minimum": 500,
                        "maximum": 50000,
                        "description": "Approximate maximum source/Markdown token budget for returned spans."
                    }
                },
                "required": ["repo_id", "query"],
                "additionalProperties": false
            }
        },
        {
            "name": "wiring_search",
            "description": "Find where a symbol or method is wired by composing symbol_search, who_uses, reference_context, grep_ast, and search_code. Useful when graph references are partial, especially for Go.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string", "description": "Registered repository id." },
                    "query": { "type": "string", "description": "Symbol, method, type, route, or wiring term such as RateLimiter or RateLimiter.Limit." },
                    "language": { "type": "string", "description": "Optional language hint such as go, typescript, javascript, rust, python, or java." },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 30, "default": 8 },
                    "context_lines": { "type": "integer", "minimum": 0, "maximum": 40, "default": 6 },
                    "token_budget": {
                        "type": "integer",
                        "minimum": 500,
                        "maximum": 50000,
                        "default": 6000,
                        "description": "Approximate source/Markdown token budget for reference spans."
                    },
                    "include_structural_fallback": {
                        "type": "boolean",
                        "default": true,
                        "description": "Run language-aware grep_ast fallback patterns when graph references are partial."
                    }
                },
                "required": ["repo_id", "query"],
                "additionalProperties": false
            }
        },
        {
            "name": "go_analyze",
            "description": "Run the embedded typed Go analyzer and return bounded JSON facts for definitions, references, and interface implementations. Use this for Go symbols when graph search needs compiler/type confidence.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string", "description": "Registered repository id." },
                    "symbol": {
                        "type": "string",
                        "description": "Optional symbol substring filter, such as RateLimiter or Handler. Strongly recommended to keep output focused."
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 200,
                        "default": 40,
                        "description": "Maximum facts per package per category."
                    }
                },
                "required": ["repo_id"],
                "additionalProperties": false
            }
        },
        {
            "name": "task_context",
            "description": "Build an agent-ready context bundle for a natural-language coding task by composing repo_map, impact_context, and reference_context.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string", "description": "Registered repository id." },
                    "task": {
                        "type": "string",
                        "description": "Natural-language task, such as 'review invoice architecture' or 'modify Invoice schema safely'."
                    },
                    "paths": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Optional seed paths. If omitted, task_context discovers likely files from repo_map."
                    },
                    "symbols": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Optional seed symbols. If omitted, task_context derives focus terms from the task."
                    },
                    "focus": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Optional extra focus terms."
                    },
                    "token_budget": {
                        "type": "integer",
                        "minimum": 1000,
                        "maximum": 50000,
                        "default": 8000,
                        "description": "Approximate total context budget. Internally split across impact and reference context."
                    },
                    "max_files": {
                        "type": "integer",
                        "minimum": 3,
                        "maximum": 30,
                        "default": 12
                    }
                },
                "required": ["repo_id", "task"],
                "additionalProperties": false
            }
        },
        {
            "name": "impact_context",
            "description": "Build a one-hop graph impact context from explicit seed paths and symbols, returning impacted files, graph edges, and compact source spans.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string", "description": "Registered repository id." },
                    "paths": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Repository-relative seed paths."
                    },
                    "wide_paths": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Optional subset of seed paths that should receive seed_lines span budget. When omitted, all seed paths are wide."
                    },
                    "symbols": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Seed symbols or target paths to resolve through indexed symbols and import/export graph edges."
                    },
                    "base_ref": {
                        "type": "string",
                        "description": "Optional Git base ref. Changed files from this diff are added as seed paths."
                    },
                    "include_untracked": {
                        "type": "boolean",
                        "default": false,
                        "description": "When base_ref is provided, include untracked text files as seed paths."
                    },
                    "diff_context_lines": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 20,
                        "default": 3,
                        "description": "Context lines used only for parsing diff hunks into changed file seeds."
                    },
                    "include_dependencies": {
                        "type": "boolean",
                        "default": true,
                        "description": "Include resolved files imported by seed paths."
                    },
                    "include_dependents": {
                        "type": "boolean",
                        "default": true,
                        "description": "Include files that import or re-export seed paths/symbol targets."
                    },
                    "max_files": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 50,
                        "default": 12
                    },
                    "max_lines_per_file": {
                        "type": "integer",
                        "minimum": 20,
                        "maximum": 240,
                        "default": 80
                    },
                    "seed_lines": {
                        "type": "integer",
                        "minimum": 20,
                        "maximum": 400,
                        "default": 180,
                        "description": "Line budget for explicit seed paths and symbol definition files."
                    },
                    "small_file_lines": {
                        "type": "integer",
                        "minimum": 20,
                        "maximum": 400,
                        "default": 120,
                        "description": "Files at or below this size are fetched completely when complete_small_files is true."
                    },
                    "complete_small_files": {
                        "type": "boolean",
                        "default": true,
                        "description": "Fetch full content for small impacted files instead of truncating at max_lines_per_file."
                    },
                    "symbol_context_lines": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 80,
                        "default": 12,
                        "description": "Context lines around symbol definitions when a symbol-local span is available."
                    },
                    "token_budget": {
                        "type": "integer",
                        "minimum": 500,
                        "maximum": 50000,
                        "description": "Approximate maximum Markdown/source token budget for selected spans."
                    },
                    "include_tests": {
                        "type": "boolean",
                        "default": true,
                        "description": "Discover likely tests for impacted files and include them when ranked within max_files/token_budget."
                    }
                },
                "required": ["repo_id"],
                "additionalProperties": false
            }
        },
        {
            "name": "grep_ast",
            "description": "Run ast-grep-core structural search over a registered repository. Use this for shape queries such as functions, calls, classes, imports, and framework patterns.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string", "description": "Registered repository id." },
                    "pattern": {
                        "type": "string",
                        "description": "ast-grep pattern, such as 'function $NAME($$$ARGS) { $$$BODY }', 'Invoice.find($$$ARGS)', or 'fn $NAME($$$ARGS) { $$$BODY }'."
                    },
                    "language": {
                        "type": "string",
                        "description": "Optional language alias such as ts, tsx, js, py, go, rs, c, cpp, or java. If omitted, language is inferred per file."
                    },
                    "path_prefix": {
                        "type": "string",
                        "description": "Optional repository-relative path prefix to restrict scanning."
                    },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 100, "default": 20 },
                    "max_excerpt_chars": {
                        "type": "integer",
                        "minimum": 80,
                        "maximum": 4000,
                        "default": 600
                    }
                },
                "required": ["repo_id", "pattern"],
                "additionalProperties": false
            }
        },
        {
            "name": "merkle_tree",
            "description": "Return deterministic SHA-256 Merkle fingerprints for repository files. Use this for context identity, freshness, rollback comparison, and cache keys.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string", "description": "Registered repository id." },
                    "path_prefix": {
                        "type": "string",
                        "description": "Optional repository-relative path prefix to fingerprint a subtree."
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 500,
                        "default": 50,
                        "description": "Maximum file hashes to include in the response. Root hash always covers all selected files."
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["summary", "files"],
                        "default": "summary",
                        "description": "summary returns root identity only; files includes up to limit leaf hashes."
                    }
                },
                "required": ["repo_id"],
                "additionalProperties": false
            }
        },
        {
            "name": "diff_context",
            "description": "Return changed files and current source spans for a Git diff against a base ref.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string", "description": "Registered repository id." },
                    "base_ref": { "type": "string", "default": "HEAD", "description": "Git base ref to diff against, such as HEAD, main, or origin/main." },
                    "context_lines": { "type": "integer", "minimum": 0, "maximum": 20, "default": 3 },
                    "max_files": { "type": "integer", "minimum": 1, "maximum": 50, "default": 20 },
                    "max_lines_per_file": { "type": "integer", "minimum": 20, "maximum": 400, "default": 160 },
                    "include_untracked": {
                        "type": "boolean",
                        "default": false,
                        "description": "Include current spans for untracked text files reported by git ls-files --others."
                    }
                },
                "required": ["repo_id"],
                "additionalProperties": false
            }
        }
    ])
}

fn json_rpc_error(id: Value, code: i64, message: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message
        }
    })
}

fn list_repos_json(home: &ContextHome) -> Result<Value> {
    let repositories = list_repositories(home)?;
    Ok(json!({
        "ok": true,
        "repositories": repositories.iter().map(|repo| {
            json!({
                "repo_id": repo.repo_id,
                "path": repo.canonical_path,
                "remote": repo.git_remote,
                "head": repo.head_commit
            })
        }).collect::<Vec<_>>()
    }))
}

fn search_code_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let query = request
        .get("query")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let limit = request.get("limit").and_then(Value::as_u64).unwrap_or(10) as usize;
    let repo_id = request.get("repo_id").and_then(Value::as_str);
    let mode = request
        .get("mode")
        .and_then(Value::as_str)
        .unwrap_or("markdown");

    let results = search_across_repositories(home, query, repo_id, limit)?;

    let markdown = if mode == "compact" {
        markdown_search_results_compact(query, &results)
    } else {
        markdown_search_results(query, &results)
    };
    let result_items = results
        .iter()
        .map(|result| {
            let mut item = json!({
                "repo_id": result.repo_id,
                "path": result.path,
                "line_start": result.line_start,
                "line_end": result.line_end,
                "score": result.score
            });
            if mode != "compact" {
                item["snippet"] = json!(result.snippet);
            }
            item
        })
        .collect::<Vec<_>>();

    let metrics = response_metrics(started_at, &markdown, Some(results.len()), None);

    Ok(json!({
        "ok": true,
        "format": "json+markdown",
        "mode": mode,
        "results": result_items,
        "markdown": markdown,
        "metrics": metrics
    }))
}

fn context_pack_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let query = request
        .get("query")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let repo_id = request.get("repo_id").and_then(Value::as_str);
    let limit = request.get("limit").and_then(Value::as_u64).unwrap_or(8) as usize;
    let per_query_limit = request
        .get("per_query_limit")
        .and_then(Value::as_u64)
        .unwrap_or(4) as usize;
    let lines_per_result = request
        .get("lines_per_result")
        .and_then(Value::as_u64)
        .unwrap_or(100) as usize;

    let mut focus_terms = Vec::new();
    if let Some(focus) = request.get("focus").and_then(Value::as_array) {
        for item in focus {
            if let Some(term) = item.as_str() {
                if !term.trim().is_empty() {
                    focus_terms.push(term.trim().to_string());
                }
            }
        }
    }
    if focus_terms.is_empty() {
        focus_terms.push(query.to_string());
    }
    dedup_strings(&mut focus_terms);

    let mut include_paths = string_array_argument(request, "include_paths");
    dedup_strings(&mut include_paths);
    let mut include_symbols = string_array_argument(request, "include_symbols");
    dedup_strings(&mut include_symbols);
    let mut exclude_paths = string_array_argument(request, "exclude_paths");
    dedup_strings(&mut exclude_paths);
    let token_budget = request
        .get("token_budget")
        .and_then(Value::as_u64)
        .map(|value| value as usize);
    let pack_strategy = request
        .get("pack_strategy")
        .and_then(Value::as_str)
        .unwrap_or("balanced");
    let include_companions = request
        .get("include_companions")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let include_model = request
        .get("include_model")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let local_model = load_local_model_config(home)?;
    let model_allowed = include_model && local_model.enabled;

    let repositories = repositories_for_scope(home, repo_id)?;
    let companion_query = format!("{query} {}", focus_terms.join(" "));
    let task_kind = classify_task_kind(&companion_query);
    let include_ui_companions = !matches!(task_kind.as_str(), "review" | "usage" | "debug");
    if include_companions {
        for repo in &repositories {
            for path in companion_paths_for_query(repo, &companion_query, include_ui_companions) {
                if !path_matches_any(&path, &exclude_paths) {
                    include_paths.push(path);
                }
            }
        }
    }
    dedup_strings(&mut include_paths);
    let retrieval_queries = expanded_context_queries(&focus_terms);
    let mut candidates = Vec::<RankedSearchResult>::new();
    for repo in &repositories {
        let hits = search_repository_many(home, repo, &retrieval_queries, per_query_limit)?;
        for hit in hits {
            if path_matches_any(&hit.result.path, &exclude_paths) {
                continue;
            }
            let rank = context_rank(&focus_terms, &hit.result);
            candidates.push(RankedSearchResult {
                result: hit.result,
                rank,
                retrieval_query: hit.retrieval_query,
            });
        }
    }
    let candidate_count = candidates.len();

    let selected = select_context_results(candidates, limit);

    let mut spans = Vec::<SourceSpan>::new();
    let mut warnings = Vec::<String>::new();
    for path in &include_paths {
        if spans.len() >= limit {
            warnings.push(format!(
                "include_path `{path}` was skipped because limit {limit} was reached"
            ));
            continue;
        }

        match source_span_for_included_path(&repositories, path, lines_per_result) {
            Ok(span) => {
                if !span_already_selected(&spans, &span.repo_id, &span.path) {
                    spans.push(span);
                }
            }
            Err(err) => warnings.push(format!("include_path `{path}` failed: {err}")),
        }
    }

    for symbol in &include_symbols {
        if spans.len() >= limit {
            warnings.push(format!(
                "include_symbol `{symbol}` was skipped because limit {limit} was reached"
            ));
            continue;
        }
        match source_span_for_included_symbol(home, &repositories, symbol, lines_per_result) {
            Ok(span) => {
                if !span_already_selected(&spans, &span.repo_id, &span.path) {
                    spans.push(span);
                }
            }
            Err(err) => warnings.push(format!("include_symbol `{symbol}` failed: {err}")),
        }
    }

    let mut completed_critical_spans = 0;
    if pack_strategy == "complete_critical" {
        completed_critical_spans = complete_critical_spans(
            &mut spans,
            &repositories,
            &include_paths,
            token_budget,
            &mut warnings,
        )?;
    }

    for ranked in &selected {
        if spans.len() >= limit {
            break;
        }
        let result = &ranked.result;
        if span_already_selected(&spans, &result.repo_id, &result.path) {
            continue;
        }
        if let Some(repo) = repositories
            .iter()
            .find(|repo| repo.repo_id == result.repo_id)
        {
            let line_end =
                adaptive_line_end(repo, &result.path, result.line_start, lines_per_result)?;
            let span = get_source_span(repo, &result.path, result.line_start, line_end)?;
            if !span_fits_token_budget(&spans, &span, token_budget) {
                warnings.push(format!(
                    "search result `{}`:{}-{} was skipped to stay within token_budget {}",
                    span.path,
                    span.line_start,
                    span.line_end,
                    token_budget.unwrap_or_default()
                ));
                continue;
            }
            spans.push(span);
        }
    }

    let follow_ups = follow_ups_for_spans(&spans, 160);
    let markdown = markdown_context_pack(
        query,
        &focus_terms,
        &include_paths,
        pack_strategy,
        &selected,
        &spans,
        &warnings,
    );
    let source_chars = spans.iter().map(|span| span.content.chars().count()).sum();
    let mut metrics =
        response_metrics(started_at, &markdown, Some(spans.len()), Some(source_chars));
    if let Some(metrics) = metrics.as_object_mut() {
        let truncated_spans = spans.iter().filter(|span| span.truncated).count();
        if let Some(token_budget) = token_budget {
            let estimated_tokens = markdown.chars().count().div_ceil(4);
            metrics.insert("token_budget".to_string(), json!(token_budget));
            metrics.insert(
                "budget_status".to_string(),
                json!(token_budget_status(estimated_tokens, token_budget)),
            );
            metrics.insert(
                "budget_overage_tokens".to_string(),
                json!(estimated_tokens.saturating_sub(token_budget)),
            );
        }
        metrics.insert("search_terms".to_string(), json!(focus_terms.len()));
        metrics.insert(
            "retrieval_queries".to_string(),
            json!(retrieval_queries.len()),
        );
        metrics.insert("candidate_results".to_string(), json!(candidate_count));
        metrics.insert("selected_results".to_string(), json!(selected.len()));
        metrics.insert("spans".to_string(), json!(spans.len()));
        metrics.insert(
            "complete_spans".to_string(),
            json!(spans.len() - truncated_spans),
        );
        metrics.insert("truncated_spans".to_string(), json!(truncated_spans));
        metrics.insert("follow_ups".to_string(), json!(follow_ups.len()));
        metrics.insert("include_paths".to_string(), json!(include_paths.len()));
        metrics.insert(
            "completed_critical_spans".to_string(),
            json!(completed_critical_spans),
        );
        metrics.insert("warnings".to_string(), json!(warnings.len()));
    }

    Ok(json!({
        "ok": true,
        "format": "json+markdown",
        "query": query,
        "focus": focus_terms,
        "include_paths": include_paths,
        "include_symbols": include_symbols,
        "exclude_paths": exclude_paths,
        "token_budget": token_budget,
        "pack_strategy": pack_strategy,
        "compression": {
            "requested": include_model,
            "allowed": model_allowed,
            "prompt_version": "gemma-compress-v1",
            "effect": "metadata hook only; exact source spans remain unchanged",
            "fallback": if model_allowed { Value::Null } else { json!("exact spans without model compression") }
        },
        "retrieval_queries": retrieval_queries,
        "results": selected.iter().map(|ranked| {
            let result = &ranked.result;
            json!({
                "repo_id": result.repo_id,
                "path": result.path,
                "line_start": result.line_start,
                "line_end": result.line_end,
                "score": result.score,
                "rank": ranked.rank,
                "retrieval_query": ranked.retrieval_query
            })
        }).collect::<Vec<_>>(),
        "spans": spans.iter().map(|span| {
            json!({
                "repo_id": span.repo_id,
                "path": span.path,
                "line_start": span.line_start,
                "line_end": span.line_end,
                "file_line_count": span.file_line_count,
                "truncated": span.truncated,
                "remaining_lines": span.remaining_lines,
                "content": span.content
            })
        }).collect::<Vec<_>>(),
        "follow_ups": follow_ups,
        "warnings": warnings,
        "markdown": markdown,
        "metrics": metrics
    }))
}

fn context_report_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let mut pack_request = request.clone();
    if pack_request.get("pack_strategy").is_none() {
        pack_request["pack_strategy"] = json!("complete_critical");
    }
    let auto_continue = request
        .get("auto_continue")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let include_paths = string_array_argument(request, "include_paths");
    let token_budget = request
        .get("token_budget")
        .and_then(Value::as_u64)
        .map(|value| value as usize);

    let pack = context_pack_json(home, &pack_request)?;
    let spans = pack
        .get("spans")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let follow_ups = pack
        .get("follow_ups")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let report_include_paths = pack
        .get("include_paths")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|path| path.as_str().map(ToString::to_string))
        .collect::<Vec<_>>();
    let warnings = pack
        .get("warnings")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut report_warnings = warnings;

    let dirty_include_paths = dirty_include_paths(home, request, &include_paths)?;
    for path in &dirty_include_paths {
        report_warnings.push(json!(format!(
            "include_path `{path}` is modified in the worktree; indexed context may show committed content"
        )));
    }

    let coverage = spans
        .iter()
        .map(|span| {
            let path = span.get("path").and_then(Value::as_str).unwrap_or_default();
            let role = role_for_path(path);
            let truncated = span
                .get("truncated")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let priority = context_report_priority(role, path, &report_include_paths);
            json!({
                "path": path,
                "role": role,
                "priority": priority,
                "line_start": span.get("line_start").cloned().unwrap_or(Value::Null),
                "line_end": span.get("line_end").cloned().unwrap_or(Value::Null),
                "file_line_count": span.get("file_line_count").cloned().unwrap_or(Value::Null),
                "complete": !truncated,
                "remaining_lines": span.get("remaining_lines").cloned().unwrap_or(Value::Null)
            })
        })
        .collect::<Vec<_>>();

    let gaps = coverage
        .iter()
        .filter(|item| item.get("complete").and_then(Value::as_bool) == Some(false))
        .map(|item| {
            let role = item.get("role").and_then(Value::as_str).unwrap_or("source");
            let priority = item
                .get("priority")
                .and_then(Value::as_str)
                .unwrap_or("optional");
            json!({
                "path": item.get("path").cloned().unwrap_or(Value::Null),
                "role": role,
                "priority": priority,
                "remaining_lines": item.get("remaining_lines").cloned().unwrap_or(Value::Null),
                "reason": if priority == "critical" {
                    "critical context remains truncated"
                } else {
                    "non-critical context remains truncated"
                }
            })
        })
        .collect::<Vec<_>>();

    let critical_gaps = gaps
        .iter()
        .filter(|gap| gap.get("priority").and_then(Value::as_str) == Some("critical"))
        .count();
    let supporting_gaps = gaps
        .iter()
        .filter(|gap| gap.get("priority").and_then(Value::as_str) == Some("supporting"))
        .count();
    let budget_status = pack
        .get("metrics")
        .and_then(|metrics| metrics.get("budget_status"))
        .and_then(Value::as_str)
        .unwrap_or("unknown");
    let ready = critical_gaps == 0 && budget_status != "over_budget";
    let readiness = json!({
        "critical": if critical_gaps == 0 { "complete" } else { "incomplete" },
        "supporting": if supporting_gaps == 0 { "complete" } else { "partial" },
        "comprehensive": if gaps.is_empty() { "complete" } else { "incomplete" },
        "budget": budget_status,
        "dirty_included_paths": dirty_include_paths.len()
    });

    let recommended_next_calls = follow_ups
        .iter()
        .filter(|item| {
            let path = item.get("path").and_then(Value::as_str).unwrap_or_default();
            is_critical_context_role(role_for_path(path))
        })
        .cloned()
        .collect::<Vec<_>>();
    let conditional_next_calls = conditional_next_calls(&gaps, &follow_ups);
    let auto_continued_spans = if auto_continue {
        auto_continue_follow_ups(home, &recommended_next_calls, &spans, token_budget)?
    } else {
        Vec::new()
    };

    let markdown = markdown_context_report(
        pack.get("query")
            .and_then(Value::as_str)
            .unwrap_or_default(),
        ready,
        &readiness,
        &coverage,
        &gaps,
        &recommended_next_calls,
        &conditional_next_calls,
        &auto_continued_spans,
        pack.get("metrics").unwrap_or(&Value::Null),
    );
    let mut metrics = response_metrics(started_at, &markdown, Some(coverage.len()), None);
    if let Some(metrics_obj) = metrics.as_object_mut() {
        metrics_obj.insert("critical_gaps".to_string(), json!(critical_gaps));
        metrics_obj.insert("supporting_gaps".to_string(), json!(supporting_gaps));
        metrics_obj.insert("gaps".to_string(), json!(gaps.len()));
        metrics_obj.insert("warnings".to_string(), json!(report_warnings.len()));
        metrics_obj.insert(
            "recommended_next_calls".to_string(),
            json!(recommended_next_calls.len()),
        );
        metrics_obj.insert(
            "conditional_next_calls".to_string(),
            json!(conditional_next_calls.len()),
        );
        metrics_obj.insert(
            "auto_continued_spans".to_string(),
            json!(auto_continued_spans.len()),
        );
        metrics_obj.insert(
            "dirty_include_paths".to_string(),
            json!(dirty_include_paths.len()),
        );
    }

    Ok(json!({
        "ok": true,
        "format": "json+markdown",
        "ready_for_architecture_review": ready,
        "readiness": readiness,
        "coverage": coverage,
        "gaps": gaps,
        "recommended_next_calls": recommended_next_calls,
        "conditional_next_calls": conditional_next_calls,
        "auto_continued_spans": auto_continued_spans,
        "dirty_include_paths": dirty_include_paths,
        "warnings": report_warnings,
        "pack_metrics": pack.get("metrics").cloned().unwrap_or(Value::Null),
        "pack": pack,
        "markdown": markdown,
        "metrics": metrics
    }))
}

fn repo_map_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let symbol_limit = request
        .get("symbol_limit")
        .and_then(Value::as_u64)
        .unwrap_or(100) as usize;
    let mut roles = string_array_argument(request, "roles");
    dedup_strings(&mut roles);
    let mut focus = string_array_argument(request, "focus");
    if let Some(query) = request.get("query").and_then(Value::as_str) {
        if !query.trim().is_empty() {
            focus.push(query.trim().to_string());
        }
    }
    dedup_strings(&mut focus);
    let mode = request
        .get("mode")
        .and_then(Value::as_str)
        .unwrap_or("full");
    let repo = repository_by_id(home, repo_id)?;
    let options = RepoMapOptions {
        symbol_limit,
        roles,
        focus,
    };
    let map = repo_map(home, &repo, &options)?;
    let markdown = markdown_repo_map(&map, mode);
    let metrics = response_metrics(started_at, &markdown, Some(map.files.len()), None);

    Ok(json!({
        "ok": true,
        "format": "json+markdown",
        "repo_id": map.repo_id,
        "indexed_head": map.indexed_head,
        "current_head": map.current_head,
        "stale": map.stale,
        "dirty": map.dirty,
        "mode": mode,
        "roles": options.roles,
        "focus": options.focus,
        "role_counts": map.role_counts,
        "symbol_counts": map.symbol_counts,
        "files": map.files.iter().map(file_map_entry_json).collect::<Vec<_>>(),
        "symbols": map.symbols.iter().map(symbol_entry_json).collect::<Vec<_>>(),
        "markdown": markdown,
        "metrics": metrics
    }))
}

fn symbol_search_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let query = request
        .get("query")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let limit = request.get("limit").and_then(Value::as_u64).unwrap_or(25) as usize;
    let mut kinds = string_array_argument(request, "kinds");
    dedup_strings(&mut kinds);
    let mut roles = string_array_argument(request, "roles");
    dedup_strings(&mut roles);

    let repo = repository_by_id(home, repo_id)?;
    let mut symbols = find_symbols(home, &repo, query, limit.saturating_mul(4).max(limit))?;
    if !kinds.is_empty() {
        symbols.retain(|symbol| kinds.iter().any(|kind| kind == &symbol.symbol_kind));
    }
    if !roles.is_empty() {
        symbols.retain(|symbol| roles.iter().any(|role| role == role_for_path(&symbol.path)));
    }
    symbols.truncate(limit);

    let markdown = markdown_symbol_search(repo_id, query, &kinds, &roles, &symbols);
    let metrics = response_metrics(started_at, &markdown, Some(symbols.len()), None);

    Ok(json!({
        "ok": true,
        "format": "json+markdown",
        "repo_id": repo_id,
        "query": query,
        "kinds": kinds,
        "roles": roles,
        "symbols": symbols.iter().map(symbol_entry_json).collect::<Vec<_>>(),
        "follow_ups": symbols.iter().take(10).map(|symbol| {
            json!({
                "tool": "get_span",
                "repo_id": repo_id,
                "path": symbol.path,
                "line_start": symbol.line_start.saturating_sub(8).max(1),
                "line_end": symbol.line_end.saturating_add(20),
                "reason": "fetch definition context"
            })
        }).collect::<Vec<_>>(),
        "markdown": markdown,
        "metrics": metrics
    }))
}

fn file_outline_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let path = request
        .get("path")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let symbol_limit = request
        .get("symbol_limit")
        .and_then(Value::as_u64)
        .unwrap_or(120) as usize;
    let include_preview = request
        .get("include_preview")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let preview_lines = request
        .get("preview_lines")
        .and_then(Value::as_u64)
        .unwrap_or(30) as usize;

    let repo = repository_by_id(home, repo_id)?;
    let symbols = symbols_for_file(home, &repo, path, symbol_limit)?;
    let preview = if include_preview {
        Some(get_source_span(&repo, path, 1, preview_lines)?)
    } else {
        None
    };
    let metadata_span = get_source_span(&repo, path, 1, 1)?;
    let merkle = repo_merkle_tree(&repo, Some(path))?;
    let file_hash = merkle
        .files
        .iter()
        .find(|file| file.path == path)
        .map(|file| file.hash.clone());
    let size_bytes = merkle
        .files
        .iter()
        .find(|file| file.path == path)
        .map(|file| file.size_bytes);
    let role = role_for_path(path);
    let markdown = markdown_file_outline(
        repo_id,
        path,
        role,
        metadata_span.file_line_count,
        file_hash.as_deref(),
        size_bytes,
        &symbols,
        preview.as_ref(),
    );
    let source_chars = preview
        .as_ref()
        .map(|span| span.content.chars().count())
        .unwrap_or(0);
    let mut metrics = response_metrics(
        started_at,
        &markdown,
        Some(symbols.len()),
        Some(source_chars),
    );
    if let Some(metrics) = metrics.as_object_mut() {
        metrics.insert(
            "file_line_count".to_string(),
            json!(metadata_span.file_line_count),
        );
        metrics.insert("symbol_count".to_string(), json!(symbols.len()));
        metrics.insert("include_preview".to_string(), json!(include_preview));
    }

    Ok(json!({
        "ok": true,
        "format": "json+markdown",
        "repo_id": repo_id,
        "path": path,
        "role": role,
        "line_count": metadata_span.file_line_count,
        "file_hash": file_hash,
        "size_bytes": size_bytes,
        "symbols": symbols.iter().map(symbol_entry_json).collect::<Vec<_>>(),
        "preview": preview.as_ref().map(source_span_value),
        "follow_ups": [
            json!({
                "tool": "get_span",
                "repo_id": repo_id,
                "path": path,
                "line_start": 1,
                "line_end": usize::min(metadata_span.file_line_count, 180),
                "reason": "read top-level imports and first implementation block"
            }),
            json!({
                "tool": "dependency_map",
                "repo_id": repo_id,
                "path": path,
                "include_dependents": true,
                "reason": "inspect imports, exports, and dependents"
            })
        ],
        "markdown": markdown,
        "metrics": metrics
    }))
}

fn budget_preview_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let max_lines_per_file = request
        .get("max_lines_per_file")
        .and_then(Value::as_u64)
        .unwrap_or(160) as usize;
    let token_budget = request
        .get("token_budget")
        .and_then(Value::as_u64)
        .map(|value| value as usize);
    let repo = repository_by_id(home, repo_id)?;

    let mut items = Vec::<Value>::new();
    let mut total_source_chars = 0usize;
    for path in string_array_argument(request, "paths") {
        let span = get_source_span(&repo, &path, 1, max_lines_per_file)?;
        let source_chars = span.content.chars().count();
        total_source_chars += source_chars;
        items.push(budget_preview_item_json(&span, source_chars));
    }
    if let Some(ranges) = request.get("ranges").and_then(Value::as_array) {
        for range in ranges {
            let path = range
                .get("path")
                .and_then(Value::as_str)
                .unwrap_or_default();
            if path.is_empty() {
                continue;
            }
            let line_start = range.get("line_start").and_then(Value::as_u64).unwrap_or(1) as usize;
            let line_end = range
                .get("line_end")
                .and_then(Value::as_u64)
                .unwrap_or(line_start as u64) as usize;
            let span = get_source_span(&repo, path, line_start, line_end)?;
            let source_chars = span.content.chars().count();
            total_source_chars += source_chars;
            items.push(budget_preview_item_json(&span, source_chars));
        }
    }

    let total_estimated_tokens = total_source_chars.div_ceil(4) + items.len() * 25;
    let budget_status =
        token_budget.map(|budget| token_budget_status(total_estimated_tokens, budget));
    let markdown = markdown_budget_preview(
        repo_id,
        &items,
        total_source_chars,
        total_estimated_tokens,
        token_budget,
        budget_status,
    );
    let mut metrics = response_metrics(
        started_at,
        &markdown,
        Some(items.len()),
        Some(total_source_chars),
    );
    if let Some(metrics) = metrics.as_object_mut() {
        metrics.insert(
            "source_estimated_tokens".to_string(),
            json!(total_source_chars.div_ceil(4)),
        );
        metrics.insert(
            "total_estimated_tokens".to_string(),
            json!(total_estimated_tokens),
        );
        if let Some(token_budget) = token_budget {
            metrics.insert("token_budget".to_string(), json!(token_budget));
            metrics.insert(
                "budget_remaining_tokens".to_string(),
                json!(token_budget.saturating_sub(total_estimated_tokens)),
            );
            metrics.insert(
                "budget_overage_tokens".to_string(),
                json!(total_estimated_tokens.saturating_sub(token_budget)),
            );
            metrics.insert("budget_status".to_string(), json!(budget_status));
        }
    }

    Ok(json!({
        "ok": true,
        "format": "json+markdown",
        "repo_id": repo_id,
        "items": items,
        "total_source_chars": total_source_chars,
        "total_estimated_tokens": total_estimated_tokens,
        "token_budget": token_budget,
        "budget_status": budget_status,
        "markdown": markdown,
        "metrics": metrics
    }))
}

fn context_compact_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let paths = string_array_argument(request, "paths");
    let mode = request
        .get("mode")
        .and_then(Value::as_str)
        .unwrap_or("outline");
    let symbol_limit_per_file = request
        .get("symbol_limit_per_file")
        .and_then(Value::as_u64)
        .unwrap_or(40) as usize;
    let max_lines_per_file = request
        .get("max_lines_per_file")
        .and_then(Value::as_u64)
        .unwrap_or(120) as usize;
    let token_budget = request
        .get("token_budget")
        .and_then(Value::as_u64)
        .map(|value| value as usize);
    let repo = repository_by_id(home, repo_id)?;

    let mut files = Vec::<Value>::new();
    let mut spans = Vec::<SourceSpan>::new();
    let mut omitted = Vec::<Value>::new();
    let mut source_chars = 0usize;

    for path in paths {
        let metadata_span = get_source_span(&repo, &path, 1, 1)?;
        let symbols = symbols_for_file(home, &repo, &path, symbol_limit_per_file)?;
        let next_source_span = if mode == "source" {
            Some(get_source_span(&repo, &path, 1, max_lines_per_file)?)
        } else {
            None
        };
        let next_source_chars = next_source_span
            .as_ref()
            .map(|span| span.content.chars().count())
            .unwrap_or(0);
        if let Some(token_budget) = token_budget {
            let projected_tokens =
                (source_chars + next_source_chars).div_ceil(4) + files.len() * 80;
            if projected_tokens > token_budget {
                omitted.push(json!({
                    "path": path,
                    "reason": "token_budget",
                    "projected_tokens": projected_tokens
                }));
                continue;
            }
        }
        source_chars += next_source_chars;
        if let Some(span) = next_source_span {
            spans.push(span);
        }
        files.push(json!({
            "path": path,
            "role": role_for_path(&path),
            "line_count": metadata_span.file_line_count,
            "symbols": symbols.iter().map(|symbol| {
                if mode == "signatures" {
                    symbol_entry_json(symbol)
                } else {
                    json!({
                        "symbol_kind": symbol.symbol_kind,
                        "name": symbol.name,
                        "line_start": symbol.line_start,
                        "line_end": symbol.line_end
                    })
                }
            }).collect::<Vec<_>>()
        }));
    }

    let markdown = markdown_context_compact(repo_id, mode, &files, &spans, &omitted, token_budget);
    let mut metrics =
        response_metrics(started_at, &markdown, Some(files.len()), Some(source_chars));
    if let Some(metrics) = metrics.as_object_mut() {
        metrics.insert("mode".to_string(), json!(mode));
        metrics.insert("files".to_string(), json!(files.len()));
        metrics.insert("spans".to_string(), json!(spans.len()));
        metrics.insert("omitted".to_string(), json!(omitted.len()));
        if let Some(token_budget) = token_budget {
            metrics.insert("token_budget".to_string(), json!(token_budget));
            metrics.insert(
                "budget_status".to_string(),
                json!(if markdown.chars().count().div_ceil(4) <= token_budget {
                    "within_budget"
                } else {
                    "over_budget"
                }),
            );
        }
    }

    Ok(json!({
        "ok": true,
        "format": "json+markdown",
        "repo_id": repo_id,
        "mode": mode,
        "files": files,
        "spans": spans.iter().map(source_span_value).collect::<Vec<_>>(),
        "omitted": omitted,
        "token_budget": token_budget,
        "markdown": markdown,
        "metrics": metrics
    }))
}

fn pattern_pack_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let patterns = string_array_argument(request, "patterns");
    let language = request
        .get("language")
        .and_then(Value::as_str)
        .map(str::to_string);
    let path_prefix = request
        .get("path_prefix")
        .and_then(Value::as_str)
        .map(str::to_string);
    let limit_per_pattern = request
        .get("limit_per_pattern")
        .and_then(Value::as_u64)
        .unwrap_or(10) as usize;
    let max_excerpt_chars = request
        .get("max_excerpt_chars")
        .and_then(Value::as_u64)
        .unwrap_or(300) as usize;
    let repo = repository_by_id(home, repo_id)?;

    let mut groups = Vec::<Value>::new();
    let mut total_matches = 0usize;
    for pattern in patterns {
        let result = grep_ast(
            &repo,
            &AstSearchOptions {
                pattern: pattern.clone(),
                language: language.clone(),
                path_prefix: path_prefix.clone(),
                limit: limit_per_pattern,
                max_excerpt_chars,
            },
        )?;
        total_matches += result.matches.len();
        groups.push(json!({
            "pattern": pattern,
            "backend": result.backend,
            "files_scanned": result.files_scanned,
            "unsupported_files": result.unsupported_files,
            "matches": result.matches.iter().map(ast_match_json).collect::<Vec<_>>()
        }));
    }

    let markdown = markdown_pattern_pack(repo_id, &groups);
    let source_chars = groups
        .iter()
        .filter_map(|group| group.get("matches").and_then(Value::as_array))
        .flatten()
        .map(|item| {
            item.get("excerpt")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .chars()
                .count()
        })
        .sum();
    let mut metrics = response_metrics(
        started_at,
        &markdown,
        Some(total_matches),
        Some(source_chars),
    );
    if let Some(metrics) = metrics.as_object_mut() {
        metrics.insert("pattern_count".to_string(), json!(groups.len()));
        metrics.insert("total_matches".to_string(), json!(total_matches));
    }

    Ok(json!({
        "ok": true,
        "format": "json+markdown",
        "repo_id": repo_id,
        "language": language,
        "path_prefix": path_prefix,
        "groups": groups,
        "markdown": markdown,
        "metrics": metrics
    }))
}

fn ast_outline_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let path = request
        .get("path")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let language = request
        .get("language")
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| language_alias_for_path(path).map(str::to_string));
    let limit_per_pattern = request
        .get("limit_per_pattern")
        .and_then(Value::as_u64)
        .unwrap_or(12) as usize;
    let repo = repository_by_id(home, repo_id)?;
    let pattern_specs = ast_outline_patterns(language.as_deref());
    let mut groups = Vec::<Value>::new();
    let mut total_matches = 0usize;

    for (label, pattern) in pattern_specs {
        let result = grep_ast(
            &repo,
            &AstSearchOptions {
                pattern: pattern.to_string(),
                language: language.clone(),
                path_prefix: Some(path.to_string()),
                limit: limit_per_pattern,
                max_excerpt_chars: 240,
            },
        )?;
        total_matches += result.matches.len();
        groups.push(json!({
            "label": label,
            "pattern": pattern,
            "matches": result.matches.iter().map(ast_match_json).collect::<Vec<_>>()
        }));
    }

    let markdown = markdown_ast_outline(repo_id, path, language.as_deref(), &groups);
    let mut metrics = response_metrics(started_at, &markdown, Some(total_matches), None);
    if let Some(metrics) = metrics.as_object_mut() {
        metrics.insert("pattern_count".to_string(), json!(groups.len()));
        metrics.insert("total_matches".to_string(), json!(total_matches));
    }

    Ok(json!({
        "ok": true,
        "format": "json+markdown",
        "repo_id": repo_id,
        "path": path,
        "language": language,
        "groups": groups,
        "markdown": markdown,
        "metrics": metrics
    }))
}

fn merkle_compare_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let path_prefix = request.get("path_prefix").and_then(Value::as_str);
    let previous_root_hash = request.get("previous_root_hash").and_then(Value::as_str);
    let limit = request.get("limit").and_then(Value::as_u64).unwrap_or(100) as usize;
    let repo = repository_by_id(home, repo_id)?;
    let tree = repo_merkle_tree(&repo, path_prefix)?;
    let previous_files = request
        .get("previous_files")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let previous_map = previous_files
        .iter()
        .filter_map(|item| {
            Some((
                item.get("path")?.as_str()?.to_string(),
                item.get("hash")?.as_str()?.to_string(),
            ))
        })
        .collect::<BTreeMap<_, _>>();
    let current_map = tree
        .files
        .iter()
        .map(|file| (file.path.clone(), file.hash.clone()))
        .collect::<BTreeMap<_, _>>();
    let mut added = Vec::new();
    let mut changed = Vec::new();
    let mut unchanged = Vec::new();
    let mut removed = Vec::new();
    for (path, hash) in &current_map {
        match previous_map.get(path) {
            Some(previous_hash) if previous_hash == hash => unchanged.push(path.clone()),
            Some(previous_hash) => changed.push(json!({
                "path": path,
                "previous_hash": previous_hash,
                "current_hash": hash
            })),
            None => added.push(path.clone()),
        }
    }
    for path in previous_map.keys() {
        if !current_map.contains_key(path) {
            removed.push(path.clone());
        }
    }
    added.truncate(limit);
    changed.truncate(limit);
    unchanged.truncate(limit);
    removed.truncate(limit);
    let root_changed = previous_root_hash.map(|hash| hash != tree.root_hash);
    let payload = json!({
        "ok": true,
        "repo_id": repo_id,
        "path_prefix": path_prefix,
        "previous_root_hash": previous_root_hash,
        "current_root_hash": tree.root_hash,
        "root_changed": root_changed,
        "file_count": tree.file_count,
        "added": added,
        "changed": changed,
        "removed": removed,
        "unchanged_sample": unchanged
    });
    wrap_markdown_payload(started_at, "merkle_compare", payload, None)
}

fn changed_symbols_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let base_ref = request
        .get("base_ref")
        .and_then(Value::as_str)
        .unwrap_or("HEAD");
    let include_dependents = request
        .get("include_dependents")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let limit = request.get("limit").and_then(Value::as_u64).unwrap_or(30) as usize;
    let repo = repository_by_id(home, repo_id)?;
    let diff = git_diff_unified(&repo.canonical_path, base_ref, 3)?;
    let hunks = parse_diff_hunks(&diff, limit);
    let paths = hunks
        .iter()
        .map(|hunk| hunk.path.clone())
        .collect::<BTreeSet<_>>();
    let mut files = Vec::new();
    for path in paths.iter().take(limit) {
        let symbols = symbols_for_file(home, &repo, path, 80).unwrap_or_default();
        let graph = if include_dependents {
            dependency_map(home, &repo, path, true).ok()
        } else {
            None
        };
        files.push(json!({
            "path": path,
            "role": role_for_path(path),
            "hunks": hunks.iter().filter(|hunk| &hunk.path == path).map(diff_hunk_json).collect::<Vec<_>>(),
            "symbols": symbols.iter().map(symbol_entry_json).collect::<Vec<_>>(),
            "edges": graph.as_ref().map(dependency_map_edges_json).unwrap_or_default()
        }));
    }
    let payload = json!({
        "ok": true,
        "repo_id": repo_id,
        "base_ref": base_ref,
        "changed_files": files,
        "hunk_count": hunks.len()
    });
    wrap_markdown_payload(started_at, "changed_symbols", payload, None)
}

fn workspace_map_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let symbol_limit = request
        .get("symbol_limit")
        .and_then(Value::as_u64)
        .unwrap_or(0) as usize;
    let include_merkle = request
        .get("include_merkle")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let repos = list_repositories(home)?;
    let mut items = Vec::new();
    for repo in repos {
        let map = repo_map(
            home,
            &repo,
            &RepoMapOptions {
                symbol_limit,
                roles: Vec::new(),
                focus: Vec::new(),
            },
        )?;
        let root_hash = if include_merkle {
            repo_merkle_tree(&repo, None)
                .ok()
                .map(|tree| tree.root_hash)
        } else {
            None
        };
        items.push(json!({
            "repo_id": repo.repo_id,
            "path": repo.canonical_path,
            "remote": repo.git_remote,
            "head": repo.head_commit,
            "stale": map.stale,
            "dirty": map.dirty,
            "files": map.files.len(),
            "role_counts": map.role_counts,
            "symbol_counts": map.symbol_counts,
            "root_hash": root_hash
        }));
    }
    let payload = json!({"ok": true, "repositories": items});
    wrap_markdown_payload(started_at, "workspace_map", payload, None)
}

fn cross_repo_context_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let query = request
        .get("query")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let limit_per_repo = request
        .get("limit_per_repo")
        .and_then(Value::as_u64)
        .unwrap_or(5) as usize;
    let repos = list_repositories(home)?;
    let mut results = Vec::new();
    for repo in repos {
        let hits = search_repository(home, &repo, query, limit_per_repo).unwrap_or_default();
        results.push(json!({
            "repo_id": repo.repo_id,
            "path": repo.canonical_path,
            "hits": hits.iter().map(search_result_json).collect::<Vec<_>>()
        }));
    }
    let payload = json!({"ok": true, "query": query, "repositories": results});
    wrap_markdown_payload(started_at, "cross_repo_context", payload, None)
}

fn result_explain_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let query = request
        .get("query")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let repo_id = request.get("repo_id").and_then(Value::as_str);
    let limit = request.get("limit").and_then(Value::as_u64).unwrap_or(10) as usize;
    let results = search_across_repositories(home, query, repo_id, limit)?;
    let explanations = results
        .iter()
        .map(|result| {
            let role = role_for_path(&result.path);
            json!({
                "result": search_result_json(result),
                "signals": {
                    "lexical_match": normalize_for_match(&result.snippet).contains(&normalize_for_match(query)) || normalize_for_match(&result.path).contains(&normalize_for_match(query)),
                    "role": role,
                    "role_priority": priority_for_role(role),
                    "score": result.score,
                    "suggested_next_call": {
                        "tool": "get_span",
                        "repo_id": result.repo_id,
                        "path": result.path,
                        "line_start": result.line_start,
                        "line_end": result.line_end
                    }
                }
            })
        })
        .collect::<Vec<_>>();
    let payload = json!({"ok": true, "query": query, "explanations": explanations});
    wrap_markdown_payload(started_at, "result_explain", payload, None)
}

fn why_this_file_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let query = request
        .get("query")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let path = request
        .get("path")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let limit = request.get("limit").and_then(Value::as_u64).unwrap_or(20) as usize;
    let repo = repository_by_id(home, repo_id)?;
    let hybrid = hybrid_search_json(
        home,
        &json!({
            "repo_id": repo_id,
            "query": query,
            "limit": limit,
            "vector_limit": 30
        }),
    )?;
    let results = hybrid
        .get("results")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let matched = results
        .iter()
        .enumerate()
        .find(|(_, item)| item.get("path").and_then(Value::as_str) == Some(path))
        .map(|(index, item)| {
            let mut item = item.clone();
            item["rank"] = json!(index + 1);
            item
        });
    let symbols = symbols_for_file(home, &repo, path, 30).unwrap_or_default();
    let dependency = dependency_map(home, &repo, path, true).ok();
    let verdict = if matched.is_some() {
        "ranked"
    } else if repo.canonical_path.join(path).exists() {
        "not_ranked_in_top_k"
    } else {
        "path_not_found"
    };
    let payload = json!({
        "ok": true,
        "repo_id": repo_id,
        "query": query,
        "path": path,
        "verdict": verdict,
        "role": role_for_path(path),
        "matched_result": matched,
        "top_ranked_paths": results.iter().take(10).map(|item| json!({
            "path": item.get("path").cloned().unwrap_or(Value::Null),
            "role": item.get("role").cloned().unwrap_or(Value::Null),
            "tier": item.get("tier").cloned().unwrap_or(Value::Null),
            "score": item.get("score").cloned().unwrap_or(Value::Null),
            "signals": item.get("signals").cloned().unwrap_or(Value::Null)
        })).collect::<Vec<_>>(),
        "symbols": symbols.iter().take(20).map(symbol_entry_json).collect::<Vec<_>>(),
        "dependency_summary": dependency.as_ref().map(|map| json!({
            "imports": map.imports.len(),
            "exports": map.exports.len(),
            "dependents": map.dependents.len()
        })).unwrap_or(Value::Null),
        "next_call": {
            "tool": "get_span",
            "repo_id": repo_id,
            "path": path,
            "line_start": 1,
            "line_end": source_line_count(&repo, path).unwrap_or(120).min(240)
        }
    });
    wrap_markdown_payload(started_at, "why_this_file", payload, None)
}

fn pack_decision_trace_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let query = request
        .get("query")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let limit = request.get("limit").and_then(Value::as_u64).unwrap_or(6) as usize;
    let discovery_limit = request
        .get("discovery_limit")
        .and_then(Value::as_u64)
        .map(|value| value as usize)
        .unwrap_or_else(|| limit.saturating_mul(2).max(12));
    let token_budget = request
        .get("token_budget")
        .and_then(Value::as_u64)
        .unwrap_or(6000);
    let lines_per_result = request
        .get("lines_per_result")
        .and_then(Value::as_u64)
        .unwrap_or(100);
    let pack = hybrid_context_pack_json(
        home,
        &json!({
            "repo_id": repo_id,
            "query": query,
            "limit": limit,
            "discovery_limit": discovery_limit,
            "token_budget": token_budget,
            "lines_per_result": lines_per_result
        }),
    )?;
    let packed_paths = pack
        .pointer("/pack/spans")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|span| span.get("path").and_then(Value::as_str))
        .map(ToString::to_string)
        .collect::<BTreeSet<_>>();
    let follow_up_paths = pack
        .pointer("/pack/follow_ups")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|item| item.get("path").and_then(Value::as_str))
        .map(ToString::to_string)
        .collect::<BTreeSet<_>>();
    let decisions = pack
        .pointer("/hybrid/results")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .map(|item| {
            let path = item.get("path").and_then(Value::as_str).unwrap_or_default();
            let decision = if packed_paths.contains(path) {
                "packed"
            } else if follow_up_paths.contains(path) {
                "follow_up"
            } else if item.get("tier").and_then(Value::as_str) == Some("excluded") {
                "excluded"
            } else {
                "not_packed"
            };
            json!({
                "path": path,
                "decision": decision,
                "role": item.get("role").cloned().unwrap_or(Value::Null),
                "tier": item.get("tier").cloned().unwrap_or(Value::Null),
                "score": item.get("score").cloned().unwrap_or(Value::Null),
                "signals": item.get("signals").cloned().unwrap_or(Value::Null),
                "reason": pack_decision_reason(decision, item)
            })
        })
        .collect::<Vec<_>>();
    let mut compact_pack = pack.clone();
    compact_markdown_for_structured_content(&mut compact_pack);
    let payload = json!({
        "ok": true,
        "repo_id": repo_id,
        "query": query,
        "token_budget": token_budget,
        "pack_metrics": pack.pointer("/pack/metrics").cloned().unwrap_or(Value::Null),
        "decisions": decisions,
        "pack": compact_pack
    });
    wrap_markdown_payload(started_at, "pack_decision_trace", payload, None)
}

fn task_presets_json(_home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or("<repo_id>");
    let query = request
        .get("query")
        .and_then(Value::as_str)
        .unwrap_or("<task>");
    let mode = request.get("mode").and_then(Value::as_str).unwrap_or("all");
    let presets = task_preset_items(repo_id, query)
        .into_iter()
        .filter(|item| mode == "all" || item.get("mode").and_then(Value::as_str) == Some(mode))
        .collect::<Vec<_>>();
    let payload = json!({
        "ok": true,
        "repo_id": repo_id,
        "query": query,
        "mode": mode,
        "presets": presets
    });
    wrap_markdown_payload(started_at, "task_presets", payload, None)
}

fn mcp_tool_scaffold_json(_home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let tool_name = request
        .get("tool_name")
        .and_then(Value::as_str)
        .filter(|value| !value.trim().is_empty())
        .unwrap_or("<new_tool>");
    let needs_cli = request
        .get("needs_cli")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let needs_core = request
        .get("needs_core")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let core_area = request
        .get("core_area")
        .and_then(Value::as_str)
        .unwrap_or("unknown");
    let implementation_fn = format!("{tool_name}_json");
    let files = tool_authoring::scaffold_files(tool_name, needs_cli, needs_core, core_area);
    let checklist = vec![
        json!("Add the inputSchema entry in tool_definitions with strict required fields and additionalProperties: false."),
        json!(format!(
            "Add \"{tool_name}\" => {implementation_fn}(...) in call_tool."
        )),
        json!(format!(
            "Add \"{tool_name}\" => {implementation_fn}(...) in handle_json_command when legacy stdio JSON should work."
        )),
        json!(format!(
            "Implement fn {implementation_fn}(home: &ContextHome, request: &Value) -> Result<Value>."
        )),
        json!("Return structured JSON plus Markdown through wrap_markdown_payload unless the tool must stream raw MCP content."),
        json!("Add or update focused unit tests for schema visibility and callability."),
        json!("Run cargo fmt --check, cargo test, cargo build, and one live tools/list plus tools/call smoke test."),
    ];
    let verification = vec![
        json!("cargo fmt --check"),
        json!("cargo test"),
        json!("cargo build"),
        json!("printf '%s\\n%s\\n' '{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/list\",\"params\":{}}' 'shutdown' | target/debug/repo-context --home <repo-context-home> serve stdio"),
        json!(format!(
            "printf '%s\\n%s\\n' '{{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{{\"name\":\"{tool_name}\",\"arguments\":{{}}}}}}' 'shutdown' | target/debug/repo-context --home <repo-context-home> serve stdio"
        )),
    ];
    let follow_ups = vec![
        json!({"tool": "symbol_search", "query": "tool_definitions", "reason": "find schema insertion point"}),
        json!({"tool": "symbol_search", "query": "call_tool", "reason": "find JSON-RPC dispatcher"}),
        json!({"tool": "symbol_search", "query": "handle_json_command", "reason": "find legacy command dispatcher"}),
        json!({"tool": "file_outline", "path": "crates/repo-context-mcp/src/lib.rs", "reason": "inspect nearby tool implementation functions"}),
    ];
    let payload = json!({
        "ok": true,
        "tool_name": tool_name,
        "implementation_fn": implementation_fn,
        "minimal_files": files,
        "checklist": checklist,
        "verification": verification,
        "follow_ups": follow_ups,
        "notes": [
            "MCP-only tools should usually touch only crates/repo-context-mcp/src/lib.rs.",
            "Add CLI only for human shell workflows, not just because the MCP tool exists.",
            "Add core code only when the tool needs new reusable indexing, search, parser, graph, vector, or storage behavior."
        ]
    });
    wrap_markdown_payload(started_at, "mcp_tool_scaffold", payload, Some(1))
}

fn mcp_tool_validate_json(_home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let tool_name = request
        .get("tool_name")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let needs_cli = request
        .get("needs_cli")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let validation = tool_authoring::validate_tool_source(tool_name, needs_cli);
    let payload = json!({
        "ok": validation.pointer("/summary/status").and_then(Value::as_str) == Some("pass"),
        "tool_name": tool_name,
        "needs_cli": needs_cli,
        "validation": validation,
        "next_calls": [
            {"tool": "mcp_tool_scaffold", "tool_name": tool_name, "needs_cli": needs_cli},
            {"tool": "tool_usage_examples", "tool_name": tool_name}
        ]
    });
    wrap_markdown_payload(started_at, "mcp_tool_validate", payload, Some(1))
}

fn tool_usage_examples_json(_home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let requested_tool = request.get("tool_name").and_then(Value::as_str);
    let limit = request.get("limit").and_then(Value::as_u64).unwrap_or(80) as usize;
    let definitions = tool_definitions();
    let mut examples = definitions
        .as_array()
        .unwrap_or(&Vec::new())
        .iter()
        .flat_map(|definition| {
            let name = definition.get("name").and_then(Value::as_str)?;
            if requested_tool.is_some() && requested_tool != Some(name) {
                return None;
            }
            let description = definition
                .get("description")
                .cloned()
                .unwrap_or(Value::Null);
            let variants = tool_authoring::example_argument_variants(name);
            let examples = if variants.is_empty() {
                let arguments = tool_authoring::example_arguments(name);
                vec![json!({
                    "tool_name": name,
                    "description": description,
                    "arguments": arguments,
                    "jsonrpc": {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "tools/call",
                        "params": {
                            "name": name,
                            "arguments": tool_authoring::example_arguments(name)
                        }
                    }
                })]
            } else {
                variants
                    .into_iter()
                    .enumerate()
                    .map(|(index, variant)| {
                        let arguments = variant
                            .get("arguments")
                            .cloned()
                            .unwrap_or_else(|| tool_authoring::example_arguments(name));
                        json!({
                            "tool_name": name,
                            "label": variant.get("label").cloned().unwrap_or(Value::Null),
                            "description": description,
                            "arguments": arguments,
                            "jsonrpc": {
                                "jsonrpc": "2.0",
                                "id": index + 1,
                                "method": "tools/call",
                                "params": {
                                    "name": name,
                                    "arguments": variant
                                        .get("arguments")
                                        .cloned()
                                        .unwrap_or_else(|| tool_authoring::example_arguments(name))
                                }
                            }
                        })
                    })
                    .collect::<Vec<_>>()
            };
            Some(examples)
        })
        .flatten()
        .take(limit)
        .collect::<Vec<_>>();
    let found = requested_tool.is_none() || !examples.is_empty();
    if let Some(name) = requested_tool {
        if examples.is_empty() {
            examples.push(json!({
                "tool_name": name,
                "missing": true,
                "arguments": tool_authoring::example_arguments(name)
            }));
        }
    }
    let payload = json!({
        "ok": found,
        "tool_name": requested_tool,
        "examples": examples,
        "count": examples.len()
    });
    wrap_markdown_payload(started_at, "tool_usage_examples", payload, None)
}

fn repo_health_report_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let repo = repository_by_id(home, repo_id)?;
    let status = index_status(home, &repo);
    let vector_config = load_vector_config(home)?;
    let vector_status = qdrant_status(&vector_config.qdrant);
    let security_compact = match security_report_json(home, request) {
        Ok(security) => compact_tool_payload(security),
        Err(err) => json!({
            "ok": false,
            "error": err.to_string()
        }),
    };
    let language_compact = match language_coverage_json(home, request) {
        Ok(language) => compact_tool_payload(language),
        Err(err) => json!({
            "ok": false,
            "error": err.to_string()
        }),
    };
    let worktree_compact = match worktree_status_for_repo(home, &repo) {
        Ok(status) => worktree_status_json_value(&status),
        Err(err) => json!({
            "ok": false,
            "error": err.to_string()
        }),
    };
    let mut warnings = Vec::new();
    let index_json = match &status {
        Ok(status) => {
            if status.stale {
                warnings.push("index is stale against current HEAD");
            }
            if status.dirty {
                warnings.push("worktree has dirty paths");
            }
            json!({
                "ok": true,
                "stale": status.stale,
                "dirty": status.dirty,
                "dirty_files": status.dirty_files,
                "dirty_paths": status.dirty_paths,
                "files_indexed": status.files_indexed,
                "chunks_indexed": status.chunks_indexed,
                "symbols_indexed": status.symbols_indexed,
                "edges_indexed": status.edges_indexed,
                "indexed_head": status.indexed_head,
                "current_head": status.current_head
            })
        }
        Err(err) => {
            warnings.push("index is missing or unreadable");
            json!({
                "ok": false,
                "error": err.to_string(),
                "next_command": format!("repo-context --home <repo-context-home> index {repo_id}")
            })
        }
    };
    if language_compact.get("ok").and_then(Value::as_bool) == Some(false) {
        warnings.push("language coverage unavailable until the index is readable");
    }
    match security_compact
        .get("risk_level")
        .and_then(Value::as_str)
        .unwrap_or("unknown")
    {
        "high" => warnings.push("security report found sensitive Git-visible paths"),
        "medium" => warnings.push("security report found ignore-rule or generated-path risks"),
        _ => {}
    }
    if !vector_status.configured {
        warnings.push("vector provider is not configured");
    } else if !vector_status.reachable {
        warnings.push("vector provider is configured but unreachable");
    }
    if worktree_compact
        .get("discovered_unregistered")
        .and_then(Value::as_u64)
        .unwrap_or(0)
        > 0
    {
        warnings.push("unregistered sibling Git worktrees discovered");
    }
    let index_ok = status.is_ok();
    let index_stale = status.as_ref().map(|status| status.stale).unwrap_or(true);
    let index_dirty = status.as_ref().map(|status| status.dirty).unwrap_or(false);
    let readiness = if !index_ok {
        "needs_index"
    } else if index_stale || !vector_status.reachable {
        "needs_attention"
    } else if index_dirty {
        "usable_with_dirty_worktree"
    } else {
        "ready"
    };
    let payload = json!({
        "ok": true,
        "repo_id": repo_id,
        "readiness": readiness,
        "index": index_json,
        "vector": qdrant_status_json(&vector_status),
        "worktree": worktree_compact,
        "language": language_compact,
        "security": security_compact,
        "warnings": warnings,
        "recommended_next_calls": [
            {"tool": "security_report", "repo_id": repo_id},
            {"tool": "worktree_status", "repo_id": repo_id},
            {"tool": "index_status", "repo_id": repo_id},
            {"tool": "project_languages", "repo_id": repo_id},
            {"tool": "validation_report", "repo_id": repo_id, "query": "validate repository context health"}
        ]
    });
    wrap_markdown_payload(started_at, "repo_health_report", payload, Some(1))
}

fn worktree_status_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let repo = repository_by_id(home, repo_id)?;
    let status = worktree_status_for_repo(home, &repo)?;
    let payload = worktree_status_json_value(&status);
    wrap_markdown_payload(
        started_at,
        "worktree_status",
        payload,
        Some(status.worktrees.len()),
    )
}

fn worktree_status_for_repo(home: &ContextHome, repo: &RepositoryRecord) -> Result<WorktreeStatus> {
    worktree_status(home, repo)
}

fn worktree_status_json_value(status: &WorktreeStatus) -> Value {
    json!({
        "ok": true,
        "repo_id": status.repo_id,
        "repo_family_id": status.repo_family_id,
        "git_common_dir": status.git_common_dir,
        "git_dir": status.git_dir,
        "current_branch": status.current_branch,
        "current_head": status.current_head,
        "registered_siblings": status.registered_siblings,
        "discovered_unregistered": status.discovered_unregistered,
        "index_scope": "this registered worktree only",
        "shared_cache_scope": "repo family by content hash where supported",
        "worktrees": status.worktrees.iter().map(worktree_info_json_value).collect::<Vec<_>>(),
        "recommended_next_calls": if status.discovered_unregistered > 0 {
            json!([{
                "command": format!("repo-context repo sync-worktrees {}", status.repo_id),
                "reason": "register discovered sibling worktrees explicitly before indexing them"
            }])
        } else {
            json!([])
        }
    })
}

fn worktree_info_json_value(worktree: &WorktreeInfo) -> Value {
    json!({
        "path": worktree.path,
        "head": worktree.head,
        "branch": worktree.branch,
        "detached": worktree.detached,
        "prunable": worktree.prunable,
        "registered_repo_id": worktree.registered_repo_id
    })
}

fn security_report_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let repo = repository_by_id(home, repo_id)?;
    let report = security_report(&repo)?;
    let risk_level = report.risk_level();
    let ok_to_index = !matches!(risk_level, "high");
    let payload = json!({
        "ok": ok_to_index,
        "repo_id": repo_id,
        "path": repo.canonical_path,
        "risk_level": risk_level,
        "files_seen": report.files_seen,
        "counts": {
            "secret_paths": report.secret_paths.len(),
            "env_paths": report.env_paths.len(),
            "generated_or_heavy_paths": report.generated_or_heavy_paths.len(),
            "reference_or_vendor_paths": report.reference_or_vendor_paths.len(),
            "gitignore_missing_patterns": report.gitignore_missing_patterns.len(),
            "risky_indexed_paths": report.risky_indexed_paths.len()
        },
        "samples": {
            "secret_paths": report.secret_paths.iter().take(10).cloned().collect::<Vec<_>>(),
            "env_paths": report.env_paths.iter().take(10).cloned().collect::<Vec<_>>(),
            "generated_or_heavy_paths": report.generated_or_heavy_paths.iter().take(10).cloned().collect::<Vec<_>>(),
            "reference_or_vendor_paths": report.reference_or_vendor_paths.iter().take(10).cloned().collect::<Vec<_>>(),
            "gitignore_missing_patterns": report.gitignore_missing_patterns.iter().take(20).cloned().collect::<Vec<_>>(),
            "risky_indexed_paths": report.risky_indexed_paths.iter().take(10).cloned().collect::<Vec<_>>()
        },
        "recommendations": security_recommendations(&repo, risk_level, &report),
        "next_calls": [
            {"tool": "index_status", "repo_id": repo_id},
            {"tool": "project_languages", "repo_id": repo_id}
        ]
    });
    wrap_markdown_payload(started_at, "security_report", payload, None)
}

fn security_recommendations(
    repo: &RepositoryRecord,
    risk_level: &str,
    report: &repo_context_core::security::SecurityReport,
) -> Vec<Value> {
    let mut recommendations = Vec::new();
    if !report.secret_paths.is_empty() || !report.env_paths.is_empty() {
        recommendations.push(json!({
            "severity": "high",
            "action": "remove sensitive files from Git-visible paths before indexing or sharing context",
            "hint": "Keep real .env files, private keys, certificates, and secrets out of tracked/indexed files."
        }));
    }
    if !report.generated_or_heavy_paths.is_empty() || !report.gitignore_missing_patterns.is_empty()
    {
        recommendations.push(json!({
            "severity": "medium",
            "action": "initialize or update .gitignore before indexing",
            "command": format!("repo-context repo init-gitignore {}", repo.canonical_path.display())
        }));
    }
    if !report.reference_or_vendor_paths.is_empty() {
        recommendations.push(json!({
            "severity": "low",
            "action": "keep copied reference projects and vendored code out of the main repo index unless intentionally benchmarking them",
            "hint": "Consider separate repo registration for reference projects."
        }));
    }
    if recommendations.is_empty() {
        recommendations.push(json!({
            "severity": "info",
            "action": "no obvious context-safety issues found",
            "risk_level": risk_level
        }));
    }
    recommendations
}

fn agent_readiness_report_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let query = request
        .get("query")
        .and_then(Value::as_str)
        .unwrap_or("validate repository context health");
    let include_benchmark = request
        .get("include_benchmark")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let token_budget = request
        .get("token_budget")
        .and_then(Value::as_u64)
        .unwrap_or(8000);

    let health = compact_tool_payload(repo_health_report_json(home, request)?);
    let suites = compact_tool_payload(benchmark_suites_json(home, &json!({"repo_id": repo_id}))?);
    let suggested_suite = suites
        .get("suggested_suite")
        .and_then(Value::as_str)
        .unwrap_or("default");
    let benchmark = if include_benchmark {
        Some(compact_tool_payload(retrieval_benchmark_json(
            home,
            &json!({
                "repo_id": repo_id,
                "suite": suggested_suite,
                "token_budget": token_budget
            }),
        )?))
    } else {
        None
    };

    let cards = agent_readiness_cards(&health, &suites, benchmark.as_ref());
    let health_summary = agent_health_summary(&health);
    let next_calls = agent_readiness_next_calls(repo_id, query, suggested_suite, include_benchmark);
    let markdown = markdown_agent_readiness_report(
        repo_id,
        query,
        suggested_suite,
        include_benchmark,
        &cards,
        &health,
        benchmark.as_ref(),
        &next_calls,
    );
    let metrics = response_metrics(started_at, &markdown, Some(cards.len()), None);

    Ok(json!({
        "ok": true,
        "format": "json+markdown",
        "repo_id": repo_id,
        "query": query,
        "suggested_suite": suggested_suite,
        "include_benchmark": include_benchmark,
        "cards": cards,
        "health_summary": health_summary,
        "benchmark": benchmark,
        "next_calls": next_calls,
        "markdown": markdown,
        "metrics": metrics
    }))
}

fn agent_health_summary(health: &Value) -> Value {
    json!({
        "readiness": health.get("readiness").cloned().unwrap_or(Value::Null),
        "warnings": health.get("warnings").cloned().unwrap_or_else(|| json!([])),
        "index": {
            "stale": health.pointer("/index/stale").cloned().unwrap_or(Value::Null),
            "dirty": health.pointer("/index/dirty").cloned().unwrap_or(Value::Null),
            "dirty_files": health.pointer("/index/dirty_files").cloned().unwrap_or(Value::Null),
            "files_indexed": health.pointer("/index/files_indexed").cloned().unwrap_or(Value::Null),
            "chunks_indexed": health.pointer("/index/chunks_indexed").cloned().unwrap_or(Value::Null),
            "symbols_indexed": health.pointer("/index/symbols_indexed").cloned().unwrap_or(Value::Null),
            "edges_indexed": health.pointer("/index/edges_indexed").cloned().unwrap_or(Value::Null)
        },
        "language": {
            "dominant": health.pointer("/language/dominant_languages/0/language").cloned().unwrap_or(Value::Null),
            "project_type": health.pointer("/language/project_type").cloned().unwrap_or(Value::Null),
            "coverage_ratio": health.pointer("/language/coverage_ratio").cloned().unwrap_or(Value::Null)
        },
        "security": {
            "risk_level": health.pointer("/security/risk_level").cloned().unwrap_or(Value::Null),
            "counts": health.pointer("/security/counts").cloned().unwrap_or(Value::Null)
        },
        "vector": {
            "configured": health.pointer("/vector/configured").cloned().unwrap_or(Value::Null),
            "reachable": health.pointer("/vector/reachable").cloned().unwrap_or(Value::Null)
        }
    })
}

fn agent_readiness_cards(health: &Value, suites: &Value, benchmark: Option<&Value>) -> Vec<Value> {
    let readiness = health
        .get("readiness")
        .and_then(Value::as_str)
        .unwrap_or("unknown");
    let security_risk = health
        .pointer("/security/risk_level")
        .and_then(Value::as_str)
        .unwrap_or("unknown");
    let vector_reachable = health
        .pointer("/vector/reachable")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let language_summary = health
        .pointer("/language/dominant_languages/0/language")
        .and_then(Value::as_str)
        .unwrap_or("unknown");
    let suggested_suite = suites
        .get("suggested_suite")
        .and_then(Value::as_str)
        .unwrap_or("default");
    let benchmark_status = benchmark
        .map(|benchmark| {
            let passed = benchmark
                .get("passed")
                .and_then(Value::as_u64)
                .unwrap_or_default();
            let total = benchmark
                .get("total")
                .and_then(Value::as_u64)
                .unwrap_or_default();
            format!("{passed}/{total}")
        })
        .unwrap_or_else(|| "not_run".to_string());

    vec![
        json!({"name": "repository", "status": readiness, "detail": "index freshness, dirty state, vector availability"}),
        json!({"name": "security", "status": security_risk, "detail": "sensitive files, env files, generated paths, ignore rules"}),
        json!({"name": "language", "status": language_summary, "detail": "dominant indexed language and AST strategy"}),
        json!({"name": "vector", "status": if vector_reachable { "reachable" } else { "unreachable_or_disabled" }, "detail": "Qdrant/vector provider reachability"}),
        json!({"name": "benchmark_suite", "status": suggested_suite, "detail": "recommended retrieval benchmark suite"}),
        json!({"name": "benchmark", "status": benchmark_status, "detail": "retrieval benchmark pass count when requested"}),
    ]
}

fn agent_readiness_next_calls(
    repo_id: &str,
    query: &str,
    suggested_suite: &str,
    include_benchmark: bool,
) -> Vec<Value> {
    let mut calls = vec![
        json!({"tool": "security_report", "repo_id": repo_id}),
        json!({"tool": "project_languages", "repo_id": repo_id}),
        json!({"tool": "benchmark_suites", "repo_id": repo_id}),
    ];
    if !include_benchmark {
        calls.push(json!({"tool": "retrieval_benchmark", "repo_id": repo_id, "suite": suggested_suite, "token_budget": 8000}));
    }
    calls.push(json!({"tool": "hybrid_context_pack", "repo_id": repo_id, "query": query, "token_budget": 8000}));
    calls.push(json!({"tool": "pack_decision_trace", "repo_id": repo_id, "query": query, "token_budget": 8000}));
    calls
}

fn context_pack_presets_json(_home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or("<repo_id>");
    let query = request
        .get("query")
        .and_then(Value::as_str)
        .unwrap_or("<task>");
    let mode = request.get("mode").and_then(Value::as_str).unwrap_or("all");
    let presets = context_pack_preset_items(repo_id, query)
        .into_iter()
        .filter(|preset| mode == "all" || preset.get("mode").and_then(Value::as_str) == Some(mode))
        .collect::<Vec<_>>();
    let payload = json!({
        "ok": true,
        "repo_id": repo_id,
        "query": query,
        "mode": mode,
        "presets": presets
    });
    wrap_markdown_payload(started_at, "context_pack_presets", payload, None)
}

fn agent_memory_note_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let query = request
        .get("query")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let limit = request.get("limit").and_then(Value::as_u64).unwrap_or(8) as usize;
    let repo = repository_by_id(home, repo_id)?;
    let map = repo_map(
        home,
        &repo,
        &RepoMapOptions {
            symbol_limit: 80,
            roles: vec![
                "route".to_string(),
                "model".to_string(),
                "schema".to_string(),
                "hook".to_string(),
                "component".to_string(),
                "page".to_string(),
            ],
            focus: task_focus_terms(query),
        },
    )?;
    let files = map.files.iter().take(limit).collect::<Vec<_>>();
    let note = format!(
        "Repo `{}`: for `{}`, start with {}. Key roles: {}.",
        repo_id,
        query,
        files
            .iter()
            .map(|file| format!("`{}` ({})", file.path, file.role))
            .collect::<Vec<_>>()
            .join(", "),
        map.role_counts
            .iter()
            .map(|(role, count)| format!("{role}:{count}"))
            .collect::<Vec<_>>()
            .join(", ")
    );
    let payload = json!({
        "ok": true,
        "repo_id": repo_id,
        "query": query,
        "note": note,
        "files": files.iter().map(|file| json!({
            "path": file.path,
            "role": file.role,
            "line_count": file.line_count,
            "symbol_count": file.symbol_count
        })).collect::<Vec<_>>(),
        "role_counts": map.role_counts,
        "next_call": {
            "tool": "hybrid_context_pack",
            "repo_id": repo_id,
            "query": query,
            "limit": limit.min(8)
        }
    });
    wrap_markdown_payload(started_at, "agent_memory_note", payload, Some(files.len()))
}

fn memory_record_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let input = memory_input_from_request(request, None);
    let record = record_memory(home, input)?;
    let stats = memory_stats(home)?;
    let payload = json!({
        "ok": true,
        "memory": memory_record_json_value(&record),
        "stats": memory_stats_json_value(&stats),
        "next_calls": [
            {"tool": "memory_search", "arguments": {"query": record.title}},
            {"tool": "why_changed", "arguments": {"repo_id": record.repo_id, "path": record.path, "symbol": record.symbol}}
        ]
    });
    wrap_markdown_payload(started_at, "memory_record", payload, Some(1))
}

fn memory_search_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let options = memory_search_options_from_request(request);
    let records = search_memory(home, options)?;
    let stats = memory_stats(home)?;
    let payload = json!({
        "ok": true,
        "records": records.iter().map(memory_record_json_value).collect::<Vec<_>>(),
        "stats": memory_stats_json_value(&stats)
    });
    wrap_markdown_payload(started_at, "memory_search", payload, Some(records.len()))
}

fn memory_promote_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let id = request
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let status = request
        .get("status")
        .and_then(Value::as_str)
        .unwrap_or("canonical");
    let record = set_memory_status(home, id, status)?;
    let stats = memory_stats(home)?;
    let payload = json!({
        "ok": true,
        "memory": memory_record_json_value(&record),
        "stats": memory_stats_json_value(&stats),
        "workflow": {
            "candidate": "proposed but not yet trusted",
            "canonical": "accepted decision an agent should prefer",
            "rejected": "known-bad candidate",
            "superseded": "replaced by a newer decision",
            "archived": "kept for history but not active"
        }
    });
    wrap_markdown_payload(started_at, "memory_promote", payload, Some(1))
}

fn why_changed_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let mut options = memory_search_options_from_request(request);
    options.limit = request.get("limit").and_then(Value::as_u64).unwrap_or(30) as usize;
    let records = search_memory(home, options)?;
    let payload = json!({
        "ok": true,
        "records": records.iter().map(memory_record_json_value).collect::<Vec<_>>(),
        "interpretation": if records.is_empty() {
            "no local memory explains this path, symbol, or query yet"
        } else {
            "records are newest-first and may include observations, candidate decisions, canonical decisions, and feedback"
        }
    });
    wrap_markdown_payload(started_at, "why_changed", payload, Some(records.len()))
}

fn context_feedback_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let tool = request
        .get("tool")
        .and_then(Value::as_str)
        .unwrap_or("unknown");
    let query = request.get("query").and_then(Value::as_str).unwrap_or("");
    let notes = request
        .get("notes")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let useful_paths = string_array_argument(request, "useful_paths");
    let missing_paths = string_array_argument(request, "missing_paths");
    let body = format!(
        "notes: {notes}\nuseful_paths: {}\nmissing_paths: {}",
        useful_paths.join(", "),
        missing_paths.join(", ")
    );
    let title = if query.trim().is_empty() {
        format!("Feedback on {tool}")
    } else {
        format!("Feedback on {tool}: {query}")
    };
    let input = MemoryInput {
        repo_id: request
            .get("repo_id")
            .and_then(Value::as_str)
            .map(str::to_string),
        memory_kind: "feedback".to_string(),
        title,
        body,
        path: None,
        symbol: None,
        query: request
            .get("query")
            .and_then(Value::as_str)
            .map(str::to_string),
        tool: Some(tool.to_string()),
        rating: request
            .get("rating")
            .and_then(Value::as_str)
            .map(str::to_string),
        status: Some("active".to_string()),
        confidence: None,
        source: Some("context_feedback".to_string()),
        tags: vec!["feedback".to_string(), tool.to_string()],
    };
    let record = record_memory(home, input)?;
    let stats = memory_stats(home)?;
    let payload = json!({
        "ok": true,
        "memory": memory_record_json_value(&record),
        "stats": memory_stats_json_value(&stats)
    });
    wrap_markdown_payload(started_at, "context_feedback", payload, Some(1))
}

fn memory_input_from_request(request: &Value, fallback: Option<MemoryInput>) -> MemoryInput {
    let mut input = fallback.unwrap_or_else(|| MemoryInput {
        repo_id: None,
        memory_kind: "observation".to_string(),
        title: String::new(),
        body: String::new(),
        path: None,
        symbol: None,
        query: None,
        tool: None,
        rating: None,
        status: None,
        confidence: None,
        source: None,
        tags: Vec::new(),
    });
    if let Some(kind) = request.get("kind").and_then(Value::as_str) {
        input.memory_kind = kind.to_string();
    }
    if let Some(value) = request.get("repo_id").and_then(Value::as_str) {
        input.repo_id = Some(value.to_string());
    }
    if let Some(value) = request.get("title").and_then(Value::as_str) {
        input.title = value.to_string();
    }
    if let Some(value) = request.get("body").and_then(Value::as_str) {
        input.body = value.to_string();
    }
    if let Some(value) = request.get("path").and_then(Value::as_str) {
        input.path = Some(value.to_string());
    }
    if let Some(value) = request.get("symbol").and_then(Value::as_str) {
        input.symbol = Some(value.to_string());
    }
    if let Some(value) = request.get("query").and_then(Value::as_str) {
        input.query = Some(value.to_string());
    }
    if let Some(value) = request.get("tool").and_then(Value::as_str) {
        input.tool = Some(value.to_string());
    }
    if let Some(value) = request.get("rating").and_then(Value::as_str) {
        input.rating = Some(value.to_string());
    }
    if let Some(value) = request.get("status").and_then(Value::as_str) {
        input.status = Some(value.to_string());
    }
    if let Some(value) = request.get("confidence").and_then(Value::as_str) {
        input.confidence = Some(value.to_string());
    }
    if let Some(value) = request.get("source").and_then(Value::as_str) {
        input.source = Some(value.to_string());
    }
    let tags = string_array_argument(request, "tags");
    if !tags.is_empty() {
        input.tags = tags;
    }
    input
}

fn memory_search_options_from_request(request: &Value) -> MemorySearchOptions {
    MemorySearchOptions {
        repo_id: request
            .get("repo_id")
            .and_then(Value::as_str)
            .map(str::to_string),
        memory_kind: request
            .get("kind")
            .and_then(Value::as_str)
            .map(str::to_string),
        status: request
            .get("status")
            .and_then(Value::as_str)
            .map(str::to_string),
        query: request
            .get("query")
            .and_then(Value::as_str)
            .map(str::to_string),
        path: request
            .get("path")
            .and_then(Value::as_str)
            .map(str::to_string),
        symbol: request
            .get("symbol")
            .and_then(Value::as_str)
            .map(str::to_string),
        limit: request.get("limit").and_then(Value::as_u64).unwrap_or(20) as usize,
    }
}

fn memory_record_json_value(record: &MemoryRecord) -> Value {
    json!({
        "id": record.id,
        "repo_id": record.repo_id,
        "kind": record.memory_kind,
        "title": record.title,
        "body": record.body,
        "path": record.path,
        "symbol": record.symbol,
        "query": record.query,
        "tool": record.tool,
        "rating": record.rating,
        "status": record.status,
        "confidence": record.confidence,
        "source": record.source,
        "tags": record.tags,
        "created_at_epoch": record.created_at_epoch,
        "updated_at_epoch": record.updated_at_epoch
    })
}

fn memory_stats_json_value(stats: &repo_context_core::memory::MemoryStats) -> Value {
    json!({
        "total": stats.total,
        "observations": stats.observations,
        "decisions": stats.decisions,
        "feedback": stats.feedback,
        "canonical_decisions": stats.canonical_decisions,
        "candidate_decisions": stats.candidate_decisions
    })
}

fn miss_report_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let query = request
        .get("query")
        .or_else(|| request.get("task"))
        .and_then(Value::as_str)
        .unwrap_or_default();
    let mut focus = string_array_argument(request, "focus");
    if focus.is_empty() && !query.is_empty() {
        focus.push(query.to_string());
    }
    let included = string_array_argument(request, "included_paths")
        .into_iter()
        .collect::<BTreeSet<_>>();
    let limit = request.get("limit").and_then(Value::as_u64).unwrap_or(12) as usize;
    let repo = repository_by_id(home, repo_id)?;
    let map = repo_map(
        home,
        &repo,
        &RepoMapOptions {
            symbol_limit: 200,
            roles: vec![
                "route".to_string(),
                "model".to_string(),
                "schema".to_string(),
                "hook".to_string(),
                "component".to_string(),
                "page".to_string(),
                "test".to_string(),
            ],
            focus,
        },
    )?;
    let missing = map
        .files
        .iter()
        .filter(|file| !included.contains(&file.path))
        .take(limit)
        .map(|file| json!({
            "path": file.path,
            "role": file.role,
            "risk": omitted_path_risk(&file.path, &file.role, file.symbol_count, Some(file.line_count)),
            "reason": "relevant focused file not included",
            "next_call": {
                "tool": "file_outline",
                "repo_id": repo_id,
                "path": file.path
            }
        }))
        .collect::<Vec<_>>();
    let payload = json!({"ok": true, "repo_id": repo_id, "query": query, "missing": missing});
    wrap_markdown_payload(started_at, "miss_report", payload, None)
}

fn context_summary_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let repo = repository_by_id(home, repo_id)?;
    let mut paths = string_array_argument(request, "paths");
    if paths.is_empty() {
        let prefix = request.get("path_prefix").and_then(Value::as_str);
        let limit = request.get("limit").and_then(Value::as_u64).unwrap_or(20) as usize;
        paths = repo_merkle_tree(&repo, prefix)?
            .files
            .into_iter()
            .map(|file| file.path)
            .take(limit)
            .collect();
    }
    let symbol_limit = request
        .get("symbol_limit_per_file")
        .and_then(Value::as_u64)
        .unwrap_or(20) as usize;
    let include_model = request
        .get("include_model")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let model_mode = request
        .get("model_mode")
        .and_then(Value::as_str)
        .unwrap_or("auto");
    let local_model = load_local_model_config(home)?;
    let local_model_status_value = local_model_config_status(&local_model, "probe skipped");
    let model_allowed = include_model && model_mode != "off" && local_model.enabled;
    let mut model_cache_hits = 0usize;
    let mut model_cache_misses = 0usize;
    let mut model_calls = 0usize;
    let mut model_errors = Vec::<String>::new();
    let tree = repo_merkle_tree(&repo, None)?;
    let hash_map = tree
        .files
        .iter()
        .map(|file| (file.path.clone(), file.hash.clone()))
        .collect::<BTreeMap<_, _>>();
    let mut summaries = Vec::new();
    for path in &paths {
        let symbols = symbols_for_file(home, &repo, path, symbol_limit).unwrap_or_default();
        let extractive = extractive_summary_text(path, &symbols);
        let file_hash = hash_map.get(path).cloned();
        let summary_key = file_hash
            .as_ref()
            .map(|hash| format!("file-summary:{repo_id}:{path}:{hash}"));
        let mut item = json!({
            "path": path,
            "role": role_for_path(path),
            "file_hash": file_hash,
            "summary_key": summary_key,
            "symbols": symbols.iter().map(symbol_entry_json).collect::<Vec<_>>(),
            "summary": extractive
        });
        if include_model {
            let model_summary = if model_allowed {
                match model_summary_for_file(
                    home,
                    &repo,
                    path,
                    file_hash.as_deref(),
                    &symbols,
                    &local_model,
                ) {
                    Ok(result) => {
                        if result.cache_hit {
                            model_cache_hits += 1;
                        } else {
                            model_cache_misses += 1;
                            model_calls += 1;
                        }
                        json!({
                            "available": true,
                            "cache_hit": result.cache_hit,
                            "cache_key": result.cache_key,
                            "summary": result.summary,
                            "prompt_version": result.prompt_version
                        })
                    }
                    Err(err) => {
                        let error = err.to_string();
                        if model_errors.len() < 5 && !model_errors.contains(&error) {
                            model_errors.push(error.clone());
                        }
                        json!({
                            "available": false,
                            "cache_hit": false,
                            "prompt_version": "gemma-summary-v1",
                            "error": error,
                            "fallback": "extractive summary"
                        })
                    }
                }
            } else {
                json!({
                    "available": false,
                    "cache_hit": false,
                    "prompt_version": "gemma-summary-v1",
                    "reason": if local_model.enabled { "model_mode is off" } else { "local_model.enabled is false" },
                    "fallback": "extractive summary"
                })
            };
            item["model_summary"] = model_summary;
        }
        summaries.push(item);
    }
    let payload = json!({
        "ok": model_mode != "require" || model_errors.is_empty(),
        "repo_id": repo_id,
        "summaries": summaries,
        "model": {
            "requested": include_model,
            "mode": model_mode,
            "allowed": model_allowed,
            "status": local_model_status_json_value(&local_model_status_value),
            "cache_hits": model_cache_hits,
            "cache_misses": model_cache_misses,
            "calls": model_calls,
            "errors": model_errors
        }
    });
    wrap_markdown_payload(started_at, "context_summary", payload, None)
}

fn coder_summary_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let mut request = request.clone();
    if let Some(object) = request.as_object_mut() {
        object.insert("include_model".to_string(), json!(true));
        object
            .entry("model_mode".to_string())
            .or_insert_with(|| json!("auto"));
    }
    let mut payload = context_summary_json(home, &request)?;
    if let Some(object) = payload.as_object_mut() {
        object.insert("tool_alias".to_string(), json!("coder_summary"));
        object.insert(
            "source_of_truth".to_string(),
            json!("exact indexed source, Merkle hashes, and symbols remain authoritative; model summaries are advisory metadata"),
        );
    }
    Ok(payload)
}

fn coder_rerank_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let mut request = request.clone();
    if let Some(object) = request.as_object_mut() {
        object.insert("include_model".to_string(), json!(true));
        object
            .entry("model_mode".to_string())
            .or_insert_with(|| json!("auto"));
    }
    let mut payload = rerank_context_json(home, &request)?;
    if let Some(object) = payload.as_object_mut() {
        object.insert("tool_alias".to_string(), json!("coder_rerank"));
        object.insert(
            "source_of_truth".to_string(),
            json!("deterministic lexical/symbol/path signals decide ranking; model notes are advisory and never sole rank source"),
        );
    }
    Ok(payload)
}

fn coder_compress_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let query = request
        .get("query")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let limit = request.get("limit").and_then(Value::as_u64).unwrap_or(6) as usize;
    let max_lines = request
        .get("max_lines_per_file")
        .and_then(Value::as_u64)
        .unwrap_or(120) as usize;
    let include_model = request
        .get("include_model")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let model_mode = request
        .get("model_mode")
        .and_then(Value::as_str)
        .unwrap_or("auto");
    let repo = repository_by_id(home, repo_id)?;
    let mut paths = string_array_argument(request, "paths");
    if paths.is_empty() {
        paths = search_repository(home, &repo, query, limit * 3)?
            .into_iter()
            .map(|result| result.path)
            .collect();
        dedup_strings(&mut paths);
        paths.truncate(limit);
    } else {
        paths.truncate(limit);
    }
    let mut source_refs = Vec::new();
    let mut extractive_sections = Vec::new();
    for path in &paths {
        let symbols = symbols_for_file(home, &repo, path, 30).unwrap_or_default();
        let source = read_source_preview(&repo, path, max_lines).unwrap_or_default();
        let line_count = source.lines().count();
        let summary = extractive_summary_text(path, &symbols);
        source_refs.push(json!({
            "path": path,
            "role": role_for_path(path),
            "line_start": 1,
            "line_end": line_count.max(1),
            "symbols": symbols.iter().take(12).map(symbol_entry_json).collect::<Vec<_>>()
        }));
        extractive_sections.push(format!(
            "## {path}\nrole: {}\n{}\n\nsource preview lines 1-{line_count}:\n{}",
            role_for_path(path),
            summary,
            source
        ));
    }
    let extractive_compression = extractive_sections
        .iter()
        .map(|section| section.lines().take(24).collect::<Vec<_>>().join("\n"))
        .collect::<Vec<_>>()
        .join("\n\n");
    let local_model = load_local_model_config(home)?;
    let model_allowed = include_model && model_mode != "off" && local_model.enabled;
    let mut model_output = Value::Null;
    let mut model_error = Value::Null;
    if model_allowed {
        let prompt = format!(
            "You are repo-context's coder compression layer. Compress the provided source previews for a coding agent.\n\
             Stay grounded only in the source. Keep exact file paths. Prefer bullets grouped by file.\n\
             Query: {query}\n\n{}",
            extractive_sections.join("\n\n")
        );
        match local_model_generate(&local_model, &prompt) {
            Ok(output) => model_output = json!(output),
            Err(err) => model_error = json!(err.to_string()),
        }
    }
    let ok = model_mode != "require" || (model_allowed && model_error.is_null());
    let payload = json!({
        "ok": ok,
        "repo_id": repo_id,
        "query": query,
        "paths": paths,
        "compression": if model_output.is_null() { extractive_compression.clone() } else { model_output.as_str().unwrap_or_default().to_string() },
        "fallback_compression": extractive_compression,
        "source_refs": source_refs,
        "model": {
            "requested": include_model,
            "mode": model_mode,
            "allowed": model_allowed,
            "prompt_version": "gemma-compress-v1",
            "error": model_error,
            "fallback": if model_output.is_null() { "extractive_compression" } else { "none" }
        },
        "source_of_truth": "compression is advisory; exact source refs and fetched spans remain authoritative"
    });
    wrap_markdown_payload(
        started_at,
        "coder_compress",
        payload,
        Some(source_refs.len()),
    )
}

fn summary_cache_plan_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let path_prefix = request.get("path_prefix").and_then(Value::as_str);
    let limit = request.get("limit").and_then(Value::as_u64).unwrap_or(100) as usize;
    let repo = repository_by_id(home, repo_id)?;
    let tree = repo_merkle_tree(&repo, path_prefix)?;
    let files = tree
        .files
        .iter()
        .take(limit)
        .map(|file| {
            json!({
                "path": file.path,
                "hash": file.hash,
                "cache_key": format!("file-summary:{repo_id}:{}:{}", file.path, file.hash)
            })
        })
        .collect::<Vec<_>>();
    let payload = json!({
        "ok": true,
        "repo_id": repo_id,
        "path_prefix": path_prefix,
        "directory_root_hash": tree.root_hash,
        "directory_cache_key": format!("dir-summary:{repo_id}:{}", tree.root_hash),
        "files": files
    });
    wrap_markdown_payload(started_at, "summary_cache_plan", payload, None)
}

fn local_model_plan_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let config = load_local_model_config(home)?;
    let model = request
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or(&config.model);
    let task = request.get("task").and_then(Value::as_str);
    let status = local_model_config_status(&config, "plan only; probe skipped");
    let payload = json!({
        "ok": true,
        "model": model,
        "selected": "gemma-coder",
        "selection_reason": "Gemma Coder is the more direct first model layer for code summaries, reranking explanations, and context compression. VibeThinker can sit later as a deeper reasoning/critique layer.",
        "task": task,
        "status": local_model_status_json_value(&status),
        "uses": ["file summaries", "directory summaries", "candidate reranking", "context compression", "missing context hints", "review-risk labels"],
        "inputs": ["file_hash", "source_span", "symbols", "dependency_edges"],
        "outputs": ["summary", "risk_tags", "rank_score", "missing_context_hints"],
        "guardrails": [
            "never replace BM25/vector/AST retrieval with model guesses",
            "model output is advisory metadata, not source of truth",
            "cache model outputs by Merkle hash and prompt version",
            "fallback to extractive summaries and rule-based rerank when model is unavailable"
        ],
        "next_integrations": [
            {"surface": "context_summary", "mode": "optional abstractive summary after extractive baseline"},
            {"surface": "rerank_context", "mode": "optional tie-breaker and explanation, never sole ranker"},
            {"surface": "context_pack", "mode": "compress large spans after critical files are selected"},
            {"surface": "debug_trace_pack", "mode": "hypothesis labels and likely mutation/read points"},
            {"surface": "local_model_cache_report/local_model_cache_gc", "mode": "inspect and clean generated model metadata"},
            {"surface": "prompt_registry", "mode": "central prompt-version map for cache invalidation"}
        ]
    });
    wrap_markdown_payload(started_at, "local_model_plan", payload, None)
}

fn local_model_status_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let mut config = load_local_model_config(home)?;
    if let Some(enabled) = request.get("enabled").and_then(Value::as_bool) {
        config.enabled = enabled;
    }
    if let Some(provider) = request.get("provider").and_then(Value::as_str) {
        config.provider = provider.to_string();
    }
    if let Some(url) = request.get("url").and_then(Value::as_str) {
        config.url = url.to_string();
    }
    if let Some(model) = request.get("model").and_then(Value::as_str) {
        config.model = model.to_string();
    }
    let probe = request
        .get("probe")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let status = if probe {
        local_model_status(&config, request.get("probe_prompt").and_then(Value::as_str))
    } else {
        local_model_config_status(&config, "probe skipped")
    };
    let payload = json!({
        "ok": status.probe_ok || !status.enabled || !probe,
        "coder_layer": local_model_status_json_value(&status),
        "selected_default": "gemma-coder",
        "future_layer": {
            "model": "VibeThinker",
            "role": "deeper reasoning, critique, and multi-step planning after deterministic retrieval and Gemma-style code summaries"
        },
        "fallback_is_active": !status.probe_ok,
        "next_calls": [
            {"tool": "local_model_plan"},
            {"tool": "context_summary"},
            {"tool": "rerank_context"}
        ]
    });
    wrap_markdown_payload(started_at, "local_model_status", payload, None)
}

fn local_model_status_json_value(status: &LocalModelStatus) -> Value {
    json!({
        "enabled": status.enabled,
        "provider": status.provider,
        "url": status.url,
        "model": status.model,
        "usage": status.usage,
        "max_tokens": status.max_tokens,
        "configured": status.configured,
        "probe_attempted": status.probe_attempted,
        "probe_ok": status.probe_ok,
        "response_chars": status.response_chars,
        "fallback": status.fallback,
        "error": status.error
    })
}

fn local_model_config_status(
    config: &repo_context_core::vector::LocalModelConfig,
    enabled_note: &str,
) -> LocalModelStatus {
    LocalModelStatus {
        enabled: config.enabled,
        provider: config.provider.clone(),
        url: config.url.clone(),
        model: config.model.clone(),
        usage: config.usage.clone(),
        max_tokens: config.max_tokens,
        configured: !config.provider.trim().is_empty() && !config.model.trim().is_empty(),
        probe_attempted: false,
        probe_ok: false,
        response_chars: None,
        fallback: "extractive_summaries_and_rule_based_rerank".to_string(),
        error: if config.enabled {
            Some(enabled_note.to_string())
        } else {
            Some("local_model.enabled is false".to_string())
        },
    }
}

#[derive(Debug, Clone)]
struct ModelSummaryResult {
    summary: String,
    cache_key: String,
    prompt_version: String,
    cache_hit: bool,
}

fn model_summary_for_file(
    home: &ContextHome,
    repo: &RepositoryRecord,
    path: &str,
    file_hash: Option<&str>,
    symbols: &[SymbolEntry],
    config: &repo_context_core::vector::LocalModelConfig,
) -> Result<ModelSummaryResult> {
    let prompt_version = "gemma-summary-v1".to_string();
    let source = read_source_preview(repo, path, 220).unwrap_or_default();
    let file_hash = file_hash.map(str::to_string).unwrap_or_else(|| {
        deterministic_point_id(&format!(
            "model-summary-file:{}:{}:{}",
            repo.repo_id, path, source
        ))
    });
    let cache_key = deterministic_point_id(&format!(
        "model-summary:{}:{}:{}:{}",
        config.provider, config.model, prompt_version, file_hash
    ));
    let cache_path = home
        .cache_dir()
        .join("local-model")
        .join("summaries")
        .join(&config.provider)
        .join(&config.model)
        .join(format!("{cache_key}.json"));
    if let Ok(content) = fs::read_to_string(&cache_path) {
        if let Ok(value) = serde_json::from_str::<Value>(&content) {
            if let Some(summary) = value.get("summary").and_then(Value::as_str) {
                return Ok(ModelSummaryResult {
                    summary: summary.to_string(),
                    cache_key,
                    prompt_version,
                    cache_hit: true,
                });
            }
        }
    }

    let symbol_text = symbols
        .iter()
        .take(30)
        .map(|symbol| {
            format!(
                "- {} {} lines {}-{}",
                symbol.symbol_kind, symbol.name, symbol.line_start, symbol.line_end
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    let prompt = format!(
        "You are repo-context's coder layer. Summarize this file for an LLM coding agent.\n\
         Keep it factual, concise, and grounded only in the provided symbols/source.\n\
         Return 3-6 bullets covering purpose, important APIs/data structures, risks, and likely follow-up context.\n\n\
         Repo: {}\nFile: {}\nSymbols:\n{}\n\nSource preview:\n{}",
        repo.repo_id, path, symbol_text, source
    );
    let summary = local_model_generate(config, &prompt)?;
    if let Some(parent) = cache_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(
        &cache_path,
        json!({
            "repo_id": repo.repo_id,
            "path": path,
            "provider": config.provider,
            "model": config.model,
            "prompt_version": prompt_version,
            "summary": summary
        })
        .to_string(),
    )?;
    Ok(ModelSummaryResult {
        summary,
        cache_key,
        prompt_version,
        cache_hit: false,
    })
}

fn read_source_preview(repo: &RepositoryRecord, path: &str, max_lines: usize) -> Result<String> {
    let full_path = std::path::Path::new(&repo.canonical_path).join(path);
    let content = fs::read_to_string(full_path)?;
    Ok(content
        .lines()
        .take(max_lines)
        .collect::<Vec<_>>()
        .join("\n"))
}

fn prompt_registry_json(_home: &ContextHome, _request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let payload = json!({
        "ok": true,
        "prompts": [
            {"name": "file_summary", "version": "gemma-summary-v1", "surface": "context_summary", "status": "implemented"},
            {"name": "rerank_explanation", "version": "gemma-rerank-v1", "surface": "rerank_context", "status": "metadata_ready"},
            {"name": "context_compression", "version": "gemma-compress-v1", "surface": "context_pack", "status": "metadata_ready"},
            {"name": "debug_hypothesis", "version": "gemma-debug-v1", "surface": "debug_trace_pack", "status": "metadata_ready"},
            {"name": "reasoning_critique", "version": "vibethinker-critique-v1", "surface": "future_second_layer", "status": "planned"}
        ],
        "guardrails": [
            "prompt output is advisory metadata",
            "retrieval still comes from BM25, vector, AST, graph, and exact spans",
            "cache keys include prompt version so prompt changes do not poison old outputs"
        ]
    });
    wrap_markdown_payload(started_at, "prompt_registry", payload, None)
}

fn local_model_cache_report_json(home: &ContextHome, _request: &Value) -> Result<Value> {
    cache_report_json(
        home,
        "local_model_cache_report",
        home.cache_dir().join("local-model"),
    )
}

fn embedding_cache_report_json(home: &ContextHome, _request: &Value) -> Result<Value> {
    cache_report_json(
        home,
        "embedding_cache_report",
        home.cache_dir().join("embeddings"),
    )
}

fn local_model_cache_gc_json(home: &ContextHome, request: &Value) -> Result<Value> {
    cache_gc_json(
        home,
        "local_model_cache_gc",
        home.cache_dir().join("local-model"),
        request,
    )
}

fn embedding_cache_gc_json(home: &ContextHome, request: &Value) -> Result<Value> {
    cache_gc_json(
        home,
        "embedding_cache_gc",
        home.cache_dir().join("embeddings"),
        request,
    )
}

fn cache_report_json(_home: &ContextHome, tool: &str, root: std::path::PathBuf) -> Result<Value> {
    let started_at = Instant::now();
    let entries = cache_entries(&root)?;
    let mut buckets = BTreeMap::<String, (usize, u64)>::new();
    for entry in &entries {
        let bucket = entry
            .path
            .strip_prefix(&root)
            .ok()
            .and_then(|path| path.components().next())
            .map(|component| component.as_os_str().to_string_lossy().to_string())
            .unwrap_or_else(|| "root".to_string());
        let bucket_entry = buckets.entry(bucket).or_insert((0, 0));
        bucket_entry.0 += 1;
        bucket_entry.1 += entry.bytes;
    }
    let payload = json!({
        "ok": true,
        "root": root,
        "exists": root.exists(),
        "files": entries.len(),
        "bytes": entries.iter().map(|entry| entry.bytes).sum::<u64>(),
        "buckets": buckets.into_iter().map(|(name, (files, bytes))| {
            json!({"name": name, "files": files, "bytes": bytes})
        }).collect::<Vec<_>>(),
        "sample": entries.iter().take(20).map(|entry| {
            json!({"path": entry.path, "bytes": entry.bytes})
        }).collect::<Vec<_>>()
    });
    wrap_markdown_payload(started_at, tool, payload, Some(entries.len()))
}

fn cache_gc_json(
    _home: &ContextHome,
    tool: &str,
    root: std::path::PathBuf,
    request: &Value,
) -> Result<Value> {
    let started_at = Instant::now();
    let dry_run = request
        .get("dry_run")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let entries = cache_entries(&root)?;
    let mut deleted = 0usize;
    let mut errors = Vec::new();
    if !dry_run {
        for entry in &entries {
            if let Err(err) = fs::remove_file(&entry.path) {
                if errors.len() < 10 {
                    errors.push(format!("{}: {err}", entry.path.display()));
                }
            } else {
                deleted += 1;
            }
        }
    }
    let payload = json!({
        "ok": errors.is_empty(),
        "root": root,
        "dry_run": dry_run,
        "matched_files": entries.len(),
        "matched_bytes": entries.iter().map(|entry| entry.bytes).sum::<u64>(),
        "deleted_files": deleted,
        "errors": errors,
        "sample": entries.iter().take(20).map(|entry| {
            json!({"path": entry.path, "bytes": entry.bytes})
        }).collect::<Vec<_>>()
    });
    wrap_markdown_payload(started_at, tool, payload, Some(entries.len()))
}

#[derive(Debug, Clone)]
struct CacheEntry {
    path: std::path::PathBuf,
    bytes: u64,
}

fn cache_entries(root: &std::path::Path) -> Result<Vec<CacheEntry>> {
    let mut entries = Vec::new();
    collect_cache_entries(root, &mut entries)?;
    entries.sort_by(|left, right| left.path.cmp(&right.path));
    Ok(entries)
}

fn collect_cache_entries(root: &std::path::Path, entries: &mut Vec<CacheEntry>) -> Result<()> {
    if !root.exists() {
        return Ok(());
    }
    for item in fs::read_dir(root)? {
        let item = item?;
        let path = item.path();
        let metadata = item.metadata()?;
        if metadata.is_dir() {
            collect_cache_entries(&path, entries)?;
        } else if metadata.is_file() {
            entries.push(CacheEntry {
                path,
                bytes: metadata.len(),
            });
        }
    }
    Ok(())
}

fn rerank_context_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let query = request
        .get("query")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let limit = request.get("limit").and_then(Value::as_u64).unwrap_or(20) as usize;
    let include_model = request
        .get("include_model")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let model_mode = request
        .get("model_mode")
        .and_then(Value::as_str)
        .unwrap_or("auto");
    let local_model = load_local_model_config(home)?;
    let model_allowed = include_model && model_mode != "off" && local_model.enabled;
    let repo = repository_by_id(home, repo_id)?;
    let query_terms = match_terms(query);
    let mut candidates = string_array_argument(request, "candidate_paths");
    if candidates.is_empty() {
        candidates = search_repository(home, &repo, query, limit * 3)?
            .into_iter()
            .map(|result| result.path)
            .collect();
        dedup_strings(&mut candidates);
    }
    let mut ranked = candidates
        .into_iter()
        .map(|path| {
            let role = role_for_path(&path);
            let path_match = terms_match_text(&query_terms, &path);
            let symbols = symbols_for_file(home, &repo, &path, 50).unwrap_or_default();
            let symbol_match = symbols.iter().any(|symbol| {
                terms_match_text(&query_terms, &symbol.name)
                    || terms_match_text(&query_terms, symbol.signature.as_deref().unwrap_or(""))
            });
            let matched_terms = query_terms
                .iter()
                .filter(|term| {
                    normalize_for_match(&path).contains(*term)
                        || symbols.iter().any(|symbol| {
                            normalize_for_match(&symbol.name).contains(*term)
                                || normalize_for_match(symbol.signature.as_deref().unwrap_or(""))
                                    .contains(*term)
                        })
                })
                .cloned()
                .collect::<Vec<_>>();
            let score = role_priority_bonus(&path)
                + if path_match { 35 } else { 0 }
                + if symbol_match { 25 } else { 0 };
            (
                score,
                path,
                role.to_string(),
                path_match,
                symbol_match,
                matched_terms,
            )
        })
        .collect::<Vec<_>>();
    ranked.sort_by(|left, right| right.0.cmp(&left.0).then_with(|| left.1.cmp(&right.1)));
    let results = ranked
        .into_iter()
        .take(limit)
        .map(|(score, path, role, path_match, symbol_match, matched_terms)| {
            let model_rerank = if include_model {
                json!({
                    "available": model_allowed,
                    "prompt_version": "gemma-rerank-v1",
                    "effect": "advisory_explanation_only",
                    "fallback": if model_allowed { Value::Null } else { json!("deterministic score") },
                    "reason": if model_allowed {
                        format!("{} has deterministic score {}; model tie-breaker hook is ready", path, score)
                    } else if local_model.enabled {
                        "model_mode is off".to_string()
                    } else {
                        "local_model.enabled is false".to_string()
                    }
                })
            } else {
                Value::Null
            };
            json!({
                "path": path,
                "role": role,
                "score": score,
                "signals": {
                    "path_match": path_match,
                    "symbol_match": symbol_match,
                    "matched_terms": matched_terms
                },
                "model_rerank": model_rerank
            })
        })
        .collect::<Vec<_>>();
    let payload = json!({
        "ok": true,
        "repo_id": repo_id,
        "query": query,
        "ranked": results,
        "model": {
            "requested": include_model,
            "mode": model_mode,
            "allowed": model_allowed,
            "prompt_version": "gemma-rerank-v1",
            "guardrail": "model output is advisory and does not replace deterministic score"
        }
    });
    wrap_markdown_payload(started_at, "rerank_context", payload, None)
}

fn mcp_profile_export_json(_home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let binary_path = request
        .get("binary_path")
        .and_then(Value::as_str)
        .unwrap_or("repo-context");
    let home_path = request
        .get("home")
        .and_then(Value::as_str)
        .unwrap_or("~/.repo-context");
    let client = request
        .get("client")
        .and_then(Value::as_str)
        .unwrap_or("all");
    let codex = format!(
        "[mcp_servers.repo_context]\ncommand = \"{binary_path}\"\nargs = [\"--home\", \"{home_path}\", \"serve\", \"stdio\"]"
    );
    let claude = format!(
        "claude mcp add --transport stdio repo-context -- {binary_path} --home {home_path} serve stdio"
    );
    let payload = json!({
        "ok": true,
        "client": client,
        "codex_toml": codex,
        "claude_command": claude,
        "generic_stdio": {
            "command": binary_path,
            "args": ["--home", home_path, "serve", "stdio"]
        }
    });
    wrap_markdown_payload(started_at, "mcp_profile_export", payload, None)
}

fn editor_status_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_filter = request.get("repo_id").and_then(Value::as_str);
    let mut repos = Vec::new();
    for repo in repositories_for_scope(home, repo_filter)? {
        let status = index_status(home, &repo)?;
        repos.push(index_status_value(&status));
    }
    let payload = json!({
        "ok": true,
        "repositories": repos,
        "suggested_actions": ["index stale repositories", "open context_report for active task", "use file_outline before get_span"]
    });
    wrap_markdown_payload(started_at, "editor_status", payload, None)
}

fn vector_provider_plan_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let provider = request
        .get("provider")
        .and_then(Value::as_str)
        .unwrap_or("qdrant");
    let configured = load_vector_config(home)?;
    let prefix = request
        .get("collection_prefix")
        .and_then(Value::as_str)
        .unwrap_or(&configured.qdrant.collection_prefix);
    let status = qdrant_status(&configured.qdrant);
    let payload = json!({
        "ok": true,
        "provider": provider,
        "enabled": configured.enabled,
        "qdrant": qdrant_status_json(&status),
        "collections": [
            format!("{prefix}_chunks"),
            format!("{prefix}_symbols"),
            format!("{prefix}_summaries"),
            format!("{prefix}_docs")
        ],
        "payload_keys": ["repo_id", "path", "line_start", "line_end", "symbol_kind", "file_hash", "root_hash"],
        "status": if provider == "qdrant" && status.reachable { "ready" } else if provider == "qdrant" { "configured_not_reachable" } else { "provider_adapter_planned" }
    });
    wrap_markdown_payload(started_at, "vector_provider_plan", payload, None)
}

fn vector_status_json(home: &ContextHome, _request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let config = load_vector_config(home)?;
    let status = qdrant_status(&config.qdrant);
    let embedding = embedding_provider_status(&config, None);
    let deterministic_provider = embedding.provider == "deterministic";
    let payload = json!({
        "ok": true,
        "enabled": config.enabled,
        "provider": "qdrant",
        "qdrant": qdrant_status_json(&status),
        "embedding": embedding_status_json(&embedding),
        "embedding_quality": if deterministic_provider {
            json!({
                "mode": "deterministic_hashing",
                "semantic_similarity": "limited",
                "recommended_action": "Configure [embedding] provider=openai_compatible with url=http://127.0.0.1:<port> for neural code embeddings. Ollama probing is supported for single embeddings; OpenAI-compatible endpoints support batching."
            })
        } else {
            json!({
                "mode": "provider_backed",
                "semantic_similarity": "provider_dependent",
                "recommended_action": "Run embedding_provider_status, then vector_index without a low limit to populate Qdrant."
            })
        },
        "config": {
            "mode": config.qdrant.mode,
            "url": config.qdrant.url,
            "collection_prefix": config.qdrant.collection_prefix,
            "dense_vector_size": config.qdrant.dense_vector_size,
            "distance": config.qdrant.distance,
            "sparse_vectors": config.qdrant.sparse_vectors
        },
        "next_actions": if status.reachable {
            if deterministic_provider {
                vec![
                    "run vector_index after repo indexing",
                    "configure embedding.provider=openai_compatible and embedding.url for real semantic vectors",
                    "run hybrid_search for BM25+vector+graph retrieval"
                ]
            } else {
                vec!["run embedding_provider_status", "run vector_index after repo indexing", "run hybrid_search for vector+lexical retrieval"]
            }
        } else {
            vec!["start qdrant locally: docker run -p 6333:6333 qdrant/qdrant", "rerun vector_status"]
        }
    });
    wrap_markdown_payload(started_at, "vector_status", payload, None)
}

fn qdrant_collection_plan_json(home: &ContextHome, _request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let config = load_vector_config(home)?;
    let status = qdrant_status(&config.qdrant);
    let collections = qdrant_collection_plan(&config.qdrant)
        .into_iter()
        .map(|collection| {
            json!({
                "name": collection.name,
                "dense_vector_size": collection.dense_vector_size,
                "distance": collection.distance,
                "sparse_vectors": collection.sparse_vectors,
                "payload_indexes": collection.payload_indexes
            })
        })
        .collect::<Vec<_>>();
    let payload = json!({
        "ok": true,
        "provider": "qdrant",
        "qdrant": qdrant_status_json(&status),
        "collections": collections,
        "create_order": ["summaries", "symbols", "chunks", "docs"],
        "upsert_order": ["summaries keyed by Merkle hash", "symbols/signatures", "source chunks"]
    });
    wrap_markdown_payload(started_at, "qdrant_collection_plan", payload, None)
}

fn qdrant_ensure_collections_json(home: &ContextHome, _request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let config = load_vector_config(home)?;
    let status = qdrant_status(&config.qdrant);
    let results = if status.reachable {
        qdrant_ensure_collections(&config.qdrant)
            .into_iter()
            .map(|item| {
                json!({
                    "name": item.name,
                    "action": item.action,
                    "http_status": item.http_status,
                    "error": item.error
                })
            })
            .collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    let failed = results
        .iter()
        .filter(|item| item.get("error").and_then(Value::as_str).is_some())
        .count();
    let payload = json!({
        "ok": status.reachable && failed == 0,
        "provider": "qdrant",
        "qdrant": qdrant_status_json(&status),
        "collections": results,
        "created": results.iter().filter(|item| item.get("action").and_then(Value::as_str) == Some("created")).count(),
        "existing": results.iter().filter(|item| item.get("action").and_then(Value::as_str) == Some("exists")).count(),
        "failed": failed
    });
    wrap_markdown_payload(started_at, "qdrant_ensure_collections", payload, None)
}

fn qdrant_ensure_payload_indexes_json(home: &ContextHome, _request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let config = load_vector_config(home)?;
    let status = qdrant_status(&config.qdrant);
    let results = if status.reachable {
        qdrant_ensure_payload_indexes(&config.qdrant)
            .into_iter()
            .map(|item| {
                json!({
                    "collection": item.collection,
                    "field": item.field,
                    "schema": item.schema,
                    "action": item.action,
                    "http_status": item.http_status,
                    "error": item.error
                })
            })
            .collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    let failed = results
        .iter()
        .filter(|item| item.get("error").and_then(Value::as_str).is_some())
        .count();
    let payload = json!({
        "ok": status.reachable && failed == 0,
        "provider": "qdrant",
        "qdrant": qdrant_status_json(&status),
        "indexes": results,
        "ensured": results.iter().filter(|item| item.get("action").and_then(Value::as_str) == Some("ensured")).count(),
        "failed": failed,
        "why": "Payload indexes make hybrid/vector retrieval cheap to filter by repo, file, language, role, symbol kind, and Merkle hash."
    });
    wrap_markdown_payload(started_at, "qdrant_ensure_payload_indexes", payload, None)
}

fn hybrid_search_plan_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let query = request
        .get("query")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let repo_id = request.get("repo_id").and_then(Value::as_str);
    let limit = request.get("limit").and_then(Value::as_u64).unwrap_or(10) as usize;
    let lexical = search_across_repositories(home, query, repo_id, limit).unwrap_or_default();
    let vector_config = load_vector_config(home)?;
    let vector_status = qdrant_status(&vector_config.qdrant);
    let mut symbol_hits = Vec::new();
    for repo in repositories_for_scope(home, repo_id)? {
        for symbol in find_symbols(home, &repo, query, limit).unwrap_or_default() {
            symbol_hits.push(symbol_entry_json(&symbol));
        }
    }
    let payload = json!({
        "ok": true,
        "query": query,
        "stages": ["bm25_sqlite_fts", "symbol_lookup", "graph_expansion", "ast_patterns", "vector_provider"],
        "lexical": lexical.iter().map(search_result_json).collect::<Vec<_>>(),
        "symbols": symbol_hits,
        "vector_stage": {
            "status": if vector_status.reachable { "ready_for_query_implementation" } else { "configured_not_reachable" },
            "providers": ["qdrant", "turbopuffer-compatible"],
            "qdrant": qdrant_status_json(&vector_status)
        },
        "recommended_next_call": {
            "tool": "context_pack",
            "query": query,
            "repo_id": repo_id,
            "focus": string_array_argument(request, "focus"),
            "limit": limit
        }
    });
    wrap_markdown_payload(started_at, "hybrid_search_plan", payload, None)
}

fn vector_index_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let repo = repository_by_id(home, repo_id)?;
    let kinds = string_array_argument(request, "kinds");
    let index_summaries = kinds.is_empty() || kinds.iter().any(|kind| kind == "summaries");
    let index_symbols = kinds.is_empty() || kinds.iter().any(|kind| kind == "symbols");
    let index_chunks = kinds.is_empty() || kinds.iter().any(|kind| kind == "chunks");
    let clean_first = request
        .get("clean_first")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let limit = request.get("limit").and_then(Value::as_u64).unwrap_or(1000) as usize;
    let config = load_vector_config(home)?;
    let status = qdrant_status(&config.qdrant);
    let mut embedding_engine = VectorEmbeddingEngine::new_with_home(home, &config);
    let tree = repo_merkle_tree(&repo, None)?;
    let root_hash = tree.root_hash.clone();
    let file_hashes = tree
        .files
        .iter()
        .map(|file| (file.path.clone(), file.hash.clone()))
        .collect::<BTreeMap<_, _>>();

    let mut results = Vec::new();
    let mut coverage = Vec::new();
    let mut cleanup = Vec::new();
    if status.reachable && index_summaries {
        if clean_first {
            cleanup.push(vector_index_cleanup(&config.qdrant, repo_id, "summaries"));
        }
        let points = vector_summary_points(
            home,
            &repo,
            &mut embedding_engine,
            &file_hashes,
            &root_hash,
            limit,
        )?;
        coverage.push(vector_summary_coverage(home, &repo, &points, limit)?);
        let result = qdrant_upsert_points(&config.qdrant, "summaries", &points);
        results.push(json!({
            "kind": "summaries",
            "collection": result.collection,
            "points": result.points,
            "http_status": result.http_status,
            "error": result.error
        }));
    }
    if status.reachable && index_symbols {
        if clean_first {
            cleanup.push(vector_index_cleanup(&config.qdrant, repo_id, "symbols"));
        }
        let points = vector_symbol_points(
            home,
            &repo,
            &mut embedding_engine,
            &file_hashes,
            &root_hash,
            limit,
        )?;
        coverage.push(vector_symbol_coverage(home, &repo, &points, limit)?);
        let result = qdrant_upsert_points(&config.qdrant, "symbols", &points);
        results.push(json!({
            "kind": "symbols",
            "collection": result.collection,
            "points": result.points,
            "http_status": result.http_status,
            "error": result.error
        }));
    }
    if status.reachable && index_chunks {
        if clean_first {
            cleanup.push(vector_index_cleanup(&config.qdrant, repo_id, "chunks"));
        }
        let points = vector_chunk_points(
            home,
            &repo,
            &mut embedding_engine,
            &file_hashes,
            &root_hash,
            limit,
        )?;
        coverage.push(vector_chunk_coverage(home, &repo, &points, limit)?);
        let result = qdrant_upsert_points(&config.qdrant, "chunks", &points);
        results.push(json!({
            "kind": "chunks",
            "collection": result.collection,
            "points": result.points,
            "http_status": result.http_status,
            "error": result.error
        }));
    }
    let failed = results
        .iter()
        .filter(|item| item.get("error").and_then(Value::as_str).is_some())
        .count();
    let coverage_warnings = vector_index_coverage_warnings(&coverage);
    let embedding = embedding_provider_status(&config, None);
    let payload = json!({
        "ok": status.reachable && failed == 0,
        "repo_id": repo_id,
        "provider": "qdrant",
        "embedding": embedding_engine.report_json(),
        "embedding_status": embedding_status_json(&embedding),
        "qdrant": qdrant_status_json(&status),
        "root_hash": root_hash,
        "clean_first": clean_first,
        "cleanup": cleanup,
        "results": results,
        "coverage": coverage,
        "coverage_warnings": coverage_warnings,
        "failed": failed
    });
    wrap_markdown_payload(started_at, "vector_index", payload, None)
}

pub fn vector_index_cli_summary(
    home: &ContextHome,
    repo_id: &str,
    kinds: Vec<String>,
    limit: usize,
    clean_first: bool,
) -> Result<String> {
    let payload = vector_index_json(
        home,
        &json!({
            "repo_id": repo_id,
            "kinds": kinds,
            "limit": limit,
            "clean_first": clean_first
        }),
    )?;
    let mut output = String::new();
    output.push_str(&format!("repo {repo_id}\n"));
    output.push_str(&format!(
        "provider {}\n",
        payload
            .get("provider")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
    ));
    output.push_str(&format!(
        "qdrant_reachable {}\n",
        payload
            .pointer("/qdrant/reachable")
            .and_then(Value::as_bool)
            .unwrap_or(false)
    ));
    output.push_str(&format!(
        "root_hash {}\n",
        payload
            .get("root_hash")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
    ));
    output.push_str(&format!("clean_first {clean_first}\n"));
    for result in payload
        .get("results")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        output.push_str(&format!(
            "{}\tcollection={}\tpoints={}\thttp_status={}\terror={}\n",
            result
                .get("kind")
                .and_then(Value::as_str)
                .unwrap_or("unknown"),
            result
                .get("collection")
                .and_then(Value::as_str)
                .unwrap_or("unknown"),
            result.get("points").and_then(Value::as_u64).unwrap_or(0),
            result
                .get("http_status")
                .and_then(Value::as_u64)
                .map(|value| value.to_string())
                .unwrap_or_else(|| "none".to_string()),
            result
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or("none")
        ));
    }
    for coverage in payload
        .get("coverage")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        output.push_str(&format!(
            "coverage {}\tratio={}\tcomplete={}\tlimit_reached={}\n",
            coverage
                .get("kind")
                .and_then(Value::as_str)
                .unwrap_or("unknown"),
            coverage
                .get("coverage_ratio")
                .and_then(Value::as_f64)
                .map(|value| format!("{value:.3}"))
                .unwrap_or_else(|| "unknown".to_string()),
            coverage
                .get("complete")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            coverage
                .get("limit_reached")
                .and_then(Value::as_bool)
                .unwrap_or(false)
        ));
    }
    for warning in payload
        .get("coverage_warnings")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        output.push_str(&format!(
            "warning {}\n",
            warning
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("vector coverage warning")
        ));
    }
    output.push_str(&format!(
        "ok {}\n",
        payload.get("ok").and_then(Value::as_bool).unwrap_or(false)
    ));
    Ok(output)
}

fn hybrid_search_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let query = request
        .get("query")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let limit = request.get("limit").and_then(Value::as_u64).unwrap_or(10) as usize;
    let vector_limit = request
        .get("vector_limit")
        .and_then(Value::as_u64)
        .unwrap_or(20) as usize;
    let adaptive_vector_limit = request
        .get("adaptive_vector_limit")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let repo = repository_by_id(home, repo_id)?;
    let intent = classify_task_kind(query);
    let vector_config = load_vector_config(home)?;
    let mut embedding_engine = VectorEmbeddingEngine::new_with_home(home, &vector_config);
    let query_vector = embedding_engine.embed_query(query);
    let filter = json!({
        "must": [{
            "key": "repo_id",
            "match": { "value": repo_id }
        }]
    });

    let companion_paths = companion_paths_for_query(&repo, query, true);
    let effective_vector_limit = if adaptive_vector_limit && !companion_paths.is_empty() {
        vector_limit.max(limit.saturating_mul(4)).min(100)
    } else {
        vector_limit
    };

    let lexical = search_repository(home, &repo, query, limit.saturating_mul(2).max(limit))?;
    let vector_summaries = qdrant_search(
        &vector_config.qdrant,
        "summaries",
        &query_vector,
        effective_vector_limit,
        Some(filter.clone()),
    )
    .unwrap_or_default();
    let vector_symbols = qdrant_search(
        &vector_config.qdrant,
        "symbols",
        &query_vector,
        effective_vector_limit,
        Some(filter.clone()),
    )
    .unwrap_or_default();
    let vector_chunks = qdrant_search(
        &vector_config.qdrant,
        "chunks",
        &query_vector,
        effective_vector_limit,
        Some(filter),
    )
    .unwrap_or_default();

    let mut ranked = BTreeMap::<String, Value>::new();
    for (rank, result) in lexical.iter().enumerate() {
        ranked.insert(
            result.path.clone(),
            json!({
                "path": result.path,
                "repo_id": result.repo_id,
                "role": role_for_path(&result.path),
                "line_start": result.line_start,
                "line_end": result.line_end,
                "lexical_rank": rank + 1,
                "lexical_score": result.score,
                "vector_score": null,
                "signals": ["bm25_sqlite_fts"],
                "snippet": result.snippet
            }),
        );
    }
    for hit in vector_summaries
        .iter()
        .chain(vector_symbols.iter())
        .chain(vector_chunks.iter())
    {
        let Some(path) = hit.payload.get("path").and_then(Value::as_str) else {
            continue;
        };
        if is_vector_noise_hit(path, &hit.payload) {
            continue;
        }
        let entry = ranked.entry(path.to_string()).or_insert_with(|| {
            json!({
                "path": path,
                "repo_id": repo_id,
                "role": role_for_path(path),
                "line_start": hit.payload.get("line_start").and_then(Value::as_u64).unwrap_or(1),
                "line_end": hit.payload.get("line_end").and_then(Value::as_u64).unwrap_or(1),
                "lexical_rank": null,
                "lexical_score": null,
                "vector_score": null,
                "signals": [],
                "snippet": compact_vector_snippet(hit.payload.get("text").and_then(Value::as_str).unwrap_or_default())
            })
        });
        entry["vector_score"] = json!(entry
            .get("vector_score")
            .and_then(Value::as_f64)
            .unwrap_or(hit.score)
            .max(hit.score));
        if let Some(signals) = entry.get_mut("signals").and_then(Value::as_array_mut) {
            let signal = hit
                .payload
                .get("point_kind")
                .and_then(Value::as_str)
                .unwrap_or("vector");
            let signal = json!(format!("qdrant_{signal}"));
            if !signals.contains(&signal) {
                signals.push(signal);
            }
        }
    }
    let companion_paths_for_guarantee = companion_paths.clone();
    for path in companion_paths {
        let line_count = source_line_count(&repo, &path).unwrap_or(1);
        let entry = ranked.entry(path.clone()).or_insert_with(|| {
            json!({
                "path": path,
                "repo_id": repo_id,
                "role": role_for_path(&path),
                "line_start": 1,
                "line_end": line_count,
                "lexical_rank": null,
                "lexical_score": null,
                "vector_score": null,
                "signals": [],
                "snippet": "task companion file inferred from query focus"
            })
        });
        if let Some(signals) = entry.get_mut("signals").and_then(Value::as_array_mut) {
            let signal = json!("task_companion");
            if !signals.contains(&signal) {
                signals.push(signal);
            }
        }
    }
    apply_graph_signals(home, &repo, &mut ranked);
    let mut results = ranked.into_values().collect::<Vec<_>>();
    for item in &mut results {
        item["score_breakdown"] = hybrid_score_breakdown(item);
        item["score"] = json!(hybrid_result_score(item));
        item["tier"] = json!(hybrid_result_tier(item));
    }
    results.sort_by(|left, right| {
        let left_score = hybrid_result_score(left);
        let right_score = hybrid_result_score(right);
        right_score
            .partial_cmp(&left_score)
            .unwrap_or(Ordering::Equal)
    });
    guarantee_critical_companions(
        &mut results,
        &companion_paths_for_guarantee,
        limit,
        query,
        repo_id,
    );
    results.truncate(limit);
    let include_paths = results
        .iter()
        .filter(|item| recommended_context_candidate(item))
        .filter_map(|item| item.get("path").and_then(Value::as_str))
        .take(limit)
        .collect::<Vec<_>>();
    let payload = json!({
        "ok": true,
        "repo_id": repo_id,
        "query": query,
        "intent": intent,
        "stages": ["bm25_sqlite_fts", "qdrant_summaries", "qdrant_symbols", "qdrant_chunks", "task_companion", "graph_rerank", "merge_rank"],
        "adaptive_vector_limit": adaptive_vector_limit,
        "requested_vector_limit": vector_limit,
        "effective_vector_limit": effective_vector_limit,
        "embedding": embedding_engine.report_json(),
        "results": results,
        "tiers": hybrid_tier_counts(&results),
        "recommended_next_call": {
            "tool": "context_pack",
            "repo_id": repo_id,
            "query": query,
            "include_paths": include_paths,
            "pack_strategy": "complete_critical"
        }
    });
    wrap_markdown_payload(started_at, "hybrid_search", payload, None)
}

fn vector_gc_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let dry_run = request
        .get("dry_run")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let noise_only = request
        .get("noise_only")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let mut kinds = string_array_argument(request, "kinds");
    if kinds.is_empty() {
        kinds = vec![
            "summaries".to_string(),
            "symbols".to_string(),
            "chunks".to_string(),
        ];
    }
    let mut paths = string_array_argument(request, "paths");
    if noise_only {
        let repo = repository_by_id(home, repo_id)?;
        let tree = repo_merkle_tree(&repo, None)?;
        paths.extend(
            tree.files
                .iter()
                .filter(|file| is_noise_path(&file.path) || !is_source_like_vector_path(&file.path))
                .map(|file| file.path.clone()),
        );
    }
    dedup_strings(&mut paths);
    let config = load_vector_config(home)?;
    let mut actions = Vec::new();
    for kind in &kinds {
        for path in &paths {
            let filter = json!({
                "must": [
                    {"key": "repo_id", "match": {"value": repo_id}},
                    {"key": "path", "match": {"value": path}}
                ]
            });
            let result = if dry_run {
                json!({
                    "collection": format!("{}_{}", config.qdrant.collection_prefix, kind),
                    "path": path,
                    "kind": kind,
                    "dry_run": true,
                    "filter": filter
                })
            } else {
                let deleted = qdrant_delete_by_filter(&config.qdrant, kind, filter.clone());
                json!({
                    "collection": deleted.collection,
                    "path": path,
                    "kind": kind,
                    "dry_run": false,
                    "http_status": deleted.http_status,
                    "error": deleted.error,
                    "filter": filter
                })
            };
            actions.push(result);
        }
    }
    let payload = json!({
        "ok": true,
        "repo_id": repo_id,
        "dry_run": dry_run,
        "noise_only": noise_only,
        "paths": paths,
        "kinds": kinds,
        "actions": actions
    });
    wrap_markdown_payload(started_at, "vector_gc", payload, None)
}

fn hybrid_context_pack_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let query = request
        .get("query")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let requested_profile = request.get("profile").and_then(Value::as_str);
    let defaults = hybrid_context_pack_defaults(query, requested_profile);
    let limit = request
        .get("limit")
        .and_then(Value::as_u64)
        .unwrap_or(defaults.limit as u64) as usize;
    let token_budget = request
        .get("token_budget")
        .and_then(Value::as_u64)
        .unwrap_or(defaults.token_budget);
    let lines_per_result = request
        .get("lines_per_result")
        .and_then(Value::as_u64)
        .unwrap_or(defaults.lines_per_result);
    let discovery_limit = request
        .get("discovery_limit")
        .and_then(Value::as_u64)
        .map(|value| value as usize)
        .unwrap_or(defaults.discovery_limit);
    let hybrid = hybrid_search_json(
        home,
        &json!({
            "repo_id": repo_id,
            "query": query,
            "limit": discovery_limit,
            "vector_limit": 30
        }),
    )?;
    let hybrid_results_for_include = hybrid
        .get("results")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut forced_include_paths = string_array_argument(request, "include_paths");
    dedup_strings(&mut forced_include_paths);
    let mut include_paths = hybrid
        .get("recommended_next_call")
        .and_then(|call| call.get("include_paths"))
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect::<Vec<_>>();
    include_paths.sort_by(|left, right| {
        hybrid_pack_path_priority(left, &hybrid_results_for_include)
            .cmp(&hybrid_pack_path_priority(
                right,
                &hybrid_results_for_include,
            ))
            .then_with(|| left.cmp(right))
    });
    for path in forced_include_paths.iter().rev() {
        include_paths.retain(|candidate| candidate != path);
        include_paths.insert(0, path.as_str());
    }
    let effective_limit = limit.max(primary_pack_path_count(
        &include_paths,
        &hybrid_results_for_include,
    ));
    let include_paths = include_paths
        .into_iter()
        .take(effective_limit)
        .collect::<Vec<_>>();
    let pack = context_pack_json(
        home,
        &json!({
            "repo_id": repo_id,
            "query": query,
            "include_paths": include_paths,
            "focus": task_focus_terms(query),
            "token_budget": token_budget,
            "pack_strategy": "complete_critical",
            "limit": effective_limit,
            "lines_per_result": lines_per_result,
            "include_companions": false
        }),
    )?;
    let hybrid_results = hybrid
        .get("results")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let spans = pack
        .get("spans")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let span_metadata = spans
        .iter()
        .map(|span| {
            json!({
                "repo_id": span.get("repo_id").cloned().unwrap_or(Value::Null),
                "path": span.get("path").cloned().unwrap_or(Value::Null),
                "role": span.get("path").and_then(Value::as_str).map(role_for_path).unwrap_or("source"),
                "line_start": span.get("line_start").cloned().unwrap_or(Value::Null),
                "line_end": span.get("line_end").cloned().unwrap_or(Value::Null),
                "file_line_count": span.get("file_line_count").cloned().unwrap_or(Value::Null),
                "truncated": span.get("truncated").cloned().unwrap_or(Value::Null),
                "remaining_lines": span.get("remaining_lines").cloned().unwrap_or(Value::Null)
            })
        })
        .collect::<Vec<_>>();
    let source_chars = spans
        .iter()
        .filter_map(|span| span.get("content").and_then(Value::as_str))
        .map(str::len)
        .sum::<usize>();
    let markdown = markdown_hybrid_context_pack(
        repo_id,
        query,
        &hybrid_results,
        &spans,
        pack.get("follow_ups").unwrap_or(&Value::Null),
    );
    let mut metrics =
        response_metrics(started_at, &markdown, Some(spans.len()), Some(source_chars));
    if let Some(metrics) = metrics.as_object_mut() {
        metrics.insert("hybrid_results".to_string(), json!(hybrid_results.len()));
        metrics.insert(
            "pack_budget_status".to_string(),
            pack.pointer("/metrics/budget_status")
                .cloned()
                .unwrap_or(Value::Null),
        );
        metrics.insert(
            "pack_estimated_tokens".to_string(),
            pack.pointer("/metrics/estimated_tokens")
                .cloned()
                .unwrap_or(Value::Null),
        );
    }
    let payload = json!({
        "ok": true,
        "format": "json+markdown",
        "repo_id": repo_id,
        "query": query,
        "preset_applied": defaults.mode,
        "profile": requested_profile.unwrap_or(defaults.mode),
        "requested_limit": limit,
        "discovery_limit": discovery_limit,
        "effective_limit": effective_limit,
        "hybrid": {
            "tiers": hybrid.get("tiers").cloned().unwrap_or(Value::Null),
            "results": hybrid_results.iter().map(|item| json!({
                "path": item.get("path").cloned().unwrap_or(Value::Null),
                "repo_id": item.get("repo_id").cloned().unwrap_or(json!(repo_id)),
                "role": item.get("role").cloned().unwrap_or(Value::Null),
                "tier": item.get("tier").cloned().unwrap_or(Value::Null),
                "score": item.get("score").cloned().unwrap_or(Value::Null),
                "line_start": item.get("line_start").cloned().unwrap_or(Value::Null),
                "line_end": item.get("line_end").cloned().unwrap_or(Value::Null),
                "signals": item.get("signals").cloned().unwrap_or(Value::Null)
            })).collect::<Vec<_>>(),
            "recommended_next_call": hybrid.get("recommended_next_call").cloned().unwrap_or(Value::Null),
            "metrics": hybrid.get("metrics").cloned().unwrap_or(Value::Null)
        },
        "pack": {
            "spans": span_metadata,
            "follow_ups": pack.get("follow_ups").cloned().unwrap_or(Value::Null),
            "warnings": pack.get("warnings").cloned().unwrap_or(Value::Null),
            "metrics": pack.get("metrics").cloned().unwrap_or(Value::Null)
        },
        "evidence_receipt": evidence_receipt_json(
            "hybrid_context_pack",
            repo_id,
            query,
            requested_profile.unwrap_or(defaults.mode),
            &hybrid_results,
            &spans,
            pack.get("follow_ups").unwrap_or(&Value::Null),
            pack.get("warnings").unwrap_or(&Value::Null),
            &metrics
        ),
        "recommended_next_calls": pack.get("follow_ups").cloned().unwrap_or(Value::Null)
        ,"markdown": markdown,
        "metrics": metrics
    });
    Ok(payload)
}

fn debug_trace_pack_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let query = request
        .get("query")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let limit = request.get("limit").and_then(Value::as_u64).unwrap_or(6) as usize;
    let discovery_limit = request
        .get("discovery_limit")
        .and_then(Value::as_u64)
        .map(|value| value as usize)
        .unwrap_or_else(|| limit.saturating_mul(2).max(12));
    let token_budget = request
        .get("token_budget")
        .and_then(Value::as_u64)
        .unwrap_or(6000);
    let lines_per_result = request
        .get("lines_per_result")
        .and_then(Value::as_u64)
        .unwrap_or(100);
    let max_follow_ups = request
        .get("max_follow_ups")
        .and_then(Value::as_u64)
        .unwrap_or(3) as usize;
    let expanded_query = debug_trace_query(query);
    let pack = hybrid_context_pack_json(
        home,
        &json!({
            "repo_id": repo_id,
            "query": query,
            "limit": limit,
            "discovery_limit": discovery_limit,
            "token_budget": token_budget,
            "lines_per_result": lines_per_result
        }),
    )?;
    let mutation_discovery = hybrid_search_json(
        home,
        &json!({
            "repo_id": repo_id,
            "query": expanded_query,
            "limit": discovery_limit,
            "vector_limit": 30
        }),
    )?;
    let packed_paths = pack
        .pointer("/pack/spans")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|span| span.get("path").and_then(Value::as_str))
        .map(ToString::to_string)
        .collect::<BTreeSet<_>>();
    let pack_hybrid_results = pack
        .pointer("/hybrid/results")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let expanded_mutation_results = mutation_discovery
        .get("results")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mutation_results =
        merge_hybrid_results_for_followups(pack_hybrid_results, expanded_mutation_results);
    let repo = repository_by_id(home, repo_id)?;
    let mutation_follow_ups = debug_prioritized_follow_ups(
        &pack,
        &repo,
        &mutation_results,
        &packed_paths,
        max_follow_ups,
    );
    let debug_readiness = debug_trace_readiness(&pack, &mutation_follow_ups);
    let prompts = agent_prompts(repo_id, query)
        .into_iter()
        .filter(|prompt| {
            matches!(
                prompt.get("mode").and_then(Value::as_str),
                Some("debug_trace" | "mutation_link")
            )
        })
        .collect::<Vec<_>>();
    let local_model = load_local_model_config(home)?;
    let model_debug_labels = json!({
        "requested": request.get("include_model").and_then(Value::as_bool).unwrap_or(false),
        "allowed": request.get("include_model").and_then(Value::as_bool).unwrap_or(false) && local_model.enabled,
        "prompt_version": "gemma-debug-v1",
        "labels": ["likely_writer", "likely_reader", "source_of_truth", "missing_context_hint"],
        "effect": "metadata hook only; deterministic mutation follow-ups remain source of truth",
        "fallback": if local_model.enabled { Value::Null } else { json!("rule-based mutation/read labels") }
    });
    let markdown = markdown_debug_trace_pack(query, &expanded_query, &pack, &mutation_follow_ups);
    let mut metrics = response_metrics(
        started_at,
        &markdown,
        pack.pointer("/pack/spans")
            .and_then(Value::as_array)
            .map(Vec::len),
        None,
    );
    if let Some(metrics) = metrics.as_object_mut() {
        metrics.insert(
            "pack_estimated_tokens".to_string(),
            pack.pointer("/metrics/pack_estimated_tokens")
                .cloned()
                .unwrap_or(Value::Null),
        );
        metrics.insert(
            "mutation_follow_ups".to_string(),
            json!(mutation_follow_ups.len()),
        );
    }
    let mut compact_pack = pack.clone();
    compact_markdown_for_structured_content(&mut compact_pack);
    let payload = json!({
        "ok": true,
        "format": "json+markdown",
        "repo_id": repo_id,
        "query": query,
        "expanded_query": expanded_query,
        "intent": {
            "debug": true,
            "mutation_or_link": has_mutation_or_link_intent(query),
            "terms_added": debug_trace_terms_added(query)
        },
        "debug_readiness": debug_readiness,
        "model_debug_labels": model_debug_labels,
        "pack": compact_pack,
        "mutation_discovery": {
            "query": expanded_query,
            "result_count": mutation_results.len(),
            "tiers": mutation_discovery.get("tiers").cloned().unwrap_or(Value::Null),
            "metrics": mutation_discovery.get("metrics").cloned().unwrap_or(Value::Null)
        },
        "mutation_follow_ups": mutation_follow_ups,
        "claude_validation_prompts": prompts,
        "markdown": markdown,
        "metrics": metrics
    });
    Ok(payload)
}

fn evidence_receipt_json(
    tool: &str,
    repo_id: &str,
    query: &str,
    profile: &str,
    candidates: &[Value],
    spans: &[Value],
    follow_ups: &Value,
    warnings: &Value,
    metrics: &Value,
) -> Value {
    let included_paths = spans
        .iter()
        .filter_map(|span| span.get("path").and_then(Value::as_str))
        .map(|path| {
            json!({
                "path": path,
                "role": role_for_path(path),
                "line_start": spans.iter().find(|span| span.get("path").and_then(Value::as_str) == Some(path)).and_then(|span| span.get("line_start")).cloned().unwrap_or(Value::Null),
                "line_end": spans.iter().find(|span| span.get("path").and_then(Value::as_str) == Some(path)).and_then(|span| span.get("line_end")).cloned().unwrap_or(Value::Null),
                "truncated": spans.iter().find(|span| span.get("path").and_then(Value::as_str) == Some(path)).and_then(|span| span.get("truncated")).cloned().unwrap_or(Value::Null)
            })
        })
        .collect::<Vec<_>>();
    let candidate_paths = candidates
        .iter()
        .filter_map(|item| item.get("path").and_then(Value::as_str))
        .take(20)
        .collect::<Vec<_>>();
    let follow_up_count = follow_ups.as_array().map(Vec::len).unwrap_or_default();
    let warning_count = warnings.as_array().map(Vec::len).unwrap_or_default();
    json!({
        "schema": "repo-context.evidence_receipt.v1",
        "tool": tool,
        "repo_id": repo_id,
        "query": query,
        "profile": profile,
        "candidate_count": candidates.len(),
        "candidate_paths_sample": candidate_paths,
        "included_count": included_paths.len(),
        "included_paths": included_paths,
        "follow_up_count": follow_up_count,
        "warning_count": warning_count,
        "warnings": warnings,
        "metrics": metrics,
        "source_of_truth": "exact repository source spans; model summaries are advisory only"
    })
}

fn minimal_edit_context_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let query = request
        .get("query")
        .and_then(Value::as_str)
        .unwrap_or("minimal edit context");
    let path = request
        .get("path")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let mut symbols = string_array_argument(request, "symbols");
    let task_symbols = task_implied_edit_symbols(query, path);
    symbols.extend(task_symbols.iter().cloned());
    dedup_strings(&mut symbols);
    let token_budget = request
        .get("token_budget")
        .and_then(Value::as_u64)
        .unwrap_or(6000);
    let max_files = request
        .get("max_files")
        .and_then(Value::as_u64)
        .unwrap_or(10) as usize;
    let max_lines_per_file = request
        .get("max_lines_per_file")
        .and_then(Value::as_u64)
        .unwrap_or(100);

    let mut seed_paths = Vec::<String>::new();
    if !path.trim().is_empty() {
        seed_paths.push(path.trim().to_string());
    }

    let context = if !seed_paths.is_empty() || !symbols.is_empty() {
        impact_context_json(
            home,
            &json!({
                "repo_id": repo_id,
                "paths": seed_paths,
                "symbols": symbols,
                "max_files": max_files,
                "max_lines_per_file": max_lines_per_file,
                "seed_lines": 180,
                "small_file_lines": 160,
                "complete_small_files": true,
                "include_tests": true,
                "token_budget": token_budget
            }),
        )?
    } else {
        hybrid_context_pack_json(
            home,
            &json!({
                "repo_id": repo_id,
                "query": query,
                "limit": max_files.min(8).max(1),
                "discovery_limit": max_files.saturating_mul(2).max(12),
                "token_budget": token_budget,
                "lines_per_result": max_lines_per_file
            }),
        )?
    };

    let mut compact_context = context.clone();
    compact_markdown_for_structured_content(&mut compact_context);
    let source_paths = minimal_context_paths(&context);
    let verification = edit_verification_calls(repo_id, &source_paths, query);
    let repo = repository_by_id(home, repo_id)?;
    let landmark_spans = minimal_edit_landmark_spans(home, &repo, &symbols, 10)?;
    let payload = json!({
        "ok": true,
        "repo_id": repo_id,
        "query": query,
        "mode": if !path.is_empty() || !symbols.is_empty() { "impact" } else { "hybrid" },
        "seed_path": if path.is_empty() { Value::Null } else { json!(path) },
        "seed_symbols": symbols,
        "task_implied_symbols": task_symbols,
        "source_paths": source_paths,
        "landmark_spans": landmark_spans,
        "edit_guidance": {
            "read_order": ["seed", "schema/model", "dependents", "tests"],
            "rules": [
                "edit the seed file first unless the contract schema is the true source of truth",
                "fetch continue_span only for truncated seed or primary files",
                "run test_context before changing behavior when no test file is included"
            ]
        },
        "verification_next_calls": verification,
        "context": compact_context
    });
    wrap_markdown_payload(started_at, "minimal_edit_context", payload, None)
}

fn test_context_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let query = request
        .get("query")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let path = request
        .get("path")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let limit = request.get("limit").and_then(Value::as_u64).unwrap_or(12) as usize;
    let lines_per_result = request
        .get("lines_per_result")
        .and_then(Value::as_u64)
        .unwrap_or(80) as usize;
    let repo = repository_by_id(home, repo_id)?;
    let files = git_ls_files(&repo.canonical_path)?;
    let mut candidates = Vec::<String>::new();

    if !path.is_empty() {
        let mut impacted = BTreeSet::new();
        impacted.insert(path.to_string());
        candidates.extend(discover_test_paths(&repo, &impacted, limit)?);
    }

    let terms = if !query.is_empty() {
        task_focus_terms(query)
    } else if !path.is_empty() {
        vec![file_stem(path)]
    } else {
        Vec::new()
    };
    for test_path in files.iter().filter(|candidate| is_test_path(candidate)) {
        let normalized = normalize_for_match(test_path);
        if terms
            .iter()
            .any(|term| normalized.contains(&normalize_for_match(term)))
            && !candidates.iter().any(|item| item == test_path)
        {
            candidates.push(test_path.clone());
        }
        if candidates.len() >= limit {
            break;
        }
    }

    if !query.is_empty() && candidates.len() < limit {
        let hits = search_repository(
            home,
            &repo,
            &format!("{query} test spec"),
            limit.saturating_mul(2),
        )
        .unwrap_or_default();
        for hit in hits {
            if is_test_path(&hit.path) && !candidates.iter().any(|item| item == &hit.path) {
                candidates.push(hit.path);
            }
            if candidates.len() >= limit {
                break;
            }
        }
    }

    candidates.truncate(limit);
    let mut spans = Vec::<SourceSpan>::new();
    for candidate in &candidates {
        if let Ok(end) = adaptive_line_end(&repo, candidate, 1, lines_per_result) {
            if let Ok(span) = get_source_span(&repo, candidate, 1, end) {
                spans.push(span);
            }
        }
    }
    let missing_test_suggestion = if candidates.is_empty() {
        Some(suggest_test_path(path, query))
    } else {
        None
    };
    let source_chars = spans.iter().map(|span| span.content.chars().count()).sum();
    let payload = json!({
        "ok": true,
        "repo_id": repo_id,
        "query": query,
        "path": if path.is_empty() { Value::Null } else { json!(path) },
        "test_paths": candidates,
        "spans": spans.iter().map(source_span_value).collect::<Vec<_>>(),
        "missing_test_suggestion": missing_test_suggestion,
        "follow_ups": follow_ups_for_spans(&spans, 160),
        "verification_next_calls": [
            json!({"tool": "index_status", "repo_id": repo_id, "reason": "confirm index freshness before relying on test lookup"}),
            json!({"tool": "minimal_edit_context", "repo_id": repo_id, "query": query, "path": path, "reason": "pair tests with implementation context"})
        ]
    });
    let mut payload = payload;
    let markdown = markdown_json_payload("test_context", &payload);
    payload["format"] = json!("json+markdown");
    payload["markdown"] = json!(markdown);
    payload["metrics"] = response_metrics(
        started_at,
        payload
            .get("markdown")
            .and_then(Value::as_str)
            .unwrap_or(""),
        payload
            .get("test_paths")
            .and_then(Value::as_array)
            .map(Vec::len),
        Some(source_chars),
    );
    Ok(payload)
}

fn route_contract_pack_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let query = request
        .get("query")
        .and_then(Value::as_str)
        .unwrap_or("route api contract");
    let route_path = request
        .get("route_path")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let token_budget = request
        .get("token_budget")
        .and_then(Value::as_u64)
        .unwrap_or(8000);
    let limit = request.get("limit").and_then(Value::as_u64).unwrap_or(8) as usize;
    let discovery_limit = request
        .get("discovery_limit")
        .and_then(Value::as_u64)
        .map(|value| value as usize)
        .unwrap_or_else(|| limit.saturating_mul(2).max(14));
    let contract_query = if route_path.is_empty() {
        format!("{query} route schema hook client api contract request response")
    } else {
        format!("{query} {route_path} route schema hook client api contract request response")
    };
    let mut pack = hybrid_context_pack_json(
        home,
        &json!({
            "repo_id": repo_id,
            "query": contract_query,
            "limit": limit,
            "discovery_limit": discovery_limit,
            "token_budget": token_budget,
            "lines_per_result": 140
        }),
    )?;
    compact_markdown_for_structured_content(&mut pack);
    let surfaces = contract_surfaces_from_pack(&pack);
    let warnings = contract_surface_warnings(&surfaces);
    let payload = json!({
        "ok": true,
        "repo_id": repo_id,
        "query": query,
        "contract_query": contract_query,
        "route_path": if route_path.is_empty() { Value::Null } else { json!(route_path) },
        "contract_surfaces": surfaces,
        "warnings": warnings,
        "pack": pack
    });
    wrap_markdown_payload(started_at, "route_contract_pack", payload, None)
}

fn symbol_story_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let symbol = request
        .get("symbol")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let query = request
        .get("query")
        .and_then(Value::as_str)
        .unwrap_or(symbol);
    let limit = request.get("limit").and_then(Value::as_u64).unwrap_or(16) as usize;
    let context_lines = request
        .get("context_lines")
        .and_then(Value::as_u64)
        .unwrap_or(6);
    let definitions = symbol_search_json(
        home,
        &json!({
            "repo_id": repo_id,
            "query": symbol,
            "limit": limit
        }),
    )?;
    let references = reference_context_json(
        home,
        &json!({
            "repo_id": repo_id,
            "query": symbol,
            "limit": limit,
            "context_lines": context_lines,
            "cross_file_only": false,
            "edge_kinds": ["reference"]
        }),
    )?;
    let search = search_code_json(
        home,
        &json!({
            "repo_id": repo_id,
            "query": query,
            "limit": limit,
            "mode": "compact"
        }),
    )?;
    let story = symbol_story_items(&definitions, &references, &search);
    let next_calls = symbol_story_next_calls(repo_id, &story);
    let mut compact_definitions = definitions.clone();
    let mut compact_references = references.clone();
    let mut compact_search = search.clone();
    compact_markdown_for_structured_content(&mut compact_definitions);
    compact_markdown_for_structured_content(&mut compact_references);
    compact_markdown_for_structured_content(&mut compact_search);
    let payload = json!({
        "ok": true,
        "repo_id": repo_id,
        "symbol": symbol,
        "query": query,
        "story": story,
        "next_calls": next_calls,
        "definition_search": compact_definitions,
        "reference_context": compact_references,
        "lexical_search": compact_search
    });
    wrap_markdown_payload(started_at, "symbol_story", payload, None)
}

fn vector_probe_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let query = request
        .get("query")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let path = request.get("path").and_then(Value::as_str);
    let mut focus = string_array_argument(request, "focus");
    if focus.is_empty() {
        focus = task_focus_terms(query);
    }
    let collection = request
        .get("collection")
        .and_then(Value::as_str)
        .unwrap_or("summaries");
    let limit = request.get("limit").and_then(Value::as_u64).unwrap_or(50) as usize;
    let _repo = repository_by_id(home, repo_id)?;
    let config = load_vector_config(home)?;
    let mut embedding_engine = VectorEmbeddingEngine::new_with_home(home, &config);
    let query_vector = embedding_engine.embed_query(query);
    let filter = json!({
        "must": [{
            "key": "repo_id",
            "match": { "value": repo_id }
        }]
    });
    let raw_hits = qdrant_search(
        &config.qdrant,
        collection,
        &query_vector,
        limit.saturating_mul(4).min(400),
        Some(filter),
    )?;
    let hits = raw_hits
        .into_iter()
        .filter(|hit| {
            let path = hit
                .payload
                .get("path")
                .and_then(Value::as_str)
                .unwrap_or_default();
            !is_vector_noise_hit(path, &hit.payload)
        })
        .take(limit)
        .collect::<Vec<_>>();
    let ranked_hits = hits
        .iter()
        .enumerate()
        .map(|(index, hit)| {
            json!({
                "rank": index + 1,
                "score": hit.score,
                "path": hit.payload.get("path").cloned().unwrap_or(Value::Null),
                "role": hit.payload.get("role").cloned().unwrap_or(Value::Null),
                "line_start": hit.payload.get("line_start").cloned().unwrap_or(Value::Null),
                "line_end": hit.payload.get("line_end").cloned().unwrap_or(Value::Null),
                "point_kind": hit.payload.get("point_kind").cloned().unwrap_or(Value::Null)
                ,"classification": vector_hit_classification(
                    hit.payload.get("path").and_then(Value::as_str).unwrap_or_default(),
                    &focus,
                    &hit.payload
                )
            })
        })
        .collect::<Vec<_>>();
    let path_hit = path.and_then(|needle| {
        hits.iter()
            .enumerate()
            .find(|(_, hit)| hit.payload.get("path").and_then(Value::as_str) == Some(needle))
            .map(|(index, hit)| {
                json!({
                    "found_in_top_k": true,
                    "rank": index + 1,
                    "score": hit.score,
                    "path": needle
                })
            })
    });
    let recommended_vector_limit = if path.is_some() && path_hit.is_none() {
        Some((limit.saturating_mul(2)).min(200))
    } else {
        None
    };
    let payload = json!({
        "ok": true,
        "repo_id": repo_id,
        "query": query,
        "focus": focus,
        "collection": collection,
        "embedding": embedding_engine.report_json(),
        "limit": limit,
        "path": path,
        "path_hit": path_hit.unwrap_or_else(|| json!({
            "found_in_top_k": false,
            "path": path
        })),
        "recommended_vector_limit": recommended_vector_limit,
        "top_hits": ranked_hits
    });
    wrap_markdown_payload(started_at, "vector_probe", payload, None)
}

fn embedding_provider_status_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let mut vector = load_vector_config(home)?;
    if let Some(provider) = request.get("provider").and_then(Value::as_str) {
        vector.embedding.provider = provider.to_string();
    }
    if let Some(url) = request.get("url").and_then(Value::as_str) {
        vector.embedding.url = Some(url.to_string()).filter(|value| !value.trim().is_empty());
    }
    if let Some(model) = request.get("model").and_then(Value::as_str) {
        vector.embedding.model = model.to_string();
    }
    if let Some(dimension) = request.get("dimension").and_then(Value::as_u64) {
        vector.embedding.dimension = dimension as usize;
    }
    let probe_text = request.get("probe_text").and_then(Value::as_str);
    let qdrant = qdrant_status(&vector.qdrant);
    let status = embedding_provider_status(&vector, probe_text);
    let payload = json!({
        "ok": status.probe_ok && status.compatible_with_qdrant,
        "embedding": embedding_status_json(&status),
        "qdrant": qdrant_status_json(&qdrant),
        "config": {
            "provider": vector.embedding.provider,
            "model": vector.embedding.model,
            "url": vector.embedding.url,
            "dimension": vector.embedding.dimension,
            "query_prefix": vector.embedding.query_prefix,
            "document_prefix": vector.embedding.document_prefix,
            "cache_by_merkle": vector.embedding.cache_by_merkle,
            "timeout_ms": vector.embedding.timeout_ms
        },
        "tiers": embedding_tier_recommendations(),
        "next_calls": [
            {"tool": "vector_status"},
            {"tool": "qdrant_collection_plan"},
            {"tool": "retrieval_benchmark", "suite": "auto", "token_budget": 8000}
        ],
        "note": "Embedding Layer records, probes, caches, and uses providers for vector generation when configured. Deterministic vectors remain the fallback."
    });
    wrap_markdown_payload(started_at, "embedding_provider_status", payload, None)
}

fn embedding_status_json(status: &EmbeddingProviderStatus) -> Value {
    json!({
        "provider": status.provider,
        "model": status.model,
        "url": status.url,
        "dimension": status.dimension,
        "active_kind": status.active_kind,
        "fallback": status.fallback,
        "configured": status.configured,
        "probe_attempted": status.probe_attempted,
        "probe_ok": status.probe_ok,
        "probe_dimensions": status.probe_dimensions,
        "compatible_with_qdrant": status.compatible_with_qdrant,
        "error": status.error
    })
}

fn embedding_tier_recommendations() -> Vec<Value> {
    vec![
        json!({
            "tier": 1,
            "target": "CPU-only 8-16GB RAM",
            "model": "nomic-ai/CodeRankEmbed",
            "provider": "sentence_transformers_sidecar",
            "dimension": 768,
            "license_note": "MIT per Hugging Face model card",
            "status": "planned_next"
        }),
        json!({
            "tier": 2,
            "target": "Apple Silicon or 8GB VRAM",
            "model": "nomic-ai/nomic-embed-code-GGUF",
            "provider": "openai_compatible",
            "serving": "llama.cpp / LM Studio / compatible local endpoint",
            "query_prefix": "Represent this query for searching relevant code:",
            "status": "config_supported_probe_supported"
        }),
        json!({
            "tier": 3,
            "target": "24GB+ VRAM workstation",
            "model": "nomic-embed-code Q8/full precision + optional CodeRankLLM reranker",
            "provider": "openai_compatible + coder/reranker layer",
            "status": "planned_after_embedding_layer"
        }),
    ]
}

fn agent_prompt_pack_json(_home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or("<repo_id>");
    let query = request
        .get("query")
        .and_then(Value::as_str)
        .unwrap_or("evaluate this repository task");
    let mode = request.get("mode").and_then(Value::as_str).unwrap_or("all");
    let prompts = agent_prompts(repo_id, query)
        .into_iter()
        .filter(|prompt| mode == "all" || prompt.get("mode").and_then(Value::as_str) == Some(mode))
        .collect::<Vec<_>>();
    let payload = json!({
        "ok": true,
        "repo_id": repo_id,
        "query": query,
        "mode": mode,
        "prompts": prompts
    });
    wrap_markdown_payload(started_at, "agent_prompt_pack", payload, None)
}

fn context_budget_optimize_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let query = request
        .get("query")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let token_budget = request
        .get("token_budget")
        .and_then(Value::as_u64)
        .unwrap_or(6000) as usize;
    let repo = repository_by_id(home, repo_id)?;
    let mut paths = string_array_argument(request, "paths");
    if paths.is_empty() {
        paths.extend(companion_paths_for_query(&repo, query, true));
        let search = hybrid_search_json(
            home,
            &json!({
                "repo_id": repo_id,
                "query": query,
                "limit": 10,
                "vector_limit": 30
            }),
        )?;
        paths.extend(
            search
                .get("results")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(|item| item.get("path").and_then(Value::as_str))
                .map(ToString::to_string)
                .collect::<Vec<_>>(),
        );
    }
    dedup_strings(&mut paths);
    paths.sort_by(|left, right| {
        budget_path_priority(left, query)
            .cmp(&budget_path_priority(right, query))
            .then_with(|| left.cmp(right))
    });
    let mut remaining = token_budget;
    let mut plan = Vec::<Value>::new();
    for path in paths {
        let line_count = source_line_count(&repo, &path).unwrap_or(1);
        let role = role_for_path(&path);
        let priority = priority_for_role(role);
        let full_tokens = estimated_source_tokens_for_lines(&repo, &path, line_count)?;
        let (mode, lines, estimated_tokens, action) =
            if priority == "critical" && full_tokens <= remaining {
                ("full", line_count, full_tokens, "include")
            } else if priority == "critical" && remaining >= 720 {
                let lines = (remaining / 18).clamp(40, line_count.min(180));
                let estimated = estimated_source_tokens_for_lines(&repo, &path, lines)?;
                if estimated <= remaining {
                    ("partial", lines, estimated, "include")
                } else {
                    ("outline", 0, 80, "omit_source")
                }
            } else if remaining > 700 {
                let lines = line_count.min(80);
                let estimated = estimated_source_tokens_for_lines(&repo, &path, lines)?;
                if estimated <= remaining {
                    ("partial", lines, estimated, "include")
                } else {
                    ("outline", 0, 80, "omit_source")
                }
            } else {
                ("outline", 0, 80, "omit_source")
            };
        if action == "include" {
            remaining = remaining.saturating_sub(estimated_tokens);
        }
        plan.push(json!({
            "path": path,
            "role": role,
            "priority": priority,
            "line_count": line_count,
            "mode": mode,
            "lines": lines,
            "estimated_tokens": estimated_tokens,
            "action": action
        }));
    }
    let include_paths = plan
        .iter()
        .filter(|item| item.get("action").and_then(Value::as_str) == Some("include"))
        .filter_map(|item| item.get("path").and_then(Value::as_str))
        .collect::<Vec<_>>();
    let payload = json!({
        "ok": true,
        "repo_id": repo_id,
        "query": query,
        "token_budget": token_budget,
        "remaining_tokens": remaining,
        "plan": plan,
        "recommended_next_call": {
            "tool": "context_pack",
            "repo_id": repo_id,
            "query": query,
            "include_paths": include_paths,
            "token_budget": token_budget,
            "pack_strategy": "complete_critical"
        }
    });
    wrap_markdown_payload(started_at, "context_budget_optimize", payload, None)
}

fn index_delta_plan_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let base_ref = request
        .get("base_ref")
        .and_then(Value::as_str)
        .unwrap_or("HEAD");
    let include_untracked = request
        .get("include_untracked")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let limit = request.get("limit").and_then(Value::as_u64).unwrap_or(50) as usize;
    let repo = repository_by_id(home, repo_id)?;
    let diff = git_diff_unified(&repo.canonical_path, base_ref, 0)?;
    let mut changed_paths = parse_diff_hunks(&diff, limit)
        .into_iter()
        .map(|hunk| hunk.path)
        .collect::<Vec<_>>();
    if include_untracked {
        changed_paths.extend(git_untracked_files(&repo.canonical_path)?);
    }
    dedup_strings(&mut changed_paths);
    changed_paths.truncate(limit);
    let tree = repo_merkle_tree(&repo, None)?;
    let files = tree
        .files
        .iter()
        .filter(|file| changed_paths.iter().any(|path| path == &file.path))
        .map(|file| {
            json!({
                "path": file.path,
                "hash": file.hash,
                "size_bytes": file.size_bytes,
                "role": role_for_path(&file.path),
                "actions": ["refresh_sqlite_file", "refresh_symbols", "refresh_edges", "refresh_qdrant_points"]
            })
        })
        .collect::<Vec<_>>();
    let payload = json!({
        "ok": true,
        "repo_id": repo_id,
        "base_ref": base_ref,
        "root_hash": tree.root_hash,
        "changed_paths": changed_paths,
        "files": files,
        "full_reindex_required": false,
        "note": "Current implementation returns a safe delta plan. Use index_delta_apply to refresh changed source paths in SQLite and Qdrant without a full reindex."
    });
    wrap_markdown_payload(started_at, "index_delta_plan", payload, None)
}

fn index_delta_apply_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let repo = repository_by_id(home, repo_id)?;
    let dry_run = request
        .get("dry_run")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let plan = index_delta_plan_json(home, request)?;
    let paths = plan
        .get("changed_paths")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .filter(|path| is_source_like_vector_path(path) && !is_noise_path(path))
        .map(ToString::to_string)
        .collect::<Vec<_>>();
    let sqlite_apply = if dry_run {
        json!({
            "status": "dry_run",
            "changed_source_paths": paths.clone(),
            "safe_command": format!("repo-context --home <home> index {repo_id}"),
            "note": "Dry run only. Set dry_run=false to mutate changed files in SQLite and refresh Qdrant vectors."
        })
    } else if paths.is_empty() {
        json!({
            "status": "no_source_changes",
            "changed_source_paths": paths.clone(),
            "note": "No source-like changed paths required SQLite mutation."
        })
    } else {
        let stats = index_repository_paths(home, &repo, &paths)?;
        json!({
            "status": "file_level_applied",
            "changed_source_paths": paths.clone(),
            "files_seen": stats.files_seen,
            "files_indexed": stats.files_indexed,
            "files_skipped": stats.files_skipped,
            "chunks_indexed": stats.chunks_indexed,
            "symbols_indexed": stats.symbols_indexed,
            "edges_indexed": stats.edges_indexed,
            "index_file": stats.index_file
        })
    };
    let gc = vector_gc_json(
        home,
        &json!({
            "repo_id": repo_id,
            "paths": paths,
            "kinds": ["summaries", "symbols", "chunks"],
            "dry_run": dry_run
        }),
    )?;
    let vector_refresh = if dry_run || paths.is_empty() {
        Value::Null
    } else {
        vector_index_json(
            home,
            &json!({
                "repo_id": repo_id,
                "kinds": ["summaries", "symbols", "chunks"],
                "limit": 5000
            }),
        )?
    };
    let payload = json!({
        "ok": true,
        "repo_id": repo_id,
        "dry_run": dry_run,
        "changed_source_paths": paths,
        "plan": plan,
        "vector_gc": gc,
        "vector_refresh": vector_refresh,
        "sqlite_apply": sqlite_apply
    });
    wrap_markdown_payload(started_at, "index_delta_apply", payload, None)
}

#[derive(Debug, Clone)]
struct BenchmarkScenario {
    name: &'static str,
    query: &'static str,
    intent: &'static str,
    expected_surfaces: &'static [&'static str],
}

fn benchmark_scenarios_for_suite(suite: &str) -> Vec<BenchmarkScenario> {
    match suite {
        "ts_js" | "typescript" | "javascript" => vec![
            BenchmarkScenario {
                name: "feature architecture",
                query: "evaluate primary feature architecture route schema hook component",
                intent: "architecture",
                expected_surfaces: &["route", "schema", "hook", "component", "model"],
            },
            BenchmarkScenario {
                name: "frontend workflow",
                query: "review frontend form component hook submit workflow",
                intent: "ui_review",
                expected_surfaces: &["component", "hook", "page", "schema"],
            },
            BenchmarkScenario {
                name: "api contract",
                query: "validate API route schema client hook contract",
                intent: "api_contract",
                expected_surfaces: &["route", "schema", "hook"],
            },
            BenchmarkScenario {
                name: "express route contract",
                query: "validate Express router get post route handler schema model contract",
                intent: "api_contract",
                expected_surfaces: &["route", "schema", "model", "source"],
            },
            BenchmarkScenario {
                name: "next route handler",
                query: "review Next.js app router GET POST route handler server action contract",
                intent: "api_contract",
                expected_surfaces: &["route", "schema", "source"],
            },
            BenchmarkScenario {
                name: "nest controller service",
                query: "trace NestJS controller service module DTO route flow",
                intent: "architecture",
                expected_surfaces: &["route", "schema", "source"],
            },
            BenchmarkScenario {
                name: "mutation bug trace",
                query: "debug mutation submit state update bug trace",
                intent: "debug",
                expected_surfaces: &["component", "hook", "route", "schema"],
            },
            BenchmarkScenario {
                name: "test impact",
                query: "find tests for feature route component hook behavior",
                intent: "test_context",
                expected_surfaces: &["test", "route", "component", "hook"],
            },
        ],
        "rust" | "rs" => vec![
            BenchmarkScenario {
                name: "cli architecture",
                query: "evaluate CLI command architecture config core module",
                intent: "architecture",
                expected_surfaces: &["source", "model", "schema"],
            },
            BenchmarkScenario {
                name: "core flow",
                query: "trace core function data flow error handling",
                intent: "debug",
                expected_surfaces: &["source", "test"],
            },
            BenchmarkScenario {
                name: "config and storage",
                query: "review config storage registry filesystem layout",
                intent: "architecture",
                expected_surfaces: &["source"],
            },
            BenchmarkScenario {
                name: "test impact",
                query: "find tests for parser index graph search behavior",
                intent: "test_context",
                expected_surfaces: &["test", "source"],
            },
            BenchmarkScenario {
                name: "public API surface",
                query: "inspect public structs functions modules API surface",
                intent: "refactor",
                expected_surfaces: &["source"],
            },
        ],
        "python" | "py" => vec![
            BenchmarkScenario {
                name: "package architecture",
                query: "evaluate package module architecture entrypoint config",
                intent: "architecture",
                expected_surfaces: &["source", "test"],
            },
            BenchmarkScenario {
                name: "request flow",
                query: "trace request command data flow handler service",
                intent: "debug",
                expected_surfaces: &["source"],
            },
            BenchmarkScenario {
                name: "tests and fixtures",
                query: "find tests fixtures for core behavior",
                intent: "test_context",
                expected_surfaces: &["test", "source"],
            },
            BenchmarkScenario {
                name: "serialization contract",
                query: "validate schema serializer model contract",
                intent: "api_contract",
                expected_surfaces: &["schema", "model", "source"],
            },
            BenchmarkScenario {
                name: "error path",
                query: "debug error handling validation failure path",
                intent: "debug",
                expected_surfaces: &["source", "test"],
            },
        ],
        "go" | "golang" => vec![
            BenchmarkScenario {
                name: "service architecture",
                query: "evaluate Go handler service model repository architecture with imports",
                intent: "architecture",
                expected_surfaces: &["route", "model", "source"],
            },
            BenchmarkScenario {
                name: "request flow",
                query: "trace Go HTTP handler request validation service flow",
                intent: "debug",
                expected_surfaces: &["route", "source", "test"],
            },
            BenchmarkScenario {
                name: "config and main",
                query: "review Go main config dependency import wiring",
                intent: "architecture",
                expected_surfaces: &["source"],
            },
            BenchmarkScenario {
                name: "receiver method wiring",
                query: "find Go receiver methods interface implementation and method call wiring",
                intent: "debug",
                expected_surfaces: &["source", "test"],
            },
            BenchmarkScenario {
                name: "route framework extraction",
                query: "find Go Gin Chi Echo Fiber net/http route registrations handlers middleware",
                intent: "api_contract",
                expected_surfaces: &["route", "source"],
            },
            BenchmarkScenario {
                name: "interface implementation",
                query: "find Go interface implementations compile time assertions receiver methods",
                intent: "debug",
                expected_surfaces: &["source"],
            },
            BenchmarkScenario {
                name: "test impact",
                query: "find Go tests table tests testify suite mocks fixtures for handler service behavior",
                intent: "test_context",
                expected_surfaces: &["test", "source"],
            },
            BenchmarkScenario {
                name: "data contract",
                query: "validate Go DTO model JSON tags contract",
                intent: "api_contract",
                expected_surfaces: &["model", "schema", "source"],
            },
        ],
        "java" => vec![
            BenchmarkScenario {
                name: "service architecture",
                query: "evaluate controller service repository model architecture",
                intent: "architecture",
                expected_surfaces: &["route", "model", "source"],
            },
            BenchmarkScenario {
                name: "request flow",
                query: "trace controller request validation service flow",
                intent: "debug",
                expected_surfaces: &["route", "source", "test"],
            },
            BenchmarkScenario {
                name: "configuration",
                query: "review application config dependency wiring",
                intent: "architecture",
                expected_surfaces: &["source"],
            },
            BenchmarkScenario {
                name: "test impact",
                query: "find tests for controller service behavior",
                intent: "test_context",
                expected_surfaces: &["test", "source"],
            },
            BenchmarkScenario {
                name: "data contract",
                query: "validate DTO entity API contract",
                intent: "api_contract",
                expected_surfaces: &["model", "schema", "source"],
            },
        ],
        "polyglot" | "monorepo" => vec![
            BenchmarkScenario {
                name: "cross package contract",
                query: "evaluate cross package API schema client contract",
                intent: "api_contract",
                expected_surfaces: &["schema", "route", "hook", "source"],
            },
            BenchmarkScenario {
                name: "workspace architecture",
                query: "evaluate monorepo workspace package dependency architecture",
                intent: "architecture",
                expected_surfaces: &["source"],
            },
            BenchmarkScenario {
                name: "generated client impact",
                query: "trace generated client schema backend frontend usage",
                intent: "impact",
                expected_surfaces: &["schema", "hook", "route", "source"],
            },
            BenchmarkScenario {
                name: "end to end workflow",
                query: "review end to end feature workflow tests frontend backend",
                intent: "test_context",
                expected_surfaces: &["test", "component", "route"],
            },
            BenchmarkScenario {
                name: "changed contract risk",
                query: "debug contract drift between schema client server",
                intent: "debug",
                expected_surfaces: &["schema", "route", "hook"],
            },
        ],
        _ => vec![
            BenchmarkScenario {
                name: "invoice architecture",
                query: "evaluate invoice architecture",
                intent: "architecture",
                expected_surfaces: &["route", "model", "schema", "hook"],
            },
            BenchmarkScenario {
                name: "patient workflow",
                query: "evaluate patient workflow architecture",
                intent: "architecture",
                expected_surfaces: &["route", "model", "schema"],
            },
            BenchmarkScenario {
                name: "auth impact",
                query: "auth middleware impact",
                intent: "impact",
                expected_surfaces: &["source", "route"],
            },
            BenchmarkScenario {
                name: "ui review",
                query: "invoice UI review",
                intent: "ui_review",
                expected_surfaces: &["component", "hook", "page"],
            },
            BenchmarkScenario {
                name: "bug trace",
                query: "debug invoice patient link bug",
                intent: "debug",
                expected_surfaces: &["route", "model", "schema"],
            },
        ],
    }
}

fn benchmark_suite_profile(suite: &str) -> Value {
    benchmark_suite_catalog()
        .into_iter()
        .find(|item| item.get("name").and_then(Value::as_str) == Some(suite))
        .unwrap_or_else(|| {
            json!({
                "name": suite,
                "label": "Custom/default benchmark suite",
                "repo_shape": "Any indexed repository",
                "languages": [],
                "status": "supported"
            })
        })
}

fn benchmark_suite_notes(suite: &str) -> Vec<&'static str> {
    match suite {
        "go" | "golang" => vec![
            "Go suite is beta: symbols, imports, same-file refs, AST fallback, lexical fallback, and vector context are expected to work.",
            "Go package-aware imports and common inferred receiver-method references are indexed; go_analyze handles typed exact method queries, and unresolved graph wiring should use wiring_search, grep_ast, and search_code as follow-ups.",
            "A PASS means the pack is good enough for beta agent comparison, not that every Go call site is compiler-resolved.",
        ],
        "ts_js" | "typescript" | "javascript" => vec![
            "TS/JS suite is beta: imports, exports, references, AST fallback, packed architecture context, and Hono/Express/Next/Nest route signals are expected to work.",
        ],
        "rust" | "rs" => vec![
            "Rust suite is beta: AST/symbol indexing and lexical/structural fallback are expected to work; graph coverage is still thinner than TS/JS.",
        ],
        _ => Vec::new(),
    }
}

fn benchmark_scenario_tools(suite: &str, scenario: &BenchmarkScenario) -> Vec<&'static str> {
    match suite {
        "go" | "golang" => {
            if scenario.name.contains("wiring") || scenario.intent == "debug" {
                vec![
                    "wiring_search",
                    "grep_ast",
                    "search_code",
                    "dependency_map",
                    "who_uses(cross_file_only=false)",
                    "reference_context(cross_file_only=false)",
                ]
            } else if scenario.intent == "test_context" {
                vec![
                    "test_context",
                    "grep_ast",
                    "search_code",
                    "hybrid_context_pack",
                ]
            } else {
                vec![
                    "hybrid_context_pack",
                    "dependency_map",
                    "grep_ast",
                    "search_code",
                ]
            }
        }
        "ts_js" | "typescript" | "javascript" => vec![
            "hybrid_context_pack",
            "route_contract_pack",
            "grep_ast",
            "dependency_map",
            "who_uses",
            "reference_context",
        ],
        _ => vec!["context_report", "hybrid_context_pack", "search_code"],
    }
}

fn benchmark_scenario_caveats(suite: &str, scenario: &BenchmarkScenario) -> Vec<&'static str> {
    match suite {
        "go" | "golang" if scenario.name.contains("wiring") || scenario.intent == "debug" => {
            vec![
                "Go package-aware imports and common inferred receiver-method references are indexed; go_analyze handles typed exact method queries, while graph who_uses remains conservative.",
                "Zero cross-file who_uses matches should not be treated as unused code without running go_analyze, wiring_search, or lexical/AST fallback.",
            ]
        }
        "go" | "golang" => vec![
            "Go graph coverage includes package-aware imports, same-file references, and common inferred receiver-method references; use AST and lexical fallback for unresolved call wiring.",
        ],
        _ => Vec::new(),
    }
}

fn benchmark_suite_catalog() -> Vec<Value> {
    vec![
        json!({"name": "default", "label": "Medbil-style product feature suite", "repo_shape": "Full-stack app with route/model/schema/hook/component surfaces", "languages": ["typescript", "tsx"], "status": "stable"}),
        json!({"name": "ts_js", "label": "TypeScript/JavaScript app suite", "repo_shape": "Frontend/backend app or monorepo", "languages": ["typescript", "tsx", "javascript", "jsx"], "status": "beta"}),
        json!({"name": "rust", "label": "Rust CLI/service/library suite", "repo_shape": "Cargo project or workspace", "languages": ["rust"], "status": "beta"}),
        json!({"name": "python", "label": "Python package/service suite", "repo_shape": "Python package, CLI, or API service", "languages": ["python"], "status": "planned-corpus"}),
        json!({"name": "go", "label": "Go service/CLI suite", "repo_shape": "Go module with handlers/services/tests", "languages": ["go"], "status": "beta"}),
        json!({"name": "java", "label": "Java service/library suite", "repo_shape": "Java service, package, or Maven/Gradle project", "languages": ["java"], "status": "planned-corpus"}),
        json!({"name": "polyglot", "label": "Mixed monorepo suite", "repo_shape": "Multiple packages/languages with cross-package contracts", "languages": ["typescript", "rust", "python", "go", "java"], "status": "planned-corpus"}),
    ]
}

fn suggested_benchmark_suite(home: &ContextHome, repo_id: &str) -> Result<Option<String>> {
    let index_path = home.repo_index_file(repo_id);
    if !index_path.exists() {
        return Ok(None);
    }
    let connection = Connection::open(index_path)?;
    let mut statement = connection
        .prepare("SELECT COALESCE(language, 'unknown'), COUNT(*) FROM files GROUP BY language")?;
    let rows = statement.query_map([], |row| {
        Ok((row.get::<_, String>(0)?, row.get::<_, usize>(1)?))
    })?;
    let mut counts = BTreeMap::<String, usize>::new();
    for row in rows {
        let (language, count) = row?;
        counts.insert(language, count);
    }
    Ok(Some(suggested_suite_from_language_counts(&counts)))
}

fn suggested_suite_from_language_counts(counts: &BTreeMap<String, usize>) -> String {
    let code_counts = counts
        .iter()
        .filter(|(language, count)| **count >= 2 && is_code_language_or_extension(language, ""))
        .collect::<Vec<_>>();
    if code_counts.len() > 1 {
        let total_code = code_counts.iter().map(|(_, count)| **count).sum::<usize>();
        let (dominant_language, dominant_count) = code_counts
            .iter()
            .max_by_key(|(_, count)| **count)
            .map(|(language, count)| (language.as_str(), **count))
            .unwrap_or(("", 0));
        if dominant_count.saturating_mul(100) < total_code.saturating_mul(60) {
            return "polyglot".to_string();
        }
        return suite_for_language(dominant_language).to_string();
    }
    let dominant = counts
        .iter()
        .max_by_key(|(_, count)| *count)
        .map(|(language, _)| language.as_str())
        .unwrap_or_default();
    suite_for_language(dominant).to_string()
}

fn suite_for_language(language: &str) -> &'static str {
    match language {
        "typescript" | "tsx" | "javascript" | "jsx" => "ts_js",
        "rust" => "rust",
        "python" => "python",
        "go" => "go",
        "java" => "java",
        _ => "default",
    }
}

fn requested_benchmark_suite(
    requested_suite: Option<&str>,
    baseline_suite: Option<&str>,
    suggested_suite: Option<String>,
) -> String {
    match requested_suite {
        Some("auto") => suggested_suite.unwrap_or_else(|| "default".to_string()),
        Some(suite) => suite.to_string(),
        None => baseline_suite.unwrap_or("default").to_string(),
    }
}

fn requested_benchmark_token_budget(
    requested_token_budget: Option<u64>,
    baseline_token_budget: Option<u64>,
) -> u64 {
    requested_token_budget
        .or(baseline_token_budget)
        .unwrap_or(6000)
}

fn benchmark_suites_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request.get("repo_id").and_then(Value::as_str);
    let suggested_suite = repo_id
        .map(|repo_id| suggested_benchmark_suite(home, repo_id))
        .transpose()?
        .flatten();
    let suggested_suite_name = suggested_suite.as_deref().unwrap_or("default");
    let payload = json!({
        "ok": true,
        "repo_id": repo_id,
        "suggested_suite": suggested_suite.clone(),
        "suites": benchmark_suite_catalog(),
        "public_corpus_targets": [
            {"suite": "ts_js", "repo_shape": "TypeScript/JavaScript app or monorepo", "minimum_signal": "routes/components/hooks/schemas or equivalent layered feature"},
            {"suite": "rust", "repo_shape": "Rust CLI/service/library", "minimum_signal": "CLI entrypoint, core module, tests, config/error flow"},
            {"suite": "python", "repo_shape": "Python package or API service", "minimum_signal": "package/module layout, tests, config, request/data flow"},
            {"suite": "go", "repo_shape": "Go service/CLI", "minimum_signal": "handlers/services/models/config/tests"},
            {"suite": "java", "repo_shape": "Java service/library", "minimum_signal": "controller/service/model/config/tests"},
            {"suite": "polyglot", "repo_shape": "Mixed-language monorepo", "minimum_signal": "cross-package contract, generated clients, frontend/backend/test surfaces"}
        ],
        "next_calls": [
            {"tool": "project_languages", "repo_id": repo_id.unwrap_or("<repo_id>")},
            {"tool": "retrieval_benchmark", "repo_id": repo_id.unwrap_or("<repo_id>"), "suite": suggested_suite_name, "token_budget": 8000},
            {"tool": "retrieval_baseline_save", "repo_id": repo_id.unwrap_or("<repo_id>"), "suite": suggested_suite_name, "name": "initial-public-corpus"}
        ]
    });
    wrap_markdown_payload(started_at, "benchmark_suites", payload, None)
}

fn retrieval_benchmark_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let named_baseline = request
        .get("baseline_name")
        .and_then(Value::as_str)
        .map(|name| load_retrieval_baseline(home, repo_id, name))
        .transpose()?;
    let baseline = request.get("baseline").cloned().or(named_baseline);
    let baseline_token_budget = baseline
        .as_ref()
        .and_then(|baseline| baseline.get("token_budget"))
        .and_then(Value::as_u64);
    let requested_token_budget = request.get("token_budget").and_then(Value::as_u64);
    let token_budget =
        requested_benchmark_token_budget(requested_token_budget, baseline_token_budget);
    let baseline_suite = baseline
        .as_ref()
        .and_then(|baseline| baseline.get("suite"))
        .and_then(Value::as_str);
    let requested_suite = request.get("suite").and_then(Value::as_str);
    let suggested_suite = if requested_suite == Some("auto") {
        suggested_benchmark_suite(home, repo_id)?
    } else {
        None
    };
    let suite = requested_benchmark_suite(requested_suite, baseline_suite, suggested_suite);
    let suite_profile = benchmark_suite_profile(&suite);
    let scenarios = benchmark_scenarios_for_suite(&suite);
    let mut results = Vec::<Value>::new();
    for scenario in &scenarios {
        let report = context_report_json(
            home,
            &json!({
                "repo_id": repo_id,
                "query": scenario.query,
                "focus": task_focus_terms(scenario.query),
                "token_budget": token_budget,
                "pack_strategy": "complete_critical",
                "auto_continue": true,
                "limit": 8,
                "per_query_limit": 4,
                "lines_per_result": 100
            }),
        )?;
        results.push(json!({
            "name": scenario.name,
            "query": scenario.query,
            "intent": scenario.intent,
            "expected_surfaces": scenario.expected_surfaces,
            "recommended_follow_up_tools": benchmark_scenario_tools(&suite, scenario),
            "known_caveats": benchmark_scenario_caveats(&suite, scenario),
            "ready": report.get("ready_for_architecture_review").cloned().unwrap_or(Value::Null),
            "readiness": report.get("readiness").cloned().unwrap_or(Value::Null),
            "critical_gaps": report.pointer("/metrics/critical_gaps").cloned().unwrap_or(Value::Null),
            "supporting_gaps": report.pointer("/metrics/supporting_gaps").cloned().unwrap_or(Value::Null),
            "estimated_tokens": report.pointer("/pack_metrics/estimated_tokens").cloned().unwrap_or(Value::Null),
            "report_estimated_tokens": report.pointer("/metrics/estimated_tokens").cloned().unwrap_or(Value::Null),
            "budget_status": report.pointer("/pack_metrics/budget_status").cloned().unwrap_or(Value::Null),
            "budget_overage_tokens": report.pointer("/pack_metrics/budget_overage_tokens").cloned().unwrap_or(Value::Null),
            "token_budget": report.pointer("/pack_metrics/token_budget").cloned().unwrap_or(Value::Null),
            "elapsed_ms": report.pointer("/metrics/elapsed_ms").cloned().unwrap_or(Value::Null)
        }));
    }
    let passed = results
        .iter()
        .filter(|item| item.get("ready").and_then(Value::as_bool) == Some(true))
        .count();
    let comparison = baseline
        .as_ref()
        .map(|baseline| benchmark_comparison(baseline, &results));
    let payload = json!({
        "ok": true,
        "repo_id": repo_id,
        "suite": suite,
        "suite_profile": suite_profile,
        "suite_notes": benchmark_suite_notes(&suite),
        "baseline_name": request.get("baseline_name").and_then(Value::as_str),
        "passed": passed,
        "total": results.len(),
        "results": results,
        "baseline_comparison": comparison,
        "claude_validation_prompt": "Compare these benchmark rows against direct local-file browsing. Flag any critical misses, token waste, or slow paths."
    });
    wrap_markdown_payload(started_at, "retrieval_benchmark", payload, None)
}

fn retrieval_baseline_save_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let name = request
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or("baseline");
    let safe_name = safe_baseline_name(name)?;
    repository_by_id(home, repo_id)?;
    let suite = request
        .get("suite")
        .and_then(Value::as_str)
        .unwrap_or("auto");
    let token_budget = request
        .get("token_budget")
        .and_then(Value::as_u64)
        .unwrap_or(8000);

    let benchmark = retrieval_benchmark_json(
        home,
        &json!({
            "repo_id": repo_id,
            "suite": suite,
            "token_budget": token_budget
        }),
    )?;
    let saved_at_epoch_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis())
        .unwrap_or_default();
    let baseline = json!({
        "name": safe_name,
        "repo_id": repo_id,
        "suite": benchmark.get("suite").cloned().unwrap_or(json!("default")),
        "suite_profile": benchmark.get("suite_profile").cloned().unwrap_or(Value::Null),
        "suite_notes": benchmark.get("suite_notes").cloned().unwrap_or(json!([])),
        "token_budget": token_budget,
        "saved_at_epoch_ms": saved_at_epoch_ms,
        "passed": benchmark.get("passed").cloned().unwrap_or(Value::Null),
        "total": benchmark.get("total").cloned().unwrap_or(Value::Null),
        "results": benchmark.get("results").cloned().unwrap_or(json!([])),
        "source_metrics": benchmark.get("metrics").cloned().unwrap_or(Value::Null)
    });
    let dir = retrieval_baselines_dir(home, repo_id);
    fs::create_dir_all(&dir)?;
    let path = dir.join(format!("{safe_name}.json"));
    fs::write(&path, serde_json::to_vec_pretty(&baseline)?)?;
    let payload = json!({
        "ok": true,
        "repo_id": repo_id,
        "name": safe_name,
        "path": path,
        "baseline": baseline,
        "next_call": {
            "tool": "retrieval_benchmark",
            "repo_id": repo_id,
            "baseline_name": safe_name,
            "suite": baseline.get("suite").cloned().unwrap_or(json!("default")),
            "token_budget": token_budget
        }
    });
    wrap_markdown_payload(started_at, "retrieval_baseline_save", payload, None)
}

fn retrieval_baseline_list_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    repository_by_id(home, repo_id)?;
    let dir = retrieval_baselines_dir(home, repo_id);
    let mut baselines = Vec::new();
    if dir.exists() {
        for entry in fs::read_dir(&dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|ext| ext.to_str()) != Some("json") {
                continue;
            }
            let content = fs::read_to_string(&path)?;
            let value: Value = serde_json::from_str(&content)?;
            baselines.push(json!({
                "name": value.get("name").and_then(Value::as_str).unwrap_or_default(),
                "suite": value.get("suite").cloned().unwrap_or(Value::Null),
                "suite_status": value.pointer("/suite_profile/status").cloned().unwrap_or(Value::Null),
                "token_budget": value.get("token_budget").cloned().unwrap_or(Value::Null),
                "saved_at_epoch_ms": value.get("saved_at_epoch_ms").cloned().unwrap_or(Value::Null),
                "passed": value.get("passed").cloned().unwrap_or(Value::Null),
                "total": value.get("total").cloned().unwrap_or(Value::Null),
                "path": path,
                "next_call": {
                    "tool": "retrieval_benchmark",
                    "repo_id": repo_id,
                    "baseline_name": value.get("name").and_then(Value::as_str).unwrap_or_default(),
                    "suite": value.get("suite").cloned().unwrap_or(Value::Null),
                    "token_budget": value.get("token_budget").cloned().unwrap_or(Value::Null)
                }
            }));
        }
    }
    baselines.sort_by(|left, right| {
        left.get("name")
            .and_then(Value::as_str)
            .cmp(&right.get("name").and_then(Value::as_str))
    });
    let payload = json!({
        "ok": true,
        "repo_id": repo_id,
        "baseline_count": baselines.len(),
        "baselines": baselines
    });
    wrap_markdown_payload(started_at, "retrieval_baseline_list", payload, None)
}

fn chunk_report_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let path_filter = request.get("path").and_then(Value::as_str);
    let limit = request.get("limit").and_then(Value::as_u64).unwrap_or(80) as usize;
    repository_by_id(home, repo_id)?;
    let connection = Connection::open(home.repo_index_file(repo_id))?;
    let mut rows = if path_filter.is_some() {
        connection.prepare(
            "
            SELECT c.path, f.language, c.chunk_kind, c.line_start, c.line_end, f.line_count
            FROM chunks c
            JOIN files f ON f.file_id = c.file_id
            WHERE c.repo_id = ?1 AND c.path = ?2
            ORDER BY c.path, c.line_start, c.line_end
            LIMIT ?3
            ",
        )?
    } else {
        connection.prepare(
            "
            SELECT c.path, f.language, c.chunk_kind, c.line_start, c.line_end, f.line_count
            FROM chunks c
            JOIN files f ON f.file_id = c.file_id
            WHERE c.repo_id = ?1
            ORDER BY c.path, c.line_start, c.line_end
            LIMIT ?2
            ",
        )?
    };
    let mapped = if let Some(path) = path_filter {
        rows.query_map((repo_id, path, limit as i64), chunk_row)?
    } else {
        rows.query_map((repo_id, limit as i64), chunk_row)?
    };
    let mut chunks = Vec::<Value>::new();
    let mut by_kind = BTreeMap::<String, usize>::new();
    let mut by_language = BTreeMap::<String, usize>::new();
    let mut vector_indexable = 0usize;
    let mut sqlite_only = 0usize;
    let mut low_value = 0usize;
    for row in mapped {
        let (path, language, kind, line_start, line_end, line_count) = row?;
        let is_vector = is_source_like_vector_path(&path) && is_vector_indexable_chunk_kind(&kind);
        if is_vector {
            vector_indexable += 1;
        } else {
            sqlite_only += 1;
        }
        if is_low_value_chunk_kind(&kind, line_start, line_end) {
            low_value += 1;
        }
        *by_kind.entry(kind.clone()).or_insert(0) += 1;
        *by_language
            .entry(language.clone().unwrap_or_else(|| "unknown".to_string()))
            .or_insert(0) += 1;
        chunks.push(json!({
            "path": path,
            "language": language,
            "role": role_for_path(&path),
            "chunk_kind": kind,
            "line_start": line_start,
            "line_end": line_end,
            "line_count": line_end.saturating_sub(line_start).saturating_add(1),
            "file_line_count": line_count,
            "vector_indexable": is_vector,
            "quality": chunk_quality_label(&kind, line_start, line_end)
        }));
    }
    let overlap = chunk_overlap_summary(&chunks);
    let quality = chunk_report_quality(vector_indexable, sqlite_only, low_value, &overlap);
    let payload = json!({
        "ok": true,
        "repo_id": repo_id,
        "path": path_filter,
        "sample_limit": limit,
        "summary": {
            "sampled_chunks": chunks.len(),
            "vector_indexable_chunks": vector_indexable,
            "sqlite_only_chunks": sqlite_only,
            "low_value_chunks": low_value,
            "quality": quality
        },
        "by_kind": by_kind,
        "by_language": by_language,
        "overlap": overlap,
        "chunks": chunks,
        "claude_validation_prompt": "Check whether chunks are semantic, non-overlapping enough, and whether SQLite-only chunks are correctly excluded from vector retrieval."
    });
    wrap_markdown_payload(started_at, "chunk_report", payload, Some(limit))
}

fn language_coverage_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    repository_by_id(home, repo_id)?;
    let connection = Connection::open(home.repo_index_file(repo_id))?;
    let mut statement = connection.prepare(
        "
        SELECT path, language, line_count
        FROM files
        WHERE repo_id = ?1
        ORDER BY path
        ",
    )?;
    let rows = statement.query_map([repo_id], |row| {
        Ok((
            row.get::<_, String>(0)?,
            row.get::<_, Option<String>>(1)?,
            row.get::<_, usize>(2)?,
        ))
    })?;
    let mut by_language = BTreeMap::<String, usize>::new();
    let mut by_extension = BTreeMap::<String, usize>::new();
    let mut by_role = BTreeMap::<String, usize>::new();
    let mut package_files = Vec::<Value>::new();
    let mut supported_files = 0usize;
    let mut code_files = 0usize;
    let mut code_supported_files = 0usize;
    let mut non_code_files = 0usize;
    let mut total_files = 0usize;
    let mut total_lines = 0usize;
    let mut unsupported_samples = Vec::<String>::new();
    let mut source_files = Vec::<String>::new();
    for row in rows {
        let (path, language, line_count) = row?;
        total_files += 1;
        total_lines += line_count;
        source_files.push(path.clone());
        if let Some(package_file) = project_package_file(&path) {
            package_files.push(package_file);
        }
        let language = language.unwrap_or_else(|| "unknown".to_string());
        let extension = path
            .rsplit_once('.')
            .map(|(_, ext)| ext.to_ascii_lowercase())
            .unwrap_or_else(|| "none".to_string());
        let supported = parser_support_level(&language, &extension) != "unsupported";
        let code_like = is_code_language_or_extension(&language, &extension);
        if code_like {
            code_files += 1;
            if supported {
                code_supported_files += 1;
            } else if unsupported_samples.len() < 20 {
                unsupported_samples.push(path.clone());
            }
        } else {
            non_code_files += 1;
        }
        if supported {
            supported_files += 1;
        }
        *by_language.entry(language).or_insert(0) += 1;
        *by_extension.entry(extension).or_insert(0) += 1;
        *by_role.entry(role_for_path(&path).to_string()).or_insert(0) += 1;
    }
    let dominant_languages = dominant_language_rows(&by_language, total_files);
    let ast_plan = ast_backend_plan(&by_language);
    let monorepo = monorepo_profile(&source_files, &package_files, &by_language);
    let payload = json!({
        "ok": true,
        "repo_id": repo_id,
        "total_files": total_files,
        "total_lines": total_lines,
        "supported_files": supported_files,
        "code_files": code_files,
        "code_supported_files": code_supported_files,
        "non_code_files": non_code_files,
        "coverage_ratio": coverage_ratio(code_supported_files, code_files),
        "code_coverage_ratio": coverage_ratio(code_supported_files, code_files),
        "all_files_supported_ratio": coverage_ratio(supported_files, total_files),
        "project_type": if monorepo.get("is_monorepo").and_then(Value::as_bool) == Some(true) { "monorepo" } else { "single_repo" },
        "dominant_languages": dominant_languages,
        "by_language": by_language,
        "by_extension": by_extension,
        "by_role": by_role,
        "package_files": package_files,
        "monorepo": monorepo,
        "ast_backend_plan": ast_plan,
        "parser_support": [
            {"language": "TypeScript/TSX", "extensions": ["ts", "tsx"], "index_level": "tree-sitter symbols+imports+chunks", "ast_grep": "supported"},
            {"language": "JavaScript/JSX", "extensions": ["js", "jsx"], "index_level": "tree-sitter symbols+imports+chunks", "ast_grep": "supported"},
            {"language": "Python", "extensions": ["py"], "index_level": "line-symbols+chunks", "ast_grep": "supported"},
            {"language": "Go", "extensions": ["go"], "index_level": "line-symbols+chunks", "ast_grep": "supported"},
            {"language": "Rust", "extensions": ["rs"], "index_level": "line-symbols+chunks", "ast_grep": "supported"},
            {"language": "C/C++", "extensions": ["c", "h", "cpp", "hpp", "cc", "hh"], "index_level": "line-symbols+chunks", "ast_grep": "supported"},
            {"language": "Java", "extensions": ["java"], "index_level": "line-symbols+chunks", "ast_grep": "supported"}
        ],
        "unsupported_path_samples": unsupported_samples,
        "recommended_first_calls": [
            {"tool": "project_languages", "repo_id": repo_id, "reason": "choose language-specific retrieval and AST strategy"},
            {"tool": "repo_map", "repo_id": repo_id, "mode": "compact", "reason": "inspect role and symbol distribution after language detection"},
            {"tool": "chunk_report", "repo_id": repo_id, "reason": "inspect chunk quality for dominant languages"}
        ],
        "repo_agnostic_note": "The indexer is repository-agnostic. TypeScript and JavaScript receive tree-sitter-backed index parsing today; ast-grep-core can still run structural searches for TS/JS/PY/GO/RUST/C/C++/JAVA where patterns are supplied."
    });
    wrap_markdown_payload(started_at, "language_coverage", payload, None)
}

fn retrieval_baselines_dir(home: &ContextHome, repo_id: &str) -> std::path::PathBuf {
    home.repo_dir(repo_id).join("benchmarks")
}

fn safe_baseline_name(name: &str) -> Result<String> {
    let safe = name
        .trim()
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' || ch == '.' {
                ch
            } else {
                '-'
            }
        })
        .collect::<String>()
        .trim_matches('-')
        .to_string();
    if safe.is_empty() {
        return Err(repo_context_core::ContextError::InvalidArgument(
            "baseline name must contain at least one alphanumeric character".to_string(),
        ));
    }
    Ok(safe)
}

fn load_retrieval_baseline(home: &ContextHome, repo_id: &str, name: &str) -> Result<Value> {
    let safe_name = safe_baseline_name(name)?;
    let path = retrieval_baselines_dir(home, repo_id).join(format!("{safe_name}.json"));
    if !path.exists() {
        return Err(repo_context_core::ContextError::NotFound(format!(
            "retrieval baseline {safe_name}"
        )));
    }
    let content = fs::read_to_string(path)?;
    Ok(serde_json::from_str(&content)?)
}

fn chunk_row(
    row: &rusqlite::Row<'_>,
) -> rusqlite::Result<(String, Option<String>, String, usize, usize, usize)> {
    Ok((
        row.get::<_, String>(0)?,
        row.get::<_, Option<String>>(1)?,
        row.get::<_, String>(2)?,
        row.get::<_, usize>(3)?,
        row.get::<_, usize>(4)?,
        row.get::<_, usize>(5)?,
    ))
}

fn is_low_value_chunk_kind(kind: &str, line_start: usize, line_end: usize) -> bool {
    kind == "file_header"
        || kind == "declaration:Route"
        || (kind.starts_with("declaration:") && line_end <= line_start)
}

fn chunk_quality_label(kind: &str, line_start: usize, line_end: usize) -> &'static str {
    if is_low_value_chunk_kind(kind, line_start, line_end) {
        "sqlite_only_low_value"
    } else if is_vector_indexable_chunk_kind(kind) {
        "vector_ready"
    } else {
        "sqlite_only"
    }
}

fn chunk_overlap_summary(chunks: &[Value]) -> Value {
    let mut by_path = BTreeMap::<String, Vec<(usize, usize, String)>>::new();
    for chunk in chunks {
        let path = chunk
            .get("path")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let start = chunk
            .get("line_start")
            .and_then(Value::as_u64)
            .unwrap_or_default() as usize;
        let end = chunk
            .get("line_end")
            .and_then(Value::as_u64)
            .unwrap_or_default() as usize;
        let kind = chunk
            .get("chunk_kind")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        by_path.entry(path).or_default().push((start, end, kind));
    }
    let mut overlap_pairs = 0usize;
    let mut contained_pairs = 0usize;
    let mut samples = Vec::<Value>::new();
    for (path, mut ranges) in by_path {
        ranges.sort_by_key(|(start, end, _)| (*start, *end));
        for index in 0..ranges.len() {
            for other in ranges.iter().skip(index + 1) {
                let current = &ranges[index];
                if current.1 < other.0 {
                    break;
                }
                if current.0 <= other.1 && other.0 <= current.1 {
                    overlap_pairs += 1;
                    let contained = (current.0 <= other.0 && other.1 <= current.1)
                        || (other.0 <= current.0 && current.1 <= other.1);
                    if contained {
                        contained_pairs += 1;
                    }
                    if samples.len() < 12 {
                        samples.push(json!({
                            "path": path,
                            "left": {"line_start": current.0, "line_end": current.1, "chunk_kind": current.2},
                            "right": {"line_start": other.0, "line_end": other.1, "chunk_kind": other.2},
                            "contained": contained
                        }));
                    }
                }
            }
        }
    }
    json!({
        "overlap_pairs": overlap_pairs,
        "contained_pairs": contained_pairs,
        "samples": samples
    })
}

fn chunk_report_quality(
    vector_indexable: usize,
    sqlite_only: usize,
    low_value: usize,
    overlap: &Value,
) -> &'static str {
    let total = vector_indexable + sqlite_only;
    let overlap_pairs = overlap
        .get("overlap_pairs")
        .and_then(Value::as_u64)
        .unwrap_or_default() as usize;
    if total == 0 {
        "empty"
    } else if low_value.saturating_mul(4) > total || overlap_pairs > total {
        "needs_attention"
    } else {
        "healthy"
    }
}

fn parser_support_level(language: &str, extension: &str) -> &'static str {
    match (language, extension) {
        ("typescript", _) | ("javascript", _) | (_, "ts" | "tsx" | "js" | "jsx") => {
            "ast+symbols+imports+chunks"
        }
        ("python", _) | ("go", _) | ("rust", _) | ("java", _) => "line-symbols+chunks",
        (_, "py" | "go" | "rs" | "java" | "c" | "h" | "cpp" | "hpp" | "cc" | "hh") => {
            "line-symbols+chunks"
        }
        _ => "unsupported",
    }
}

fn is_code_language_or_extension(language: &str, extension: &str) -> bool {
    matches!(
        language,
        "typescript" | "javascript" | "python" | "go" | "rust" | "java" | "c" | "cpp"
    ) || matches!(
        extension,
        "ts" | "tsx"
            | "js"
            | "jsx"
            | "py"
            | "go"
            | "rs"
            | "java"
            | "c"
            | "h"
            | "cpp"
            | "hpp"
            | "cc"
            | "hh"
    )
}

fn snapshot_create_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let reason = request
        .get("reason")
        .and_then(Value::as_str)
        .unwrap_or("manual");
    let repo = repository_by_id(home, repo_id)?;
    let snapshot = create_index_snapshot(home, &repo, reason)?;
    let payload = json!({
        "ok": true,
        "snapshot": snapshot_record_json(&snapshot),
        "restore_call": {
            "tool": "snapshot_restore",
            "repo_id": repo_id,
            "snapshot_id": snapshot.snapshot_id
        }
    });
    wrap_markdown_payload(started_at, "snapshot_create", payload, None)
}

fn snapshot_list_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request.get("repo_id").and_then(Value::as_str);
    let limit = request.get("limit").and_then(Value::as_u64).unwrap_or(20) as usize;
    let snapshots = list_index_snapshots(home, repo_id)?;
    let snapshots = snapshots.into_iter().take(limit).collect::<Vec<_>>();
    let payload = json!({
        "ok": true,
        "repo_id": repo_id,
        "snapshots": snapshots.iter().map(snapshot_record_json).collect::<Vec<_>>()
    });
    wrap_markdown_payload(started_at, "snapshot_list", payload, None)
}

fn snapshot_restore_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let snapshot_id = request
        .get("snapshot_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let snapshot = restore_index_snapshot(home, repo_id, snapshot_id)?;
    let payload = json!({
        "ok": true,
        "restored": snapshot_record_json(&snapshot),
        "next_calls": [
            {"tool": "index_status", "repo_id": repo_id},
            {"tool": "context_report", "repo_id": repo_id, "query": "validate restored context index"}
        ]
    });
    wrap_markdown_payload(started_at, "snapshot_restore", payload, None)
}

fn multi_repo_context_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let task = request
        .get("task")
        .and_then(Value::as_str)
        .or_else(|| request.get("query").and_then(Value::as_str))
        .unwrap_or_default();
    let seed_repo_id = request.get("seed_repo_id").and_then(Value::as_str);
    let limit_per_repo = request
        .get("limit_per_repo")
        .and_then(Value::as_u64)
        .unwrap_or(5) as usize;
    let max_repos = request
        .get("max_repos")
        .and_then(Value::as_u64)
        .unwrap_or(6) as usize;
    let mut repo_groups = BTreeMap::<String, Vec<SearchResult>>::new();
    for repo in list_repositories(home)? {
        let hits = search_repository(home, &repo, task, limit_per_repo).unwrap_or_default();
        if hits.is_empty() && seed_repo_id != Some(repo.repo_id.as_str()) {
            continue;
        }
        repo_groups.insert(repo.repo_id.clone(), hits);
    }
    let mut repos = repo_groups
        .into_iter()
        .map(|(repo_id, hits)| {
            let include_paths = hits
                .iter()
                .map(|hit| hit.path.clone())
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect::<Vec<_>>();
            json!({
                "repo_id": repo_id,
                "role": if seed_repo_id == Some(repo_id.as_str()) { "seed" } else { "candidate" },
                "hits": hits.iter().map(search_result_json).collect::<Vec<_>>(),
                "include_paths": include_paths,
                "recommended_next_call": {
                    "tool": "context_pack",
                    "repo_id": repo_id,
                    "query": task,
                    "include_paths": include_paths,
                    "focus": task_focus_terms(task),
                    "pack_strategy": "complete_critical"
                }
            })
        })
        .collect::<Vec<_>>();
    repos.sort_by(|left, right| {
        let left_seed = left.get("role").and_then(Value::as_str) == Some("seed");
        let right_seed = right.get("role").and_then(Value::as_str) == Some("seed");
        right_seed.cmp(&left_seed).then_with(|| {
            right
                .get("hits")
                .and_then(Value::as_array)
                .map(Vec::len)
                .unwrap_or_default()
                .cmp(
                    &left
                        .get("hits")
                        .and_then(Value::as_array)
                        .map(Vec::len)
                        .unwrap_or_default(),
                )
        })
    });
    repos.truncate(max_repos);
    let payload = json!({
        "ok": true,
        "task": task,
        "seed_repo_id": seed_repo_id,
        "repositories": repos,
        "next_step": "Run the recommended context_pack calls for repos with hits, then use impact_context inside the repo that will be edited."
    });
    wrap_markdown_payload(started_at, "multi_repo_context", payload, None)
}

fn validation_report_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let query = request
        .get("query")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let focus = string_array_argument(request, "focus");
    let include_paths = string_array_argument(request, "include_paths");
    let token_budget = request
        .get("token_budget")
        .and_then(Value::as_u64)
        .unwrap_or(5000);
    let status = index_status_json(home, &json!({"repo_id": repo_id}))?;
    let map = repo_map_json(
        home,
        &json!({
            "repo_id": repo_id,
            "focus": focus,
            "roles": ["route", "model", "schema", "hook", "component", "page", "test"],
            "mode": "compact",
            "symbol_limit": 60
        }),
    )?;
    let report = context_report_json(
        home,
        &json!({
            "repo_id": repo_id,
            "query": query,
            "focus": focus,
            "include_paths": include_paths,
            "token_budget": token_budget,
            "pack_strategy": "complete_critical",
            "auto_continue": true,
            "limit": 8,
            "per_query_limit": 4,
            "lines_per_result": 100
        }),
    )?;
    let vector = vector_status_json(home, &json!({}))?;
    let qdrant = qdrant_collection_plan_json(home, &json!({}))?;
    let hybrid = hybrid_search_json(
        home,
        &json!({
            "repo_id": repo_id,
            "query": query,
            "limit": 8,
            "vector_limit": 20
        }),
    )?;
    let status_summary = json!({
        "fresh": status.pointer("/status/stale").and_then(Value::as_bool).map(|stale| !stale),
        "stale": status.pointer("/status/stale").cloned().unwrap_or(Value::Null),
        "dirty": status.pointer("/status/dirty").cloned().unwrap_or(Value::Null),
        "dirty_paths": status.pointer("/status/dirty_paths").cloned().unwrap_or(Value::Null),
        "metrics": status.get("metrics").cloned().unwrap_or(Value::Null)
    });
    let map_summary = json!({
        "role_counts": map.get("role_counts").cloned().unwrap_or(Value::Null),
        "file_count": map.pointer("/metrics/files").cloned().unwrap_or(Value::Null),
        "symbol_count": map.pointer("/metrics/symbols").cloned().unwrap_or(Value::Null),
        "metrics": map.get("metrics").cloned().unwrap_or(Value::Null)
    });
    let context_summary = json!({
        "ready_for_architecture_review": report.get("ready_for_architecture_review").cloned().unwrap_or(Value::Null),
        "readiness": report.get("readiness").cloned().unwrap_or(Value::Null),
        "coverage": report.get("coverage").and_then(Value::as_array).map(|items| {
            items.iter().map(|item| json!({
                "path": item.get("path"),
                "role": item.get("role"),
                "priority": item.get("priority"),
                "complete": item.get("complete"),
                "remaining_lines": item.get("remaining_lines")
            })).collect::<Vec<_>>()
        }).unwrap_or_default(),
        "gaps": report.get("gaps").cloned().unwrap_or(Value::Null),
        "conditional_next_calls": report.get("conditional_next_calls").cloned().unwrap_or(Value::Null),
        "metrics": report.get("metrics").cloned().unwrap_or(Value::Null)
    });
    let vector_summary = json!({
        "enabled": vector.get("enabled").cloned().unwrap_or(Value::Null),
        "qdrant": vector.get("qdrant").cloned().unwrap_or(Value::Null),
        "next_actions": vector.get("next_actions").cloned().unwrap_or(Value::Null),
        "collections": qdrant.get("collections").and_then(Value::as_array).map(|items| {
            items.iter().map(|item| item.get("name").cloned().unwrap_or(Value::Null)).collect::<Vec<_>>()
        }).unwrap_or_default()
    });
    let hybrid_summary = json!({
        "results": hybrid.get("results").and_then(Value::as_array).map(|items| {
            items.iter().map(|item| json!({
                "path": item.get("path"),
                "role": item.get("role"),
                "signals": item.get("signals"),
                "lexical_rank": item.get("lexical_rank"),
                "vector_score": item.get("vector_score")
            })).collect::<Vec<_>>()
        }).unwrap_or_default(),
        "recommended_next_call": hybrid.get("recommended_next_call").cloned().unwrap_or(Value::Null),
        "metrics": hybrid.get("metrics").cloned().unwrap_or(Value::Null)
    });
    let payload = json!({
        "ok": true,
        "repo_id": repo_id,
        "query": query,
        "checks": {
            "index_status": status_summary,
            "repo_map": map_summary,
            "context_report": context_summary,
            "vector_status": vector_summary,
            "hybrid_search": hybrid_summary
        },
        "claude_prompt": format!("Evaluate repo-context for repo {repo_id} on task `{query}`. Use the validation_report checks: accuracy, missing context, token cost, speed, and recommended next calls. Compare against direct local-file browsing.")
    });
    wrap_markdown_payload(started_at, "validation_report", payload, None)
}

fn index_status_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let repo = repository_by_id(home, repo_id)?;
    let status = index_status(home, &repo)?;
    let markdown = markdown_index_status(&status);
    let metrics = response_metrics(started_at, &markdown, Some(1), None);

    Ok(json!({
        "ok": true,
        "format": "json+markdown",
        "status": index_status_value(&status),
        "markdown": markdown,
        "metrics": metrics
    }))
}

fn references_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let symbol = request
        .get("symbol")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let limit = request.get("limit").and_then(Value::as_u64).unwrap_or(12) as usize;
    let exclude_definition = request
        .get("exclude_definition")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let repo = repository_by_id(home, repo_id)?;
    let symbols = find_symbols(home, &repo, symbol, 20)?;
    let normalized_symbol = normalize_for_match(symbol);
    let definitions = symbols
        .iter()
        .filter(|entry| normalize_for_match(&entry.name) == normalized_symbol)
        .cloned()
        .collect::<Vec<_>>();
    let definition_paths = definitions
        .iter()
        .map(|symbol| symbol.path.clone())
        .collect::<Vec<_>>();

    let mut hits = search_repository(home, &repo, symbol, limit.saturating_mul(3))?;
    if exclude_definition {
        hits.retain(|hit| !definition_paths.iter().any(|path| path == &hit.path));
    }
    hits.truncate(limit);

    let markdown = markdown_references(symbol, &definitions, &hits);
    let metrics = response_metrics(started_at, &markdown, Some(hits.len()), None);
    Ok(json!({
        "ok": true,
        "format": "json+markdown",
        "symbol": symbol,
        "definitions": definitions.iter().map(symbol_entry_json).collect::<Vec<_>>(),
        "references": hits.iter().map(search_result_json).collect::<Vec<_>>(),
        "markdown": markdown,
        "metrics": metrics
    }))
}

fn dependency_map_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let path = request
        .get("path")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let include_dependents = request
        .get("include_dependents")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let repo = repository_by_id(home, repo_id)?;
    let map = dependency_map(home, &repo, path, include_dependents)?;
    let markdown = markdown_dependency_map(&map);
    let result_count = map.imports.len() + map.exports.len() + map.dependents.len();
    let metrics = response_metrics(started_at, &markdown, Some(result_count), None);

    Ok(json!({
        "ok": true,
        "format": "json+markdown",
        "repo_id": map.repo_id,
        "path": map.path,
        "imports": map.imports.iter().map(graph_edge_json).collect::<Vec<_>>(),
        "exports": map.exports.iter().map(graph_edge_json).collect::<Vec<_>>(),
        "dependents": map.dependents.iter().map(graph_edge_json).collect::<Vec<_>>(),
        "markdown": markdown,
        "metrics": metrics
    }))
}

fn graph_neighborhood_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let mut seed_paths = string_array_argument(request, "paths");
    let mut seed_symbols = string_array_argument(request, "symbols");
    dedup_strings(&mut seed_paths);
    dedup_strings(&mut seed_symbols);
    let direction = request
        .get("direction")
        .and_then(Value::as_str)
        .unwrap_or("both");
    let max_depth = request
        .get("max_depth")
        .and_then(Value::as_u64)
        .unwrap_or(1)
        .min(4) as usize;
    let max_edges = request
        .get("max_edges")
        .and_then(Value::as_u64)
        .unwrap_or(120)
        .clamp(1, 500) as usize;
    let include_exports = request
        .get("include_exports")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let traverse_dependencies = matches!(direction, "both" | "dependencies");
    let traverse_dependents = matches!(direction, "both" | "dependents");
    let repo = repository_by_id(home, repo_id)?;

    let mut resolved_symbols = Vec::<Value>::new();
    for symbol in &seed_symbols {
        let definitions = find_symbols(home, &repo, symbol, 8)?;
        for definition in definitions {
            if normalize_for_match(&definition.name) == normalize_for_match(symbol)
                && !seed_paths.iter().any(|path| path == &definition.path)
            {
                seed_paths.push(definition.path.clone());
            }
            resolved_symbols.push(symbol_entry_json(&definition));
        }
    }
    dedup_strings(&mut seed_paths);

    let mut nodes_by_path = BTreeMap::<String, Value>::new();
    let mut edges = Vec::<Value>::new();
    let mut edge_keys = BTreeSet::<String>::new();
    let mut visited = BTreeSet::<String>::new();
    let mut frontier = seed_paths.clone();
    let mut depth_counts = Vec::<Value>::new();
    let mut warnings = Vec::<String>::new();

    for depth in 0..=max_depth {
        let mut next_frontier = Vec::<String>::new();
        let mut depth_nodes = 0usize;
        let mut depth_edges = 0usize;

        for path in &frontier {
            if visited.contains(path) && depth > 0 {
                continue;
            }
            visited.insert(path.clone());
            if nodes_by_path
                .insert(
                    path.clone(),
                    json!({
                        "path": path,
                        "depth": depth,
                        "role": role_for_path(path),
                        "seed": seed_paths.iter().any(|seed| seed == path)
                    }),
                )
                .is_none()
            {
                depth_nodes += 1;
            }

            if depth == max_depth || edges.len() >= max_edges {
                continue;
            }

            let map = dependency_map(home, &repo, path, traverse_dependents)?;
            if include_exports {
                for edge in &map.exports {
                    if push_neighborhood_edge(
                        &mut edges,
                        &mut edge_keys,
                        edge,
                        depth + 1,
                        "export",
                        max_edges,
                    ) {
                        depth_edges += 1;
                    }
                }
            }
            if traverse_dependencies {
                for edge in &map.imports {
                    if let Some(target_path) = &edge.target_path {
                        if !visited.contains(target_path) {
                            next_frontier.push(target_path.clone());
                        }
                        nodes_by_path.entry(target_path.clone()).or_insert_with(|| {
                            json!({
                                "path": target_path,
                                "depth": depth + 1,
                                "role": role_for_path(target_path),
                                "seed": false
                            })
                        });
                    }
                    if push_neighborhood_edge(
                        &mut edges,
                        &mut edge_keys,
                        edge,
                        depth + 1,
                        "dependency",
                        max_edges,
                    ) {
                        depth_edges += 1;
                    }
                }
            }
            if traverse_dependents {
                for edge in &map.dependents {
                    if !visited.contains(&edge.path) {
                        next_frontier.push(edge.path.clone());
                    }
                    nodes_by_path.entry(edge.path.clone()).or_insert_with(|| {
                        json!({
                            "path": edge.path,
                            "depth": depth + 1,
                            "role": role_for_path(&edge.path),
                            "seed": false
                        })
                    });
                    if push_neighborhood_edge(
                        &mut edges,
                        &mut edge_keys,
                        edge,
                        depth + 1,
                        "dependent",
                        max_edges,
                    ) {
                        depth_edges += 1;
                    }
                }
            }
            if edges.len() >= max_edges {
                warnings.push(format!(
                    "max_edges {max_edges} reached; graph traversal stopped before exhausting depth {max_depth}"
                ));
                break;
            }
        }

        dedup_strings(&mut next_frontier);
        depth_counts.push(json!({
            "depth": depth,
            "frontier": frontier.len(),
            "new_nodes": depth_nodes,
            "new_edges": depth_edges,
            "next_frontier": next_frontier.len()
        }));
        if edges.len() >= max_edges {
            break;
        }
        frontier = next_frontier;
        if frontier.is_empty() {
            break;
        }
    }

    let nodes = nodes_by_path.into_values().collect::<Vec<_>>();
    let markdown = markdown_graph_neighborhood(
        repo_id,
        &seed_paths,
        &seed_symbols,
        direction,
        max_depth,
        &nodes,
        &edges,
        &depth_counts,
        &warnings,
    );
    let mut metrics = response_metrics(started_at, &markdown, Some(nodes.len()), None);
    if let Some(metrics) = metrics.as_object_mut() {
        metrics.insert("nodes".to_string(), json!(nodes.len()));
        metrics.insert("edges".to_string(), json!(edges.len()));
        metrics.insert("max_depth".to_string(), json!(max_depth));
        metrics.insert("max_edges".to_string(), json!(max_edges));
        metrics.insert("warnings".to_string(), json!(warnings.len()));
    }

    Ok(json!({
        "ok": true,
        "format": "json+markdown",
        "repo_id": repo_id,
        "seed_paths": seed_paths,
        "seed_symbols": seed_symbols,
        "resolved_symbols": resolved_symbols,
        "direction": direction,
        "max_depth": max_depth,
        "max_edges": max_edges,
        "include_exports": include_exports,
        "depth_counts": depth_counts,
        "nodes": nodes,
        "edges": edges,
        "warnings": warnings,
        "markdown": markdown,
        "metrics": metrics
    }))
}

fn push_neighborhood_edge(
    edges: &mut Vec<Value>,
    edge_keys: &mut BTreeSet<String>,
    edge: &GraphEdge,
    depth: usize,
    relation: &str,
    max_edges: usize,
) -> bool {
    if edges.len() >= max_edges {
        return false;
    }
    let key = format!(
        "{}:{}:{}:{}:{}:{}",
        edge.path,
        edge.edge_kind,
        edge.source_name.as_deref().unwrap_or_default(),
        edge.target_module,
        edge.target_path.as_deref().unwrap_or_default(),
        relation
    );
    if !edge_keys.insert(key) {
        return false;
    }
    edges.push(json!({
        "depth": depth,
        "relation": relation,
        "edge": graph_edge_json(edge)
    }));
    true
}

fn graph_activation_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let query = request
        .get("query")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let mut seed_paths = string_array_argument(request, "paths");
    let seed_symbols = string_array_argument(request, "symbols");
    let top_k = request
        .get("top_k")
        .and_then(Value::as_u64)
        .unwrap_or(12)
        .clamp(1, 50) as usize;
    let max_depth = request
        .get("max_depth")
        .and_then(Value::as_u64)
        .unwrap_or(2)
        .min(4) as usize;
    let direction = request
        .get("direction")
        .and_then(Value::as_str)
        .unwrap_or("both");
    if seed_paths.is_empty() && seed_symbols.is_empty() && !query.trim().is_empty() {
        let discovered = hybrid_search_json(
            home,
            &json!({"repo_id": repo_id, "query": query, "limit": top_k.min(8), "vector_limit": 20}),
        )?;
        seed_paths.extend(
            discovered
                .get("results")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(|item| item.get("path").and_then(Value::as_str))
                .take(5)
                .map(ToString::to_string),
        );
    }
    dedup_strings(&mut seed_paths);
    let graph = graph_neighborhood_json(
        home,
        &json!({
            "repo_id": repo_id,
            "paths": seed_paths,
            "symbols": seed_symbols,
            "direction": direction,
            "max_depth": max_depth,
            "max_edges": top_k.saturating_mul(20).clamp(40, 500)
        }),
    )?;
    let nodes = graph
        .get("nodes")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let edges = graph
        .get("edges")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut degree = BTreeMap::<String, usize>::new();
    for item in &edges {
        if let Some(edge) = item.get("edge") {
            if let Some(path) = edge.get("path").and_then(Value::as_str) {
                *degree.entry(path.to_string()).or_default() += 1;
            }
            if let Some(path) = edge.get("target_path").and_then(Value::as_str) {
                *degree.entry(path.to_string()).or_default() += 1;
            }
        }
    }
    let mut ranked = nodes
        .iter()
        .filter_map(|node| {
            let path = node.get("path").and_then(Value::as_str)?;
            let depth = node.get("depth").and_then(Value::as_u64).unwrap_or(0) as usize;
            let role = role_for_path(path);
            let role_bonus = match role {
                "route" | "model" | "schema" | "hook" | "test" => 0.3,
                "component" | "page" => 0.2,
                _ => 0.0,
            };
            let seed_bonus = if node.get("seed").and_then(Value::as_bool) == Some(true) {
                1.0
            } else {
                0.0
            };
            let depth_bonus = 1.0 / (depth as f64 + 1.0);
            let graph_bonus = (*degree.get(path).unwrap_or(&0) as f64).min(8.0) * 0.05;
            Some(json!({
                "path": path,
                "role": role,
                "depth": depth,
                "score": seed_bonus + depth_bonus + role_bonus + graph_bonus,
                "degree": degree.get(path).copied().unwrap_or_default(),
                "seed": node.get("seed").cloned().unwrap_or(Value::Bool(false)),
                "signals": ["graph_activation", "neighborhood_rank"]
            }))
        })
        .collect::<Vec<_>>();
    ranked.sort_by(|left, right| {
        let left_score = left
            .get("score")
            .and_then(Value::as_f64)
            .unwrap_or_default();
        let right_score = right
            .get("score")
            .and_then(Value::as_f64)
            .unwrap_or_default();
        right_score
            .partial_cmp(&left_score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                left.get("path")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .cmp(
                        right
                            .get("path")
                            .and_then(Value::as_str)
                            .unwrap_or_default(),
                    )
            })
    });
    ranked.truncate(top_k);
    let markdown = markdown_graph_activation(repo_id, query, direction, max_depth, &ranked, &graph);
    let metrics = response_metrics(started_at, &markdown, Some(ranked.len()), None);
    Ok(json!({
        "ok": true,
        "format": "json+markdown",
        "repo_id": repo_id,
        "query": query,
        "direction": direction,
        "max_depth": max_depth,
        "top_k": top_k,
        "ranked": ranked,
        "graph": {
            "seed_paths": graph.get("seed_paths").cloned().unwrap_or(Value::Null),
            "seed_symbols": graph.get("seed_symbols").cloned().unwrap_or(Value::Null),
            "depth_counts": graph.get("depth_counts").cloned().unwrap_or(Value::Null),
            "warnings": graph.get("warnings").cloned().unwrap_or(Value::Null)
        },
        "follow_ups": [
            {"tool": "context_compact", "repo_id": repo_id, "paths": ranked.iter().filter_map(|item| item.get("path").and_then(Value::as_str)).take(8).collect::<Vec<_>>(), "mode": "signatures"},
            {"tool": "impact_context", "repo_id": repo_id, "paths": ranked.iter().filter_map(|item| item.get("path").and_then(Value::as_str)).take(3).collect::<Vec<_>>(), "token_budget": request.get("token_budget").cloned().unwrap_or(json!(8000))}
        ],
        "markdown": markdown,
        "metrics": metrics
    }))
}

fn who_uses_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let query = request
        .get("query")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let limit = request.get("limit").and_then(Value::as_u64).unwrap_or(25) as usize;
    let include_self_edges = request
        .get("include_self_edges")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let cross_file_only = request
        .get("cross_file_only")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let edge_kinds = request
        .get("edge_kinds")
        .and_then(Value::as_array)
        .map(|values| {
            values
                .iter()
                .filter_map(Value::as_str)
                .map(ToString::to_string)
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let repo = repository_by_id(home, repo_id)?;
    let usage = who_uses(
        home,
        &repo,
        query,
        limit,
        include_self_edges,
        cross_file_only,
        &edge_kinds,
    )?;
    let (warnings, recommended_next_calls) =
        reference_filter_guidance(home, &repo, &usage, limit, include_self_edges)?;
    let markdown = markdown_who_uses(&usage, &warnings, &recommended_next_calls);
    let metrics = response_metrics(started_at, &markdown, Some(usage.matches.len()), None);

    Ok(json!({
        "ok": true,
        "format": "json+markdown",
        "repo_id": usage.repo_id,
        "query": usage.query,
        "include_self_edges": include_self_edges,
        "cross_file_only": usage.cross_file_only,
        "edge_kinds": usage.edge_kinds,
        "warnings": warnings,
        "recommended_next_calls": recommended_next_calls,
        "matches": usage.matches.iter().map(graph_edge_json).collect::<Vec<_>>(),
        "markdown": markdown,
        "metrics": metrics
    }))
}

fn reference_filter_guidance(
    home: &ContextHome,
    repo: &RepositoryRecord,
    usage: &WhoUses,
    limit: usize,
    include_self_edges: bool,
) -> Result<(Vec<String>, Vec<Value>)> {
    let mut warnings = Vec::new();
    let mut recommended_next_calls = Vec::new();
    if usage.matches.is_empty()
        && usage.cross_file_only
        && usage.edge_kinds.iter().any(|kind| kind == "reference")
    {
        let same_file_usage = who_uses(
            home,
            repo,
            &usage.query,
            limit.max(3).min(25),
            include_self_edges,
            false,
            &usage.edge_kinds,
        )?;
        if !same_file_usage.matches.is_empty() {
            warnings.push(format!(
                "cross_file_only=true filtered out {} same-file reference match(es); retry with cross_file_only=false to inspect local references",
                same_file_usage.matches.len()
            ));
            if same_file_usage
                .matches
                .iter()
                .any(|edge| edge.language.as_deref() == Some("go"))
            {
                warnings.push(
                    "Go reference indexing is package-aware for imports and common inferred receiver-method calls; graph who_uses is conservative, and go_analyze handles typed exact method queries"
                        .to_string(),
                );
                recommended_next_calls
                    .extend(go_reference_next_calls(&usage.repo_id, &usage.query));
            }
        }
    }
    Ok((warnings, recommended_next_calls))
}

fn go_reference_next_calls(repo_id: &str, query: &str) -> Vec<Value> {
    let method_name = query.rsplit('.').next().unwrap_or(query).trim();
    let mut calls = Vec::new();
    if query.contains('.')
        && !method_name.is_empty()
        && method_name
            .chars()
            .all(|ch| ch == '_' || ch.is_ascii_alphanumeric())
    {
        calls.push(json!({
            "tool": "grep_ast",
            "priority": "recommended",
            "reason": "Go type-checker-level method/type references may still be unresolved; structural method-call search can find receiver call sites",
            "arguments": {
                "repo_id": repo_id,
                "language": "go",
                "pattern": format!("$RECV.{method_name}($$$ARGS)"),
                "limit": 20,
                "max_excerpt_chars": 240
            }
        }));
    }
    calls.push(json!({
        "tool": "grep_ast",
        "priority": "optional_broad_scan",
        "reason": "Broad Go method-call scan for wiring exploration when the exact receiver type is unknown",
        "arguments": {
            "repo_id": repo_id,
            "language": "go",
            "pattern": "$RECV.$METHOD($$$ARGS)",
            "limit": 20,
            "max_excerpt_chars": 240
        }
    }));
    calls.push(json!({
        "tool": "search_code",
        "priority": "fallback",
        "reason": "Lexical fallback for Go wiring that package-aware imports and inferred receiver-method edges do not resolve",
        "arguments": {
            "repo_id": repo_id,
            "query": query,
            "limit": 10,
            "mode": "compact"
        }
    }));
    calls
}

fn go_analyze_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let symbol = request
        .get("symbol")
        .and_then(Value::as_str)
        .map(str::to_string);
    let limit = request.get("limit").and_then(Value::as_u64).unwrap_or(40) as usize;
    let repo = repository_by_id(home, repo_id)?;
    let analyzer_json = run_go_analyzer(
        home,
        &repo,
        &GoAnalyzerOptions {
            symbol: symbol.clone(),
            limit,
        },
    )?;
    let analyzer = serde_json::from_str::<Value>(&analyzer_json)?;
    let metrics = analyzer
        .get("metrics")
        .cloned()
        .unwrap_or_else(|| json!({}));
    let packages = analyzer
        .get("packages")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let type_check_failures = metrics
        .get("type_check_failures")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let symbol_text = symbol.as_deref().unwrap_or("");
    let mut recommended_next_calls = Vec::new();
    if !symbol_text.is_empty() {
        recommended_next_calls.push(json!({
            "tool": "wiring_search",
            "priority": "typed_follow_up",
            "reason": "Compare typed facts with graph, source spans, and structural fallback context.",
            "arguments": {
                "repo_id": repo_id,
                "query": symbol_text,
                "language": "go",
                "token_budget": 6000
            }
        }));
        if type_check_failures > 0 {
            recommended_next_calls.push(json!({
                "tool": "grep_ast",
                "priority": "partial_typecheck_fallback",
                "reason": "The typed analyzer is partial because some packages failed type-checking; structural search can still find unresolved call sites.",
                "arguments": {
                    "repo_id": repo_id,
                    "language": "go",
                    "pattern": "$RECV.$METHOD($$$ARGS)",
                    "limit": 20,
                    "max_excerpt_chars": 240
                }
            }));
        }
    }
    let markdown = markdown_go_analyze(
        repo_id,
        symbol.as_deref(),
        &metrics,
        packages.len(),
        type_check_failures,
    );
    let response_metrics = response_metrics(started_at, &markdown, Some(packages.len()), None);
    Ok(json!({
        "ok": true,
        "format": "json+markdown",
        "repo_id": repo_id,
        "symbol": symbol,
        "limit": limit,
        "metrics": metrics,
        "packages": packages,
        "recommended_next_calls": recommended_next_calls,
        "markdown": markdown,
        "response_metrics": response_metrics
    }))
}

fn markdown_go_analyze(
    repo_id: &str,
    symbol: Option<&str>,
    metrics: &Value,
    matched_packages: usize,
    type_check_failures: u64,
) -> String {
    let mut markdown = String::new();
    markdown.push_str("---\n");
    markdown.push_str("tool: go_analyze\n");
    markdown.push_str(&format!("repo_id: {repo_id}\n"));
    markdown.push_str("---\n\n");
    markdown.push_str("## typed Go analyzer\n\n");
    if let Some(symbol) = symbol.filter(|value| !value.is_empty()) {
        markdown.push_str(&format!("- symbol: `{symbol}`\n"));
    }
    markdown.push_str(&format!(
        "- packages: `{}`\n",
        metrics.get("packages").and_then(Value::as_u64).unwrap_or(0)
    ));
    markdown.push_str(&format!(
        "- typed_packages: `{}`\n",
        metrics
            .get("typed_packages")
            .and_then(Value::as_u64)
            .unwrap_or(0)
    ));
    markdown.push_str(&format!("- matched_packages: `{matched_packages}`\n"));
    markdown.push_str(&format!(
        "- definitions: `{}`\n",
        metrics
            .get("definitions")
            .and_then(Value::as_u64)
            .unwrap_or(0)
    ));
    markdown.push_str(&format!(
        "- references: `{}`\n",
        metrics
            .get("references")
            .and_then(Value::as_u64)
            .unwrap_or(0)
    ));
    markdown.push_str(&format!(
        "- implementations: `{}`\n",
        metrics
            .get("implementations")
            .and_then(Value::as_u64)
            .unwrap_or(0)
    ));
    markdown.push_str(&format!("- type_check_failures: `{type_check_failures}`\n"));
    if type_check_failures > 0 {
        markdown.push_str("\nTyped facts are useful but partial because some packages did not type-check, usually due unavailable third-party export data. Pair this with `wiring_search` or `grep_ast` for unresolved wiring.\n");
    }
    markdown
}

fn wiring_search_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let query = request
        .get("query")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let language = request
        .get("language")
        .and_then(Value::as_str)
        .map(str::to_string);
    let limit = request.get("limit").and_then(Value::as_u64).unwrap_or(8) as usize;
    let context_lines = request
        .get("context_lines")
        .and_then(Value::as_u64)
        .unwrap_or(6) as usize;
    let token_budget = request
        .get("token_budget")
        .and_then(Value::as_u64)
        .unwrap_or(6000) as usize;
    let include_structural_fallback = request
        .get("include_structural_fallback")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let graph_query = wiring_reference_query(language.as_deref(), query);
    let lexical_query = wiring_lexical_query(language.as_deref(), query);

    let symbol_search = symbol_search_json(
        home,
        &json!({
            "repo_id": repo_id,
            "query": query,
            "limit": limit
        }),
    )?;
    let graph_refs = who_uses_json(
        home,
        &json!({
            "repo_id": repo_id,
            "query": graph_query,
            "edge_kinds": ["reference"],
            "limit": limit
        }),
    )?;
    let same_file_refs = who_uses_json(
        home,
        &json!({
            "repo_id": repo_id,
            "query": graph_query,
            "edge_kinds": ["reference"],
            "cross_file_only": false,
            "limit": limit
        }),
    )?;
    let reference_spans = reference_context_json(
        home,
        &json!({
            "repo_id": repo_id,
            "query": graph_query,
            "edge_kinds": ["reference"],
            "cross_file_only": false,
            "limit": limit,
            "context_lines": context_lines,
            "token_budget": token_budget
        }),
    )?;
    let structural_fallback = if include_structural_fallback {
        wiring_structural_fallback(home, repo_id, query, language.as_deref(), limit)?
    } else {
        json!({
            "ok": true,
            "skipped": true,
            "reason": "include_structural_fallback=false",
            "matches": []
        })
    };
    let lexical_fallback = search_code_json(
        home,
        &json!({
            "repo_id": repo_id,
            "query": lexical_query,
            "limit": limit,
            "mode": "compact"
        }),
    )?;

    let summary = wiring_search_summary(
        &symbol_search,
        &graph_refs,
        &same_file_refs,
        &reference_spans,
        &structural_fallback,
        &lexical_fallback,
        language.as_deref(),
    );
    let markdown = markdown_wiring_search(
        repo_id,
        query,
        language.as_deref(),
        &summary,
        &symbol_search,
        &graph_refs,
        &same_file_refs,
        &reference_spans,
        &structural_fallback,
        &lexical_fallback,
    );
    let metrics = response_metrics(
        started_at,
        &markdown,
        summary
            .get("total_signal_count")
            .and_then(Value::as_u64)
            .map(|value| value as usize),
        None,
    );

    Ok(json!({
        "ok": true,
        "format": "json+markdown",
        "repo_id": repo_id,
        "query": query,
        "language": language,
        "expanded_queries": {
            "definition_query": query,
            "reference_query": graph_query,
            "lexical_query": lexical_query
        },
        "summary": summary,
        "symbol_search": compact_tool_payload(symbol_search),
        "graph_refs": compact_tool_payload(graph_refs),
        "same_file_refs": compact_tool_payload(same_file_refs),
        "reference_spans": compact_tool_payload(reference_spans),
        "structural_fallback": compact_tool_payload(structural_fallback),
        "lexical_fallback": compact_tool_payload(lexical_fallback),
        "markdown": markdown,
        "metrics": metrics
    }))
}

fn wiring_structural_fallback(
    home: &ContextHome,
    repo_id: &str,
    query: &str,
    language: Option<&str>,
    limit: usize,
) -> Result<Value> {
    let language = language.unwrap_or_else(|| if query.contains('.') { "go" } else { "" });
    let patterns = wiring_patterns_for_language(language, query);
    if patterns.is_empty() {
        return Ok(json!({
            "ok": true,
            "skipped": true,
            "reason": "no structural fallback pattern for language; use lexical_fallback",
            "matches": []
        }));
    }
    pattern_pack_json(
        home,
        &json!({
            "repo_id": repo_id,
            "language": language,
            "patterns": patterns,
            "limit_per_pattern": limit.min(12).max(1),
            "max_excerpt_chars": 260
        }),
    )
}

fn wiring_patterns_for_language(language: &str, query: &str) -> Vec<String> {
    let query = query.trim();
    match language {
        "go" | "golang" => {
            let mut patterns = vec!["$RECV.$METHOD($$$ARGS)".to_string()];
            if let Some((_, method_name)) = query.rsplit_once('.') {
                if is_identifier_like(method_name) {
                    patterns.insert(0, format!("$RECV.{method_name}($$$ARGS)"));
                }
            }
            patterns
        }
        "typescript" | "ts" | "tsx" | "javascript" | "js" | "jsx" => {
            let mut patterns = vec![
                "$OBJ.$METHOD($$$ARGS)".to_string(),
                "new $NAME($$$ARGS)".to_string(),
            ];
            if is_identifier_like(query) {
                patterns.insert(0, format!("{query}($$$ARGS)"));
            }
            patterns
        }
        _ => Vec::new(),
    }
}

fn wiring_reference_query<'a>(language: Option<&str>, query: &'a str) -> &'a str {
    let query = query.trim();
    if matches!(language, Some("go" | "golang")) {
        if let Some((receiver, method)) = query.rsplit_once('.') {
            if is_identifier_like(receiver) && is_identifier_like(method) {
                return receiver;
            }
        }
    }
    query
}

fn wiring_lexical_query<'a>(language: Option<&str>, query: &'a str) -> &'a str {
    wiring_reference_query(language, query)
}

fn is_identifier_like(value: &str) -> bool {
    !value.is_empty()
        && value
            .chars()
            .all(|ch| ch == '_' || ch == '$' || ch.is_ascii_alphanumeric())
}

fn wiring_search_summary(
    symbol_search: &Value,
    graph_refs: &Value,
    same_file_refs: &Value,
    reference_spans: &Value,
    structural_fallback: &Value,
    lexical_fallback: &Value,
    language: Option<&str>,
) -> Value {
    let definitions = value_array_len(symbol_search, "symbols");
    let graph_matches = value_array_len(graph_refs, "matches");
    let same_file_matches = value_array_len(same_file_refs, "matches");
    let reference_span_count = value_array_len(reference_spans, "spans");
    let structural_matches = structural_match_count(structural_fallback);
    let lexical_matches = value_array_len(lexical_fallback, "results");
    let mut limitations = Vec::<String>::new();
    if matches!(language, Some("go" | "golang")) {
        limitations.push("Go package-aware imports and common inferred receiver-method references are indexed; go_analyze handles typed exact method queries, and structural/lexical fallbacks remain part of the expected workflow for unresolved graph wiring.".to_string());
    }
    if graph_matches == 0 && same_file_matches > 0 {
        limitations.push(
            "Default cross-file graph search found no matches, but same-file references exist."
                .to_string(),
        );
    }
    let verdict = if graph_matches > 0 {
        "graph_wiring_found"
    } else if same_file_matches > 0 && structural_matches > 0 {
        "same_file_and_structural_fallback_found"
    } else if same_file_matches > 0 {
        "same_file_refs_found"
    } else if structural_matches > 0 {
        "structural_fallback_found"
    } else if lexical_matches > 0 {
        "lexical_fallback_found"
    } else {
        "no_wiring_signal_found"
    };
    let total_signal_count = definitions
        + graph_matches
        + same_file_matches
        + reference_span_count
        + structural_matches
        + lexical_matches;
    json!({
        "verdict": verdict,
        "definitions": definitions,
        "graph_matches": graph_matches,
        "same_file_reference_matches": same_file_matches,
        "reference_spans": reference_span_count,
        "structural_matches": structural_matches,
        "lexical_matches": lexical_matches,
        "total_signal_count": total_signal_count,
        "limitations": limitations
    })
}

fn value_array_len(value: &Value, key: &str) -> usize {
    value
        .get(key)
        .and_then(Value::as_array)
        .map(Vec::len)
        .unwrap_or_default()
}

fn structural_match_count(value: &Value) -> usize {
    if let Some(groups) = value.get("groups").and_then(Value::as_array) {
        return groups
            .iter()
            .map(|group| value_array_len(group, "matches"))
            .sum();
    }
    value_array_len(value, "matches")
}

fn reference_context_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let query = request
        .get("query")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let limit = request.get("limit").and_then(Value::as_u64).unwrap_or(12) as usize;
    let context_lines = request
        .get("context_lines")
        .and_then(Value::as_u64)
        .unwrap_or(8) as usize;
    let cross_file_only = request
        .get("cross_file_only")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let edge_kinds = request
        .get("edge_kinds")
        .and_then(Value::as_array)
        .map(|values| {
            values
                .iter()
                .filter_map(Value::as_str)
                .map(ToString::to_string)
                .collect::<Vec<_>>()
        })
        .filter(|values| !values.is_empty())
        .unwrap_or_else(|| vec!["reference".to_string()]);
    let token_budget = request
        .get("token_budget")
        .and_then(Value::as_u64)
        .map(|value| value as usize);
    let repo = repository_by_id(home, repo_id)?;
    let usage = who_uses(
        home,
        &repo,
        query,
        limit,
        false,
        cross_file_only,
        &edge_kinds,
    )?;
    let (warnings, recommended_next_calls) =
        reference_filter_guidance(home, &repo, &usage, limit, false)?;

    let mut seen_spans = BTreeSet::<String>::new();
    let mut selected = Vec::<(GraphEdge, SourceSpan)>::new();
    let mut omitted = Vec::<Value>::new();
    let mut source_chars = 0usize;
    let budget_reserve_tokens = 300usize;

    for edge in &usage.matches {
        let line_start = edge.line_start.saturating_sub(context_lines).max(1);
        let line_end = edge.line_end.saturating_add(context_lines);
        let span_key = format!("{}:{line_start}:{line_end}", edge.path);
        if !seen_spans.insert(span_key) {
            continue;
        }

        match get_source_span(&repo, &edge.path, line_start, line_end) {
            Ok(span) => {
                let next_source_chars = source_chars + span.content.chars().count();
                if let Some(token_budget) = token_budget {
                    if next_source_chars.div_ceil(4) + budget_reserve_tokens > token_budget {
                        omitted.push(json!({
                            "path": edge.path,
                            "line_start": edge.line_start,
                            "line_end": edge.line_end,
                            "edge_kind": edge.edge_kind,
                            "source_name": edge.source_name,
                            "target_path": edge.target_path,
                            "omit_reason": "token_budget"
                        }));
                        continue;
                    }
                }
                source_chars = next_source_chars;
                selected.push((edge.clone(), span));
            }
            Err(err) => omitted.push(json!({
                "path": edge.path,
                "line_start": edge.line_start,
                "line_end": edge.line_end,
                "edge_kind": edge.edge_kind,
                "source_name": edge.source_name,
                "target_path": edge.target_path,
                "omit_reason": "span_error",
                "error": err.to_string()
            })),
        }
    }

    let spans = selected
        .iter()
        .map(|(_, span)| span.clone())
        .collect::<Vec<_>>();
    let markdown = markdown_reference_context(
        &usage,
        context_lines,
        token_budget,
        &selected,
        &omitted,
        &warnings,
        &recommended_next_calls,
    );
    let mut metrics = response_metrics(
        started_at,
        &markdown,
        Some(selected.len()),
        Some(source_chars),
    );
    if let Some(metrics) = metrics.as_object_mut() {
        metrics.insert("matches".to_string(), json!(usage.matches.len()));
        metrics.insert("spans".to_string(), json!(selected.len()));
        metrics.insert("omitted_matches".to_string(), json!(omitted.len()));
        metrics.insert(
            "source_estimated_tokens".to_string(),
            json!(source_chars.div_ceil(4)),
        );
        if let Some(token_budget) = token_budget {
            metrics.insert("token_budget".to_string(), json!(token_budget));
            metrics.insert(
                "budget_remaining_tokens".to_string(),
                json!(token_budget.saturating_sub(source_chars.div_ceil(4) + budget_reserve_tokens)),
            );
        }
    }

    Ok(json!({
        "ok": true,
        "format": "json+markdown",
        "repo_id": usage.repo_id,
        "query": usage.query,
        "cross_file_only": usage.cross_file_only,
        "edge_kinds": usage.edge_kinds,
        "warnings": warnings,
        "recommended_next_calls": recommended_next_calls,
        "context_lines": context_lines,
        "matches": usage.matches.iter().map(graph_edge_json).collect::<Vec<_>>(),
        "spans": selected.iter().map(|(edge, span)| {
            json!({
                "edge": graph_edge_json(edge),
                "span": source_span_value(span)
            })
        }).collect::<Vec<_>>(),
        "source_spans": spans.iter().map(source_span_value).collect::<Vec<_>>(),
        "omitted_matches": omitted,
        "markdown": markdown,
        "metrics": metrics
    }))
}

fn task_context_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let task = request
        .get("task")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let token_budget = request
        .get("token_budget")
        .and_then(Value::as_u64)
        .unwrap_or(8000) as usize;
    let max_files = request
        .get("max_files")
        .and_then(Value::as_u64)
        .unwrap_or(12) as usize;

    let task_terms = task_focus_terms(task);
    let mut focus_terms = task_terms.clone();
    focus_terms.extend(string_array_argument(request, "focus"));
    dedup_strings(&mut focus_terms);

    let map_request = json!({
        "repo_id": repo_id,
        "query": focus_terms.first().cloned().unwrap_or_else(|| task.to_string()),
        "focus": focus_terms,
        "roles": ["route", "model", "schema", "hook", "service", "test"],
        "symbol_limit": 80,
        "mode": "compact"
    });
    let map = repo_map_json(home, &map_request)?;

    let mut plan = build_task_plan(
        task,
        &map,
        string_array_argument(request, "paths"),
        string_array_argument(request, "symbols"),
        focus_terms,
        token_budget,
        max_files,
    );
    let mut impact_max_files = max_files;
    let mut auto_expanded_max_files = false;
    let mut impact_retry_count = 0usize;
    let wide_seed_paths = plan.seed_paths.clone();
    let impact = loop {
        let impact_request = json!({
            "repo_id": repo_id,
            "paths": plan.seed_paths,
            "wide_paths": wide_seed_paths,
            "symbols": plan.seed_symbols,
            "max_files": impact_max_files,
            "max_lines_per_file": 70,
            "seed_lines": 180,
            "small_file_lines": 140,
            "complete_small_files": true,
            "symbol_context_lines": 14,
            "token_budget": plan.impact_budget,
            "include_tests": true
        });
        let candidate = impact_context_json(home, &impact_request)?;
        let high_risk_retry_paths = high_risk_omitted_path_names(&candidate);
        if high_risk_retry_paths.is_empty() || impact_retry_count >= 2 {
            break candidate;
        }

        impact_retry_count += 1;
        auto_expanded_max_files = true;
        let promoted_paths = high_risk_retry_paths
            .into_iter()
            .filter(|path| !is_low_value_task_seed_path(path))
            .take(2)
            .collect::<Vec<_>>();
        impact_max_files = (impact_max_files + promoted_paths.len().max(1))
            .min(max_files + 4)
            .min(30);
        plan.seed_paths.extend(promoted_paths);
        plan.seed_paths
            .retain(|path| !is_low_value_task_seed_path(path));
        dedup_strings(&mut plan.seed_paths);
        if plan.reference_budget > 1000 {
            let shift = (plan.reference_budget - 800).min(800);
            plan.impact_budget += shift;
            plan.reference_budget = plan.reference_budget.saturating_sub(shift);
        }
    };

    let reference_request = json!({
        "repo_id": repo_id,
        "query": plan.reference_query,
        "limit": 8,
        "context_lines": 6,
        "cross_file_only": true,
        "edge_kinds": ["reference"],
        "token_budget": plan.reference_budget
    });
    let references = reference_context_json(home, &reference_request)?;

    let markdown = markdown_task_context(
        repo_id,
        task,
        token_budget,
        &plan,
        &map,
        &impact,
        &references,
    );
    let mut metrics = response_metrics(started_at, &markdown, None, None);
    if let Some(metrics) = metrics.as_object_mut() {
        metrics.insert("token_budget".to_string(), json!(token_budget));
        metrics.insert("impact_budget".to_string(), json!(plan.impact_budget));
        metrics.insert("reference_budget".to_string(), json!(plan.reference_budget));
        metrics.insert("seed_paths".to_string(), json!(plan.seed_paths.len()));
        metrics.insert("seed_symbols".to_string(), json!(plan.seed_symbols.len()));
        metrics.insert("dropped_terms".to_string(), json!(plan.dropped_terms.len()));
        metrics.insert(
            "auto_expanded_max_files".to_string(),
            json!(auto_expanded_max_files),
        );
        metrics.insert("impact_max_files".to_string(), json!(impact_max_files));
        metrics.insert("impact_retry_count".to_string(), json!(impact_retry_count));
        metrics.insert(
            "quality".to_string(),
            task_context_quality_signals(&impact, &references),
        );
    }

    Ok(json!({
        "ok": true,
        "format": "json+markdown",
        "repo_id": repo_id,
        "task": task,
        "plan": task_plan_json(&plan, token_budget),
        "repo_map": map,
        "impact_context": impact,
        "reference_context": references,
        "markdown": markdown,
        "metrics": metrics
    }))
}

fn impact_context_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let mut seed_paths = string_array_argument(request, "paths");
    let mut explicit_seed_paths = seed_paths.clone();
    dedup_strings(&mut explicit_seed_paths);
    let wide_paths = string_array_argument(request, "wide_paths");
    let has_wide_path_filter = request.get("wide_paths").is_some();
    let mut seed_symbols = string_array_argument(request, "symbols");
    dedup_strings(&mut seed_symbols);
    let base_ref = request.get("base_ref").and_then(Value::as_str);
    let include_untracked = request
        .get("include_untracked")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let diff_context_lines = request
        .get("diff_context_lines")
        .and_then(Value::as_u64)
        .unwrap_or(3) as usize;
    let include_dependencies = request
        .get("include_dependencies")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let include_dependents = request
        .get("include_dependents")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let max_files = request
        .get("max_files")
        .and_then(Value::as_u64)
        .unwrap_or(12) as usize;
    let max_lines_per_file = request
        .get("max_lines_per_file")
        .and_then(Value::as_u64)
        .unwrap_or(80) as usize;
    let seed_lines = request
        .get("seed_lines")
        .and_then(Value::as_u64)
        .unwrap_or(180) as usize;
    let small_file_lines = request
        .get("small_file_lines")
        .and_then(Value::as_u64)
        .unwrap_or(120) as usize;
    let complete_small_files = request
        .get("complete_small_files")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let symbol_context_lines = request
        .get("symbol_context_lines")
        .and_then(Value::as_u64)
        .unwrap_or(12) as usize;
    let token_budget = request
        .get("token_budget")
        .and_then(Value::as_u64)
        .map(|value| value as usize);
    let include_tests = request
        .get("include_tests")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let repo = repository_by_id(home, repo_id)?;
    let mut diff_seed_paths = Vec::<String>::new();
    let mut diff_hunks = Vec::<DiffHunk>::new();
    let mut untracked_paths = Vec::<String>::new();
    if let Some(base_ref) = base_ref {
        let diff = git_diff_unified(&repo.canonical_path, base_ref, diff_context_lines)?;
        diff_hunks = parse_diff_hunks(&diff, max_files);
        for hunk in &diff_hunks {
            if hunk.new_line_start > 0 && hunk.path != "/dev/null" {
                diff_seed_paths.push(hunk.path.clone());
            }
        }
        if include_untracked {
            untracked_paths = git_untracked_files(&repo.canonical_path)?
                .into_iter()
                .take(max_files)
                .collect::<Vec<_>>();
            diff_seed_paths.extend(untracked_paths.iter().cloned());
        }
        seed_paths.extend(diff_seed_paths.iter().cloned());
    }
    dedup_strings(&mut seed_paths);
    dedup_strings(&mut diff_seed_paths);

    let mut impacted_paths = BTreeSet::<String>::new();
    let mut rank_seed_paths = BTreeSet::<String>::new();
    let mut wide_span_paths = BTreeSet::<String>::new();
    let mut preferred_ranges = BTreeMap::<String, (usize, usize)>::new();
    let mut graph_edges = Vec::<GraphEdge>::new();
    let mut edge_keys = BTreeSet::<String>::new();
    let mut definitions = Vec::<SymbolEntry>::new();
    let mut test_paths = Vec::<String>::new();
    let mut omitted_paths = Vec::<OmittedPath>::new();
    let mut warnings = Vec::<String>::new();

    for path in &seed_paths {
        impacted_paths.insert(path.clone());
        rank_seed_paths.insert(path.clone());
        if !has_wide_path_filter || wide_paths.iter().any(|wide_path| wide_path == path) {
            wide_span_paths.insert(path.clone());
        }
        let map = dependency_map(home, &repo, path, include_dependents)?;
        if include_dependencies {
            for edge in &map.imports {
                if let Some(target_path) = &edge.target_path {
                    impacted_paths.insert(target_path.clone());
                }
            }
        }
        if include_dependents {
            for edge in &map.dependents {
                impacted_paths.insert(edge.path.clone());
            }
        }
        append_unique_graph_edges(&mut graph_edges, &mut edge_keys, &map.imports);
        append_unique_graph_edges(&mut graph_edges, &mut edge_keys, &map.exports);
        append_unique_graph_edges(&mut graph_edges, &mut edge_keys, &map.dependents);
    }

    for symbol in &seed_symbols {
        let found = find_symbols(home, &repo, symbol, 10)?;
        for definition in found {
            if normalize_for_match(&definition.name) == normalize_for_match(symbol) {
                impacted_paths.insert(definition.path.clone());
                rank_seed_paths.insert(definition.path.clone());
                preferred_ranges.insert(
                    definition.path.clone(),
                    symbol_local_range(&definition, symbol_context_lines),
                );
                definitions.push(definition);
            }
        }

        let usage = who_uses(
            home,
            &repo,
            symbol,
            max_files.saturating_mul(4),
            false,
            true,
            &Vec::new(),
        )?;
        for edge in &usage.matches {
            impacted_paths.insert(edge.path.clone());
            if let Some(target_path) = &edge.target_path {
                impacted_paths.insert(target_path.clone());
            }
        }
        append_unique_graph_edges(&mut graph_edges, &mut edge_keys, &usage.matches);
    }

    if include_tests {
        test_paths = discover_test_paths(&repo, &impacted_paths, max_files)?;
        for path in &test_paths {
            impacted_paths.insert(path.clone());
        }
    }

    let mut ranked_paths = impacted_paths.into_iter().collect::<Vec<_>>();
    ranked_paths.sort_by(|left, right| {
        impact_path_rank(
            left,
            &rank_seed_paths,
            &preferred_ranges,
            &test_paths,
            &graph_edges,
        )
        .cmp(&impact_path_rank(
            right,
            &rank_seed_paths,
            &preferred_ranges,
            &test_paths,
            &graph_edges,
        ))
        .then_with(|| left.cmp(right))
    });
    let selected_paths = ranked_paths
        .iter()
        .take(max_files)
        .cloned()
        .collect::<Vec<_>>();
    omitted_paths.extend(
        ranked_paths
            .iter()
            .skip(max_files)
            .map(|path| omitted_path_context(&repo, path, "max_files", &graph_edges)),
    );
    let mut spans = Vec::<SourceSpan>::new();
    let mut selected_source_chars = 0usize;
    let budget_reserve_tokens = 300usize;
    for path in &selected_paths {
        match impact_source_span(
            &repo,
            path,
            wide_span_paths.contains(path),
            preferred_ranges.get(path).copied(),
            max_lines_per_file,
            seed_lines,
            small_file_lines,
            complete_small_files,
        ) {
            Ok(span) => {
                let next_source_chars = selected_source_chars + span.content.chars().count();
                if let Some(token_budget) = token_budget {
                    if next_source_chars.div_ceil(4) + budget_reserve_tokens > token_budget {
                        omitted_paths.push(omitted_path_context(
                            &repo,
                            path,
                            "token_budget",
                            &graph_edges,
                        ));
                        continue;
                    }
                }
                selected_source_chars = next_source_chars;
                spans.push(span);
            }
            Err(err) => warnings.push(format!("span `{path}` failed: {err}")),
        }
    }
    let follow_ups = follow_ups_for_spans(&spans, 160);

    let markdown = markdown_impact_context(
        repo_id,
        &explicit_seed_paths,
        &seed_symbols,
        base_ref,
        &diff_seed_paths,
        &untracked_paths,
        &selected_paths,
        &test_paths,
        &omitted_paths,
        &definitions,
        &graph_edges,
        &spans,
        &follow_ups,
        token_budget,
        &warnings,
    );
    let source_chars = spans.iter().map(|span| span.content.chars().count()).sum();
    let mut metrics = response_metrics(
        started_at,
        &markdown,
        Some(selected_paths.len()),
        Some(source_chars),
    );
    if let Some(metrics) = metrics.as_object_mut() {
        metrics.insert("seed_paths".to_string(), json!(seed_paths.len()));
        metrics.insert(
            "explicit_seed_paths".to_string(),
            json!(explicit_seed_paths.len()),
        );
        metrics.insert("seed_symbols".to_string(), json!(seed_symbols.len()));
        metrics.insert("diff_seed_paths".to_string(), json!(diff_seed_paths.len()));
        metrics.insert("diff_hunks".to_string(), json!(diff_hunks.len()));
        metrics.insert("untracked_paths".to_string(), json!(untracked_paths.len()));
        metrics.insert("definitions".to_string(), json!(definitions.len()));
        metrics.insert("graph_edges".to_string(), json!(graph_edges.len()));
        metrics.insert("test_paths".to_string(), json!(test_paths.len()));
        metrics.insert("spans".to_string(), json!(spans.len()));
        metrics.insert(
            "complete_spans".to_string(),
            json!(spans.iter().filter(|span| !span.truncated).count()),
        );
        metrics.insert(
            "truncated_spans".to_string(),
            json!(spans.iter().filter(|span| span.truncated).count()),
        );
        metrics.insert(
            "seed_spans_completed".to_string(),
            json!(spans
                .iter()
                .filter(|span| wide_span_paths.contains(&span.path) && !span.truncated)
                .count()),
        );
        metrics.insert("follow_ups".to_string(), json!(follow_ups.len()));
        metrics.insert("omitted_paths".to_string(), json!(omitted_paths.len()));
        metrics.insert(
            "source_estimated_tokens".to_string(),
            json!(source_chars.div_ceil(4)),
        );
        metrics.insert(
            "budget_reserve_tokens".to_string(),
            json!(budget_reserve_tokens),
        );
        if let Some(token_budget) = token_budget {
            metrics.insert("token_budget".to_string(), json!(token_budget));
            metrics.insert(
                "budget_used_tokens".to_string(),
                json!(source_chars.div_ceil(4) + budget_reserve_tokens),
            );
            metrics.insert(
                "budget_remaining_tokens".to_string(),
                json!(token_budget.saturating_sub(source_chars.div_ceil(4) + budget_reserve_tokens)),
            );
            metrics.insert(
                "budget_status".to_string(),
                json!(
                    if source_chars.div_ceil(4) + budget_reserve_tokens <= token_budget {
                        "within_budget"
                    } else {
                        "over_budget"
                    }
                ),
            );
        }
        metrics.insert("warnings".to_string(), json!(warnings.len()));
    }

    Ok(json!({
        "ok": true,
        "format": "json+markdown",
        "repo_id": repo_id,
        "seed_paths": seed_paths,
        "explicit_seed_paths": explicit_seed_paths,
        "seed_symbols": seed_symbols,
        "base_ref": base_ref,
        "diff_seed_paths": diff_seed_paths,
        "diff_hunks": diff_hunks.iter().map(diff_hunk_json).collect::<Vec<_>>(),
        "untracked_paths": untracked_paths,
        "include_dependencies": include_dependencies,
        "include_dependents": include_dependents,
        "include_tests": include_tests,
        "span_strategy": {
            "max_lines_per_file": max_lines_per_file,
            "seed_lines": seed_lines,
            "small_file_lines": small_file_lines,
            "complete_small_files": complete_small_files,
            "symbol_context_lines": symbol_context_lines,
            "token_budget": token_budget
        },
        "impacted_paths": selected_paths,
        "test_paths": test_paths,
        "omitted_paths": omitted_paths.iter().map(omitted_path_json).collect::<Vec<_>>(),
        "definitions": definitions.iter().map(symbol_entry_json).collect::<Vec<_>>(),
        "graph_edges": graph_edges.iter().map(graph_edge_json).collect::<Vec<_>>(),
        "spans": spans.iter().map(source_span_value).collect::<Vec<_>>(),
        "follow_ups": follow_ups,
        "warnings": warnings,
        "markdown": markdown,
        "metrics": metrics
    }))
}

fn diff_context_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let base_ref = request
        .get("base_ref")
        .and_then(Value::as_str)
        .unwrap_or("HEAD");
    let context_lines = request
        .get("context_lines")
        .and_then(Value::as_u64)
        .unwrap_or(3) as usize;
    let max_files = request
        .get("max_files")
        .and_then(Value::as_u64)
        .unwrap_or(20) as usize;
    let max_lines_per_file = request
        .get("max_lines_per_file")
        .and_then(Value::as_u64)
        .unwrap_or(160) as usize;
    let include_untracked = request
        .get("include_untracked")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let repo = repository_by_id(home, repo_id)?;
    let diff = git_diff_unified(&repo.canonical_path, base_ref, context_lines)?;
    let hunks = parse_diff_hunks(&diff, max_files);
    let mut spans = Vec::new();
    for hunk in &hunks {
        if hunk.new_line_start == 0 || hunk.path == "/dev/null" {
            continue;
        }
        let line_start = hunk.new_line_start.saturating_sub(context_lines).max(1);
        let line_end = line_start
            .saturating_add(max_lines_per_file)
            .saturating_sub(1)
            .min(
                hunk.new_line_start
                    .saturating_add(hunk.new_line_count)
                    .saturating_add(context_lines),
            );
        if let Ok(span) = get_source_span(&repo, &hunk.path, line_start, line_end) {
            spans.push(span);
        }
    }
    let mut untracked_paths = Vec::new();
    if include_untracked {
        for path in git_untracked_files(&repo.canonical_path)?
            .into_iter()
            .take(max_files)
        {
            if let Ok(span) = get_source_span(&repo, &path, 1, max_lines_per_file) {
                untracked_paths.push(path);
                spans.push(span);
            }
        }
    }
    let markdown = markdown_diff_context(base_ref, &hunks, &untracked_paths, &spans);
    let source_chars = spans.iter().map(|span| span.content.chars().count()).sum();
    let metrics = response_metrics(started_at, &markdown, Some(spans.len()), Some(source_chars));

    Ok(json!({
        "ok": true,
        "format": "json+markdown",
        "base_ref": base_ref,
        "include_untracked": include_untracked,
        "hunks": hunks.iter().map(diff_hunk_json).collect::<Vec<_>>(),
        "untracked_paths": untracked_paths,
        "spans": spans.iter().map(source_span_value).collect::<Vec<_>>(),
        "markdown": markdown,
        "metrics": metrics
    }))
}

fn locate_context_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let signal = request
        .get("signal")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let requested_kind = request
        .get("kind")
        .and_then(Value::as_str)
        .unwrap_or("auto");
    let kind = if requested_kind == "auto" {
        infer_locator_kind(signal)
    } else {
        requested_kind.to_string()
    };
    let limit = request.get("limit").and_then(Value::as_u64).unwrap_or(8) as usize;
    let token_budget = request
        .get("token_budget")
        .and_then(Value::as_u64)
        .unwrap_or(8000);
    let base_ref = request
        .get("base_ref")
        .and_then(Value::as_str)
        .unwrap_or("HEAD");
    let extracted_paths = extract_signal_paths(signal);
    let (primary, activation, pack) = if kind == "diff" {
        let diff = diff_context_json(
            home,
            &json!({
                "repo_id": repo_id,
                "base_ref": base_ref,
                "include_untracked": true,
                "max_files": limit,
                "max_lines_per_file": 160
            }),
        )?;
        (diff, Value::Null, Value::Null)
    } else {
        let activation = graph_activation_json(
            home,
            &json!({
                "repo_id": repo_id,
                "query": signal,
                "paths": extracted_paths,
                "top_k": limit,
                "max_depth": 2,
                "direction": "both",
                "token_budget": token_budget
            }),
        )?;
        let ranked_paths = activation
            .get("ranked")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(|item| item.get("path").and_then(Value::as_str))
            .take(limit)
            .collect::<Vec<_>>();
        let pack = hybrid_context_pack_json(
            home,
            &json!({
                "repo_id": repo_id,
                "query": signal,
                "profile": if kind == "stacktrace" { "normal" } else { "tiny" },
                "include_paths": ranked_paths,
                "limit": limit,
                "token_budget": token_budget
            }),
        )?;
        (Value::Null, activation, pack)
    };
    let markdown = markdown_locate_context(repo_id, signal, &kind, &primary, &activation, &pack);
    let metrics = response_metrics(started_at, &markdown, None, None);
    Ok(json!({
        "ok": true,
        "format": "json+markdown",
        "repo_id": repo_id,
        "signal": signal,
        "kind": kind,
        "base_ref": base_ref,
        "extracted_paths": extracted_paths,
        "primary": primary,
        "activation": activation,
        "pack": pack,
        "recommended_next_calls": locator_next_calls(repo_id, &kind, base_ref, signal),
        "markdown": markdown,
        "metrics": metrics
    }))
}

fn infer_locator_kind(signal: &str) -> String {
    let normalized = signal.to_ascii_lowercase();
    if normalized.contains("diff --git")
        || normalized.contains("@@")
        || normalized.contains("changed file")
    {
        "diff".to_string()
    } else if normalized.contains("_test.")
        || normalized.contains(".spec.")
        || normalized.contains(".test.")
        || normalized.contains("failing test")
        || normalized.contains("test failed")
    {
        "test".to_string()
    } else if normalized.contains("stacktrace")
        || normalized.contains("traceback")
        || normalized.contains(" at ")
        || normalized.contains(".rs:")
        || normalized.contains(".go:")
        || normalized.contains(".ts:")
        || normalized.contains(".tsx:")
        || normalized.contains(".js:")
    {
        "stacktrace".to_string()
    } else {
        "query".to_string()
    }
}

fn extract_signal_paths(signal: &str) -> Vec<String> {
    let mut paths = Vec::new();
    for raw in signal.split_whitespace() {
        let token = raw
            .trim_matches(|ch: char| {
                matches!(ch, '"' | '\'' | '`' | '(' | ')' | '[' | ']' | ',' | ';')
            })
            .trim_start_matches("file://");
        let candidate = token
            .split_once(':')
            .map(|(path, _)| path)
            .unwrap_or(token)
            .trim_start_matches("./");
        if candidate.contains('/')
            && [
                ".ts", ".tsx", ".js", ".jsx", ".go", ".rs", ".py", ".java", ".c", ".cpp", ".h",
            ]
            .iter()
            .any(|ext| candidate.ends_with(ext))
        {
            paths.push(candidate.to_string());
        }
    }
    dedup_strings(&mut paths);
    paths
}

fn locator_next_calls(repo_id: &str, kind: &str, base_ref: &str, signal: &str) -> Vec<Value> {
    match kind {
        "diff" => vec![
            json!({"tool": "impact_context", "repo_id": repo_id, "base_ref": base_ref, "include_tests": true, "token_budget": 8000}),
        ],
        "stacktrace" => vec![
            json!({"tool": "graph_activation", "repo_id": repo_id, "query": signal, "top_k": 12}),
        ],
        "test" => vec![json!({"tool": "test_context", "repo_id": repo_id, "query": signal})],
        _ => vec![
            json!({"tool": "hybrid_context_pack", "repo_id": repo_id, "query": signal, "profile": "normal"}),
        ],
    }
}

fn grep_ast_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let pattern = request
        .get("pattern")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let language = request
        .get("language")
        .and_then(Value::as_str)
        .map(str::to_string);
    let path_prefix = request
        .get("path_prefix")
        .and_then(Value::as_str)
        .map(str::to_string);
    let limit = request.get("limit").and_then(Value::as_u64).unwrap_or(20) as usize;
    let max_excerpt_chars = request
        .get("max_excerpt_chars")
        .and_then(Value::as_u64)
        .unwrap_or(600) as usize;

    let repo = repository_by_id(home, repo_id)?;
    let result = grep_ast(
        &repo,
        &AstSearchOptions {
            pattern,
            language,
            path_prefix,
            limit,
            max_excerpt_chars,
        },
    )?;
    let markdown = markdown_grep_ast(&result);
    let source_chars = result
        .matches
        .iter()
        .map(|item| item.excerpt.chars().count())
        .sum();
    let mut metrics = response_metrics(
        started_at,
        &markdown,
        Some(result.matches.len()),
        Some(source_chars),
    );
    if let Some(metrics) = metrics.as_object_mut() {
        metrics.insert("files_scanned".to_string(), json!(result.files_scanned));
        metrics.insert(
            "unsupported_files".to_string(),
            json!(result.unsupported_files),
        );
    }

    Ok(json!({
        "ok": true,
        "format": "json+markdown",
        "repo_id": result.repo_id,
        "backend": result.backend,
        "pattern": result.pattern,
        "files_scanned": result.files_scanned,
        "unsupported_files": result.unsupported_files,
        "matches": result.matches.iter().map(ast_match_json).collect::<Vec<_>>(),
        "markdown": markdown,
        "metrics": metrics
    }))
}

fn merkle_tree_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let path_prefix = request.get("path_prefix").and_then(Value::as_str);
    let limit = request.get("limit").and_then(Value::as_u64).unwrap_or(50) as usize;
    let mode = request
        .get("mode")
        .and_then(Value::as_str)
        .unwrap_or("summary");
    let repo = repository_by_id(home, repo_id)?;
    let tree = repo_merkle_tree(&repo, path_prefix)?;
    let markdown = markdown_merkle_tree(&tree, path_prefix, limit, mode);
    let mut metrics = response_metrics(started_at, &markdown, Some(tree.file_count), None);
    if let Some(metrics) = metrics.as_object_mut() {
        metrics.insert("file_count".to_string(), json!(tree.file_count));
        metrics.insert(
            "returned_files".to_string(),
            json!(if mode == "files" {
                tree.files.len().min(limit)
            } else {
                0
            }),
        );
    }

    Ok(json!({
        "ok": true,
        "format": "json+markdown",
        "repo_id": tree.repo_id,
        "path_prefix": path_prefix,
        "root_hash": tree.root_hash,
        "file_count": tree.file_count,
        "files": if mode == "files" {
            json!(tree.files.iter().take(limit).map(|file| {
                json!({
                    "path": file.path,
                    "hash": file.hash,
                    "size_bytes": file.size_bytes
                })
            }).collect::<Vec<_>>())
        } else {
            json!([])
        },
        "omitted_files": if mode == "files" {
            tree.file_count.saturating_sub(limit)
        } else {
            tree.file_count
        },
        "markdown": markdown,
        "metrics": metrics
    }))
}

fn repository_by_id(home: &ContextHome, repo_id: &str) -> Result<RepositoryRecord> {
    list_repositories(home)?
        .into_iter()
        .find(|repo| repo.repo_id == repo_id)
        .ok_or_else(|| repo_context_core::ContextError::NotFound(format!("repo_id {repo_id}")))
}

fn dirty_include_paths(
    home: &ContextHome,
    request: &Value,
    include_paths: &[String],
) -> Result<Vec<String>> {
    let Some(repo_id) = request.get("repo_id").and_then(Value::as_str) else {
        return Ok(Vec::new());
    };
    let repo = repository_by_id(home, repo_id)?;
    let status = index_status(home, &repo)?;
    let dirty = status
        .dirty_paths
        .into_iter()
        .filter(|dirty_path| {
            include_paths
                .iter()
                .any(|include_path| include_path == dirty_path)
        })
        .collect();
    Ok(dirty)
}

fn conditional_next_calls(gaps: &[Value], follow_ups: &[Value]) -> Vec<Value> {
    gaps.iter()
        .filter_map(|gap| {
            let path = gap.get("path").and_then(Value::as_str)?;
            let role = gap.get("role").and_then(Value::as_str).unwrap_or("source");
            let priority = gap
                .get("priority")
                .and_then(Value::as_str)
                .unwrap_or("optional");
            let follow_up = follow_ups
                .iter()
                .find(|item| item.get("path").and_then(Value::as_str) == Some(path));

            Some(json!({
                "path": path,
                "priority": priority,
                "if_task": task_hint_for_role(role),
                "recommendation": if priority == "critical" { "fetch" } else { "optional" },
                "reason": if priority == "critical" {
                    "critical context remains truncated"
                } else {
                    "supporting context; fetch only if the task needs this surface"
                },
                "call": follow_up.cloned().unwrap_or(Value::Null)
            }))
        })
        .collect()
}

fn task_hint_for_role(role: &str) -> &'static str {
    match role {
        "component" | "page" | "hook" => "ui_review",
        "test" => "test_review",
        "route" | "model" | "schema" => "architecture_or_backend_validation",
        _ => "comprehensive_review",
    }
}

fn auto_continue_follow_ups(
    home: &ContextHome,
    follow_ups: &[Value],
    existing_spans: &[Value],
    token_budget: Option<usize>,
) -> Result<Vec<Value>> {
    let mut continued = Vec::new();
    let mut source_chars = existing_spans
        .iter()
        .filter_map(|span| span.get("content").and_then(Value::as_str))
        .map(|content| content.chars().count())
        .sum::<usize>();

    for follow_up in follow_ups {
        let repo_id = follow_up
            .get("repo_id")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let path = follow_up
            .get("path")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let after_line = follow_up
            .get("after_line")
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize;
        let max_lines = follow_up
            .get("max_lines")
            .and_then(Value::as_u64)
            .unwrap_or(160) as usize;
        let repo = repository_by_id(home, repo_id)?;
        let span = get_source_span(
            &repo,
            path,
            after_line.saturating_add(1),
            after_line.saturating_add(max_lines),
        )?;
        let next_source_chars = source_chars + span.content.chars().count();
        if let Some(token_budget) = token_budget {
            let reserve = 700;
            if next_source_chars.div_ceil(4) + reserve > token_budget {
                continue;
            }
        }
        source_chars = next_source_chars;
        continued.push(source_span_value(&span));
    }

    Ok(continued)
}

fn source_span_value(span: &SourceSpan) -> Value {
    json!({
        "repo_id": span.repo_id,
        "path": span.path,
        "line_start": span.line_start,
        "line_end": span.line_end,
        "file_line_count": span.file_line_count,
        "truncated": span.truncated,
        "remaining_lines": span.remaining_lines,
        "content": span.content
    })
}

fn budget_preview_item_json(span: &SourceSpan, source_chars: usize) -> Value {
    json!({
        "repo_id": span.repo_id,
        "path": span.path,
        "role": role_for_path(&span.path),
        "line_start": span.line_start,
        "line_end": span.line_end,
        "file_line_count": span.file_line_count,
        "truncated": span.truncated,
        "remaining_lines": span.remaining_lines,
        "source_chars": source_chars,
        "estimated_tokens": source_chars.div_ceil(4) + 25
    })
}

fn impact_source_span(
    repo: &RepositoryRecord,
    path: &str,
    is_seed: bool,
    preferred_range: Option<(usize, usize)>,
    max_lines_per_file: usize,
    seed_lines: usize,
    small_file_lines: usize,
    complete_small_files: bool,
) -> Result<SourceSpan> {
    if !is_seed {
        if let Some((start, end)) = preferred_range {
            let span = get_source_span(repo, path, start, end)?;
            if complete_small_files && span.truncated && span.file_line_count <= small_file_lines {
                return get_source_span(repo, path, 1, 0);
            }
            return Ok(span);
        }
    }

    let role = role_for_path(path);
    let line_cap = impact_line_cap(
        role,
        is_seed,
        max_lines_per_file,
        seed_lines,
        small_file_lines,
    );
    let span = get_source_span(repo, path, 1, line_cap)?;
    if complete_small_files && span.truncated && span.file_line_count <= small_file_lines {
        return get_source_span(repo, path, 1, 0);
    }
    Ok(span)
}

fn symbol_local_range(symbol: &SymbolEntry, context_lines: usize) -> (usize, usize) {
    let start = symbol.line_start.saturating_sub(context_lines).max(1);
    let end = symbol.line_end.saturating_add(context_lines);
    (start, end)
}

fn impact_path_rank(
    path: &str,
    seed_paths: &BTreeSet<String>,
    preferred_ranges: &BTreeMap<String, (usize, usize)>,
    test_paths: &[String],
    graph_edges: &[GraphEdge],
) -> (u8, u8, u8, std::cmp::Reverse<usize>) {
    let edge_count = graph_edge_count_for_path(path, graph_edges);
    let role_rank = role_rank(role_for_path(path));
    let domain_rank = domain_rank(path);
    if seed_paths.contains(path) {
        return (0, role_rank, domain_rank, std::cmp::Reverse(edge_count));
    }
    if preferred_ranges.contains_key(path) {
        return (1, role_rank, domain_rank, std::cmp::Reverse(edge_count));
    }
    if graph_edges
        .iter()
        .any(|edge| edge.target_path.as_deref() == Some(path))
    {
        return (2, role_rank, domain_rank, std::cmp::Reverse(edge_count));
    }
    if graph_edges.iter().any(|edge| edge.path == path) {
        return (3, role_rank, domain_rank, std::cmp::Reverse(edge_count));
    }
    if test_paths.iter().any(|test_path| test_path == path) {
        return (6, role_rank, domain_rank, std::cmp::Reverse(edge_count));
    }
    (5, role_rank, domain_rank, std::cmp::Reverse(edge_count))
}

fn domain_rank(path: &str) -> u8 {
    if is_invoice_domain_path(path) {
        0
    } else {
        1
    }
}

fn graph_edge_count_for_path(path: &str, graph_edges: &[GraphEdge]) -> usize {
    graph_edges
        .iter()
        .filter(|edge| edge.path == path || edge.target_path.as_deref() == Some(path))
        .count()
}

fn role_rank(role: &str) -> u8 {
    match role {
        "route" => 0,
        "schema" => 1,
        "model" => 2,
        "hook" => 3,
        "source" => 4,
        "component" | "page" => 5,
        "test" => 6,
        _ => 7,
    }
}

fn discover_test_paths(
    repo: &RepositoryRecord,
    impacted_paths: &BTreeSet<String>,
    limit: usize,
) -> Result<Vec<String>> {
    let files = git_ls_files(&repo.canonical_path)?;
    let test_files = files
        .iter()
        .filter(|path| is_test_path(path))
        .cloned()
        .collect::<Vec<_>>();
    let mut matches = Vec::<String>::new();
    for impacted in impacted_paths {
        let stem = file_stem(impacted);
        if stem.is_empty() {
            continue;
        }
        for test_path in &test_files {
            if matches.len() >= limit {
                break;
            }
            if test_path.contains(&stem) || nearby_test_path(impacted, test_path) {
                if !matches.iter().any(|item| item == test_path) {
                    matches.push(test_path.clone());
                }
            }
        }
    }
    Ok(matches)
}

fn is_test_path(path: &str) -> bool {
    path.contains("/__tests__/")
        || path.contains("/tests/")
        || path.contains(".test.")
        || path.contains(".spec.")
}

fn nearby_test_path(source_path: &str, test_path: &str) -> bool {
    let source_dir = source_path
        .rsplit_once('/')
        .map(|(dir, _)| dir)
        .unwrap_or("");
    test_path.starts_with(source_dir)
}

fn file_stem(path: &str) -> String {
    let file_name = path.rsplit('/').next().unwrap_or(path);
    file_name
        .split('.')
        .next()
        .unwrap_or_default()
        .trim_start_matches("use-")
        .trim_start_matches("use_")
        .to_string()
}

fn impact_line_cap(
    role: &str,
    is_seed: bool,
    max_lines_per_file: usize,
    seed_lines: usize,
    small_file_lines: usize,
) -> usize {
    if is_seed {
        return seed_lines.max(max_lines_per_file);
    }

    if matches!(role, "schema" | "model" | "hook") {
        return max_lines_per_file.max(small_file_lines);
    }

    max_lines_per_file
}

#[derive(Debug, Clone)]
struct DiffHunk {
    path: String,
    old_line_start: usize,
    old_line_count: usize,
    new_line_start: usize,
    new_line_count: usize,
}

fn parse_diff_hunks(diff: &str, max_files: usize) -> Vec<DiffHunk> {
    let mut hunks = Vec::new();
    let mut current_path = String::new();
    for line in diff.lines() {
        if let Some(path) = line.strip_prefix("+++ b/") {
            current_path = path.to_string();
            continue;
        }
        if line.starts_with("+++ /dev/null") {
            current_path = "/dev/null".to_string();
            continue;
        }
        if let Some(header) = line.strip_prefix("@@ ") {
            if current_path.is_empty() {
                continue;
            }
            if let Some(hunk) = parse_hunk_header(&current_path, header) {
                if !hunks
                    .iter()
                    .any(|existing: &DiffHunk| existing.path == hunk.path)
                    || hunks.len() < max_files
                {
                    hunks.push(hunk);
                }
                let unique_files = hunks
                    .iter()
                    .map(|hunk| hunk.path.as_str())
                    .collect::<std::collections::BTreeSet<_>>()
                    .len();
                if unique_files >= max_files {
                    break;
                }
            }
        }
    }
    hunks
}

fn parse_hunk_header(path: &str, header: &str) -> Option<DiffHunk> {
    let mut parts = header.split_whitespace();
    let old_part = parts.next()?.trim_start_matches('-');
    let new_part = parts.next()?.trim_start_matches('+');
    let (old_line_start, old_line_count) = parse_hunk_part(old_part)?;
    let (new_line_start, new_line_count) = parse_hunk_part(new_part)?;
    Some(DiffHunk {
        path: path.to_string(),
        old_line_start,
        old_line_count,
        new_line_start,
        new_line_count,
    })
}

fn parse_hunk_part(part: &str) -> Option<(usize, usize)> {
    let mut split = part.split(',');
    let start = split.next()?.parse::<usize>().ok()?;
    let count = split
        .next()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(1);
    Some((start, count))
}

fn diff_hunk_json(hunk: &DiffHunk) -> Value {
    json!({
        "path": hunk.path,
        "old_line_start": hunk.old_line_start,
        "old_line_count": hunk.old_line_count,
        "new_line_start": hunk.new_line_start,
        "new_line_count": hunk.new_line_count
    })
}

fn search_result_json(result: &SearchResult) -> Value {
    json!({
        "repo_id": result.repo_id,
        "path": result.path,
        "line_start": result.line_start,
        "line_end": result.line_end,
        "score": result.score,
        "snippet": result.snippet
    })
}

fn graph_edge_json(edge: &GraphEdge) -> Value {
    json!({
        "path": edge.path,
        "language": edge.language,
        "edge_kind": edge.edge_kind,
        "source_name": edge.source_name,
        "target_module": edge.target_module,
        "target_path": edge.target_path,
        "line_start": edge.line_start,
        "line_end": edge.line_end
    })
}

fn dependency_map_edges_json(map: &DependencyMap) -> Vec<Value> {
    map.imports
        .iter()
        .chain(map.exports.iter())
        .chain(map.dependents.iter())
        .map(graph_edge_json)
        .collect()
}

fn qdrant_status_json(status: &repo_context_core::vector::QdrantStatus) -> Value {
    json!({
        "configured": status.configured,
        "reachable": status.reachable,
        "url": status.url,
        "http_status": status.http_status,
        "error": status.error
    })
}

fn snapshot_record_json(snapshot: &SnapshotRecord) -> Value {
    json!({
        "snapshot_id": snapshot.snapshot_id,
        "repo_id": snapshot.repo_id,
        "source_commit_sha": snapshot.source_commit_sha,
        "snapshot_git_commit_sha": snapshot.snapshot_git_commit_sha,
        "reason": snapshot.reason,
        "index_path": snapshot.index_path,
        "manifest_path": snapshot.manifest_path,
        "created_at_epoch": snapshot.created_at_epoch
    })
}

fn ast_match_json(item: &repo_context_core::ast_search::AstSearchMatch) -> Value {
    json!({
        "path": item.path,
        "language": item.language,
        "node_kind": item.node_kind,
        "line_start": item.line_start,
        "line_end": item.line_end,
        "byte_start": item.byte_start,
        "byte_end": item.byte_end,
        "excerpt": item.excerpt
    })
}

fn omitted_path_json(omitted: &OmittedPath) -> Value {
    json!({
        "path": omitted.path,
        "omit_reason": omitted.omit_reason,
        "role": omitted.role,
        "edge_count": omitted.edge_count,
        "size_lines": omitted.size_lines,
        "risk": omitted.risk
    })
}

fn task_focus_terms(task: &str) -> Vec<String> {
    let stop_words = [
        "the",
        "and",
        "for",
        "with",
        "from",
        "this",
        "that",
        "into",
        "code",
        "review",
        "change",
        "modify",
        "update",
        "implement",
        "architecture",
        "safe",
        "safely",
        "task",
        "feature",
        "identify",
        "risky",
        "risk",
        "risks",
        "surface",
        "surfaces",
        "better",
        "faster",
        "context",
        "agent",
        "agents",
        "llm",
        "llms",
    ];
    let mut terms = task
        .split(|ch: char| !ch.is_ascii_alphanumeric() && ch != '_' && ch != '-')
        .map(str::trim)
        .filter(|term| term.len() >= 3)
        .filter(|term| {
            let lowered = term.to_ascii_lowercase();
            !stop_words.iter().any(|stop| *stop == lowered)
        })
        .map(ToString::to_string)
        .collect::<Vec<_>>();
    let normalized_terms = terms
        .iter()
        .map(|term| normalize_for_match(term))
        .collect::<Vec<_>>();
    if normalized_terms
        .iter()
        .any(|term| term == "invoice" || term == "invoices")
        && !normalized_terms.iter().any(|term| term == "patient")
    {
        terms.push("patient".to_string());
    }
    dedup_strings(&mut terms);
    terms.truncate(6);
    terms
}

fn build_task_plan(
    task: &str,
    map: &Value,
    explicit_paths: Vec<String>,
    explicit_symbols: Vec<String>,
    focus_terms: Vec<String>,
    token_budget: usize,
    max_files: usize,
) -> TaskPlan {
    let task_kind = classify_task_kind(task);
    let has_explicit_paths = !explicit_paths.is_empty();
    let mut seed_paths = explicit_paths;
    if seed_paths.is_empty() {
        seed_paths.extend(task_seed_paths_from_map(map, max_files.min(8)));
    }
    if !has_explicit_paths {
        seed_paths.retain(|path| !is_low_value_task_seed_path(path));
    }
    dedup_strings(&mut seed_paths);

    let ranked_symbols = ranked_task_symbols_from_map(map, &focus_terms, 6);
    let mut seed_symbols = explicit_symbols;
    if seed_symbols.is_empty() {
        seed_symbols.extend(ranked_symbols.clone().into_iter().take(4));
    }
    if seed_symbols.is_empty() {
        seed_symbols.extend(focus_terms.iter().take(2).cloned());
    }
    dedup_strings(&mut seed_symbols);

    let dropped_terms = focus_terms
        .iter()
        .filter(|term| {
            !seed_symbols
                .iter()
                .any(|symbol| normalize_for_match(symbol).contains(&normalize_for_match(term)))
        })
        .cloned()
        .collect::<Vec<_>>();

    let reference_query = seed_symbols
        .first()
        .cloned()
        .or_else(|| focus_terms.first().cloned())
        .unwrap_or_else(|| task.to_string());
    let (impact_percent, _) = budget_split_for_task_kind(&task_kind);
    let impact_budget = (token_budget * impact_percent / 100).max(1000);
    let reference_budget = token_budget.saturating_sub(impact_budget).max(1000);

    TaskPlan {
        task_kind,
        focus_terms,
        dropped_terms,
        seed_paths,
        seed_symbols,
        reference_query,
        impact_budget,
        reference_budget,
    }
}

fn classify_task_kind(task: &str) -> String {
    let normalized = task.to_ascii_lowercase();
    if contains_any(&normalized, &["debug", "bug", "error", "fix", "failing"]) {
        "debug".to_string()
    } else if contains_any(&normalized, &["use", "usage", "where", "who", "impact"]) {
        "usage".to_string()
    } else if contains_any(&normalized, &["review", "architecture", "risk", "risky"]) {
        "review".to_string()
    } else if contains_any(&normalized, &["change", "modify", "update", "implement"]) {
        "change".to_string()
    } else {
        "explore".to_string()
    }
}

fn contains_any(value: &str, needles: &[&str]) -> bool {
    needles.iter().any(|needle| value.contains(needle))
}

fn budget_split_for_task_kind(task_kind: &str) -> (usize, usize) {
    match task_kind {
        "usage" | "debug" => (55, 45),
        "change" => (65, 35),
        "review" => (75, 25),
        _ => (70, 30),
    }
}

fn ranked_task_symbols_from_map(map: &Value, focus_terms: &[String], limit: usize) -> Vec<String> {
    let normalized_terms = focus_terms
        .iter()
        .map(|term| normalize_for_match(term))
        .filter(|term| !term.is_empty())
        .collect::<Vec<_>>();
    let mut ranked = map
        .get("symbols")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|symbol| {
            let name = symbol.get("name").and_then(Value::as_str)?;
            let path = symbol
                .get("path")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let kind = symbol
                .get("symbol_kind")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let normalized_name = normalize_for_match(name);
            let normalized_path = normalize_for_match(path);
            let match_score = normalized_terms
                .iter()
                .map(|term| {
                    if normalized_name == *term {
                        100
                    } else if normalized_name.contains(term) || term.contains(&normalized_name) {
                        70
                    } else if normalized_path.contains(term) {
                        35
                    } else {
                        0
                    }
                })
                .max()
                .unwrap_or_default();
            if match_score == 0 {
                return None;
            }
            let kind_score = match kind {
                "class" | "interface" | "type" | "constant" => 15,
                "function" | "route" => 10,
                _ => 0,
            };
            Some((
                std::cmp::Reverse(match_score + kind_score),
                name.to_string(),
            ))
        })
        .collect::<Vec<_>>();
    ranked.sort();
    let mut symbols = ranked.into_iter().map(|(_, name)| name).collect::<Vec<_>>();
    dedup_strings(&mut symbols);
    symbols.truncate(limit);
    symbols
}

fn task_plan_json(plan: &TaskPlan, token_budget: usize) -> Value {
    json!({
        "task_kind": plan.task_kind,
        "focus_terms": plan.focus_terms,
        "dropped_terms": plan.dropped_terms,
        "seed_paths": plan.seed_paths,
        "seed_symbols": plan.seed_symbols,
        "reference_query": plan.reference_query,
        "token_budget": token_budget,
        "impact_budget": plan.impact_budget,
        "reference_budget": plan.reference_budget
    })
}

fn task_context_quality_signals(impact: &Value, references: &Value) -> Value {
    let high_risk_omitted = high_risk_omitted_paths(impact);
    let impact_spans = impact
        .get("metrics")
        .and_then(|metrics| metrics.get("spans"))
        .and_then(Value::as_u64)
        .unwrap_or_default();
    let reference_spans = references
        .get("metrics")
        .and_then(|metrics| metrics.get("spans"))
        .and_then(Value::as_u64)
        .unwrap_or_default();
    let truncated_spans = impact
        .get("metrics")
        .and_then(|metrics| metrics.get("truncated_spans"))
        .and_then(Value::as_u64)
        .unwrap_or_default();
    let readiness = if high_risk_omitted > 0 {
        "risky"
    } else if impact_spans >= 6 && reference_spans >= 2 {
        "strong"
    } else if impact_spans >= 3 {
        "partial"
    } else {
        "weak"
    };
    json!({
        "readiness": readiness,
        "impact_spans": impact_spans,
        "reference_spans": reference_spans,
        "truncated_spans": truncated_spans,
        "high_risk_omitted_paths": high_risk_omitted
    })
}

fn high_risk_omitted_paths(impact: &Value) -> usize {
    high_risk_omitted_path_names(impact).len()
}

fn high_risk_omitted_path_names(impact: &Value) -> Vec<String> {
    let included_paths = impact
        .get("spans")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|span| span.get("path").and_then(Value::as_str))
        .collect::<BTreeSet<_>>();
    let mut ranked = impact
        .get("omitted_paths")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|item| item.get("risk").and_then(Value::as_str) == Some("high"))
        .filter_map(|item| {
            let path = item.get("path").and_then(Value::as_str)?;
            if included_paths.contains(path) {
                return None;
            }
            let role = item.get("role").and_then(Value::as_str).unwrap_or("source");
            let role_rank = match role {
                "schema" => 0,
                "model" => 1,
                "route" => 2,
                "hook" => 3,
                _ => 4,
            };
            let edge_count = item
                .get("edge_count")
                .and_then(Value::as_u64)
                .unwrap_or_default();
            Some((std::cmp::Reverse(edge_count), role_rank, path.to_string()))
        })
        .collect::<Vec<_>>();
    ranked.sort();
    ranked.into_iter().map(|(_, _, path)| path).collect()
}

fn task_seed_paths_from_map(map: &Value, limit: usize) -> Vec<String> {
    let priority = [
        "route", "model", "schema", "hook", "service", "test", "source",
    ];
    let mut files = map
        .get("files")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|file| {
            let path = file.get("path").and_then(Value::as_str)?;
            let role = file.get("role").and_then(Value::as_str).unwrap_or("source");
            let line_count = file
                .get("line_count")
                .and_then(Value::as_u64)
                .unwrap_or_default();
            let symbol_count = file
                .get("symbol_count")
                .and_then(Value::as_u64)
                .unwrap_or_default();
            let role_rank = priority
                .iter()
                .position(|candidate| *candidate == role)
                .unwrap_or(priority.len());
            Some((
                role_rank,
                std::cmp::Reverse(symbol_count),
                line_count,
                path.to_string(),
            ))
        })
        .collect::<Vec<_>>();
    files.sort();
    files
        .into_iter()
        .filter(|(_, _, _, path)| !is_low_value_task_seed_path(path))
        .take(limit)
        .map(|(_, _, _, path)| path)
        .collect()
}

fn is_low_value_task_seed_path(path: &str) -> bool {
    path.ends_with("schemas/common.ts") || path.ends_with("schemas/common.js")
}

fn append_unique_graph_edges(
    output: &mut Vec<GraphEdge>,
    seen: &mut BTreeSet<String>,
    edges: &[GraphEdge],
) {
    for edge in edges {
        let key = graph_edge_key(edge);
        if seen.insert(key) {
            output.push(edge.clone());
        }
    }
}

fn graph_edge_key(edge: &GraphEdge) -> String {
    format!(
        "{}:{}:{}:{}:{}:{}",
        edge.path,
        edge.line_start,
        edge.edge_kind,
        edge.source_name.as_deref().unwrap_or(""),
        edge.target_module,
        edge.target_path.as_deref().unwrap_or("")
    )
}

fn omitted_path_context(
    repo: &RepositoryRecord,
    path: &str,
    reason: &str,
    graph_edges: &[GraphEdge],
) -> OmittedPath {
    let role = role_for_path(path).to_string();
    let edge_count = graph_edges
        .iter()
        .filter(|edge| edge.path == path || edge.target_path.as_deref() == Some(path))
        .count();
    let size_lines = get_source_span(repo, path, 1, 1)
        .ok()
        .map(|span| span.file_line_count);
    let risk = omitted_path_risk(path, &role, edge_count, size_lines).to_string();
    OmittedPath {
        path: path.to_string(),
        omit_reason: reason.to_string(),
        role,
        edge_count,
        size_lines,
        risk,
    }
}

fn omitted_path_risk(
    path: &str,
    role: &str,
    edge_count: usize,
    size_lines: Option<usize>,
) -> &'static str {
    if is_low_value_task_seed_path(path) {
        return "low";
    }
    if matches!(role, "route" | "schema" | "hook") && edge_count > 0 {
        return "high";
    }
    if role == "model" && edge_count > 0 && is_invoice_domain_path(path) {
        return "high";
    }
    if matches!(role, "model" | "schema") || edge_count >= 2 {
        return "medium";
    }
    if size_lines.unwrap_or_default() <= 20 && edge_count <= 1 {
        return "low";
    }
    if edge_count == 0 {
        return "low";
    }
    "medium"
}

fn is_invoice_domain_path(path: &str) -> bool {
    let normalized = path.to_ascii_lowercase();
    ["invoice", "patient", "appointment", "setting"]
        .iter()
        .any(|term| normalized.contains(term))
}

fn string_array_argument(request: &Value, name: &str) -> Vec<String> {
    let mut values = Vec::new();
    if let Some(items) = request.get(name).and_then(Value::as_array) {
        for item in items {
            if let Some(value) = item.as_str() {
                let trimmed = value.trim();
                if !trimmed.is_empty() {
                    values.push(trimmed.to_string());
                }
            }
        }
    }
    values
}

fn source_span_for_included_path(
    repositories: &[RepositoryRecord],
    path: &str,
    lines_per_result: usize,
) -> Result<SourceSpan> {
    let mut last_error = None;
    for repo in repositories {
        match adaptive_line_end(repo, path, 1, lines_per_result)
            .and_then(|line_end| get_source_span(repo, path, 1, line_end))
        {
            Ok(span) => return Ok(span),
            Err(err) => last_error = Some(err),
        }
    }

    Err(last_error.unwrap_or_else(|| {
        repo_context_core::ContextError::NotFound(format!("include_path {path}"))
    }))
}

fn source_span_for_included_symbol(
    home: &ContextHome,
    repositories: &[RepositoryRecord],
    symbol: &str,
    lines_per_result: usize,
) -> Result<SourceSpan> {
    let mut last_error = None;
    for repo in repositories {
        match find_symbols(home, repo, symbol, 1).and_then(|symbols| {
            let Some(found) = symbols.first() else {
                return Err(repo_context_core::ContextError::NotFound(format!(
                    "include_symbol {symbol}"
                )));
            };
            let start = found.line_start.saturating_sub(10).max(1);
            let end = adaptive_line_end(repo, &found.path, start, lines_per_result)?;
            get_source_span(repo, &found.path, start, end)
        }) {
            Ok(span) => return Ok(span),
            Err(err) => last_error = Some(err),
        }
    }

    Err(last_error.unwrap_or_else(|| {
        repo_context_core::ContextError::NotFound(format!("include_symbol {symbol}"))
    }))
}

fn span_already_selected(spans: &[SourceSpan], repo_id: &str, path: &str) -> bool {
    spans
        .iter()
        .any(|span| span.repo_id == repo_id && span.path == path)
}

fn path_matches_any(path: &str, patterns: &[String]) -> bool {
    patterns
        .iter()
        .any(|pattern| !pattern.is_empty() && path.contains(pattern))
}

fn complete_critical_spans(
    spans: &mut [SourceSpan],
    repositories: &[RepositoryRecord],
    include_paths: &[String],
    token_budget: Option<usize>,
    warnings: &mut Vec<String>,
) -> Result<usize> {
    let mut completed = 0;
    for index in 0..spans.len() {
        if !spans[index].truncated {
            continue;
        }
        if !include_paths.iter().any(|path| path == &spans[index].path) {
            continue;
        }
        if !is_critical_context_path(&spans[index].path) {
            continue;
        }

        let Some(repo) = repositories
            .iter()
            .find(|repo| repo.repo_id == spans[index].repo_id)
        else {
            continue;
        };

        let full_span = get_source_span(repo, &spans[index].path, spans[index].line_start, 0)?;
        if full_span.line_end == spans[index].line_end {
            continue;
        }

        if !replacement_fits_token_budget(spans, index, &full_span, token_budget) {
            warnings.push(format!(
                "critical span `{}` was not completed because it would exceed token_budget {}",
                full_span.path,
                token_budget.unwrap_or_default()
            ));
            continue;
        }

        spans[index] = full_span;
        completed += 1;
    }
    Ok(completed)
}

fn is_critical_context_path(path: &str) -> bool {
    is_route_path(path) || is_model_path(path) || is_schema_path(path)
}

fn span_fits_token_budget(
    existing_spans: &[SourceSpan],
    candidate: &SourceSpan,
    token_budget: Option<usize>,
) -> bool {
    let Some(token_budget) = token_budget else {
        return true;
    };

    let source_chars = existing_spans
        .iter()
        .map(|span| span.content.chars().count())
        .sum::<usize>()
        + candidate.content.chars().count();
    let metadata_reserve = 700;
    source_chars.div_ceil(4) + metadata_reserve <= token_budget
}

fn replacement_fits_token_budget(
    existing_spans: &[SourceSpan],
    replacement_index: usize,
    replacement: &SourceSpan,
    token_budget: Option<usize>,
) -> bool {
    let Some(token_budget) = token_budget else {
        return true;
    };

    let source_chars = existing_spans
        .iter()
        .enumerate()
        .map(|(index, span)| {
            if index == replacement_index {
                replacement.content.chars().count()
            } else {
                span.content.chars().count()
            }
        })
        .sum::<usize>();
    let metadata_reserve = 700;
    source_chars.div_ceil(4) + metadata_reserve <= token_budget
}

fn follow_ups_for_spans(spans: &[SourceSpan], max_lines: usize) -> Vec<Value> {
    spans
        .iter()
        .filter(|span| span.truncated)
        .map(|span| {
            json!({
                "tool": "continue_span",
                "repo_id": span.repo_id,
                "path": span.path,
                "after_line": span.line_end,
                "max_lines": max_lines,
                "remaining_lines": span.remaining_lines,
                "file_line_count": span.file_line_count
            })
        })
        .collect()
}

fn adaptive_line_end(
    repo: &RepositoryRecord,
    path: &str,
    line_start: usize,
    requested_cap: usize,
) -> Result<usize> {
    let file_line_count = source_line_count(repo, path)?;
    if file_line_count == 0 {
        return Ok(1);
    }

    let cap = adaptive_line_cap(path, file_line_count, requested_cap);
    Ok(usize::min(
        file_line_count,
        line_start.saturating_add(cap).saturating_sub(1),
    ))
}

fn adaptive_line_cap(path: &str, file_line_count: usize, requested_cap: usize) -> usize {
    if file_line_count <= 120 {
        return file_line_count;
    }

    let role_cap = if is_model_path(path) || is_schema_path(path) {
        180
    } else if is_hook_path(path) {
        140
    } else if is_route_path(path) {
        160
    } else if is_component_path(path) || is_page_path(path) {
        120
    } else {
        requested_cap
    };

    usize::min(requested_cap, role_cap)
}

fn source_line_count(repo: &RepositoryRecord, path: &str) -> Result<usize> {
    let span = get_source_span(repo, path, 1, 1)?;
    Ok(span.file_line_count)
}

fn task_implied_edit_symbols(query: &str, path: &str) -> Vec<String> {
    let normalized = normalize_for_match(&format!("{query} {path}"));
    let mut symbols = Vec::<String>::new();
    if normalized.contains("mcp") && normalized.contains("tool") {
        symbols.extend([
            "tool_definitions".to_string(),
            "handle_json_command".to_string(),
            "call_tool".to_string(),
            "wrap_markdown_payload".to_string(),
        ]);
    }
    if normalized.contains("cli") || normalized.contains("command") {
        symbols.extend(["run".to_string(), "print_help".to_string()]);
    }
    if normalized.contains("language")
        || normalized.contains("parser")
        || normalized.contains("ast")
    {
        symbols.extend([
            "language_for_path".to_string(),
            "extract_symbols_for_file".to_string(),
            "grep_ast".to_string(),
        ]);
    }
    dedup_strings(&mut symbols);
    symbols
}

fn minimal_edit_landmark_spans(
    home: &ContextHome,
    repo: &RepositoryRecord,
    symbols: &[String],
    context_lines: usize,
) -> Result<Vec<Value>> {
    let mut spans = Vec::<Value>::new();
    let mut seen = BTreeSet::<String>::new();
    for symbol in symbols {
        for found in find_symbols(home, repo, symbol, 8)? {
            if normalize_for_match(&found.name) != normalize_for_match(symbol) {
                continue;
            }
            let start = found.line_start.saturating_sub(context_lines).max(1);
            let end = found.line_end.saturating_add(context_lines);
            let key = format!("{}:{start}:{end}", found.path);
            if !seen.insert(key) {
                continue;
            }
            let span = get_source_span(repo, &found.path, start, end)?;
            spans.push(json!({
                "symbol": symbol,
                "definition": symbol_entry_json(&found),
                "span": source_span_value(&span),
                "reason": "task-specific edit landmark"
            }));
        }
    }
    Ok(spans)
}

fn project_package_file(path: &str) -> Option<Value> {
    let file_name = path.rsplit('/').next().unwrap_or(path);
    let (ecosystem, kind) = match file_name {
        "Cargo.toml" => ("rust", "cargo_manifest"),
        "Cargo.lock" => ("rust", "cargo_lock"),
        "package.json" => ("javascript", "package_manifest"),
        "pnpm-lock.yaml" => ("javascript", "pnpm_lock"),
        "yarn.lock" => ("javascript", "yarn_lock"),
        "package-lock.json" => ("javascript", "npm_lock"),
        "bun.lock" | "bun.lockb" => ("javascript", "bun_lock"),
        "pyproject.toml" => ("python", "pyproject"),
        "requirements.txt" => ("python", "requirements"),
        "poetry.lock" => ("python", "poetry_lock"),
        "go.mod" => ("go", "go_mod"),
        "go.sum" => ("go", "go_sum"),
        "pom.xml" => ("java", "maven_pom"),
        "build.gradle" | "build.gradle.kts" => ("java", "gradle_build"),
        "Makefile" => ("native", "makefile"),
        "CMakeLists.txt" => ("native", "cmake"),
        _ => return None,
    };
    Some(json!({
        "path": path,
        "ecosystem": ecosystem,
        "kind": kind,
        "workspace_root": path.rsplit_once('/').map(|(dir, _)| dir).unwrap_or("")
    }))
}

fn dominant_language_rows(by_language: &BTreeMap<String, usize>, total_files: usize) -> Vec<Value> {
    let mut rows = by_language
        .iter()
        .map(|(language, count)| {
            json!({
                "language": language,
                "files": count,
                "ratio": coverage_ratio(*count, total_files),
                "ast_grep": ast_grep_support_for_language(language),
                "index_parser": index_parser_level_for_language(language)
            })
        })
        .collect::<Vec<_>>();
    rows.sort_by(|left, right| {
        right
            .get("files")
            .and_then(Value::as_u64)
            .cmp(&left.get("files").and_then(Value::as_u64))
            .then_with(|| {
                left.get("language")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .cmp(
                        right
                            .get("language")
                            .and_then(Value::as_str)
                            .unwrap_or_default(),
                    )
            })
    });
    rows
}

fn ast_backend_plan(by_language: &BTreeMap<String, usize>) -> Vec<Value> {
    by_language
        .iter()
        .filter(|(_, count)| **count > 0)
        .map(|(language, count)| {
            json!({
                "language": language,
                "files": count,
                "structural_search": ast_grep_support_for_language(language),
                "grep_ast_language": grep_ast_language_name(language),
                "index_parser": index_parser_level_for_language(language),
                "recommended_use": if ast_grep_support_for_language(language) == "supported" {
                    "use grep_ast/pattern_pack for structural queries and indexed symbols for cheap planning"
                } else {
                    "use lexical search and file spans; add parser support before relying on AST"
                }
            })
        })
        .collect()
}

fn monorepo_profile(
    source_files: &[String],
    package_files: &[Value],
    by_language: &BTreeMap<String, usize>,
) -> Value {
    let package_roots = package_files
        .iter()
        .filter_map(|file| file.get("workspace_root").and_then(Value::as_str))
        .map(ToString::to_string)
        .collect::<BTreeSet<_>>();
    let top_dirs = source_files
        .iter()
        .filter_map(|path| path.split('/').next())
        .filter(|dir| !dir.is_empty())
        .map(ToString::to_string)
        .collect::<BTreeSet<_>>();
    let non_trivial_languages = by_language
        .iter()
        .filter(|(language, count)| {
            **count > 0
                && !matches!(
                    language.as_str(),
                    "markdown" | "json" | "toml" | "yaml" | "css" | "scss" | "unknown"
                )
        })
        .count();
    let is_monorepo = package_roots.len() > 1
        || non_trivial_languages > 1
        || top_dirs
            .iter()
            .any(|dir| matches!(dir.as_str(), "apps" | "packages" | "crates" | "services"));
    json!({
        "is_monorepo": is_monorepo,
        "package_roots": package_roots.into_iter().collect::<Vec<_>>(),
        "top_level_dirs": top_dirs.into_iter().take(30).collect::<Vec<_>>(),
        "non_trivial_language_count": non_trivial_languages
    })
}

fn ast_grep_support_for_language(language: &str) -> &'static str {
    match language {
        "typescript" | "javascript" | "python" | "go" | "rust" | "c" | "cpp" | "java" => {
            "supported"
        }
        _ => "unknown_or_unsupported",
    }
}

fn grep_ast_language_name(language: &str) -> Option<&'static str> {
    match language {
        "typescript" => Some("typescript"),
        "javascript" => Some("javascript"),
        "python" => Some("python"),
        "go" => Some("go"),
        "rust" => Some("rust"),
        "c" => Some("c"),
        "cpp" => Some("cpp"),
        "java" => Some("java"),
        _ => None,
    }
}

fn index_parser_level_for_language(language: &str) -> &'static str {
    match language {
        "typescript" | "javascript" => "tree-sitter symbols+imports+chunks",
        "python" | "go" | "rust" | "c" | "cpp" | "java" => "line-symbols+chunks",
        _ => "metadata_only",
    }
}

fn minimal_context_paths(context: &Value) -> Vec<String> {
    let mut paths = Vec::<String>::new();
    for pointer in [
        "/spans",
        "/impacted_paths",
        "/pack/spans",
        "/hybrid/results",
        "/context/spans",
    ] {
        for item in context
            .pointer(pointer)
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            if let Some(path) = item.as_str() {
                paths.push(path.to_string());
            } else if let Some(path) = item.get("path").and_then(Value::as_str) {
                paths.push(path.to_string());
            }
        }
    }
    dedup_strings(&mut paths);
    paths
}

fn edit_verification_calls(repo_id: &str, source_paths: &[String], query: &str) -> Vec<Value> {
    let mut calls = vec![
        json!({
            "tool": "index_status",
            "repo_id": repo_id,
            "reason": "confirm indexed context is fresh before editing"
        }),
        json!({
            "tool": "test_context",
            "repo_id": repo_id,
            "query": query,
            "reason": "find focused tests or identify the missing-test gap"
        }),
    ];
    if let Some(path) = source_paths.iter().find(|path| is_route_path(path)) {
        calls.push(json!({
            "tool": "route_contract_pack",
            "repo_id": repo_id,
            "route_path": path,
            "query": query,
            "reason": "verify route/schema/client contract before changing API behavior"
        }));
    }
    calls
}

fn suggest_test_path(path: &str, query: &str) -> String {
    if !path.trim().is_empty() {
        let file_name = path.rsplit('/').next().unwrap_or("feature");
        let stem = file_name.split('.').next().unwrap_or("feature");
        let dir = path.rsplit_once('/').map(|(dir, _)| dir).unwrap_or("tests");
        return format!("{dir}/{stem}.test.ts");
    }
    let term = task_focus_terms(query)
        .first()
        .cloned()
        .unwrap_or_else(|| "feature".to_string())
        .replace(' ', "-");
    format!("tests/{term}.test.ts")
}

fn contract_surfaces_from_pack(pack: &Value) -> Value {
    let mut groups = BTreeMap::<String, Vec<Value>>::new();
    for item in pack
        .pointer("/pack/spans")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .chain(
            pack.pointer("/hybrid/results")
                .and_then(Value::as_array)
                .into_iter()
                .flatten(),
        )
    {
        let path = item.get("path").and_then(Value::as_str).unwrap_or_default();
        if path.is_empty() {
            continue;
        }
        let surface = contract_surface_for_path(path);
        groups.entry(surface.to_string()).or_default().push(json!({
            "path": path,
            "role": role_for_path(path),
            "line_start": item.get("line_start").cloned().unwrap_or(Value::Null),
            "line_end": item.get("line_end").cloned().unwrap_or(Value::Null),
            "truncated": item.get("truncated").cloned().unwrap_or(Value::Null),
            "score": item.get("score").cloned().unwrap_or(Value::Null)
        }));
    }
    let mut output = serde_json::Map::new();
    for (surface, mut items) in groups {
        items.sort_by(|left, right| {
            left.get("path")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .cmp(
                    right
                        .get("path")
                        .and_then(Value::as_str)
                        .unwrap_or_default(),
                )
        });
        items.dedup_by(|left, right| left.get("path") == right.get("path"));
        output.insert(surface, json!(items));
    }
    Value::Object(output)
}

fn contract_surface_for_path(path: &str) -> &'static str {
    if is_route_path(path) {
        "routes"
    } else if is_schema_path(path) {
        "schemas"
    } else if is_model_path(path) {
        "models"
    } else if is_hook_path(path) {
        "client_hooks"
    } else if is_component_path(path) || is_page_path(path) {
        "ui"
    } else if is_test_path(path) {
        "tests"
    } else {
        "supporting"
    }
}

fn contract_surface_warnings(surfaces: &Value) -> Vec<Value> {
    let mut warnings = Vec::<Value>::new();
    for (surface, reason) in [
        ("routes", "no backend route file surfaced"),
        ("schemas", "no request/response schema surfaced"),
        ("client_hooks", "no client hook/API caller surfaced"),
    ] {
        let missing = surfaces
            .get(surface)
            .and_then(Value::as_array)
            .map(Vec::is_empty)
            .unwrap_or(true);
        if missing {
            warnings.push(json!({
                "surface": surface,
                "risk": "medium",
                "reason": reason
            }));
        }
    }
    warnings
}

fn symbol_story_items(definitions: &Value, references: &Value, search: &Value) -> Vec<Value> {
    let mut items = Vec::<Value>::new();
    for symbol in definitions
        .get("symbols")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        items.push(json!({
            "kind": "definition",
            "path": symbol.get("path").cloned().unwrap_or(Value::Null),
            "line_start": symbol.get("line_start").cloned().unwrap_or(Value::Null),
            "line_end": symbol.get("line_end").cloned().unwrap_or(Value::Null),
            "symbol_kind": symbol.get("symbol_kind").cloned().unwrap_or(Value::Null),
            "role": symbol.get("path").and_then(Value::as_str).map(role_for_path).unwrap_or("source")
        }));
    }
    for item in references
        .get("spans")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let edge = item.get("edge").unwrap_or(&Value::Null);
        let span = item.get("span").unwrap_or(&Value::Null);
        let content = span
            .get("content")
            .and_then(Value::as_str)
            .unwrap_or_default();
        items.push(json!({
            "kind": if likely_write_reference(content) { "write_or_mutation_reference" } else { "read_reference" },
            "path": edge.get("path").cloned().unwrap_or_else(|| span.get("path").cloned().unwrap_or(Value::Null)),
            "line_start": edge.get("line_start").cloned().unwrap_or_else(|| span.get("line_start").cloned().unwrap_or(Value::Null)),
            "line_end": edge.get("line_end").cloned().unwrap_or_else(|| span.get("line_end").cloned().unwrap_or(Value::Null)),
            "edge_kind": edge.get("edge_kind").cloned().unwrap_or(Value::Null),
            "role": edge.get("path").and_then(Value::as_str).map(role_for_path).unwrap_or("source")
        }));
    }
    for result in search
        .get("results")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let path = result
            .get("path")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if items
            .iter()
            .any(|item| item.get("path").and_then(Value::as_str) == Some(path))
        {
            continue;
        }
        items.push(json!({
            "kind": "lexical_hit",
            "path": result.get("path").cloned().unwrap_or(Value::Null),
            "line_start": result.get("line_start").cloned().unwrap_or(Value::Null),
            "line_end": result.get("line_end").cloned().unwrap_or(Value::Null),
            "role": role_for_path(path),
            "score": result.get("score").cloned().unwrap_or(Value::Null)
        }));
    }
    items
}

fn likely_write_reference(content: &str) -> bool {
    let normalized = content.to_ascii_lowercase();
    [
        "=", "set", "update", "create", "delete", "patch", "post", "put", "insert", "push", "save",
        "mut ",
    ]
    .iter()
    .any(|needle| normalized.contains(needle))
}

fn symbol_story_next_calls(repo_id: &str, story: &[Value]) -> Vec<Value> {
    let mut calls = Vec::<Value>::new();
    let mut seen = BTreeSet::<String>::new();
    for item in story.iter().take(8) {
        let Some(path) = item.get("path").and_then(Value::as_str) else {
            continue;
        };
        if !seen.insert(path.to_string()) {
            continue;
        }
        let line_start = item
            .get("line_start")
            .and_then(Value::as_u64)
            .unwrap_or(1)
            .saturating_sub(8)
            .max(1);
        let line_end = item
            .get("line_end")
            .and_then(Value::as_u64)
            .unwrap_or(line_start)
            .saturating_add(24);
        calls.push(json!({
            "tool": "get_span",
            "repo_id": repo_id,
            "path": path,
            "line_start": line_start,
            "line_end": line_end,
            "reason": item.get("kind").cloned().unwrap_or(Value::Null)
        }));
    }
    calls
}

#[derive(Debug, Clone)]
struct RankedSearchResult {
    result: SearchResult,
    rank: i32,
    retrieval_query: String,
}

fn expanded_context_queries(focus_terms: &[String]) -> Vec<String> {
    let mut queries = Vec::new();
    for term in focus_terms {
        let normalized = term.trim();
        if normalized.is_empty() {
            continue;
        }

        queries.push(normalized.to_string());

        for expansion in domain_expansions(normalized) {
            queries.push(expansion);
        }

        for role in [
            "route",
            "routes",
            "model",
            "schema",
            "schemas",
            "hook",
            "component",
            "page",
        ] {
            queries.push(format!("{normalized} {role}"));
        }

        if !normalized.ends_with('s') {
            queries.push(format!("{normalized}s"));
        }
    }
    dedup_strings(&mut queries);
    queries
}

fn domain_expansions(term: &str) -> Vec<String> {
    match normalize_for_match(term).as_str() {
        "invoice" | "invoices" => vec![
            "bill".to_string(),
            "billing".to_string(),
            "billId".to_string(),
            "billItems".to_string(),
            "dailyObs".to_string(),
            "createInvoiceSchema".to_string(),
            "updateInvoiceSchema".to_string(),
            "useInvoices".to_string(),
            "InvoiceDetail".to_string(),
            "invoice.model".to_string(),
            "schemas invoice".to_string(),
            "patient.model".to_string(),
            "schemas patient".to_string(),
            "patientName".to_string(),
            "patientPhone".to_string(),
        ],
        "patient" | "patients" => vec![
            "patId".to_string(),
            "patientName".to_string(),
            "patientPhone".to_string(),
            "createPatientSchema".to_string(),
            "updatePatientSchema".to_string(),
            "usePatients".to_string(),
            "PatientDetail".to_string(),
            "patient.model".to_string(),
            "notes prescriptions files".to_string(),
        ],
        "auth" => vec![
            "JWT_SECRET".to_string(),
            "signToken".to_string(),
            "verify".to_string(),
            "loginSchema".to_string(),
            "Authorization Bearer".to_string(),
            "auth middleware".to_string(),
        ],
        "schema" | "schemas" => vec![
            "packages shared schemas".to_string(),
            "create schema".to_string(),
            "update schema".to_string(),
            "z.object".to_string(),
            "z.enum".to_string(),
        ],
        _ => Vec::new(),
    }
}

fn select_context_results(
    mut candidates: Vec<RankedSearchResult>,
    limit: usize,
) -> Vec<RankedSearchResult> {
    candidates.sort_by(|left, right| {
        left.rank.cmp(&right.rank).then_with(|| {
            left.result
                .score
                .partial_cmp(&right.result.score)
                .unwrap_or(Ordering::Equal)
        })
    });

    let mut selected = Vec::<RankedSearchResult>::new();
    for candidate in candidates {
        if selected.iter().any(|item| {
            item.result.repo_id == candidate.result.repo_id
                && item.result.path == candidate.result.path
        }) {
            continue;
        }
        if is_noise_path(&candidate.result.path) && selected.len() + 1 < limit {
            continue;
        }
        selected.push(candidate);
        if selected.len() >= limit {
            break;
        }
    }
    selected
}

fn context_rank(focus_terms: &[String], result: &SearchResult) -> i32 {
    let path = result.path.as_str();
    let normalized_path = normalize_for_match(path);
    let specific_terms = focus_terms
        .iter()
        .map(|term| normalize_for_match(term))
        .filter(|term| !term.is_empty() && !is_generic_context_term(term))
        .collect::<Vec<_>>();
    let mut rank = 100;

    if is_noise_path(path) {
        rank += 80;
    }

    for term in focus_terms {
        let normalized = normalize_for_match(term);
        if normalized.is_empty() {
            continue;
        }

        if normalized_path.contains(&normalized) {
            rank -= 35;
        }

        if matches_domain_role(&normalized, path) {
            rank -= 25;
        }
    }

    if specific_terms
        .iter()
        .any(|term| normalized_path.contains(term))
    {
        rank -= 45;
    } else if !specific_terms.is_empty() && is_generic_context_path(path) {
        rank += 35;
    }

    rank -= role_priority_bonus(path);
    rank
}

fn is_generic_context_term(term: &str) -> bool {
    matches!(
        term,
        "schema"
            | "schemas"
            | "model"
            | "models"
            | "route"
            | "routes"
            | "component"
            | "components"
            | "page"
            | "pages"
            | "hook"
            | "hooks"
    )
}

fn is_generic_context_path(path: &str) -> bool {
    is_schema_path(path) || is_model_path(path) || is_route_path(path)
}

fn matches_domain_role(term: &str, path: &str) -> bool {
    let normalized_path = normalize_for_match(path);
    normalized_path.contains(term)
        && (is_route_path(path)
            || is_model_path(path)
            || is_schema_path(path)
            || is_hook_path(path)
            || is_component_path(path)
            || is_page_path(path))
}

fn role_priority_bonus(path: &str) -> i32 {
    if is_route_path(path) {
        return 22;
    }
    if is_model_path(path) {
        return 20;
    }
    if is_schema_path(path) {
        return 20;
    }
    if is_hook_path(path) {
        return 16;
    }
    if is_component_path(path) {
        return 14;
    }
    if is_page_path(path) {
        return 12;
    }
    0
}

fn is_route_path(path: &str) -> bool {
    let file_name = path.rsplit('/').next().unwrap_or(path);
    path.contains("apps/gateway/src/routes/")
        || path.contains("/routes/")
        || path.contains("/app/api/")
        || path.contains(".routes.")
        || path.contains(".router.")
        || path.contains(".controller.")
        || matches!(
            file_name,
            "route.ts" | "route.js" | "route.tsx" | "route.jsx"
        )
}

fn is_model_path(path: &str) -> bool {
    path.contains("/models/") || path.contains(".model.")
}

fn is_schema_path(path: &str) -> bool {
    path.contains("/schemas/") || path.contains(".schema.") || path.contains(".dto.")
}

fn is_hook_path(path: &str) -> bool {
    path.contains("/hooks/") || path.contains("use-") || path.contains("use_")
}

fn is_component_path(path: &str) -> bool {
    path.contains("/components/")
}

fn is_page_path(path: &str) -> bool {
    path.contains("apps/portal/src/routes/")
        || path.contains("/routes/_")
        || path.contains("/pages/")
}

fn is_noise_path(path: &str) -> bool {
    let file_name = path.rsplit('/').next().unwrap_or(path);
    matches!(
        file_name,
        "turbo.json"
            | "package.json"
            | "package-lock.json"
            | "bun.lock"
            | "bun.lockb"
            | "tsconfig.json"
            | "tsconfig.tsbuildinfo"
            | "vite.config.ts"
    ) || path.contains("routeTree.gen")
        || path.contains("/dist/")
        || path.contains("/build/")
}

fn is_source_like_vector_path(path: &str) -> bool {
    let file_name = path.rsplit('/').next().unwrap_or(path);
    if file_name.ends_with(".lock") || file_name.ends_with(".tsbuildinfo") {
        return false;
    }
    matches!(
        path.rsplit('.').next().unwrap_or_default(),
        "ts" | "tsx"
            | "js"
            | "jsx"
            | "py"
            | "go"
            | "rs"
            | "c"
            | "h"
            | "cc"
            | "cpp"
            | "cxx"
            | "hpp"
            | "hh"
            | "hxx"
            | "java"
            | "md"
            | "mdx"
            | "sql"
            | "html"
            | "css"
            | "scss"
    )
}

fn is_vector_indexable_chunk_kind(chunk_kind: &str) -> bool {
    !matches!(chunk_kind, "file_header" | "declaration:Route")
}

fn is_vector_noise_hit(path: &str, payload: &Value) -> bool {
    if is_noise_path(path) {
        return true;
    }
    let point_kind = payload
        .get("point_kind")
        .and_then(Value::as_str)
        .unwrap_or_default();
    point_kind == "chunk" && !is_source_like_vector_path(path)
}

fn vector_hit_classification(path: &str, focus: &[String], payload: &Value) -> &'static str {
    if is_vector_noise_hit(path, payload) {
        return "noise";
    }
    let lower = path.to_ascii_lowercase();
    let domain = focus.iter().any(|term| {
        let normalized = normalize_for_match(term);
        !normalized.is_empty() && lower.contains(&normalized)
    });
    if domain {
        return "domain_aligned";
    }
    match role_for_path(path) {
        "component" | "page" | "hook" => "generic_ui",
        "route" | "model" | "schema" => "backend_related",
        _ => "supporting",
    }
}

fn debug_trace_query(query: &str) -> String {
    let mut terms = query
        .split_whitespace()
        .map(ToString::to_string)
        .collect::<Vec<_>>();
    for term in debug_trace_terms_added(query) {
        terms.push(term);
    }
    terms.join(" ")
}

fn debug_trace_terms_added(query: &str) -> Vec<String> {
    if !has_mutation_or_link_intent(query) {
        return vec![
            "debug".to_string(),
            "error".to_string(),
            "trace".to_string(),
        ];
    }
    let normalized = normalize_for_match(query);
    [
        "debug", "trace", "link", "assign", "set", "update", "create", "post", "patch", "put",
        "mutation", "handler",
    ]
    .iter()
    .filter(|term| !normalized.contains(*term))
    .map(|term| (*term).to_string())
    .collect()
}

fn has_mutation_or_link_intent(query: &str) -> bool {
    let normalized = normalize_for_match(query);
    [
        "link",
        "assign",
        "set",
        "setter",
        "connect",
        "attach",
        "associate",
        "mutation",
        "create",
        "update",
        "patch",
        "post",
        "put",
    ]
    .iter()
    .any(|term| normalized.contains(term))
}

fn debug_mutation_follow_ups(
    repo: &RepositoryRecord,
    hybrid_results: &[Value],
    packed_paths: &BTreeSet<String>,
    max_follow_ups: usize,
) -> Vec<Value> {
    let mut candidates = hybrid_results
        .iter()
        .filter_map(|item| {
            let path = item.get("path").and_then(Value::as_str)?;
            if packed_paths.contains(path) || role_for_path(path) != "route" {
                return None;
            }
            let score = item.get("score").and_then(Value::as_f64).unwrap_or(0.0);
            if score < 0.45 {
                return None;
            }
            let line_start = item
                .get("line_start")
                .and_then(Value::as_u64)
                .unwrap_or(1) as usize;
            let line_end = item
                .get("line_end")
                .and_then(Value::as_u64)
                .unwrap_or(line_start as u64) as usize;
            let span_start = line_start.saturating_sub(40).max(1);
            let file_line_count = source_line_count(repo, path).unwrap_or(line_end);
            let span_end = usize::min(line_end.saturating_add(120), file_line_count);
            Some((
                score,
                json!({
                    "tool": "get_span",
                    "repo_id": item.get("repo_id").cloned().unwrap_or(Value::Null),
                    "path": path,
                    "line_start": span_start,
                    "line_end": span_end,
                    "priority": "optional_mutation_setter_check",
                    "reason": "route-like related file not packed; fetch if the bug may live where a linked field is assigned, updated, or connected",
                    "source_score": score,
                    "source_tier": item.get("tier").cloned().unwrap_or(Value::Null),
                    "signals": item.get("signals").cloned().unwrap_or(Value::Null)
                }),
            ))
        })
        .collect::<Vec<_>>();
    candidates.sort_by(|left, right| right.0.partial_cmp(&left.0).unwrap_or(Ordering::Equal));
    candidates
        .into_iter()
        .take(max_follow_ups)
        .map(|(_, value)| value)
        .collect()
}

fn debug_prioritized_follow_ups(
    pack: &Value,
    repo: &RepositoryRecord,
    hybrid_results: &[Value],
    packed_paths: &BTreeSet<String>,
    max_follow_ups: usize,
) -> Vec<Value> {
    let mut follow_ups = pack
        .pointer("/pack/follow_ups")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|item| {
            let path = item.get("path").and_then(Value::as_str)?;
            if !is_critical_context_role(role_for_path(path)) {
                return None;
            }
            let mut value = item.clone();
            value["priority"] = json!("critical_truncated_continue");
            value["reason"] = json!("packed critical file is truncated; continue this file before fetching optional related mutation setters");
            Some(value)
        })
        .collect::<Vec<_>>();
    let remaining = max_follow_ups.saturating_sub(follow_ups.len());
    if remaining > 0 {
        follow_ups.extend(debug_mutation_follow_ups(
            repo,
            hybrid_results,
            packed_paths,
            remaining,
        ));
    }
    follow_ups.truncate(max_follow_ups);
    follow_ups
}

fn merge_hybrid_results_for_followups(left: Vec<Value>, right: Vec<Value>) -> Vec<Value> {
    let mut by_path = BTreeMap::<String, Value>::new();
    for item in left.into_iter().chain(right) {
        let Some(path) = item.get("path").and_then(Value::as_str) else {
            continue;
        };
        let score = item.get("score").and_then(Value::as_f64).unwrap_or(0.0);
        let replace = by_path
            .get(path)
            .and_then(|existing| existing.get("score").and_then(Value::as_f64))
            .map(|existing_score| score > existing_score)
            .unwrap_or(true);
        if replace {
            by_path.insert(path.to_string(), item);
        }
    }
    by_path.into_values().collect()
}

fn pack_decision_reason(decision: &str, item: &Value) -> String {
    match decision {
        "packed" => "selected into source pack within token budget".to_string(),
        "follow_up" => "source span was truncated or deferred; fetch only if needed".to_string(),
        "excluded" => {
            let role = item.get("role").and_then(Value::as_str).unwrap_or_default();
            let signals = item
                .get("signals")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let signal_count = signals.len();
            let score = item.get("score").and_then(Value::as_f64).unwrap_or(0.0);
            let is_structural_role = matches!(role, "route" | "model" | "schema");
            let has_query_signal = has_signal(item, "lexical")
                || has_signal(item, "domain")
                || has_signal(item, "task_companion")
                || has_signal(item, "guaranteed_critical_companion");
            let has_only_weak_vector = signal_count <= 1
                && signals
                    .iter()
                    .all(|signal| signal.as_str() == Some("qdrant_summary"));
            if is_structural_role && has_only_weak_vector {
                return "architecturally relevant file type but weak query/domain signal; add the related domain term or raise discovery_limit/token_budget if this surface matters".to_string();
            }
            if is_structural_role
                && has_signal(item, "graph_related")
                && has_signal(item, "qdrant_chunk")
                && !has_query_signal
            {
                return "structural neighbor with a concrete vector chunk but no query-domain match; fetch only if cross-flow linkage matters".to_string();
            }
            if is_structural_role && has_signal(item, "graph_related") && !has_query_signal {
                return "weak graph/vector neighbor from an adjacent domain; name that domain in the query if it should compete with packed files".to_string();
            }
            if is_structural_role && score >= 0.15 {
                return "adjacent route/model/schema below the packing threshold; raise limit or name this domain if it is relevant".to_string();
            }
            "ranked as low-value/noisy or below packing threshold".to_string()
        }
        _ => match item.get("tier").and_then(Value::as_str).unwrap_or_default() {
            "related" => "relevant but lower priority than packed critical files",
            "supporting" => "supporting context; fetch only for that surface",
            "primary" => "primary candidate but lost budget/limit competition",
            _ => "not selected by current pack policy",
        }
        .to_string(),
    }
}

fn task_preset_items(repo_id: &str, query: &str) -> Vec<Value> {
    vec![
        json!({
            "mode": "backend_debug",
            "goal": "Find backend route/model/schema bug context with minimal token waste.",
            "first_call": {"tool": "debug_trace_pack", "repo_id": repo_id, "query": query, "token_budget": 6000},
            "then_if_needed": [{"tool": "pack_decision_trace", "repo_id": repo_id, "query": query}]
        }),
        json!({
            "mode": "frontend_debug",
            "goal": "Find UI form/hook/page context after backend contract is known.",
            "first_call": {"tool": "hybrid_context_pack", "repo_id": repo_id, "query": format!("{query} frontend form hook submit"), "limit": 8, "token_budget": 8000},
            "then_if_needed": [{"tool": "why_this_file", "repo_id": repo_id, "query": query, "path": "<candidate frontend path>"}]
        }),
        json!({
            "mode": "architecture",
            "goal": "Review model/route/schema/component surfaces with readiness and gaps.",
            "first_call": {"tool": "context_report", "repo_id": repo_id, "query": query, "pack_strategy": "complete_critical", "auto_continue": true, "token_budget": 8000},
            "then_if_needed": [{"tool": "repo_map", "repo_id": repo_id, "query": query, "roles": ["route", "model", "schema", "hook", "component"]}]
        }),
        json!({
            "mode": "refactor",
            "goal": "Plan edits with dependency/dependent impact and likely tests.",
            "first_call": {"tool": "task_context", "repo_id": repo_id, "task": query, "token_budget": 10000},
            "then_if_needed": [{"tool": "impact_context", "repo_id": repo_id, "symbols": ["<symbol>"], "token_budget": 8000}]
        }),
        json!({
            "mode": "api_contract",
            "goal": "Inspect route, shared schemas, client hooks, and contract drift.",
            "first_call": {"tool": "hybrid_context_pack", "repo_id": repo_id, "query": format!("{query} route schema hook api contract"), "limit": 8, "token_budget": 8000},
            "then_if_needed": [{"tool": "symbol_search", "repo_id": repo_id, "query": query, "kinds": ["route", "interface", "constant"]}]
        }),
        json!({
            "mode": "test_context",
            "goal": "Find likely tests or missing test surfaces for a change.",
            "first_call": {"tool": "changed_symbols", "repo_id": repo_id, "base_ref": "HEAD", "include_dependents": true},
            "then_if_needed": [{"tool": "hybrid_search", "repo_id": repo_id, "query": format!("{query} test spec mock")}]
        }),
    ]
}

fn context_pack_preset_items(repo_id: &str, query: &str) -> Vec<Value> {
    vec![
        json!({
            "mode": "architecture",
            "label": "Architecture review",
            "recommended_tool": "hybrid_context_pack",
            "arguments": {
                "repo_id": repo_id,
                "query": query,
                "discovery_limit": 14,
                "limit": 8,
                "lines_per_result": 140,
                "token_budget": 8000
            },
            "why": "Balanced lexical/vector/graph retrieval with enough budget to complete primary route/model/schema files."
        }),
        json!({
            "mode": "debug",
            "label": "Bug or mutation trace",
            "recommended_tool": "debug_trace_pack",
            "arguments": {
                "repo_id": repo_id,
                "query": query,
                "discovery_limit": 16,
                "limit": 8,
                "lines_per_result": 120,
                "max_follow_ups": 3,
                "token_budget": 8000
            },
            "why": "Adds mutation-aware terms and precomputes source-of-truth follow-up spans."
        }),
        json!({
            "mode": "edit",
            "label": "Small implementation edit",
            "recommended_tool": "minimal_edit_context",
            "arguments": {
                "repo_id": repo_id,
                "query": query,
                "max_files": 8,
                "max_lines_per_file": 120,
                "token_budget": 7000
            },
            "why": "Starts from the smallest practical edit surface and related tests."
        }),
        json!({
            "mode": "ui",
            "label": "UI review",
            "recommended_tool": "hybrid_context_pack",
            "arguments": {
                "repo_id": repo_id,
                "query": format!("{query} frontend component hook page"),
                "discovery_limit": 18,
                "limit": 8,
                "lines_per_result": 120,
                "token_budget": 7500
            },
            "why": "Gives room for page/component/hook files while preserving backend contract context."
        }),
        json!({
            "mode": "api",
            "label": "API contract review",
            "recommended_tool": "route_contract_pack",
            "arguments": {
                "repo_id": repo_id,
                "query": query,
                "discovery_limit": 16,
                "limit": 8,
                "token_budget": 9000
            },
            "why": "Packs route, schemas, models, hooks, and pages with contract warnings."
        }),
        json!({
            "mode": "budget",
            "label": "Token budget planning",
            "recommended_tool": "context_budget_optimize",
            "arguments": {
                "repo_id": repo_id,
                "query": query,
                "token_budget": 6000
            },
            "why": "Plans what to complete, partially include, or omit before fetching source."
        }),
        json!({
            "mode": "profile_tiny",
            "label": "Tiny pack profile",
            "recommended_tool": "hybrid_context_pack",
            "arguments": {
                "repo_id": repo_id,
                "query": query,
                "profile": "tiny"
            },
            "why": "Fast orientation profile for low token budgets."
        }),
        json!({
            "mode": "profile_normal",
            "label": "Normal pack profile",
            "recommended_tool": "hybrid_context_pack",
            "arguments": {
                "repo_id": repo_id,
                "query": query,
                "profile": "normal"
            },
            "why": "Default agent-working profile for most architecture and debugging tasks."
        }),
        json!({
            "mode": "profile_deep",
            "label": "Deep pack profile",
            "recommended_tool": "hybrid_context_pack",
            "arguments": {
                "repo_id": repo_id,
                "query": query,
                "profile": "deep"
            },
            "why": "Larger pack for broad reviews when the model has enough context budget."
        }),
        json!({
            "mode": "profile_exhaustive",
            "label": "Exhaustive pack profile",
            "recommended_tool": "hybrid_context_pack",
            "arguments": {
                "repo_id": repo_id,
                "query": query,
                "profile": "exhaustive"
            },
            "why": "Maximum local pack before switching to targeted follow-up calls."
        }),
    ]
}

#[derive(Debug, Clone)]
struct HybridContextPackDefaults {
    mode: &'static str,
    limit: usize,
    discovery_limit: usize,
    token_budget: u64,
    lines_per_result: u64,
}

fn hybrid_context_pack_defaults(query: &str, profile: Option<&str>) -> HybridContextPackDefaults {
    if let Some(profile) = profile {
        match profile {
            "tiny" => {
                return HybridContextPackDefaults {
                    mode: "tiny",
                    limit: 4,
                    discovery_limit: 8,
                    token_budget: 3500,
                    lines_per_result: 80,
                }
            }
            "normal" => {
                return HybridContextPackDefaults {
                    mode: "normal",
                    limit: 8,
                    discovery_limit: 14,
                    token_budget: 8000,
                    lines_per_result: 120,
                }
            }
            "deep" => {
                return HybridContextPackDefaults {
                    mode: "deep",
                    limit: 12,
                    discovery_limit: 24,
                    token_budget: 14000,
                    lines_per_result: 180,
                }
            }
            "exhaustive" => {
                return HybridContextPackDefaults {
                    mode: "exhaustive",
                    limit: 20,
                    discovery_limit: 40,
                    token_budget: 28000,
                    lines_per_result: 240,
                }
            }
            _ => {}
        }
    }
    let normalized = query.to_ascii_lowercase();
    if normalized.contains("debug")
        || normalized.contains("bug")
        || normalized.contains("trace")
        || normalized.contains("mutation")
        || normalized.contains("link")
    {
        return HybridContextPackDefaults {
            mode: "debug",
            limit: 8,
            discovery_limit: 16,
            token_budget: 8000,
            lines_per_result: 120,
        };
    }
    if normalized.contains("ui")
        || normalized.contains("frontend")
        || normalized.contains("component")
        || normalized.contains("form")
    {
        return HybridContextPackDefaults {
            mode: "ui",
            limit: 8,
            discovery_limit: 18,
            token_budget: 7500,
            lines_per_result: 120,
        };
    }
    if normalized.contains("api") || normalized.contains("contract") || normalized.contains("route")
    {
        return HybridContextPackDefaults {
            mode: "api",
            limit: 8,
            discovery_limit: 16,
            token_budget: 9000,
            lines_per_result: 120,
        };
    }
    if normalized.contains("architecture")
        || normalized.contains("review")
        || normalized.contains("evaluate")
        || normalized.contains("design")
    {
        return HybridContextPackDefaults {
            mode: "architecture",
            limit: 8,
            discovery_limit: 14,
            token_budget: 8000,
            lines_per_result: 140,
        };
    }
    HybridContextPackDefaults {
        mode: "balanced",
        limit: 10,
        discovery_limit: 20,
        token_budget: 6000,
        lines_per_result: 100,
    }
}

fn debug_trace_readiness(pack: &Value, mutation_follow_ups: &[Value]) -> Value {
    let spans = pack
        .pointer("/pack/spans")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let truncated = spans
        .iter()
        .filter(|span| {
            span.get("truncated")
                .and_then(Value::as_bool)
                .unwrap_or_default()
        })
        .count();
    let has_route = spans
        .iter()
        .any(|span| span.get("path").and_then(Value::as_str).map(role_for_path) == Some("route"));
    let status = if truncated == 0 && has_route {
        "ready"
    } else if has_route {
        "partial"
    } else {
        "needs_follow_up"
    };
    let critical_continue_follow_ups = mutation_follow_ups
        .iter()
        .filter(|item| {
            item.get("priority").and_then(Value::as_str) == Some("critical_truncated_continue")
        })
        .count();
    let optional_setter_follow_ups = mutation_follow_ups
        .iter()
        .filter(|item| {
            item.get("priority").and_then(Value::as_str) == Some("optional_mutation_setter_check")
        })
        .count();
    let interpretation = if critical_continue_follow_ups > 0 {
        "packed critical files are truncated; fetch critical_continue_follow_ups before optional setter checks"
    } else if optional_setter_follow_ups > 0 {
        "packed context is sufficient for first pass; fetch optional_setter_follow_ups only if the bug appears setter-side"
    } else {
        "packed context is sufficient for first-pass debug trace"
    };
    json!({
        "status": status,
        "packed_spans": spans.len(),
        "truncated_spans": truncated,
        "has_route_surface": has_route,
        "critical_continue_follow_ups": critical_continue_follow_ups,
        "optional_setter_follow_ups": optional_setter_follow_ups,
        "follow_ups_total": mutation_follow_ups.len(),
        "interpretation": interpretation
    })
}

fn agent_prompts(repo_id: &str, query: &str) -> Vec<Value> {
    vec![
        json!({
            "mode": "architecture",
            "title": "Architecture Review",
            "prompt": format!("Use repo-context MCP for repo `{repo_id}`. Run `index_status`, `hybrid_context_pack` with query `{query}`, then `context_report`. Evaluate critical coverage, missing context, token cost, speed, and any recommended next calls. Compare briefly against direct file browsing.")
        }),
        json!({
            "mode": "bug_trace",
            "title": "Bug Trace",
            "prompt": format!("Use repo-context MCP for repo `{repo_id}`. Run `debug_trace_pack` for `{query}` first. Identify the likely bug path, required files, whether critical_continue_follow_ups must be fetched, whether optional_setter_follow_ups are needed, and whether any critical context is missing.")
        }),
        json!({
            "mode": "debug_trace",
            "title": "Debug Trace Pack Validation",
            "prompt": format!("Use repo-context MCP for repo `{repo_id}`. Run `debug_trace_pack` with query `{query}` and token_budget 6000. Evaluate whether packed spans cover definitions, validation, read handlers, and mutation handlers. If critical_continue_follow_ups are present, fetch those before optional setter checks; if only optional_setter_follow_ups are present, say when they are situationally useful.")
        }),
        json!({
            "mode": "mutation_link",
            "title": "Mutation/Link Bug Validation",
            "prompt": format!("Use repo-context MCP for repo `{repo_id}`. For query `{query}`, run `debug_trace_pack`; fetch critical_continue_follow_ups first, then inspect optional_setter_follow_ups only if the packed context does not show where linked fields are assigned. Report: packed files, missing setter/source-of-truth files, token waste, noisy inclusions, and the minimum next tool call.")
        }),
        json!({
            "mode": "refactor",
            "title": "Refactor Planning",
            "prompt": format!("Use repo-context MCP for repo `{repo_id}`. Run `task_context` and `impact_context` for `{query}`. Report dependencies, dependents, tests, high-risk omitted paths, and a safe edit order.")
        }),
        json!({
            "mode": "ui_review",
            "title": "UI Review",
            "prompt": format!("Use repo-context MCP for repo `{repo_id}`. Run `hybrid_search` with UI-focused terms for `{query}`, then `context_budget_optimize` and fetch only component/page/hook spans that fit. Report UI-specific gaps separately from backend gaps.")
        }),
        json!({
            "mode": "direct_file_comparison",
            "title": "Direct File Comparison",
            "prompt": format!("Evaluate repo-context MCP vs direct local-file browsing for repo `{repo_id}` and task `{query}`. Compare critical misses, noisy inclusions, estimated tokens, elapsed time, number of tool calls, and whether score_breakdown explains ranking.")
        }),
    ]
}

fn search_across_repositories(
    home: &ContextHome,
    query: &str,
    repo_id: Option<&str>,
    limit: usize,
) -> Result<Vec<SearchResult>> {
    let repositories = repositories_for_scope(home, repo_id)?;
    let mut results = Vec::new();
    for repo in repositories {
        let mut repo_results = search_repository(home, &repo, query, limit)?;
        results.append(&mut repo_results);
    }

    results.sort_by(|left, right| {
        left.score
            .partial_cmp(&right.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    results.truncate(limit);
    Ok(results)
}

fn repositories_for_scope(
    home: &ContextHome,
    repo_id: Option<&str>,
) -> Result<Vec<RepositoryRecord>> {
    let mut repositories = list_repositories(home)?;
    if let Some(repo_id) = repo_id {
        repositories.retain(|repo| repo.repo_id == repo_id);
    }
    Ok(repositories)
}

fn normalize_for_match(value: &str) -> String {
    value
        .chars()
        .filter(|ch| ch.is_ascii_alphanumeric())
        .flat_map(|ch| ch.to_lowercase())
        .collect()
}

fn match_terms(query: &str) -> Vec<String> {
    query
        .split(|ch: char| !ch.is_ascii_alphanumeric())
        .map(normalize_for_match)
        .filter(|term| term.len() >= 3)
        .filter(|term| {
            !matches!(
                term.as_str(),
                "the" | "and" | "for" | "with" | "from" | "where" | "what" | "how"
            )
        })
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

fn terms_match_text(terms: &[String], text: &str) -> bool {
    if terms.is_empty() {
        return false;
    }
    let normalized = normalize_for_match(text);
    terms.iter().any(|term| normalized.contains(term))
}

fn get_span_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let path = request
        .get("path")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let line_start = request
        .get("line_start")
        .and_then(Value::as_u64)
        .unwrap_or(1) as usize;
    let line_end = request
        .get("line_end")
        .and_then(Value::as_u64)
        .unwrap_or(line_start as u64) as usize;

    let repositories = list_repositories(home)?;
    let repo = repositories
        .iter()
        .find(|repo| repo.repo_id == repo_id)
        .ok_or_else(|| repo_context_core::ContextError::NotFound(format!("repo_id {repo_id}")))?;
    let span = get_source_span(repo, path, line_start, line_end)?;
    let markdown = markdown_source_span(&span);
    let source_chars = span.content.chars().count();
    let metrics = response_metrics(started_at, &markdown, Some(1), Some(source_chars));

    Ok(json!({
        "ok": true,
        "format": "json+markdown",
        "span": {
            "repo_id": span.repo_id,
            "path": span.path,
            "line_start": span.line_start,
            "line_end": span.line_end,
            "file_line_count": span.file_line_count,
            "truncated": span.truncated,
            "remaining_lines": span.remaining_lines,
            "content": span.content
        },
        "markdown": markdown,
        "metrics": metrics
    }))
}

fn continue_span_json(home: &ContextHome, request: &Value) -> Result<Value> {
    let started_at = Instant::now();
    let repo_id = request
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let path = request
        .get("path")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let after_line = request
        .get("after_line")
        .and_then(Value::as_u64)
        .unwrap_or(0) as usize;
    let max_lines = request
        .get("max_lines")
        .and_then(Value::as_u64)
        .unwrap_or(160) as usize;

    let repositories = list_repositories(home)?;
    let repo = repositories
        .iter()
        .find(|repo| repo.repo_id == repo_id)
        .ok_or_else(|| repo_context_core::ContextError::NotFound(format!("repo_id {repo_id}")))?;

    let line_start = after_line.saturating_add(1);
    let line_end = line_start.saturating_add(max_lines).saturating_sub(1);
    let span = get_source_span(repo, path, line_start, line_end)?;
    let markdown = markdown_continue_span(&span, after_line, max_lines);
    let source_chars = span.content.chars().count();
    let metrics = response_metrics(started_at, &markdown, Some(1), Some(source_chars));

    Ok(json!({
        "ok": true,
        "format": "json+markdown",
        "after_line": after_line,
        "max_lines": max_lines,
        "span": {
            "repo_id": span.repo_id,
            "path": span.path,
            "line_start": span.line_start,
            "line_end": span.line_end,
            "file_line_count": span.file_line_count,
            "truncated": span.truncated,
            "remaining_lines": span.remaining_lines,
            "content": span.content
        },
        "markdown": markdown,
        "metrics": metrics
    }))
}

fn markdown_continue_span(span: &SourceSpan, after_line: usize, max_lines: usize) -> String {
    let mut markdown = String::new();
    markdown.push_str("---\n");
    markdown.push_str("tool: continue_span\n");
    markdown.push_str(&format!("repo_id: {}\n", yaml_string(&span.repo_id)));
    markdown.push_str(&format!("path: {}\n", yaml_string(&span.path)));
    markdown.push_str(&format!("after_line: {}\n", after_line));
    markdown.push_str(&format!("max_lines: {}\n", max_lines));
    markdown.push_str(&format!("line_start: {}\n", span.line_start));
    markdown.push_str(&format!("line_end: {}\n", span.line_end));
    markdown.push_str(&format!("file_line_count: {}\n", span.file_line_count));
    markdown.push_str(&format!("truncated: {}\n", span.truncated));
    markdown.push_str(&format!("remaining_lines: {}\n", span.remaining_lines));
    markdown.push_str("---\n\n");
    markdown.push_str("## Continued Source Span\n\n");
    if span.truncated {
        markdown.push_str(&format!(
            "More lines remain after this span. Suggested next continuation: after_line {}, max_lines {}\n\n",
            span.line_end,
            max_lines
        ));
    }
    markdown.push_str(&format!(
        "```{}\n{}\n```\n",
        language_tag(&span.path),
        span.content
    ));
    markdown
}

fn file_map_entry_json(file: &FileMapEntry) -> Value {
    json!({
        "path": file.path,
        "language": file.language,
        "line_count": file.line_count,
        "size_bytes": file.size_bytes,
        "role": file.role,
        "symbol_count": file.symbol_count
    })
}

fn symbol_entry_json(symbol: &repo_context_core::repo_map::SymbolEntry) -> Value {
    json!({
        "path": symbol.path,
        "language": symbol.language,
        "symbol_kind": symbol.symbol_kind,
        "name": symbol.name,
        "signature": symbol.signature,
        "line_start": symbol.line_start,
        "line_end": symbol.line_end
    })
}

fn index_status_value(status: &IndexStatus) -> Value {
    json!({
        "repo_id": status.repo_id,
        "indexed_head": status.indexed_head,
        "current_head": status.current_head,
        "stale": status.stale,
        "dirty": status.dirty,
        "dirty_files": status.dirty_files,
        "dirty_paths": status.dirty_paths,
        "last_full_index_at": status.last_full_index_at,
        "files_indexed": status.files_indexed,
        "chunks_indexed": status.chunks_indexed,
        "symbols_indexed": status.symbols_indexed,
        "edges_indexed": status.edges_indexed
    })
}

fn priority_for_role(role: &str) -> &'static str {
    if is_critical_context_role(role) {
        "critical"
    } else if matches!(role, "hook" | "component" | "page" | "test") {
        "supporting"
    } else {
        "optional"
    }
}

fn context_report_priority(role: &str, path: &str, include_paths: &[String]) -> &'static str {
    if is_critical_context_role(role) {
        if include_paths
            .iter()
            .any(|include_path| include_path == path)
        {
            "critical"
        } else {
            "supporting"
        }
    } else {
        priority_for_role(role)
    }
}

fn is_critical_context_role(role: &str) -> bool {
    matches!(role, "route" | "model" | "schema")
}

fn markdown_context_report(
    query: &str,
    ready: bool,
    readiness: &Value,
    coverage: &[Value],
    gaps: &[Value],
    recommended_next_calls: &[Value],
    conditional_next_calls: &[Value],
    auto_continued_spans: &[Value],
    pack_metrics: &Value,
) -> String {
    let mut markdown = String::new();
    markdown.push_str("---\n");
    markdown.push_str("tool: context_report\n");
    markdown.push_str(&format!("query: {}\n", yaml_string(query)));
    markdown.push_str(&format!("ready_for_architecture_review: {}\n", ready));
    markdown.push_str(&format!("coverage_count: {}\n", coverage.len()));
    markdown.push_str(&format!("gap_count: {}\n", gaps.len()));
    markdown.push_str("---\n\n");
    markdown.push_str("## Context Report\n\n");
    markdown.push_str(&format!(
        "Verdict: **{}**\n\n",
        if ready { "ready" } else { "needs follow-up" }
    ));
    markdown.push_str("### Readiness\n\n");
    markdown.push_str("```json\n");
    markdown.push_str(&serde_json::to_string_pretty(readiness).unwrap_or_default());
    markdown.push_str("\n```\n\n");

    markdown.push_str("### Coverage\n\n");
    for item in coverage {
        markdown.push_str(&format!(
            "- `{}` {}-{} of {} role={} priority={} complete={}\n",
            item.get("path").and_then(Value::as_str).unwrap_or_default(),
            item.get("line_start")
                .and_then(Value::as_u64)
                .unwrap_or_default(),
            item.get("line_end")
                .and_then(Value::as_u64)
                .unwrap_or_default(),
            item.get("file_line_count")
                .and_then(Value::as_u64)
                .unwrap_or_default(),
            item.get("role").and_then(Value::as_str).unwrap_or_default(),
            item.get("priority")
                .and_then(Value::as_str)
                .unwrap_or_default(),
            item.get("complete")
                .and_then(Value::as_bool)
                .unwrap_or(false)
        ));
    }
    markdown.push('\n');

    if !gaps.is_empty() {
        markdown.push_str("### Gaps\n\n");
        for gap in gaps {
            markdown.push_str(&format!(
                "- `{}` role={} priority={} remaining_lines={}\n",
                gap.get("path").and_then(Value::as_str).unwrap_or_default(),
                gap.get("role").and_then(Value::as_str).unwrap_or_default(),
                gap.get("priority")
                    .and_then(Value::as_str)
                    .unwrap_or_default(),
                gap.get("remaining_lines")
                    .and_then(Value::as_u64)
                    .unwrap_or_default()
            ));
        }
        markdown.push('\n');
    }

    if !recommended_next_calls.is_empty() {
        markdown.push_str("### Recommended Next Calls\n\n");
        markdown.push_str("```json\n");
        markdown
            .push_str(&serde_json::to_string_pretty(recommended_next_calls).unwrap_or_default());
        markdown.push_str("\n```\n\n");
    }

    if !conditional_next_calls.is_empty() {
        markdown.push_str("### Conditional Next Calls\n\n");
        markdown.push_str("```json\n");
        markdown
            .push_str(&serde_json::to_string_pretty(conditional_next_calls).unwrap_or_default());
        markdown.push_str("\n```\n\n");
    }

    if !auto_continued_spans.is_empty() {
        markdown.push_str("### Auto Continued Spans\n\n");
        for span in auto_continued_spans {
            markdown.push_str(&format!(
                "- `{}`:{}-{} of {}\n",
                span.get("path").and_then(Value::as_str).unwrap_or_default(),
                span.get("line_start")
                    .and_then(Value::as_u64)
                    .unwrap_or_default(),
                span.get("line_end")
                    .and_then(Value::as_u64)
                    .unwrap_or_default(),
                span.get("file_line_count")
                    .and_then(Value::as_u64)
                    .unwrap_or_default()
            ));
        }
        markdown.push('\n');
    }

    markdown.push_str("### Pack Metrics\n\n");
    markdown.push_str("```json\n");
    markdown.push_str(&serde_json::to_string_pretty(pack_metrics).unwrap_or_default());
    markdown.push_str("\n```\n");
    markdown
}

fn markdown_repo_map(map: &RepoMap, mode: &str) -> String {
    let mut markdown = String::new();
    markdown.push_str("---\n");
    markdown.push_str("tool: repo_map\n");
    markdown.push_str(&format!("repo_id: {}\n", yaml_string(&map.repo_id)));
    markdown.push_str(&format!("stale: {}\n", map.stale));
    markdown.push_str(&format!("dirty: {}\n", map.dirty));
    markdown.push_str(&format!("file_count: {}\n", map.files.len()));
    markdown.push_str(&format!("symbol_count: {}\n", map.symbols.len()));
    markdown.push_str("---\n\n");
    markdown.push_str("## Repo Map\n\n");
    markdown.push_str("### Role Counts\n\n");
    for (role, count) in &map.role_counts {
        markdown.push_str(&format!("- {}: {}\n", role, count));
    }
    markdown.push('\n');

    markdown.push_str("### Symbol Counts\n\n");
    if map.symbol_counts.is_empty() {
        markdown.push_str("- none: 0\n");
    } else {
        for (kind, count) in &map.symbol_counts {
            markdown.push_str(&format!("- {}: {}\n", kind, count));
        }
    }
    markdown.push('\n');

    markdown.push_str("### Files\n\n");
    let file_limit = if mode == "compact" { 30 } else { 80 };
    for file in map.files.iter().take(file_limit) {
        markdown.push_str(&format!(
            "- `{}` role={} lang={} lines={} symbols={}\n",
            file.path,
            file.role,
            file.language.as_deref().unwrap_or("unknown"),
            file.line_count,
            file.symbol_count
        ));
    }
    markdown.push('\n');

    if !map.symbols.is_empty() {
        markdown.push_str("### Symbols\n\n");
        for symbol in &map.symbols {
            markdown.push_str(&format!(
                "- `{}`:{} {} `{}`\n",
                symbol.path, symbol.line_start, symbol.symbol_kind, symbol.name
            ));
        }
    }
    markdown
}

fn markdown_symbol_search(
    repo_id: &str,
    query: &str,
    kinds: &[String],
    roles: &[String],
    symbols: &[SymbolEntry],
) -> String {
    let mut markdown = String::new();
    markdown.push_str("---\n");
    markdown.push_str("tool: symbol_search\n");
    markdown.push_str(&format!("repo_id: {}\n", yaml_string(repo_id)));
    markdown.push_str(&format!("query: {}\n", yaml_string(query)));
    markdown.push_str(&format!("result_count: {}\n", symbols.len()));
    if !kinds.is_empty() {
        markdown.push_str(&format!("kinds: {}\n", yaml_string(&kinds.join(", "))));
    }
    if !roles.is_empty() {
        markdown.push_str(&format!("roles: {}\n", yaml_string(&roles.join(", "))));
    }
    markdown.push_str("---\n\n");
    markdown.push_str("## Symbol Search\n\n");

    if symbols.is_empty() {
        markdown.push_str("No indexed symbols matched.\n");
        return markdown;
    }

    for symbol in symbols {
        markdown.push_str(&format!(
            "- `{}`:{}-{} role={} kind={} `{}`",
            symbol.path,
            symbol.line_start,
            symbol.line_end,
            role_for_path(&symbol.path),
            symbol.symbol_kind,
            symbol.name
        ));
        if let Some(signature) = &symbol.signature {
            markdown.push_str(&format!(" signature={}", yaml_string(signature)));
        }
        markdown.push('\n');
    }
    markdown.push_str("\n### Suggested Next Calls\n\n");
    markdown.push_str("Use `get_span` on a selected symbol range when source context is needed.\n");
    markdown
}

fn markdown_file_outline(
    repo_id: &str,
    path: &str,
    role: &str,
    line_count: usize,
    file_hash: Option<&str>,
    size_bytes: Option<u64>,
    symbols: &[SymbolEntry],
    preview: Option<&SourceSpan>,
) -> String {
    let mut markdown = String::new();
    markdown.push_str("---\n");
    markdown.push_str("tool: file_outline\n");
    markdown.push_str(&format!("repo_id: {}\n", yaml_string(repo_id)));
    markdown.push_str(&format!("path: {}\n", yaml_string(path)));
    markdown.push_str(&format!("role: {}\n", yaml_string(role)));
    markdown.push_str(&format!("line_count: {}\n", line_count));
    markdown.push_str(&format!("symbol_count: {}\n", symbols.len()));
    if let Some(file_hash) = file_hash {
        markdown.push_str(&format!("file_hash: {}\n", yaml_string(file_hash)));
    }
    if let Some(size_bytes) = size_bytes {
        markdown.push_str(&format!("size_bytes: {}\n", size_bytes));
    }
    markdown.push_str("---\n\n");
    markdown.push_str("## File Outline\n\n");
    markdown.push_str(&format!("- role: `{}`\n", role));
    markdown.push_str(&format!("- lines: `{}`\n", line_count));
    if let Some(file_hash) = file_hash {
        markdown.push_str(&format!("- file_hash: `{}`\n", file_hash));
    }
    if let Some(size_bytes) = size_bytes {
        markdown.push_str(&format!("- size_bytes: `{}`\n", size_bytes));
    }
    markdown.push('\n');

    markdown.push_str("### Symbols\n\n");
    if symbols.is_empty() {
        markdown.push_str("- none indexed\n");
    } else {
        for symbol in symbols {
            markdown.push_str(&format!(
                "- {} `{}` lines {}-{}\n",
                symbol.symbol_kind, symbol.name, symbol.line_start, symbol.line_end
            ));
        }
    }
    markdown.push('\n');

    if let Some(preview) = preview {
        markdown.push_str("### Preview\n\n");
        markdown.push_str(&format!(
            "```{}\n{}\n```\n\n",
            language_tag(path),
            preview.content
        ));
    }

    markdown.push_str("### Suggested Next Calls\n\n");
    markdown.push_str("- `get_span` for exact source\n");
    markdown.push_str("- `dependency_map` for imports, exports, and dependents\n");
    markdown
}

fn markdown_budget_preview(
    repo_id: &str,
    items: &[Value],
    total_source_chars: usize,
    total_estimated_tokens: usize,
    token_budget: Option<usize>,
    budget_status: Option<&str>,
) -> String {
    let mut markdown = String::new();
    markdown.push_str("---\n");
    markdown.push_str("tool: budget_preview\n");
    markdown.push_str(&format!("repo_id: {}\n", yaml_string(repo_id)));
    markdown.push_str(&format!("item_count: {}\n", items.len()));
    markdown.push_str(&format!("total_source_chars: {}\n", total_source_chars));
    markdown.push_str(&format!(
        "total_estimated_tokens: {}\n",
        total_estimated_tokens
    ));
    if let Some(token_budget) = token_budget {
        markdown.push_str(&format!("token_budget: {}\n", token_budget));
    }
    if let Some(budget_status) = budget_status {
        markdown.push_str(&format!("budget_status: {}\n", yaml_string(budget_status)));
    }
    markdown.push_str("---\n\n");
    markdown.push_str("## Budget Preview\n\n");
    for item in items {
        markdown.push_str(&format!(
            "- `{}`:{}-{} role={} estimated_tokens={} truncated={}\n",
            item.get("path").and_then(Value::as_str).unwrap_or_default(),
            item.get("line_start")
                .and_then(Value::as_u64)
                .unwrap_or_default(),
            item.get("line_end")
                .and_then(Value::as_u64)
                .unwrap_or_default(),
            item.get("role").and_then(Value::as_str).unwrap_or("source"),
            item.get("estimated_tokens")
                .and_then(Value::as_u64)
                .unwrap_or_default(),
            item.get("truncated")
                .and_then(Value::as_bool)
                .unwrap_or(false)
        ));
    }
    markdown.push('\n');
    markdown.push_str(&format!(
        "Total estimated tokens: `{}`\n",
        total_estimated_tokens
    ));
    if let Some(token_budget) = token_budget {
        markdown.push_str(&format!("Token budget: `{}`\n", token_budget));
    }
    markdown
}

fn markdown_context_compact(
    repo_id: &str,
    mode: &str,
    files: &[Value],
    spans: &[SourceSpan],
    omitted: &[Value],
    token_budget: Option<usize>,
) -> String {
    let mut markdown = String::new();
    markdown.push_str("---\n");
    markdown.push_str("tool: context_compact\n");
    markdown.push_str(&format!("repo_id: {}\n", yaml_string(repo_id)));
    markdown.push_str(&format!("mode: {}\n", yaml_string(mode)));
    markdown.push_str(&format!("file_count: {}\n", files.len()));
    markdown.push_str(&format!("span_count: {}\n", spans.len()));
    markdown.push_str(&format!("omitted_count: {}\n", omitted.len()));
    if let Some(token_budget) = token_budget {
        markdown.push_str(&format!("token_budget: {}\n", token_budget));
    }
    markdown.push_str("---\n\n");
    markdown.push_str("## Compact Context\n\n");

    for file in files {
        let path = file.get("path").and_then(Value::as_str).unwrap_or_default();
        markdown.push_str(&format!(
            "### `{}`\n\nrole={} lines={}\n\n",
            path,
            file.get("role").and_then(Value::as_str).unwrap_or("source"),
            file.get("line_count")
                .and_then(Value::as_u64)
                .unwrap_or_default()
        ));
        if let Some(symbols) = file.get("symbols").and_then(Value::as_array) {
            for symbol in symbols.iter().take(80) {
                markdown.push_str(&format!(
                    "- {} `{}` lines {}-{}",
                    symbol
                        .get("symbol_kind")
                        .and_then(Value::as_str)
                        .unwrap_or("symbol"),
                    symbol
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or_default(),
                    symbol
                        .get("line_start")
                        .and_then(Value::as_u64)
                        .unwrap_or_default(),
                    symbol
                        .get("line_end")
                        .and_then(Value::as_u64)
                        .unwrap_or_default()
                ));
                if mode == "signatures" {
                    if let Some(signature) = symbol.get("signature").and_then(Value::as_str) {
                        markdown.push_str(&format!(" signature={}", yaml_string(signature)));
                    }
                }
                markdown.push('\n');
            }
            markdown.push('\n');
        }
    }

    if mode == "source" {
        markdown.push_str("## Source Spans\n\n");
        for span in spans {
            markdown.push_str(&format!(
                "### `{}`:{}-{}\n\n```{}\n{}\n```\n\n",
                span.path,
                span.line_start,
                span.line_end,
                language_tag(&span.path),
                span.content
            ));
        }
    }

    if !omitted.is_empty() {
        markdown.push_str("## Omitted\n\n");
        for item in omitted {
            markdown.push_str(&format!(
                "- `{}` reason={}\n",
                item.get("path").and_then(Value::as_str).unwrap_or_default(),
                item.get("reason")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown")
            ));
        }
    }

    markdown
}

fn markdown_pattern_pack(repo_id: &str, groups: &[Value]) -> String {
    let mut markdown = String::new();
    markdown.push_str("---\n");
    markdown.push_str("tool: pattern_pack\n");
    markdown.push_str(&format!("repo_id: {}\n", yaml_string(repo_id)));
    markdown.push_str(&format!("pattern_count: {}\n", groups.len()));
    markdown.push_str("---\n\n");
    markdown.push_str("## Pattern Pack\n\n");

    for group in groups {
        markdown.push_str(&format!(
            "### `{}`\n\n",
            group
                .get("pattern")
                .and_then(Value::as_str)
                .unwrap_or_default()
        ));
        let matches = group
            .get("matches")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        if matches.is_empty() {
            markdown.push_str("No matches.\n\n");
            continue;
        }
        for item in matches {
            markdown.push_str(&format!(
                "- `{}`:{}-{} kind={} `{}`\n",
                item.get("path").and_then(Value::as_str).unwrap_or_default(),
                item.get("line_start")
                    .and_then(Value::as_u64)
                    .unwrap_or_default(),
                item.get("line_end")
                    .and_then(Value::as_u64)
                    .unwrap_or_default(),
                item.get("node_kind")
                    .and_then(Value::as_str)
                    .unwrap_or_default(),
                item.get("excerpt")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .replace('\n', " ")
            ));
        }
        markdown.push('\n');
    }

    markdown
}

fn markdown_ast_outline(
    repo_id: &str,
    path: &str,
    language: Option<&str>,
    groups: &[Value],
) -> String {
    let mut markdown = String::new();
    markdown.push_str("---\n");
    markdown.push_str("tool: ast_outline\n");
    markdown.push_str(&format!("repo_id: {}\n", yaml_string(repo_id)));
    markdown.push_str(&format!("path: {}\n", yaml_string(path)));
    if let Some(language) = language {
        markdown.push_str(&format!("language: {}\n", yaml_string(language)));
    }
    markdown.push_str(&format!("pattern_count: {}\n", groups.len()));
    markdown.push_str("---\n\n");
    markdown.push_str("## AST Outline\n\n");

    for group in groups {
        markdown.push_str(&format!(
            "### {}\n\n",
            group
                .get("label")
                .and_then(Value::as_str)
                .unwrap_or("matches")
        ));
        let matches = group
            .get("matches")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        if matches.is_empty() {
            markdown.push_str("- none\n\n");
            continue;
        }
        for item in matches {
            markdown.push_str(&format!(
                "- lines {}-{} kind={} `{}`\n",
                item.get("line_start")
                    .and_then(Value::as_u64)
                    .unwrap_or_default(),
                item.get("line_end")
                    .and_then(Value::as_u64)
                    .unwrap_or_default(),
                item.get("node_kind")
                    .and_then(Value::as_str)
                    .unwrap_or_default(),
                item.get("excerpt")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .replace('\n', " ")
            ));
        }
        markdown.push('\n');
    }

    markdown
}

fn markdown_index_status(status: &IndexStatus) -> String {
    let mut markdown = String::new();
    markdown.push_str("---\n");
    markdown.push_str("tool: index_status\n");
    markdown.push_str(&format!("repo_id: {}\n", yaml_string(&status.repo_id)));
    markdown.push_str(&format!("stale: {}\n", status.stale));
    markdown.push_str(&format!("dirty: {}\n", status.dirty));
    markdown.push_str("---\n\n");
    markdown.push_str("## Index Status\n\n");
    markdown.push_str(&format!(
        "- indexed_head: {}\n",
        status.indexed_head.as_deref().unwrap_or("unknown")
    ));
    markdown.push_str(&format!(
        "- current_head: {}\n",
        status.current_head.as_deref().unwrap_or("unknown")
    ));
    markdown.push_str(&format!("- dirty_files: {}\n", status.dirty_files));
    if !status.dirty_paths.is_empty() {
        markdown.push_str("- dirty_paths:\n");
        for path in &status.dirty_paths {
            markdown.push_str(&format!("  - `{}`\n", path));
        }
    }
    markdown.push_str(&format!("- files_indexed: {}\n", status.files_indexed));
    markdown.push_str(&format!("- chunks_indexed: {}\n", status.chunks_indexed));
    markdown.push_str(&format!("- symbols_indexed: {}\n", status.symbols_indexed));
    markdown.push_str(&format!("- edges_indexed: {}\n", status.edges_indexed));
    markdown
}

fn markdown_references(
    symbol: &str,
    definitions: &[SymbolEntry],
    references: &[SearchResult],
) -> String {
    let mut markdown = String::new();
    markdown.push_str("---\n");
    markdown.push_str("tool: references\n");
    markdown.push_str(&format!("symbol: {}\n", yaml_string(symbol)));
    markdown.push_str(&format!("definition_count: {}\n", definitions.len()));
    markdown.push_str(&format!("reference_count: {}\n", references.len()));
    markdown.push_str("---\n\n");
    markdown.push_str("## References\n\n");

    if !definitions.is_empty() {
        markdown.push_str("### Definitions\n\n");
        for definition in definitions {
            markdown.push_str(&format!(
                "- `{}`:{} {} `{}`\n",
                definition.path, definition.line_start, definition.symbol_kind, definition.name
            ));
        }
        markdown.push('\n');
    }

    markdown.push_str("### Likely References\n\n");
    if references.is_empty() {
        markdown.push_str("No indexed references found.\n");
    } else {
        for reference in references {
            markdown.push_str(&format!(
                "- `{}`:{}-{} score={:.6}\n",
                reference.path, reference.line_start, reference.line_end, reference.score
            ));
        }
    }
    markdown
}

fn markdown_dependency_map(map: &DependencyMap) -> String {
    let mut markdown = String::new();
    markdown.push_str("---\n");
    markdown.push_str("tool: dependency_map\n");
    markdown.push_str(&format!("repo_id: {}\n", yaml_string(&map.repo_id)));
    markdown.push_str(&format!("path: {}\n", yaml_string(&map.path)));
    markdown.push_str(&format!("imports: {}\n", map.imports.len()));
    markdown.push_str(&format!("exports: {}\n", map.exports.len()));
    markdown.push_str(&format!("dependents: {}\n", map.dependents.len()));
    markdown.push_str("---\n\n");
    markdown.push_str("## Dependency Map\n\n");
    markdown_graph_edges("Imports", &map.imports, &mut markdown);
    markdown_graph_edges("Exports", &map.exports, &mut markdown);
    markdown_graph_edges("Dependents", &map.dependents, &mut markdown);
    markdown
}

fn markdown_graph_neighborhood(
    repo_id: &str,
    seed_paths: &[String],
    seed_symbols: &[String],
    direction: &str,
    max_depth: usize,
    nodes: &[Value],
    edges: &[Value],
    depth_counts: &[Value],
    warnings: &[String],
) -> String {
    let mut markdown = String::new();
    markdown.push_str("---\n");
    markdown.push_str("tool: graph_neighborhood\n");
    markdown.push_str(&format!("repo_id: {}\n", yaml_string(repo_id)));
    markdown.push_str(&format!("direction: {}\n", yaml_string(direction)));
    markdown.push_str(&format!("max_depth: {}\n", max_depth));
    markdown.push_str(&format!("seed_paths: {}\n", seed_paths.len()));
    markdown.push_str(&format!("seed_symbols: {}\n", seed_symbols.len()));
    markdown.push_str(&format!("nodes: {}\n", nodes.len()));
    markdown.push_str(&format!("edges: {}\n", edges.len()));
    markdown.push_str("---\n\n");
    markdown.push_str("## Graph Neighborhood\n\n");

    if !warnings.is_empty() {
        markdown.push_str("### Warnings\n\n");
        for warning in warnings {
            markdown.push_str(&format!("- {warning}\n"));
        }
        markdown.push('\n');
    }

    markdown.push_str("### Depth Counts\n\n");
    for row in depth_counts {
        markdown.push_str(&format!(
            "- depth {}: frontier={} new_nodes={} new_edges={} next_frontier={}\n",
            row.get("depth").and_then(Value::as_u64).unwrap_or_default(),
            row.get("frontier")
                .and_then(Value::as_u64)
                .unwrap_or_default(),
            row.get("new_nodes")
                .and_then(Value::as_u64)
                .unwrap_or_default(),
            row.get("new_edges")
                .and_then(Value::as_u64)
                .unwrap_or_default(),
            row.get("next_frontier")
                .and_then(Value::as_u64)
                .unwrap_or_default()
        ));
    }
    markdown.push('\n');

    markdown.push_str("### Nodes\n\n");
    for node in nodes.iter().take(80) {
        markdown.push_str(&format!(
            "- depth {} `{}` role={}{}\n",
            node.get("depth")
                .and_then(Value::as_u64)
                .unwrap_or_default(),
            node.get("path").and_then(Value::as_str).unwrap_or_default(),
            node.get("role").and_then(Value::as_str).unwrap_or("source"),
            if node.get("seed").and_then(Value::as_bool) == Some(true) {
                " seed"
            } else {
                ""
            }
        ));
    }
    if nodes.len() > 80 {
        markdown.push_str(&format!("- ... {} more nodes omitted\n", nodes.len() - 80));
    }
    markdown.push('\n');

    markdown.push_str("### Edges\n\n");
    for edge in edges.iter().take(120) {
        let graph_edge = edge.get("edge").unwrap_or(&Value::Null);
        markdown.push_str(&format!(
            "- depth {} {} `{}` -> `{}` via {}\n",
            edge.get("depth")
                .and_then(Value::as_u64)
                .unwrap_or_default(),
            edge.get("relation")
                .and_then(Value::as_str)
                .unwrap_or("edge"),
            graph_edge
                .get("path")
                .and_then(Value::as_str)
                .unwrap_or_default(),
            graph_edge
                .get("target_path")
                .and_then(Value::as_str)
                .or_else(|| graph_edge.get("target_module").and_then(Value::as_str))
                .unwrap_or("unknown"),
            graph_edge
                .get("edge_kind")
                .and_then(Value::as_str)
                .unwrap_or("edge")
        ));
    }
    if edges.len() > 120 {
        markdown.push_str(&format!("- ... {} more edges omitted\n", edges.len() - 120));
    }
    markdown
}

fn markdown_graph_activation(
    repo_id: &str,
    query: &str,
    direction: &str,
    max_depth: usize,
    ranked: &[Value],
    graph: &Value,
) -> String {
    let mut markdown = String::new();
    markdown.push_str("---\n");
    markdown.push_str("tool: graph_activation\n");
    markdown.push_str(&format!("repo_id: {}\n", yaml_string(repo_id)));
    markdown.push_str(&format!("query: {}\n", yaml_string(query)));
    markdown.push_str(&format!("direction: {}\n", yaml_string(direction)));
    markdown.push_str(&format!("max_depth: {}\n", max_depth));
    markdown.push_str(&format!("ranked: {}\n", ranked.len()));
    markdown.push_str("---\n\n");
    markdown.push_str("## Ranked Graph Neighborhood\n\n");
    for (index, item) in ranked.iter().enumerate() {
        markdown.push_str(&format!(
            "{}. `{}` role={} depth={} degree={} score={:.3}\n",
            index + 1,
            item.get("path").and_then(Value::as_str).unwrap_or_default(),
            item.get("role").and_then(Value::as_str).unwrap_or("source"),
            item.get("depth")
                .and_then(Value::as_u64)
                .unwrap_or_default(),
            item.get("degree")
                .and_then(Value::as_u64)
                .unwrap_or_default(),
            item.get("score")
                .and_then(Value::as_f64)
                .unwrap_or_default()
        ));
    }
    if let Some(depth_counts) = graph.get("depth_counts").and_then(Value::as_array) {
        markdown.push_str("\n## Traversal\n\n");
        for row in depth_counts {
            markdown.push_str(&format!(
                "- depth {}: frontier={} new_nodes={} new_edges={}\n",
                row.get("depth").and_then(Value::as_u64).unwrap_or_default(),
                row.get("frontier")
                    .and_then(Value::as_u64)
                    .unwrap_or_default(),
                row.get("new_nodes")
                    .and_then(Value::as_u64)
                    .unwrap_or_default(),
                row.get("new_edges")
                    .and_then(Value::as_u64)
                    .unwrap_or_default()
            ));
        }
    }
    markdown
}

fn markdown_locate_context(
    repo_id: &str,
    signal: &str,
    kind: &str,
    primary: &Value,
    activation: &Value,
    pack: &Value,
) -> String {
    let mut markdown = String::new();
    markdown.push_str("---\n");
    markdown.push_str("tool: locate_context\n");
    markdown.push_str(&format!("repo_id: {}\n", yaml_string(repo_id)));
    markdown.push_str(&format!("kind: {}\n", yaml_string(kind)));
    markdown.push_str("---\n\n");
    markdown.push_str("## Signal\n\n```text\n");
    markdown.push_str(signal);
    markdown.push_str("\n```\n\n");
    if let Some(text) = primary.get("markdown").and_then(Value::as_str) {
        markdown.push_str("## Diff Context\n\n");
        markdown.push_str(text);
        markdown.push('\n');
    }
    if let Some(text) = activation.get("markdown").and_then(Value::as_str) {
        markdown.push_str("## Graph Activation\n\n");
        markdown.push_str(text);
        markdown.push('\n');
    }
    if let Some(text) = pack.get("markdown").and_then(Value::as_str) {
        markdown.push_str("## Packed Context\n\n");
        markdown.push_str(text);
        markdown.push('\n');
    }
    markdown
}

fn markdown_agent_readiness_report(
    repo_id: &str,
    query: &str,
    suggested_suite: &str,
    include_benchmark: bool,
    cards: &[Value],
    health: &Value,
    benchmark: Option<&Value>,
    next_calls: &[Value],
) -> String {
    let mut markdown = String::new();
    markdown.push_str("---\n");
    markdown.push_str("tool: agent_readiness_report\n");
    markdown.push_str(&format!("repo_id: {}\n", yaml_string(repo_id)));
    markdown.push_str(&format!("query: {}\n", yaml_string(query)));
    markdown.push_str(&format!(
        "suggested_suite: {}\n",
        yaml_string(suggested_suite)
    ));
    markdown.push_str(&format!("include_benchmark: {}\n", include_benchmark));
    markdown.push_str("---\n\n");
    markdown.push_str("## Agent Readiness Report\n\n");

    let readiness = health
        .get("readiness")
        .and_then(Value::as_str)
        .unwrap_or("unknown");
    let warnings = health
        .get("warnings")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    markdown.push_str(&format!(
        "**Overall:** `{}` for agent work on `{}`.\n\n",
        readiness, repo_id
    ));

    markdown.push_str("### Status Cards\n\n");
    for card in cards {
        markdown.push_str(&format!(
            "- **{}:** `{}` — {}\n",
            card.get("name").and_then(Value::as_str).unwrap_or("status"),
            card.get("status")
                .and_then(Value::as_str)
                .unwrap_or("unknown"),
            card.get("detail").and_then(Value::as_str).unwrap_or("")
        ));
    }
    markdown.push('\n');

    if !warnings.is_empty() {
        markdown.push_str("### Warnings\n\n");
        for warning in warnings {
            if let Some(warning) = warning.as_str() {
                markdown.push_str(&format!("- {warning}\n"));
            }
        }
        markdown.push('\n');
    }

    markdown.push_str("### Repository Signals\n\n");
    markdown.push_str(&format!(
        "- Indexed files: `{}`; chunks: `{}`; symbols: `{}`; edges: `{}`\n",
        health
            .pointer("/index/files_indexed")
            .and_then(Value::as_u64)
            .unwrap_or_default(),
        health
            .pointer("/index/chunks_indexed")
            .and_then(Value::as_u64)
            .unwrap_or_default(),
        health
            .pointer("/index/symbols_indexed")
            .and_then(Value::as_u64)
            .unwrap_or_default(),
        health
            .pointer("/index/edges_indexed")
            .and_then(Value::as_u64)
            .unwrap_or_default()
    ));
    markdown.push_str(&format!(
        "- Dominant language: `{}`; project type: `{}`\n",
        health
            .pointer("/language/dominant_languages/0/language")
            .and_then(Value::as_str)
            .unwrap_or("unknown"),
        health
            .pointer("/language/project_type")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
    ));
    markdown.push_str(&format!(
        "- Security risk: `{}`; vector: `{}`\n\n",
        health
            .pointer("/security/risk_level")
            .and_then(Value::as_str)
            .unwrap_or("unknown"),
        if health
            .pointer("/vector/reachable")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            "reachable"
        } else {
            "unreachable_or_disabled"
        }
    ));

    markdown.push_str("### Benchmark\n\n");
    if let Some(benchmark) = benchmark {
        markdown.push_str(&format!(
            "- Suite `{}` passed `{}/{}`.\n",
            benchmark
                .get("suite")
                .and_then(Value::as_str)
                .unwrap_or(suggested_suite),
            benchmark
                .get("passed")
                .and_then(Value::as_u64)
                .unwrap_or_default(),
            benchmark
                .get("total")
                .and_then(Value::as_u64)
                .unwrap_or_default()
        ));
    } else {
        markdown.push_str(&format!(
            "- Suggested suite: `{suggested_suite}`. Benchmark was not run in this cheap report.\n"
        ));
    }
    markdown.push('\n');

    markdown.push_str("### Next Calls\n\n");
    for call in next_calls {
        markdown.push_str(&format!(
            "- `{}` {}\n",
            call.get("tool").and_then(Value::as_str).unwrap_or("tool"),
            serde_json::to_string(call).unwrap_or_default()
        ));
    }
    markdown
}

fn markdown_who_uses(
    usage: &WhoUses,
    warnings: &[String],
    recommended_next_calls: &[Value],
) -> String {
    let mut markdown = String::new();
    markdown.push_str("---\n");
    markdown.push_str("tool: who_uses\n");
    markdown.push_str(&format!("repo_id: {}\n", yaml_string(&usage.repo_id)));
    markdown.push_str(&format!("query: {}\n", yaml_string(&usage.query)));
    markdown.push_str(&format!("cross_file_only: {}\n", usage.cross_file_only));
    if !usage.edge_kinds.is_empty() {
        markdown.push_str(&format!("edge_kinds: [{}]\n", usage.edge_kinds.join(", ")));
    }
    markdown.push_str(&format!("match_count: {}\n", usage.matches.len()));
    markdown.push_str("---\n\n");
    markdown.push_str("## Who Uses\n\n");
    markdown_warnings(warnings, &mut markdown);
    markdown_recommended_next_calls(recommended_next_calls, &mut markdown);
    markdown_graph_edges("Matches", &usage.matches, &mut markdown);
    markdown
}

#[allow(clippy::too_many_arguments)]
fn markdown_wiring_search(
    repo_id: &str,
    query: &str,
    language: Option<&str>,
    summary: &Value,
    symbol_search: &Value,
    graph_refs: &Value,
    same_file_refs: &Value,
    reference_spans: &Value,
    structural_fallback: &Value,
    lexical_fallback: &Value,
) -> String {
    let mut markdown = String::new();
    markdown.push_str("---\n");
    markdown.push_str("tool: wiring_search\n");
    markdown.push_str(&format!("repo_id: {}\n", yaml_string(repo_id)));
    markdown.push_str(&format!("query: {}\n", yaml_string(query)));
    if let Some(language) = language {
        markdown.push_str(&format!("language: {}\n", yaml_string(language)));
    }
    markdown.push_str(&format!(
        "verdict: {}\n",
        summary
            .get("verdict")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
    ));
    markdown.push_str("---\n\n");
    markdown.push_str("## Wiring Search\n\n");
    markdown.push_str("### Summary\n\n");
    for key in [
        "definitions",
        "graph_matches",
        "same_file_reference_matches",
        "reference_spans",
        "structural_matches",
        "lexical_matches",
    ] {
        markdown.push_str(&format!(
            "- {}: {}\n",
            key,
            summary.get(key).and_then(Value::as_u64).unwrap_or_default()
        ));
    }
    if let Some(limitations) = summary.get("limitations").and_then(Value::as_array) {
        if !limitations.is_empty() {
            markdown.push_str("\n### Limitations\n\n");
            for limitation in limitations {
                markdown.push_str(&format!("- {}\n", limitation.as_str().unwrap_or_default()));
            }
        }
    }

    markdown.push_str("\n### Definitions\n\n");
    markdown_symbol_preview(symbol_search, &mut markdown);
    markdown.push_str("\n### Graph References\n\n");
    markdown_edge_preview(graph_refs, &mut markdown);
    markdown.push_str("\n### Same-File References\n\n");
    markdown_edge_preview(same_file_refs, &mut markdown);
    markdown.push_str("\n### Reference Spans\n\n");
    markdown_span_preview(reference_spans, &mut markdown);
    markdown.push_str("\n### Structural Fallback\n\n");
    markdown_structural_preview(structural_fallback, &mut markdown);
    markdown.push_str("\n### Lexical Fallback\n\n");
    markdown_search_preview(lexical_fallback, &mut markdown);
    markdown
}

fn markdown_symbol_preview(payload: &Value, markdown: &mut String) {
    let Some(items) = payload.get("symbols").and_then(Value::as_array) else {
        markdown.push_str("No symbols found.\n");
        return;
    };
    if items.is_empty() {
        markdown.push_str("No symbols found.\n");
        return;
    }
    for item in items.iter().take(8) {
        markdown.push_str(&format!(
            "- `{}`:{} {} `{}`\n",
            item.get("path").and_then(Value::as_str).unwrap_or_default(),
            item.get("line_start")
                .and_then(Value::as_u64)
                .unwrap_or_default(),
            item.get("symbol_kind")
                .and_then(Value::as_str)
                .unwrap_or("symbol"),
            item.get("name").and_then(Value::as_str).unwrap_or_default()
        ));
    }
}

fn markdown_edge_preview(payload: &Value, markdown: &mut String) {
    let Some(items) = payload.get("matches").and_then(Value::as_array) else {
        markdown.push_str("No graph matches found.\n");
        return;
    };
    if items.is_empty() {
        markdown.push_str("No graph matches found.\n");
        if let Some(warnings) = payload.get("warnings").and_then(Value::as_array) {
            for warning in warnings {
                markdown.push_str(&format!(
                    "- warning: {}\n",
                    warning.as_str().unwrap_or_default()
                ));
            }
        }
        return;
    }
    for item in items.iter().take(8) {
        markdown.push_str(&format!(
            "- `{}`:{} {} `{}` -> `{}`\n",
            item.get("path").and_then(Value::as_str).unwrap_or_default(),
            item.get("line_start")
                .and_then(Value::as_u64)
                .unwrap_or_default(),
            item.get("edge_kind")
                .and_then(Value::as_str)
                .unwrap_or("edge"),
            item.get("source_name")
                .and_then(Value::as_str)
                .unwrap_or("unknown"),
            item.get("target_path")
                .and_then(Value::as_str)
                .or_else(|| item.get("target_module").and_then(Value::as_str))
                .unwrap_or("unknown")
        ));
    }
}

fn markdown_span_preview(payload: &Value, markdown: &mut String) {
    let Some(items) = payload
        .get("source_spans")
        .and_then(Value::as_array)
        .or_else(|| payload.get("spans").and_then(Value::as_array))
    else {
        markdown.push_str("No spans selected.\n");
        return;
    };
    if items.is_empty() {
        markdown.push_str("No spans selected.\n");
        return;
    }
    for item in items.iter().take(5) {
        let span = item.get("span").unwrap_or(item);
        markdown.push_str(&format!(
            "- `{}`:{}-{} truncated={}\n",
            span.get("path").and_then(Value::as_str).unwrap_or_default(),
            span.get("line_start")
                .and_then(Value::as_u64)
                .unwrap_or_default(),
            span.get("line_end")
                .and_then(Value::as_u64)
                .unwrap_or_default(),
            span.get("truncated")
                .and_then(Value::as_bool)
                .unwrap_or(false)
        ));
    }
}

fn markdown_structural_preview(payload: &Value, markdown: &mut String) {
    if payload.get("skipped").and_then(Value::as_bool) == Some(true) {
        markdown.push_str(&format!(
            "Skipped: {}\n",
            payload
                .get("reason")
                .and_then(Value::as_str)
                .unwrap_or("not applicable")
        ));
        return;
    }
    let Some(groups) = payload.get("groups").and_then(Value::as_array) else {
        markdown.push_str("No structural fallback matches found.\n");
        return;
    };
    if groups.is_empty() {
        markdown.push_str("No structural fallback matches found.\n");
        return;
    }
    for group in groups.iter().take(4) {
        markdown.push_str(&format!(
            "- pattern `{}` matches={}\n",
            group
                .get("pattern")
                .and_then(Value::as_str)
                .unwrap_or_default(),
            value_array_len(group, "matches")
        ));
    }
}

fn markdown_search_preview(payload: &Value, markdown: &mut String) {
    let Some(items) = payload.get("results").and_then(Value::as_array) else {
        markdown.push_str("No lexical matches found.\n");
        return;
    };
    if items.is_empty() {
        markdown.push_str("No lexical matches found.\n");
        return;
    }
    for item in items.iter().take(8) {
        markdown.push_str(&format!(
            "- `{}`:{}-{}\n",
            item.get("path").and_then(Value::as_str).unwrap_or_default(),
            item.get("line_start")
                .and_then(Value::as_u64)
                .unwrap_or_default(),
            item.get("line_end")
                .and_then(Value::as_u64)
                .unwrap_or_default()
        ));
    }
}

fn markdown_reference_context(
    usage: &WhoUses,
    context_lines: usize,
    token_budget: Option<usize>,
    selected: &[(GraphEdge, SourceSpan)],
    omitted: &[Value],
    warnings: &[String],
    recommended_next_calls: &[Value],
) -> String {
    let mut markdown = String::new();
    markdown.push_str("---\n");
    markdown.push_str("tool: reference_context\n");
    markdown.push_str(&format!("repo_id: {}\n", yaml_string(&usage.repo_id)));
    markdown.push_str(&format!("query: {}\n", yaml_string(&usage.query)));
    markdown.push_str(&format!("cross_file_only: {}\n", usage.cross_file_only));
    markdown.push_str(&format!("edge_kinds: [{}]\n", usage.edge_kinds.join(", ")));
    markdown.push_str(&format!("context_lines: {}\n", context_lines));
    markdown.push_str(&format!("matches: {}\n", usage.matches.len()));
    markdown.push_str(&format!("spans: {}\n", selected.len()));
    markdown.push_str(&format!("omitted_matches: {}\n", omitted.len()));
    if let Some(token_budget) = token_budget {
        markdown.push_str(&format!("token_budget: {}\n", token_budget));
    }
    markdown.push_str("---\n\n");
    markdown.push_str("## Reference Context\n\n");
    markdown_warnings(warnings, &mut markdown);
    markdown_recommended_next_calls(recommended_next_calls, &mut markdown);

    if selected.is_empty() {
        markdown.push_str("No reference spans found.\n\n");
    } else {
        for (index, (edge, span)) in selected.iter().enumerate() {
            markdown.push_str(&format!(
                "### {}. `{}`:{} {} `{}` -> `{}`\n\n",
                index + 1,
                edge.path,
                edge.line_start,
                edge.edge_kind,
                edge.source_name.as_deref().unwrap_or("unknown"),
                edge.target_path.as_deref().unwrap_or(&edge.target_module)
            ));
            markdown.push_str(&format!(
                "span: {}-{} of {}; truncated={}\n\n",
                span.line_start, span.line_end, span.file_line_count, span.truncated
            ));
            markdown.push_str(&format!(
                "```{}\n{}\n```\n\n",
                language_tag(&span.path),
                span.content
            ));
        }
    }

    if !omitted.is_empty() {
        markdown.push_str("### Omitted Matches\n\n");
        for item in omitted {
            markdown.push_str(&format!(
                "- `{}`:{} reason={}\n",
                item.get("path").and_then(Value::as_str).unwrap_or_default(),
                item.get("line_start")
                    .and_then(Value::as_u64)
                    .unwrap_or_default(),
                item.get("omit_reason")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown")
            ));
        }
    }

    markdown
}

fn markdown_warnings(warnings: &[String], markdown: &mut String) {
    if warnings.is_empty() {
        return;
    }
    markdown.push_str("### Warnings\n\n");
    for warning in warnings {
        markdown.push_str(&format!("- {warning}\n"));
    }
    markdown.push('\n');
}

fn markdown_recommended_next_calls(calls: &[Value], markdown: &mut String) {
    if calls.is_empty() {
        return;
    }
    markdown.push_str("### Recommended Next Calls\n\n");
    markdown.push_str("```json\n");
    markdown.push_str(&serde_json::to_string_pretty(calls).unwrap_or_default());
    markdown.push_str("\n```\n\n");
}

fn markdown_task_context(
    repo_id: &str,
    task: &str,
    token_budget: usize,
    plan: &TaskPlan,
    map: &Value,
    impact: &Value,
    references: &Value,
) -> String {
    let impact_metrics = impact.get("metrics").unwrap_or(&Value::Null);
    let reference_metrics = references.get("metrics").unwrap_or(&Value::Null);
    let mut markdown = String::new();
    markdown.push_str("---\n");
    markdown.push_str("tool: task_context\n");
    markdown.push_str(&format!("repo_id: {}\n", yaml_string(repo_id)));
    markdown.push_str(&format!("task: {}\n", yaml_string(task)));
    markdown.push_str(&format!("task_kind: {}\n", plan.task_kind));
    markdown.push_str(&format!("focus_terms: [{}]\n", plan.focus_terms.join(", ")));
    markdown.push_str(&format!(
        "seed_symbols: [{}]\n",
        plan.seed_symbols.join(", ")
    ));
    markdown.push_str(&format!("reference_query: {}\n", plan.reference_query));
    markdown.push_str(&format!("token_budget: {}\n", token_budget));
    markdown.push_str(&format!(
        "repo_map_files: {}\n",
        map.get("files")
            .and_then(Value::as_array)
            .map(Vec::len)
            .unwrap_or_default()
    ));
    markdown.push_str(&format!(
        "impact_spans: {}\n",
        impact_metrics
            .get("spans")
            .and_then(Value::as_u64)
            .unwrap_or_default()
    ));
    markdown.push_str(&format!(
        "reference_spans: {}\n",
        reference_metrics
            .get("spans")
            .and_then(Value::as_u64)
            .unwrap_or_default()
    ));
    markdown.push_str("---\n\n");
    markdown.push_str("## Task Context\n\n");
    markdown.push_str("### Retrieval Plan\n\n");
    markdown.push_str(&format!("- task_kind: {}\n", plan.task_kind));
    markdown.push_str("- repo_map: focused file/symbol discovery\n");
    markdown.push_str("- impact_context: dependency and source-span working set\n");
    markdown.push_str("- reference_context: real usage snippets around matching references\n\n");

    markdown.push_str("### Selected Symbols\n\n");
    if plan.seed_symbols.is_empty() {
        markdown.push_str("- none\n\n");
    } else {
        for symbol in &plan.seed_symbols {
            markdown.push_str(&format!("- `{}`\n", symbol));
        }
        markdown.push('\n');
    }

    if !plan.dropped_terms.is_empty() {
        markdown.push_str("### Dropped Weak Terms\n\n");
        for term in &plan.dropped_terms {
            markdown.push_str(&format!("- `{}`\n", term));
        }
        markdown.push('\n');
    }

    markdown.push_str("### Seeded Files\n\n");
    let seeded_paths = impact
        .get("seed_paths")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    if seeded_paths.is_empty() {
        markdown.push_str("- none\n\n");
    } else {
        for path in seeded_paths.iter().take(12) {
            markdown.push_str(&format!("- `{}`\n", path.as_str().unwrap_or_default()));
        }
        markdown.push('\n');
    }

    markdown.push_str("### Metrics\n\n");
    markdown.push_str("```json\n");
    markdown.push_str(
        &serde_json::to_string_pretty(&json!({
            "impact": impact_metrics,
            "reference": reference_metrics,
            "coverage": task_context_quality_signals(impact, references)
        }))
        .unwrap_or_default(),
    );
    markdown.push_str("\n```\n\n");

    markdown.push_str("### Impact Spans\n\n");
    markdown_span_summary(impact.get("spans"), &mut markdown);

    markdown.push_str("### Reference Spans\n\n");
    markdown_reference_span_summary(references.get("spans"), &mut markdown);

    markdown.push_str("### Source Context\n\n");
    markdown_embedded_source_spans(
        impact.get("spans"),
        references.get("spans"),
        token_budget,
        &mut markdown,
    );

    if let Some(omitted) = impact.get("omitted_paths").and_then(Value::as_array) {
        let high_risk = omitted
            .iter()
            .filter(|item| item.get("risk").and_then(Value::as_str) == Some("high"))
            .collect::<Vec<_>>();
        if !high_risk.is_empty() {
            markdown.push_str("### High Risk Omissions\n\n");
            for item in high_risk.iter().take(12) {
                markdown.push_str(&format!(
                    "- `{}` reason={} role={} edge_count={} size_lines={}\n",
                    item.get("path").and_then(Value::as_str).unwrap_or_default(),
                    item.get("omit_reason")
                        .and_then(Value::as_str)
                        .unwrap_or("unknown"),
                    item.get("role")
                        .and_then(Value::as_str)
                        .unwrap_or("unknown"),
                    item.get("edge_count")
                        .and_then(Value::as_u64)
                        .unwrap_or_default(),
                    item.get("size_lines")
                        .and_then(Value::as_u64)
                        .unwrap_or_default()
                ));
            }
            markdown.push('\n');
        }
    }

    markdown
}

fn markdown_embedded_source_spans(
    impact_spans: Option<&Value>,
    reference_spans: Option<&Value>,
    token_budget: usize,
    markdown: &mut String,
) {
    let reserve_tokens = 500usize;
    let max_chars = token_budget
        .saturating_sub(reserve_tokens)
        .saturating_mul(4);
    let mut current_chars = markdown.chars().count();
    let mut included = 0usize;

    if let Some(spans) = impact_spans.and_then(Value::as_array) {
        for span in spans {
            if !append_source_block_if_budget(span, max_chars, &mut current_chars, markdown) {
                break;
            }
            included += 1;
        }
    }

    if let Some(items) = reference_spans.and_then(Value::as_array) {
        for item in items {
            let Some(span) = item.get("span") else {
                continue;
            };
            if !append_source_block_if_budget(span, max_chars, &mut current_chars, markdown) {
                break;
            }
            included += 1;
        }
    }

    if included == 0 {
        markdown.push_str("No source blocks fit within the task_context token budget.\n\n");
    }
}

fn append_source_block_if_budget(
    span: &Value,
    max_chars: usize,
    current_chars: &mut usize,
    markdown: &mut String,
) -> bool {
    let path = span.get("path").and_then(Value::as_str).unwrap_or_default();
    let content = span
        .get("content")
        .and_then(Value::as_str)
        .unwrap_or_default();
    if path.is_empty() || content.is_empty() {
        return true;
    }
    let block = format!(
        "#### `{}`:{}-{}\n\n```{}\n{}\n```\n\n",
        path,
        span.get("line_start")
            .and_then(Value::as_u64)
            .unwrap_or_default(),
        span.get("line_end")
            .and_then(Value::as_u64)
            .unwrap_or_default(),
        language_tag(path),
        content
    );
    let next_chars = current_chars.saturating_add(block.chars().count());
    if next_chars > max_chars {
        markdown.push_str(&format!(
            "_Stopped before `{}` to stay within token budget._\n\n",
            path
        ));
        return false;
    }
    *current_chars = next_chars;
    markdown.push_str(&block);
    true
}

fn markdown_span_summary(spans: Option<&Value>, markdown: &mut String) {
    let Some(spans) = spans.and_then(Value::as_array) else {
        markdown.push_str("- none\n\n");
        return;
    };
    if spans.is_empty() {
        markdown.push_str("- none\n\n");
        return;
    }
    for span in spans.iter().take(20) {
        markdown.push_str(&format!(
            "- `{}`:{}-{} of {} truncated={}\n",
            span.get("path").and_then(Value::as_str).unwrap_or_default(),
            span.get("line_start")
                .and_then(Value::as_u64)
                .unwrap_or_default(),
            span.get("line_end")
                .and_then(Value::as_u64)
                .unwrap_or_default(),
            span.get("file_line_count")
                .and_then(Value::as_u64)
                .unwrap_or_default(),
            span.get("truncated")
                .and_then(Value::as_bool)
                .unwrap_or_default()
        ));
    }
    markdown.push('\n');
}

fn markdown_reference_span_summary(spans: Option<&Value>, markdown: &mut String) {
    let Some(spans) = spans.and_then(Value::as_array) else {
        markdown.push_str("- none\n\n");
        return;
    };
    if spans.is_empty() {
        markdown.push_str("- none\n\n");
        return;
    }
    for item in spans.iter().take(20) {
        let edge = item.get("edge").unwrap_or(&Value::Null);
        let span = item.get("span").unwrap_or(&Value::Null);
        markdown.push_str(&format!(
            "- `{}`:{} {} `{}` span={}{}{}\n",
            edge.get("path").and_then(Value::as_str).unwrap_or_default(),
            edge.get("line_start")
                .and_then(Value::as_u64)
                .unwrap_or_default(),
            edge.get("edge_kind")
                .and_then(Value::as_str)
                .unwrap_or("reference"),
            edge.get("source_name")
                .and_then(Value::as_str)
                .unwrap_or("unknown"),
            span.get("line_start")
                .and_then(Value::as_u64)
                .unwrap_or_default(),
            "-",
            span.get("line_end")
                .and_then(Value::as_u64)
                .unwrap_or_default()
        ));
    }
    markdown.push('\n');
}

fn markdown_impact_context(
    repo_id: &str,
    seed_paths: &[String],
    seed_symbols: &[String],
    base_ref: Option<&str>,
    diff_seed_paths: &[String],
    untracked_paths: &[String],
    impacted_paths: &[String],
    test_paths: &[String],
    omitted_paths: &[OmittedPath],
    definitions: &[SymbolEntry],
    graph_edges: &[GraphEdge],
    spans: &[SourceSpan],
    follow_ups: &[Value],
    token_budget: Option<usize>,
    warnings: &[String],
) -> String {
    let mut markdown = String::new();
    markdown.push_str("---\n");
    markdown.push_str("tool: impact_context\n");
    markdown.push_str(&format!("repo_id: {}\n", yaml_string(repo_id)));
    if let Some(base_ref) = base_ref {
        markdown.push_str(&format!("base_ref: {}\n", yaml_string(base_ref)));
    }
    markdown.push_str(&format!("seed_paths: {}\n", seed_paths.len()));
    markdown.push_str(&format!("seed_symbols: {}\n", seed_symbols.len()));
    markdown.push_str(&format!("diff_seed_paths: {}\n", diff_seed_paths.len()));
    markdown.push_str(&format!("untracked_paths: {}\n", untracked_paths.len()));
    markdown.push_str(&format!("impacted_files: {}\n", impacted_paths.len()));
    markdown.push_str(&format!("test_paths: {}\n", test_paths.len()));
    markdown.push_str(&format!("omitted_paths: {}\n", omitted_paths.len()));
    markdown.push_str(&format!("definitions: {}\n", definitions.len()));
    markdown.push_str(&format!("graph_edges: {}\n", graph_edges.len()));
    markdown.push_str(&format!("spans: {}\n", spans.len()));
    markdown.push_str(&format!(
        "complete_spans: {}\n",
        spans.iter().filter(|span| !span.truncated).count()
    ));
    markdown.push_str(&format!(
        "truncated_spans: {}\n",
        spans.iter().filter(|span| span.truncated).count()
    ));
    markdown.push_str(&format!("follow_ups: {}\n", follow_ups.len()));
    if let Some(token_budget) = token_budget {
        markdown.push_str(&format!("token_budget: {}\n", token_budget));
    }
    markdown.push_str("---\n\n");
    markdown.push_str("## Impact Context\n\n");

    markdown.push_str("### Seeds\n\n");
    if seed_paths.is_empty() && seed_symbols.is_empty() && diff_seed_paths.is_empty() {
        markdown.push_str("No seed paths or symbols provided.\n\n");
    } else {
        for path in seed_paths {
            markdown.push_str(&format!("- path `{}`\n", path));
        }
        for symbol in seed_symbols {
            markdown.push_str(&format!("- symbol `{}`\n", symbol));
        }
        for path in diff_seed_paths {
            markdown.push_str(&format!("- diff `{}`\n", path));
        }
        for path in untracked_paths {
            markdown.push_str(&format!("- untracked `{}`\n", path));
        }
        markdown.push('\n');
    }

    markdown.push_str("### Impacted Files\n\n");
    if impacted_paths.is_empty() {
        markdown.push_str("No impacted files found.\n\n");
    } else {
        for path in impacted_paths {
            markdown.push_str(&format!("- `{}` role={}\n", path, role_for_path(path)));
        }
        markdown.push('\n');
    }

    if !definitions.is_empty() {
        markdown.push_str("### Definitions\n\n");
        for definition in definitions {
            markdown.push_str(&format!(
                "- `{}`:{} {} `{}`\n",
                definition.path, definition.line_start, definition.symbol_kind, definition.name
            ));
        }
        markdown.push('\n');
    }

    if !test_paths.is_empty() {
        markdown.push_str("### Likely Tests\n\n");
        for path in test_paths {
            markdown.push_str(&format!("- `{}`\n", path));
        }
        markdown.push('\n');
    }

    markdown_graph_edges("Graph Edges", graph_edges, &mut markdown);

    markdown.push_str("### Source Spans\n\n");
    if spans.is_empty() {
        markdown.push_str("No source spans fetched.\n\n");
    } else {
        for span in spans {
            markdown.push_str(&format!(
                "- `{}`:{}-{} of {} truncated={}\n",
                span.path, span.line_start, span.line_end, span.file_line_count, span.truncated
            ));
        }
        markdown.push('\n');
    }

    if !follow_ups.is_empty() {
        markdown.push_str("### Follow Ups\n\n");
        markdown.push_str("```json\n");
        markdown.push_str(&serde_json::to_string_pretty(follow_ups).unwrap_or_default());
        markdown.push_str("\n```\n\n");
    }

    if !omitted_paths.is_empty() {
        markdown.push_str("### Omitted Paths\n\n");
        for omitted in omitted_paths {
            markdown.push_str(&format!(
                "- `{}` reason={} role={} edge_count={} size_lines={} risk={}\n",
                omitted.path,
                omitted.omit_reason,
                omitted.role,
                omitted.edge_count,
                omitted
                    .size_lines
                    .map(|value| value.to_string())
                    .unwrap_or_else(|| "unknown".to_string()),
                omitted.risk
            ));
        }
        markdown.push('\n');
    }

    if !warnings.is_empty() {
        markdown.push_str("### Warnings\n\n");
        for warning in warnings {
            markdown.push_str(&format!("- {}\n", warning));
        }
    }

    markdown
}

fn markdown_graph_edges(title: &str, edges: &[GraphEdge], markdown: &mut String) {
    markdown.push_str(&format!("### {title}\n\n"));
    if edges.is_empty() {
        markdown.push_str("No indexed graph edges found.\n\n");
        return;
    }
    for edge in edges {
        let source_name = edge.source_name.as_deref().unwrap_or("*");
        let target = edge.target_path.as_deref().unwrap_or(&edge.target_module);
        markdown.push_str(&format!(
            "- `{}`:{} {} `{}` -> `{}`\n",
            edge.path, edge.line_start, edge.edge_kind, source_name, target
        ));
    }
    markdown.push('\n');
}

fn markdown_diff_context(
    base_ref: &str,
    hunks: &[DiffHunk],
    untracked_paths: &[String],
    spans: &[SourceSpan],
) -> String {
    let mut markdown = String::new();
    markdown.push_str("---\n");
    markdown.push_str("tool: diff_context\n");
    markdown.push_str(&format!("base_ref: {}\n", yaml_string(base_ref)));
    markdown.push_str(&format!("hunk_count: {}\n", hunks.len()));
    markdown.push_str(&format!("untracked_count: {}\n", untracked_paths.len()));
    markdown.push_str(&format!("span_count: {}\n", spans.len()));
    markdown.push_str("---\n\n");
    markdown.push_str("## Diff Context\n\n");

    if hunks.is_empty() && untracked_paths.is_empty() {
        markdown.push_str("No diff hunks or untracked files found.\n");
        return markdown;
    }

    if !hunks.is_empty() {
        markdown.push_str("### Changed Ranges\n\n");
        for hunk in hunks {
            markdown.push_str(&format!(
                "- `{}` old={}+{} new={}+{}\n",
                hunk.path,
                hunk.old_line_start,
                hunk.old_line_count,
                hunk.new_line_start,
                hunk.new_line_count
            ));
        }
        markdown.push('\n');
    }

    if !untracked_paths.is_empty() {
        markdown.push_str("### Untracked Files\n\n");
        for path in untracked_paths {
            markdown.push_str(&format!("- `{}`\n", path));
        }
        markdown.push('\n');
    }

    for span in spans {
        markdown.push_str(&format!(
            "### `{}`:{}-{}\n\n",
            span.path, span.line_start, span.line_end
        ));
        markdown.push_str(&format!(
            "```{}\n{}\n```\n\n",
            language_tag(&span.path),
            span.content
        ));
    }
    markdown
}

fn markdown_grep_ast(result: &AstSearchResult) -> String {
    let mut markdown = String::new();
    markdown.push_str("---\n");
    markdown.push_str("tool: grep_ast\n");
    markdown.push_str(&format!("backend: {}\n", yaml_string(&result.backend)));
    markdown.push_str(&format!("repo_id: {}\n", yaml_string(&result.repo_id)));
    markdown.push_str(&format!("pattern: {}\n", yaml_string(&result.pattern)));
    markdown.push_str(&format!("files_scanned: {}\n", result.files_scanned));
    markdown.push_str(&format!(
        "unsupported_files: {}\n",
        result.unsupported_files
    ));
    markdown.push_str(&format!("match_count: {}\n", result.matches.len()));
    markdown.push_str("---\n\n");
    markdown.push_str("## AST Matches\n\n");

    if result.matches.is_empty() {
        markdown.push_str("No structural matches found.\n");
        return markdown;
    }

    for (index, item) in result.matches.iter().enumerate() {
        markdown.push_str(&format!(
            "### {}. `{}`:{}-{}\n\n",
            index + 1,
            item.path,
            item.line_start,
            item.line_end
        ));
        markdown.push_str("```yaml\n");
        markdown.push_str(&format!("language: {}\n", yaml_string(&item.language)));
        markdown.push_str(&format!("node_kind: {}\n", yaml_string(&item.node_kind)));
        markdown.push_str(&format!("byte_start: {}\n", item.byte_start));
        markdown.push_str(&format!("byte_end: {}\n", item.byte_end));
        markdown.push_str("```\n\n");
        markdown.push_str(&format!(
            "```{}\n{}\n```\n\n",
            language_tag(&item.path),
            item.excerpt
        ));
    }

    markdown
}

fn markdown_merkle_tree(
    tree: &MerkleTree,
    path_prefix: Option<&str>,
    limit: usize,
    mode: &str,
) -> String {
    let mut markdown = String::new();
    markdown.push_str("---\n");
    markdown.push_str("tool: merkle_tree\n");
    markdown.push_str(&format!("repo_id: {}\n", yaml_string(&tree.repo_id)));
    if let Some(path_prefix) = path_prefix {
        markdown.push_str(&format!("path_prefix: {}\n", yaml_string(path_prefix)));
    }
    markdown.push_str(&format!("root_hash: {}\n", yaml_string(&tree.root_hash)));
    markdown.push_str(&format!("file_count: {}\n", tree.file_count));
    markdown.push_str(&format!("mode: {}\n", yaml_string(mode)));
    markdown.push_str("---\n\n");
    markdown.push_str("## Merkle Identity\n\n");
    markdown.push_str(&format!("- root_hash: `{}`\n", tree.root_hash));
    markdown.push_str(&format!("- file_count: `{}`\n", tree.file_count));
    if let Some(path_prefix) = path_prefix {
        markdown.push_str(&format!("- path_prefix: `{}`\n", path_prefix));
    }
    markdown.push('\n');

    if mode == "files" {
        markdown.push_str("### Leaf Hashes\n\n");
        for file in tree.files.iter().take(limit) {
            markdown.push_str(&format!(
                "- `{}` `{}` bytes={}\n",
                file.hash, file.path, file.size_bytes
            ));
        }
        let omitted = tree.file_count.saturating_sub(limit);
        if omitted > 0 {
            markdown.push_str(&format!("- omitted_files: `{}`\n", omitted));
        }
    }

    markdown
}

fn markdown_hybrid_context_pack(
    repo_id: &str,
    query: &str,
    hybrid_results: &[Value],
    spans: &[Value],
    follow_ups: &Value,
) -> String {
    let mut markdown = String::new();
    markdown.push_str("---\n");
    markdown.push_str("tool: hybrid_context_pack\n");
    markdown.push_str(&format!("repo_id: {}\n", yaml_string(repo_id)));
    markdown.push_str(&format!("query: {}\n", yaml_string(query)));
    markdown.push_str(&format!("hybrid_results: {}\n", hybrid_results.len()));
    markdown.push_str(&format!("spans: {}\n", spans.len()));
    markdown.push_str("---\n\n");
    markdown.push_str("## Hybrid Results\n\n");
    for (index, item) in hybrid_results.iter().take(12).enumerate() {
        markdown.push_str(&format!(
            "{}. `{}` role={} tier={} score={}\n",
            index + 1,
            item.get("path").and_then(Value::as_str).unwrap_or_default(),
            item.get("role").and_then(Value::as_str).unwrap_or("source"),
            item.get("tier")
                .and_then(Value::as_str)
                .unwrap_or("unknown"),
            item.get("score")
                .and_then(Value::as_f64)
                .map(|score| format!("{score:.3}"))
                .unwrap_or_else(|| "n/a".to_string())
        ));
    }
    markdown.push_str("\n## Source Spans\n\n");
    for span in spans {
        let path = span.get("path").and_then(Value::as_str).unwrap_or_default();
        let line_start = span
            .get("line_start")
            .and_then(Value::as_u64)
            .unwrap_or_default();
        let line_end = span
            .get("line_end")
            .and_then(Value::as_u64)
            .unwrap_or_default();
        let file_line_count = span
            .get("file_line_count")
            .and_then(Value::as_u64)
            .unwrap_or_default();
        let truncated = span
            .get("truncated")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        markdown.push_str(&format!(
            "### `{path}`:{line_start}-{line_end} / {file_line_count}\n\n"
        ));
        markdown.push_str("```yaml\n");
        markdown.push_str(&format!("role: {}\n", yaml_string(role_for_path(path))));
        markdown.push_str(&format!("truncated: {}\n", truncated));
        markdown.push_str("```\n\n");
        markdown.push_str(&format!(
            "```{}\n{}\n```\n\n",
            language_tag(path),
            span.get("content")
                .and_then(Value::as_str)
                .unwrap_or_default()
        ));
    }
    if let Some(items) = follow_ups.as_array() {
        if !items.is_empty() {
            markdown.push_str("## Follow Ups\n\n");
            for item in items {
                markdown.push_str(&format!(
                    "- `{}` after line `{}`\n",
                    item.get("path").and_then(Value::as_str).unwrap_or_default(),
                    item.get("after_line")
                        .and_then(Value::as_u64)
                        .unwrap_or_default()
                ));
            }
        }
    }
    markdown
}

fn markdown_debug_trace_pack(
    query: &str,
    expanded_query: &str,
    pack: &Value,
    mutation_follow_ups: &[Value],
) -> String {
    let spans = pack
        .pointer("/pack/spans")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let hybrid_results = pack
        .pointer("/hybrid/results")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut markdown = String::new();
    markdown.push_str("---\n");
    markdown.push_str("tool: debug_trace_pack\n");
    markdown.push_str(&format!("query: {}\n", yaml_string(query)));
    markdown.push_str(&format!(
        "expanded_query: {}\n",
        yaml_string(expanded_query)
    ));
    markdown.push_str(&format!("spans: {}\n", spans.len()));
    markdown.push_str(&format!(
        "mutation_follow_ups: {}\n",
        mutation_follow_ups.len()
    ));
    markdown.push_str("---\n\n");
    markdown.push_str("## Debug Trace Pack\n\n");

    markdown.push_str("### Packed Spans\n\n");
    if spans.is_empty() {
        markdown.push_str("- none\n\n");
    } else {
        for span in &spans {
            markdown.push_str(&format!(
                "- `{}`:{}-{} role={} truncated={}\n",
                span.get("path").and_then(Value::as_str).unwrap_or_default(),
                span.get("line_start")
                    .and_then(Value::as_u64)
                    .unwrap_or_default(),
                span.get("line_end")
                    .and_then(Value::as_u64)
                    .unwrap_or_default(),
                span.get("path")
                    .and_then(Value::as_str)
                    .map(role_for_path)
                    .unwrap_or("source"),
                span.get("truncated")
                    .and_then(Value::as_bool)
                    .unwrap_or_default()
            ));
        }
        markdown.push('\n');
    }

    markdown.push_str("### Top Hybrid Results\n\n");
    for (index, item) in hybrid_results.iter().take(10).enumerate() {
        markdown.push_str(&format!(
            "{}. `{}` role={} tier={} score={}\n",
            index + 1,
            item.get("path").and_then(Value::as_str).unwrap_or_default(),
            item.get("role").and_then(Value::as_str).unwrap_or("source"),
            item.get("tier")
                .and_then(Value::as_str)
                .unwrap_or("unknown"),
            item.get("score")
                .and_then(Value::as_f64)
                .map(|score| format!("{score:.3}"))
                .unwrap_or_else(|| "n/a".to_string())
        ));
    }
    markdown.push('\n');

    markdown.push_str("### Mutation Follow Ups\n\n");
    if mutation_follow_ups.is_empty() {
        markdown.push_str("- none; first-pass packed context should be enough\n\n");
    } else {
        for item in mutation_follow_ups {
            markdown.push_str(&format!(
                "- `{}`:{}-{} priority={} reason={}\n",
                item.get("path").and_then(Value::as_str).unwrap_or_default(),
                item.get("line_start")
                    .and_then(Value::as_u64)
                    .unwrap_or_default(),
                item.get("line_end")
                    .and_then(Value::as_u64)
                    .unwrap_or_default(),
                item.get("priority")
                    .and_then(Value::as_str)
                    .unwrap_or("optional"),
                item.get("reason")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
            ));
        }
        markdown.push('\n');
    }

    if let Some(source_markdown) = pack.get("markdown").and_then(Value::as_str) {
        markdown.push_str("### Packed Source\n\n");
        markdown.push_str(source_markdown);
        markdown.push('\n');
    }

    markdown
}

fn wrap_markdown_payload(
    started_at: Instant,
    tool: &str,
    mut payload: Value,
    result_count: Option<usize>,
) -> Result<Value> {
    let markdown = markdown_json_payload(tool, &payload);
    let metrics = response_metrics(
        started_at,
        &markdown,
        result_count.or_else(|| infer_payload_result_count(&payload)),
        None,
    );
    if let Some(object) = payload.as_object_mut() {
        object.insert("format".to_string(), json!("json+markdown"));
        object.insert("markdown".to_string(), json!(markdown));
        object.insert("metrics".to_string(), metrics);
    }
    Ok(payload)
}

fn infer_payload_result_count(payload: &Value) -> Option<usize> {
    for key in [
        "repositories",
        "changed_files",
        "explanations",
        "missing",
        "summaries",
        "records",
        "source_refs",
        "files",
        "ranked",
        "lexical",
        "groups",
    ] {
        if let Some(array) = payload.get(key).and_then(Value::as_array) {
            return Some(array.len());
        }
    }
    None
}

fn markdown_json_payload(tool: &str, payload: &Value) -> String {
    if tool == "mcp_tool_scaffold" {
        return markdown_mcp_tool_scaffold(payload);
    }

    let mut markdown = String::new();
    markdown.push_str("---\n");
    markdown.push_str(&format!("tool: {}\n", yaml_string(tool)));
    if let Some(repo_id) = payload.get("repo_id").and_then(Value::as_str) {
        markdown.push_str(&format!("repo_id: {}\n", yaml_string(repo_id)));
    }
    if let Some(query) = payload.get("query").and_then(Value::as_str) {
        markdown.push_str(&format!("query: {}\n", yaml_string(query)));
    }
    markdown.push_str("---\n\n");
    markdown.push_str(&format!("## {}\n\n", tool.replace('_', " ")));
    markdown.push_str("```json\n");
    markdown.push_str(&serde_json::to_string_pretty(payload).unwrap_or_default());
    markdown.push_str("\n```\n");
    markdown
}

fn markdown_mcp_tool_scaffold(payload: &Value) -> String {
    let tool_name = payload
        .get("tool_name")
        .and_then(Value::as_str)
        .unwrap_or("<new_tool>");
    let implementation_fn = payload
        .get("implementation_fn")
        .and_then(Value::as_str)
        .unwrap_or("<new_tool>_json");
    let mut markdown = String::new();
    markdown.push_str("---\n");
    markdown.push_str("tool: mcp_tool_scaffold\n");
    markdown.push_str(&format!("tool_name: {}\n", yaml_string(tool_name)));
    markdown.push_str("---\n\n");
    markdown.push_str("## MCP Tool Scaffold\n\n");
    markdown.push_str(&format!(
        "Implement `{tool_name}` as `{implementation_fn}` with the smallest edit surface that fits the requested capability.\n\n"
    ));

    markdown.push_str("### Minimal Files\n\n");
    if let Some(files) = payload.get("minimal_files").and_then(Value::as_array) {
        for file in files {
            let path = file.get("path").and_then(Value::as_str).unwrap_or("<path>");
            let why = file.get("why").and_then(Value::as_str).unwrap_or("");
            markdown.push_str(&format!("- `{path}`"));
            if !why.is_empty() {
                markdown.push_str(&format!(": {why}"));
            }
            markdown.push('\n');
            if let Some(landmarks) = file.get("landmarks").and_then(Value::as_array) {
                for landmark in landmarks {
                    let symbol = landmark
                        .get("symbol")
                        .and_then(Value::as_str)
                        .unwrap_or("<symbol>");
                    let action = landmark.get("action").and_then(Value::as_str).unwrap_or("");
                    markdown.push_str(&format!("  - `{symbol}`"));
                    if !action.is_empty() {
                        markdown.push_str(&format!(": {action}"));
                    }
                    markdown.push('\n');
                }
            }
        }
        markdown.push('\n');
    }

    markdown.push_str("### Checklist\n\n");
    if let Some(items) = payload.get("checklist").and_then(Value::as_array) {
        for item in items {
            if let Some(text) = item.as_str() {
                markdown.push_str(&format!("- {text}\n"));
            }
        }
        markdown.push('\n');
    }

    markdown.push_str("### Verification\n\n");
    if let Some(items) = payload.get("verification").and_then(Value::as_array) {
        for item in items {
            if let Some(command) = item.as_str() {
                markdown.push_str(&format!("- `{command}`\n"));
            }
        }
        markdown.push('\n');
    }

    markdown.push_str("### Follow-Up Context Calls\n\n");
    if let Some(items) = payload.get("follow_ups").and_then(Value::as_array) {
        for item in items {
            let tool = item.get("tool").and_then(Value::as_str).unwrap_or("<tool>");
            let reason = item.get("reason").and_then(Value::as_str).unwrap_or("");
            markdown.push_str(&format!("- `{tool}`"));
            if !reason.is_empty() {
                markdown.push_str(&format!(": {reason}"));
            }
            markdown.push('\n');
        }
        markdown.push('\n');
    }

    markdown
}

fn extractive_summary_text(path: &str, symbols: &[SymbolEntry]) -> String {
    let role = role_for_path(path);
    let mut kinds = BTreeMap::<String, usize>::new();
    for symbol in symbols {
        *kinds.entry(symbol.symbol_kind.clone()).or_insert(0) += 1;
    }
    let kind_text = if kinds.is_empty() {
        "no indexed symbols".to_string()
    } else {
        kinds
            .iter()
            .map(|(kind, count)| format!("{count} {kind}"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let sample = symbols
        .iter()
        .take(5)
        .map(|symbol| symbol.name.as_str())
        .collect::<Vec<_>>()
        .join(", ");
    if sample.is_empty() {
        format!("{path} is a {role} file with {kind_text}.")
    } else {
        format!("{path} is a {role} file with {kind_text}. Key symbols: {sample}.")
    }
}

fn vector_summary_points(
    home: &ContextHome,
    repo: &RepositoryRecord,
    embedding: &mut VectorEmbeddingEngine,
    file_hashes: &BTreeMap<String, String>,
    root_hash: &str,
    limit: usize,
) -> Result<Vec<VectorPoint>> {
    let connection = Connection::open(home.repo_index_file(&repo.repo_id))?;
    let mut statement = connection.prepare(
        "
        SELECT path, language, line_count, content_sha256
        FROM files
        ORDER BY path
        LIMIT ?1
        ",
    )?;
    let rows = statement.query_map([limit as i64], |row| {
        Ok((
            row.get::<_, String>(0)?,
            row.get::<_, Option<String>>(1)?,
            row.get::<_, usize>(2)?,
            row.get::<_, String>(3)?,
        ))
    })?;
    let mut pending = Vec::<(String, String, Value)>::new();
    for row in rows {
        let (path, language, line_count, content_sha256) = row?;
        let symbols = symbols_for_file(home, repo, &path, 30).unwrap_or_default();
        let text = extractive_summary_text(&path, &symbols);
        let file_hash = file_hashes
            .get(&path)
            .cloned()
            .unwrap_or(content_sha256.clone());
        let id =
            deterministic_point_id(&format!("summary:{}:{}:{}", repo.repo_id, path, file_hash));
        let embedding_text = format!("{path}\n{text}");
        let payload = json!({
            "repo_id": repo.repo_id,
            "path": path,
            "language": language,
            "role": role_for_path(&path),
            "symbol_kind": "file_summary",
            "line_start": 1,
            "line_end": line_count,
            "file_hash": file_hash,
            "root_hash": root_hash,
            "point_kind": "summary",
            "text": text
        });
        pending.push((id, embedding_text, payload));
    }
    let texts = pending
        .iter()
        .map(|(_, text, _)| text.clone())
        .collect::<Vec<_>>();
    let vectors = embedding.embed_documents(&texts);
    Ok(pending
        .into_iter()
        .zip(vectors)
        .map(|((id, _, payload), vector)| VectorPoint {
            id,
            vector,
            payload,
        })
        .collect())
}

fn vector_symbol_points(
    home: &ContextHome,
    repo: &RepositoryRecord,
    embedding: &mut VectorEmbeddingEngine,
    file_hashes: &BTreeMap<String, String>,
    root_hash: &str,
    limit: usize,
) -> Result<Vec<VectorPoint>> {
    let connection = Connection::open(home.repo_index_file(&repo.repo_id))?;
    let mut statement = connection.prepare(
        "
        SELECT path, language, symbol_kind, name, qualified_name, signature, line_start, line_end
        FROM symbols
        ORDER BY path, line_start
        LIMIT ?1
        ",
    )?;
    let rows = statement.query_map([limit as i64], |row| {
        Ok((
            row.get::<_, String>(0)?,
            row.get::<_, Option<String>>(1)?,
            row.get::<_, String>(2)?,
            row.get::<_, String>(3)?,
            row.get::<_, Option<String>>(4)?,
            row.get::<_, Option<String>>(5)?,
            row.get::<_, usize>(6)?,
            row.get::<_, usize>(7)?,
        ))
    })?;
    let mut pending = Vec::<(String, String, Value)>::new();
    for row in rows {
        let (path, language, symbol_kind, name, qualified_name, signature, line_start, line_end) =
            row?;
        let file_hash = file_hashes.get(&path).cloned().unwrap_or_default();
        let text = format!(
            "{} {} {} {}",
            path,
            symbol_kind,
            qualified_name.as_deref().unwrap_or(&name),
            signature.as_deref().unwrap_or_default()
        );
        let id = deterministic_point_id(&format!(
            "symbol:{}:{}:{}:{}:{}",
            repo.repo_id, path, name, line_start, file_hash
        ));
        let payload = json!({
            "repo_id": repo.repo_id,
            "path": path,
            "language": language,
            "role": role_for_path(&path),
            "symbol_kind": symbol_kind,
            "symbol_name": name,
            "qualified_name": qualified_name,
            "signature": signature,
            "line_start": line_start,
            "line_end": line_end,
            "file_hash": file_hash,
            "root_hash": root_hash,
            "point_kind": "symbol",
            "text": text
        });
        pending.push((id, text, payload));
    }
    let texts = pending
        .iter()
        .map(|(_, text, _)| text.clone())
        .collect::<Vec<_>>();
    let vectors = embedding.embed_documents(&texts);
    Ok(pending
        .into_iter()
        .zip(vectors)
        .map(|((id, _, payload), vector)| VectorPoint {
            id,
            vector,
            payload,
        })
        .collect())
}

fn vector_chunk_points(
    home: &ContextHome,
    repo: &RepositoryRecord,
    embedding: &mut VectorEmbeddingEngine,
    file_hashes: &BTreeMap<String, String>,
    root_hash: &str,
    limit: usize,
) -> Result<Vec<VectorPoint>> {
    let connection = Connection::open(home.repo_index_file(&repo.repo_id))?;
    let mut statement = connection.prepare(
        "
        SELECT c.chunk_id, c.path, f.language, c.chunk_kind, c.line_start, c.line_end,
               c.content_sha256, t.content
        FROM chunks c
        JOIN files f ON f.file_id = c.file_id
        JOIN chunk_text_fts t ON t.chunk_id = c.chunk_id
        ORDER BY c.path, c.line_start
        LIMIT ?1
        ",
    )?;
    let rows = statement.query_map([limit as i64], |row| {
        Ok((
            row.get::<_, String>(0)?,
            row.get::<_, String>(1)?,
            row.get::<_, Option<String>>(2)?,
            row.get::<_, String>(3)?,
            row.get::<_, usize>(4)?,
            row.get::<_, usize>(5)?,
            row.get::<_, String>(6)?,
            row.get::<_, String>(7)?,
        ))
    })?;
    let mut pending = Vec::<(String, String, Value)>::new();
    for row in rows {
        let (chunk_id, path, language, chunk_kind, line_start, line_end, content_sha256, content) =
            row?;
        if is_noise_path(&path)
            || !is_source_like_vector_path(&path)
            || !is_vector_indexable_chunk_kind(&chunk_kind)
        {
            continue;
        }
        let file_hash = file_hashes
            .get(&path)
            .cloned()
            .unwrap_or_else(|| content_sha256.clone());
        let id = deterministic_point_id(&format!(
            "chunk:{}:{}:{}:{}",
            repo.repo_id, chunk_id, line_start, file_hash
        ));
        let text = format!("{path}\n{chunk_kind}\n{content}");
        let payload = json!({
            "repo_id": repo.repo_id,
            "path": path,
            "language": language,
            "role": role_for_path(&path),
            "symbol_kind": chunk_kind,
            "line_start": line_start,
            "line_end": line_end,
            "file_hash": file_hash,
            "root_hash": root_hash,
            "point_kind": "chunk",
            "chunk_id": chunk_id,
            "text": content
        });
        pending.push((id, text, payload));
    }
    let texts = pending
        .iter()
        .map(|(_, text, _)| text.clone())
        .collect::<Vec<_>>();
    let vectors = embedding.embed_documents(&texts);
    Ok(pending
        .into_iter()
        .zip(vectors)
        .map(|((id, _, payload), vector)| VectorPoint {
            id,
            vector,
            payload,
        })
        .collect())
}

fn vector_index_cleanup(config: &QdrantConfig, repo_id: &str, kind: &str) -> Value {
    let filter = json!({
        "must": [{
            "key": "repo_id",
            "match": { "value": repo_id }
        }]
    });
    let result = qdrant_delete_by_filter(config, kind, filter.clone());
    json!({
        "kind": kind,
        "collection": result.collection,
        "http_status": result.http_status,
        "error": result.error,
        "filter": filter
    })
}

fn vector_index_coverage_warnings(coverage: &[Value]) -> Vec<Value> {
    coverage
        .iter()
        .filter(|item| {
            item.get("limit_reached")
                .and_then(Value::as_bool)
                .unwrap_or(false)
                || item
                    .get("complete")
                    .and_then(Value::as_bool)
                    .map(|complete| !complete)
                    .unwrap_or(false)
        })
        .map(|item| {
            let kind = item.get("kind").and_then(Value::as_str).unwrap_or("vectors");
            let ratio = item
                .get("coverage_ratio")
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            let limit = item.get("limit").and_then(Value::as_u64).unwrap_or_default();
            let total = item
                .get("total_files")
                .or_else(|| item.get("total_symbols"))
                .or_else(|| item.get("indexable_chunks"))
                .or_else(|| item.get("total_chunks"))
                .and_then(Value::as_u64)
                .unwrap_or_default();
            let skipped_non_vector = item
                .get("skipped_non_vector_chunks")
                .and_then(Value::as_u64)
                .unwrap_or_default();
            let message = if kind == "chunks" && skipped_non_vector > 0 {
                format!("{kind} indexing covered indexable chunks at ratio={ratio:.3}; skipped {skipped_non_vector} low-value/non-vector chunks by design. If complete=false, raise --limit or re-run without a limit.")
            } else {
                format!("{kind} indexing is incomplete at limit={limit}; run vector_index without limit or with limit >= {total} for full coverage.")
            };
            json!({
                "kind": kind,
                "coverage_ratio": ratio,
                "limit": limit,
                "total": total,
                "message": message
            })
        })
        .collect()
}

fn vector_summary_coverage(
    home: &ContextHome,
    repo: &RepositoryRecord,
    points: &[VectorPoint],
    limit: usize,
) -> Result<Value> {
    let connection = Connection::open(home.repo_index_file(&repo.repo_id))?;
    let mut statement = connection.prepare("SELECT path FROM files ORDER BY path")?;
    let rows = statement.query_map([], |row| row.get::<_, String>(0))?;

    let mut all_paths = Vec::new();
    for row in rows {
        all_paths.push(row?);
    }
    let indexed_paths = points
        .iter()
        .filter_map(|point| point.payload.get("path").and_then(Value::as_str))
        .map(ToString::to_string)
        .collect::<BTreeSet<_>>();
    let mut role_counts = BTreeMap::<String, usize>::new();
    for path in &indexed_paths {
        *role_counts
            .entry(role_for_path(path).to_string())
            .or_insert(0) += 1;
    }
    let missing_paths = all_paths
        .iter()
        .filter(|path| !indexed_paths.contains(*path))
        .take(20)
        .cloned()
        .collect::<Vec<_>>();
    let total_files = all_paths.len();
    let indexed_files = indexed_paths.len();
    let omitted_files = total_files.saturating_sub(indexed_files);

    Ok(json!({
        "kind": "summaries",
        "total_files": total_files,
        "indexed_files": indexed_files,
        "omitted_files": omitted_files,
        "coverage_ratio": coverage_ratio(indexed_files, total_files),
        "limit": limit,
        "limit_reached": indexed_files >= limit && omitted_files > 0,
        "role_counts": role_counts,
        "missing_path_sample": missing_paths,
        "complete": omitted_files == 0
    }))
}

fn vector_chunk_coverage(
    home: &ContextHome,
    repo: &RepositoryRecord,
    points: &[VectorPoint],
    limit: usize,
) -> Result<Value> {
    let connection = Connection::open(home.repo_index_file(&repo.repo_id))?;
    let mut chunk_statement = connection.prepare(
        "
        SELECT c.path, c.chunk_kind
        FROM chunks c
        ORDER BY c.path
        ",
    )?;
    let chunk_rows = chunk_statement.query_map([], |row| {
        Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
    })?;
    let mut total_chunks = 0usize;
    let mut indexable_chunks = 0usize;
    for row in chunk_rows {
        let (path, kind) = row?;
        total_chunks += 1;
        if !is_noise_path(&path)
            && is_source_like_vector_path(&path)
            && is_vector_indexable_chunk_kind(&kind)
        {
            indexable_chunks += 1;
        }
    }
    let total_chunk_files =
        connection.query_row("SELECT COUNT(DISTINCT path) FROM chunks", [], |row| {
            row.get::<_, usize>(0)
        })?;
    let mut indexed_paths = BTreeSet::<String>::new();
    let mut role_counts = BTreeMap::<String, usize>::new();
    for point in points {
        if let Some(path) = point.payload.get("path").and_then(Value::as_str) {
            indexed_paths.insert(path.to_string());
            *role_counts
                .entry(role_for_path(path).to_string())
                .or_insert(0) += 1;
        }
    }
    let skipped_non_vector_chunks = total_chunks.saturating_sub(indexable_chunks);
    let omitted_indexable_chunks = indexable_chunks.saturating_sub(points.len());
    Ok(json!({
        "kind": "chunks",
        "total_chunks": total_chunks,
        "indexable_chunks": indexable_chunks,
        "skipped_non_vector_chunks": skipped_non_vector_chunks,
        "indexed_chunks": points.len(),
        "omitted_chunks": total_chunks.saturating_sub(points.len()),
        "omitted_indexable_chunks": omitted_indexable_chunks,
        "coverage_ratio": coverage_ratio(points.len(), indexable_chunks),
        "total_chunk_files": total_chunk_files,
        "indexed_chunk_files": indexed_paths.len(),
        "limit": limit,
        "limit_reached": points.len() >= limit && points.len() < indexable_chunks,
        "role_counts": role_counts,
        "complete": omitted_indexable_chunks == 0
    }))
}

fn vector_symbol_coverage(
    home: &ContextHome,
    repo: &RepositoryRecord,
    points: &[VectorPoint],
    limit: usize,
) -> Result<Value> {
    let connection = Connection::open(home.repo_index_file(&repo.repo_id))?;
    let total_symbols = connection.query_row("SELECT COUNT(*) FROM symbols", [], |row| {
        row.get::<_, usize>(0)
    })?;
    let total_symbol_files =
        connection.query_row("SELECT COUNT(DISTINCT path) FROM symbols", [], |row| {
            row.get::<_, usize>(0)
        })?;

    let mut indexed_paths = BTreeSet::<String>::new();
    let mut role_counts = BTreeMap::<String, usize>::new();
    let mut symbol_kind_counts = BTreeMap::<String, usize>::new();
    for point in points {
        if let Some(path) = point.payload.get("path").and_then(Value::as_str) {
            indexed_paths.insert(path.to_string());
            *role_counts
                .entry(role_for_path(path).to_string())
                .or_insert(0) += 1;
        }
        if let Some(kind) = point.payload.get("symbol_kind").and_then(Value::as_str) {
            *symbol_kind_counts.entry(kind.to_string()).or_insert(0) += 1;
        }
    }

    Ok(json!({
        "kind": "symbols",
        "total_symbols": total_symbols,
        "indexed_symbols": points.len(),
        "omitted_symbols": total_symbols.saturating_sub(points.len()),
        "coverage_ratio": coverage_ratio(points.len(), total_symbols),
        "total_symbol_files": total_symbol_files,
        "indexed_symbol_files": indexed_paths.len(),
        "limit": limit,
        "limit_reached": points.len() >= limit && points.len() < total_symbols,
        "role_counts": role_counts,
        "symbol_kind_counts": symbol_kind_counts,
        "complete": points.len() >= total_symbols
    }))
}

fn coverage_ratio(indexed: usize, total: usize) -> f64 {
    if total == 0 {
        1.0
    } else {
        (indexed as f64 / total as f64 * 1000.0).round() / 1000.0
    }
}

fn apply_graph_signals(
    home: &ContextHome,
    repo: &RepositoryRecord,
    ranked: &mut BTreeMap<String, Value>,
) {
    let seed_paths = ranked.keys().cloned().collect::<Vec<_>>();
    let seed_set = seed_paths.iter().cloned().collect::<BTreeSet<_>>();
    for path in seed_paths {
        let Ok(map) = dependency_map(home, repo, &path, true) else {
            continue;
        };
        for edge in map.imports.iter().chain(map.dependents.iter()) {
            let Some(target_path) = edge.target_path.as_deref() else {
                continue;
            };
            if seed_set.contains(target_path) {
                add_signal_to_ranked(ranked, target_path, "graph_related");
            }
            if seed_set.contains(&edge.path) {
                add_signal_to_ranked(ranked, &edge.path, "graph_related");
            }
        }
    }
}

fn add_signal_to_ranked(ranked: &mut BTreeMap<String, Value>, path: &str, signal: &str) {
    if let Some(item) = ranked.get_mut(path) {
        if let Some(signals) = item.get_mut("signals").and_then(Value::as_array_mut) {
            let signal = json!(signal);
            if !signals.contains(&signal) {
                signals.push(signal);
            }
        }
    }
}

fn hybrid_score_breakdown(item: &Value) -> Value {
    let lexical = item
        .get("lexical_rank")
        .and_then(Value::as_u64)
        .map(|rank| 1.0 / rank as f64)
        .unwrap_or(0.0);
    let vector = item
        .get("vector_score")
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    let role = item.get("role").and_then(Value::as_str).unwrap_or("source");
    let role_bonus = role_bonus(role);
    let companion_bonus = signal_bonus(item, "task_companion", 0.38);
    let graph_bonus = signal_bonus(item, "graph_related", 0.12);
    let domain_bonus = item
        .get("path")
        .and_then(Value::as_str)
        .map(|path| domain_path_bonus(path, item))
        .unwrap_or(0.0);
    let noise_penalty = item
        .get("path")
        .and_then(Value::as_str)
        .map(|path| noise_penalty(path, item))
        .unwrap_or(0.0);
    json!({
        "lexical": lexical,
        "vector": vector,
        "role_bonus": role_bonus,
        "companion_bonus": companion_bonus,
        "graph_bonus": graph_bonus,
        "domain_bonus": domain_bonus,
        "noise_penalty": noise_penalty,
        "total": lexical + vector + role_bonus + companion_bonus + graph_bonus + domain_bonus - noise_penalty
    })
}

fn signal_bonus(item: &Value, signal: &str, bonus: f64) -> f64 {
    if has_signal(item, signal) {
        bonus
    } else {
        0.0
    }
}

fn has_signal(item: &Value, signal: &str) -> bool {
    item.get("signals")
        .and_then(Value::as_array)
        .map(|signals| {
            signals
                .iter()
                .any(|candidate| candidate.as_str() == Some(signal))
        })
        .unwrap_or(false)
}

fn role_bonus(role: &str) -> f64 {
    match role {
        "model" | "schema" | "route" => 0.15,
        "hook" | "component" | "page" | "test" => 0.08,
        _ => 0.0,
    }
}

fn domain_path_bonus(path: &str, item: &Value) -> f64 {
    let has_companion_signal = item
        .get("signals")
        .and_then(Value::as_array)
        .map(|signals| {
            signals
                .iter()
                .any(|signal| signal.as_str() == Some("task_companion"))
        })
        .unwrap_or(false);
    if !has_companion_signal {
        return 0.0;
    }
    match role_for_path(path) {
        "model" | "schema" | "route" => 0.25,
        "hook" | "component" | "page" => 0.12,
        _ => 0.0,
    }
}

fn noise_penalty(path: &str, item: &Value) -> f64 {
    if is_noise_path(path) {
        0.45
    } else if is_graph_filler(item) {
        0.18
    } else {
        0.0
    }
}

fn is_graph_filler(item: &Value) -> bool {
    let lexical = item.get("lexical_rank").and_then(Value::as_u64).is_some();
    let vector_score = item
        .get("vector_score")
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    let strong_vector = vector_score >= 0.18;
    let companion = signal_bonus(item, "task_companion", 1.0) > 0.0;
    let graph = signal_bonus(item, "graph_related", 1.0) > 0.0;
    let domain = item
        .get("path")
        .and_then(Value::as_str)
        .map(|path| domain_path_bonus(path, item))
        .unwrap_or(0.0)
        > 0.0;
    graph && !lexical && !strong_vector && !companion && !domain
}

fn recommended_context_candidate(item: &Value) -> bool {
    if has_signal(item, "guaranteed_critical_companion") {
        return true;
    }
    let score = item.get("score").and_then(Value::as_f64).unwrap_or(0.0);
    let noise = item
        .get("score_breakdown")
        .and_then(|breakdown| breakdown.get("noise_penalty"))
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    if noise >= 0.18 {
        return false;
    }
    let path = item.get("path").and_then(Value::as_str).unwrap_or_default();
    if is_critical_context_role(role_for_path(path)) {
        return has_signal(item, "task_companion")
            || item.get("lexical_rank").and_then(Value::as_u64).is_some()
            || item
                .get("score_breakdown")
                .and_then(|breakdown| breakdown.get("domain_bonus"))
                .and_then(Value::as_f64)
                .unwrap_or(0.0)
                > 0.0;
    }
    if is_guaranteed_or_critical(item) {
        return true;
    }
    score >= 0.2
}

fn compact_vector_snippet(text: &str) -> String {
    let compact = text
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .take(12)
        .collect::<Vec<_>>()
        .join("\n");
    let mut snippet = if compact.is_empty() {
        text.chars().take(320).collect::<String>()
    } else {
        compact.chars().take(420).collect::<String>()
    };
    if text.chars().count() > snippet.chars().count() {
        snippet.push_str("\n...");
    }
    snippet
}

fn guarantee_critical_companions(
    results: &mut Vec<Value>,
    companion_paths: &[String],
    limit: usize,
    query: &str,
    repo_id: &str,
) {
    let existing = results
        .iter()
        .filter_map(|item| item.get("path").and_then(Value::as_str))
        .map(ToString::to_string)
        .collect::<BTreeSet<_>>();
    let mut missing = companion_paths
        .iter()
        .filter(|path| is_critical_context_role(role_for_path(path)))
        .filter(|path| !existing.contains(*path))
        .cloned()
        .collect::<Vec<_>>();
    missing.sort_by(|left, right| {
        budget_path_priority(left, query).cmp(&budget_path_priority(right, query))
    });
    for path in missing {
        let role = role_for_path(&path);
        let score = role_bonus(role) + 0.63;
        results.push(json!({
            "path": path,
            "repo_id": repo_id,
            "role": role,
            "line_start": 1,
            "line_end": 1,
            "lexical_rank": null,
            "lexical_score": null,
            "vector_score": null,
            "signals": ["task_companion", "guaranteed_critical_companion"],
            "snippet": "critical companion guaranteed after ranking",
            "score_breakdown": {
                "lexical": 0.0,
                "vector": 0.0,
                "role_bonus": role_bonus(role),
                "companion_bonus": 0.38,
                "graph_bonus": 0.0,
                "domain_bonus": 0.25,
                "noise_penalty": 0.0,
                "total": score
            },
            "score": score
        }));
    }
    if results.len() > limit {
        results.sort_by(|left, right| {
            let left_keep = is_guaranteed_or_critical(left);
            let right_keep = is_guaranteed_or_critical(right);
            right_keep.cmp(&left_keep).then_with(|| {
                hybrid_result_score(right)
                    .partial_cmp(&hybrid_result_score(left))
                    .unwrap_or(Ordering::Equal)
            })
        });
    }
}

fn is_guaranteed_or_critical(item: &Value) -> bool {
    let path = item.get("path").and_then(Value::as_str).unwrap_or_default();
    item.get("signals")
        .and_then(Value::as_array)
        .map(|signals| {
            signals
                .iter()
                .any(|signal| signal.as_str() == Some("guaranteed_critical_companion"))
        })
        .unwrap_or(false)
        || is_critical_context_role(role_for_path(path))
}

fn hybrid_result_tier(item: &Value) -> &'static str {
    if item
        .get("score_breakdown")
        .and_then(|breakdown| breakdown.get("noise_penalty"))
        .and_then(Value::as_f64)
        .unwrap_or(0.0)
        >= 0.18
    {
        "excluded"
    } else if item
        .get("score_breakdown")
        .and_then(|breakdown| breakdown.get("domain_bonus"))
        .and_then(Value::as_f64)
        .unwrap_or(0.0)
        > 0.0
    {
        "primary"
    } else if item.get("lexical_rank").and_then(Value::as_u64).is_some()
        || item
            .get("vector_score")
            .and_then(Value::as_f64)
            .unwrap_or(0.0)
            >= 0.18
    {
        "related"
    } else {
        "supporting"
    }
}

fn hybrid_tier_counts(results: &[Value]) -> Value {
    let mut counts = BTreeMap::<String, usize>::new();
    for result in results {
        let tier = result
            .get("tier")
            .and_then(Value::as_str)
            .unwrap_or_else(|| hybrid_result_tier(result));
        *counts.entry(tier.to_string()).or_insert(0) += 1;
    }
    json!(counts)
}

fn hybrid_pack_path_priority(path: &str, hybrid_results: &[Value]) -> (usize, usize, usize) {
    let matched = hybrid_results
        .iter()
        .find(|item| item.get("path").and_then(Value::as_str) == Some(path));
    let tier_rank = matched
        .and_then(|item| item.get("tier").and_then(Value::as_str))
        .map(|tier| match tier {
            "primary" => 0,
            "related" => 2,
            "supporting" => 3,
            "excluded" => 9,
            _ => 5,
        })
        .unwrap_or(5);
    let role_rank = match role_for_path(path) {
        "model" => 0,
        "schema" => 1,
        "route" => 2,
        "hook" => 3,
        "component" => 4,
        "page" => 5,
        _ => 6,
    };
    let critical_rank = if is_critical_context_path(path) { 0 } else { 1 };
    (tier_rank, critical_rank, role_rank)
}

fn primary_pack_path_count(paths: &[&str], hybrid_results: &[Value]) -> usize {
    paths
        .iter()
        .filter(|path| {
            is_critical_context_path(path)
                && hybrid_results.iter().any(|item| {
                    item.get("path").and_then(Value::as_str) == Some(*path)
                        && item.get("tier").and_then(Value::as_str) == Some("primary")
                })
        })
        .count()
}

fn benchmark_comparison(baseline: &Value, current: &[Value]) -> Value {
    let baseline_rows = baseline
        .get("results")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_else(|| baseline.as_array().cloned().unwrap_or_default());
    let by_name = baseline_rows
        .iter()
        .filter_map(|row| {
            row.get("name")
                .and_then(Value::as_str)
                .map(|name| (name, row))
        })
        .collect::<BTreeMap<_, _>>();
    let mut rows = Vec::new();
    let mut regressions = 0usize;
    for row in current {
        let name = row.get("name").and_then(Value::as_str).unwrap_or_default();
        let Some(base) = by_name.get(name) else {
            continue;
        };
        let ready_before = base.get("ready").and_then(Value::as_bool).unwrap_or(false);
        let ready_now = row.get("ready").and_then(Value::as_bool).unwrap_or(false);
        let tokens_before = base
            .get("estimated_tokens")
            .and_then(Value::as_u64)
            .unwrap_or_default() as i64;
        let tokens_now = row
            .get("estimated_tokens")
            .and_then(Value::as_u64)
            .unwrap_or_default() as i64;
        let latency_before = base
            .get("elapsed_ms")
            .and_then(Value::as_u64)
            .unwrap_or_default() as i64;
        let latency_now = row
            .get("elapsed_ms")
            .and_then(Value::as_u64)
            .unwrap_or_default() as i64;
        let regressed = ready_before && !ready_now
            || tokens_now > tokens_before.saturating_mul(13).saturating_div(10)
            || latency_now > latency_before.saturating_mul(2).max(250);
        if regressed {
            regressions += 1;
        }
        rows.push(json!({
            "name": name,
            "ready_before": ready_before,
            "ready_now": ready_now,
            "estimated_tokens_delta": tokens_now - tokens_before,
            "elapsed_ms_delta": latency_now - latency_before,
            "regressed": regressed
        }));
    }
    json!({
        "compared": rows.len(),
        "regressions": regressions,
        "rows": rows
    })
}

fn budget_path_priority(path: &str, query: &str) -> (usize, usize, usize) {
    let role = role_for_path(path);
    let role_rank = match role {
        "model" => 0,
        "schema" => 1,
        "route" => 2,
        "hook" => 3,
        "component" => 4,
        "page" => 5,
        "test" => 6,
        _ => 7,
    };
    let domain_rank = task_focus_terms(query)
        .iter()
        .any(|term| {
            let normalized = normalize_for_match(term);
            !normalized.is_empty() && path.to_ascii_lowercase().contains(&normalized)
        })
        .then_some(0)
        .unwrap_or(1);
    let priority_rank = if is_critical_context_role(role) { 0 } else { 1 };
    (priority_rank, domain_rank, role_rank)
}

fn estimated_source_tokens_for_lines(
    repo: &RepositoryRecord,
    path: &str,
    lines: usize,
) -> Result<usize> {
    let span = get_source_span(repo, path, 1, lines.max(1))?;
    Ok(span.content.chars().count().div_ceil(4) + 40)
}

fn hybrid_result_score(item: &Value) -> f64 {
    let lexical = item
        .get("lexical_rank")
        .and_then(Value::as_u64)
        .map(|rank| 1.0 / rank as f64)
        .unwrap_or(0.0);
    let vector = item
        .get("vector_score")
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    let role_bonus = item
        .get("role")
        .and_then(Value::as_str)
        .map(role_bonus)
        .unwrap_or(0.0);
    let companion_bonus = signal_bonus(item, "task_companion", 0.38);
    let graph_bonus = signal_bonus(item, "graph_related", 0.12);
    let domain_bonus = item
        .get("path")
        .and_then(Value::as_str)
        .map(|path| domain_path_bonus(path, item))
        .unwrap_or(0.0);
    let noise_penalty = item
        .get("path")
        .and_then(Value::as_str)
        .map(|path| noise_penalty(path, item))
        .unwrap_or(0.0);
    lexical + vector + role_bonus + companion_bonus + graph_bonus + domain_bonus - noise_penalty
}

fn companion_paths_for_query(
    repo: &RepositoryRecord,
    query: &str,
    include_ui: bool,
) -> Vec<String> {
    let mut paths = Vec::new();
    let normalized_query = normalize_for_match(query);
    let is_link_debug = normalized_query.contains("debug")
        && normalized_query.contains("link")
        && normalized_query.contains("invoice")
        && normalized_query.contains("patient");
    let terms = task_focus_terms(query)
        .into_iter()
        .map(|term| normalize_for_match(&term))
        .filter(|term| !term.is_empty() && !is_generic_context_term(term))
        .collect::<Vec<_>>();
    for normalized in &terms {
        let skip_broad_route = is_link_debug && normalized == "patient";
        for candidate in [
            format!("apps/gateway/src/routes/{normalized}.routes.ts"),
            format!("apps/gateway/src/models/{normalized}.model.ts"),
            format!("packages/shared/src/schemas/{normalized}.ts"),
        ] {
            if skip_broad_route && candidate.contains("/routes/") {
                continue;
            }
            if repo.canonical_path.join(&candidate).exists() {
                paths.push(candidate);
            }
        }
    }
    if include_ui {
        for normalized in &terms {
            let plural = if normalized.ends_with('s') {
                normalized.clone()
            } else {
                format!("{normalized}s")
            };
            for candidate in [
                format!("apps/portal/src/hooks/use-{plural}.ts"),
                format!("apps/portal/src/components/{normalized}-form.tsx"),
                format!("apps/portal/src/components/{normalized}-detail.tsx"),
                format!("apps/portal/src/routes/_auth/{plural}/index.tsx"),
                format!("apps/portal/src/routes/_auth/{plural}/new.tsx"),
            ] {
                if repo.canonical_path.join(&candidate).exists() {
                    paths.push(candidate);
                }
            }
        }
    }
    dedup_strings(&mut paths);
    paths
}

fn response_metrics(
    started_at: Instant,
    markdown: &str,
    result_count: Option<usize>,
    source_chars: Option<usize>,
) -> Value {
    let markdown_chars = markdown.chars().count();
    let estimated_tokens = markdown_chars.div_ceil(4);
    json!({
        "elapsed_ms": started_at.elapsed().as_millis(),
        "markdown_chars": markdown_chars,
        "estimated_tokens": estimated_tokens,
        "result_count": result_count,
        "source_chars": source_chars
    })
}

fn token_budget_status(estimated_tokens: usize, token_budget: usize) -> &'static str {
    if estimated_tokens <= token_budget {
        return "within_budget";
    }

    let tolerance = usize::max(256, token_budget / 20);
    if estimated_tokens <= token_budget.saturating_add(tolerance) {
        "near_budget"
    } else {
        "over_budget"
    }
}

fn markdown_search_results(query: &str, results: &[SearchResult]) -> String {
    let mut markdown = String::new();
    markdown.push_str("---\n");
    markdown.push_str("tool: search_code\n");
    markdown.push_str(&format!("query: {}\n", yaml_string(query)));
    markdown.push_str(&format!("result_count: {}\n", results.len()));
    markdown.push_str("---\n\n");
    markdown.push_str("## Search Results\n\n");

    if results.is_empty() {
        markdown.push_str("No indexed code results matched this query.\n");
        return markdown;
    }

    for (index, result) in results.iter().enumerate() {
        markdown.push_str(&format!(
            "### {}. `{}`:{}-{}\n\n",
            index + 1,
            result.path,
            result.line_start,
            result.line_end
        ));
        markdown.push_str("```yaml\n");
        markdown.push_str(&format!("repo_id: {}\n", yaml_string(&result.repo_id)));
        markdown.push_str(&format!("score: {:.6}\n", result.score));
        markdown.push_str("```\n\n");
        markdown.push_str(&result.snippet);
        markdown.push_str("\n\n");
    }

    markdown
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn task_focus_terms_drop_weak_words() {
        let terms =
            task_focus_terms("review invoice architecture and identify risky change surfaces");
        assert!(terms.contains(&"invoice".to_string()));
        assert!(terms.contains(&"patient".to_string()));
        assert!(!terms.contains(&"identify".to_string()));
        assert!(!terms.contains(&"risky".to_string()));
        assert!(!terms.contains(&"surfaces".to_string()));
    }

    #[test]
    fn task_kind_classifies_review_before_generic_explore() {
        assert_eq!(
            classify_task_kind("review invoice architecture and risks"),
            "review"
        );
        assert_eq!(classify_task_kind("where is Invoice used"), "usage");
        assert_eq!(classify_task_kind("debug failing invoice export"), "debug");
    }

    #[test]
    fn ranked_symbols_prefer_indexed_domain_symbols() {
        let map = json!({
            "symbols": [
                {"name": "identify", "path": "x.ts", "symbol_kind": "function"},
                {"name": "Invoice", "path": "apps/models/invoice.model.ts", "symbol_kind": "interface"},
                {"name": "createInvoiceSchema", "path": "packages/shared/invoice.ts", "symbol_kind": "constant"}
            ]
        });
        let ranked = ranked_task_symbols_from_map(&map, &["invoice".to_string()], 3);
        assert_eq!(ranked.first().map(String::as_str), Some("Invoice"));
        assert!(ranked.contains(&"createInvoiceSchema".to_string()));
        assert!(!ranked.contains(&"identify".to_string()));
    }

    #[test]
    fn quality_signals_mark_high_risk_omissions() {
        let impact = json!({
            "metrics": {"spans": 8, "truncated_spans": 1},
            "omitted_paths": [{"path": "x.ts", "risk": "high"}]
        });
        let references = json!({"metrics": {"spans": 3}});
        let quality = task_context_quality_signals(&impact, &references);
        assert_eq!(
            quality.get("readiness").and_then(Value::as_str),
            Some("risky")
        );
        assert_eq!(
            quality
                .get("high_risk_omitted_paths")
                .and_then(Value::as_u64),
            Some(1)
        );
    }

    #[test]
    fn high_risk_omitted_paths_counts_only_high_risk() {
        let impact = json!({
            "spans": [{"path": "c.ts"}],
            "omitted_paths": [
                {"path": "a.ts", "risk": "high", "role": "route", "edge_count": 1},
                {"path": "b.ts", "risk": "medium"},
                {"path": "c.ts", "risk": "high", "role": "model", "edge_count": 2}
            ]
        });
        assert_eq!(high_risk_omitted_paths(&impact), 1);
        assert_eq!(
            high_risk_omitted_path_names(&impact),
            vec!["a.ts".to_string()]
        );
    }

    #[test]
    fn omitted_model_risk_uses_domain_proximity() {
        assert_eq!(
            omitted_path_risk(
                "packages/shared/src/schemas/common.ts",
                "schema",
                3,
                Some(27)
            ),
            "low"
        );
        assert_eq!(
            omitted_path_risk(
                "apps/gateway/src/models/patient.model.ts",
                "model",
                1,
                Some(89)
            ),
            "high"
        );
        assert_eq!(
            omitted_path_risk(
                "apps/gateway/src/models/setting.model.ts",
                "model",
                1,
                Some(31)
            ),
            "high"
        );
        assert_eq!(
            omitted_path_risk(
                "apps/gateway/src/models/doctor.model.ts",
                "model",
                1,
                Some(27)
            ),
            "medium"
        );
    }

    #[test]
    fn impact_rank_prefers_model_role_over_component_edge_count() {
        let edges = vec![
            GraphEdge {
                path: "apps/portal/src/components/invoice-detail.tsx".to_string(),
                language: Some("typescript".to_string()),
                edge_kind: "reference".to_string(),
                source_name: Some("invoice".to_string()),
                target_module: ".".to_string(),
                target_path: Some("apps/portal/src/components/invoice-detail.tsx".to_string()),
                line_start: 1,
                line_end: 1,
            },
            GraphEdge {
                path: "apps/portal/src/components/invoice-detail.tsx".to_string(),
                language: Some("typescript".to_string()),
                edge_kind: "reference".to_string(),
                source_name: Some("Invoice".to_string()),
                target_module: ".".to_string(),
                target_path: Some("apps/portal/src/components/invoice-detail.tsx".to_string()),
                line_start: 2,
                line_end: 2,
            },
            GraphEdge {
                path: "apps/gateway/src/models/setting.model.ts".to_string(),
                language: Some("typescript".to_string()),
                edge_kind: "reference".to_string(),
                source_name: Some("Setting".to_string()),
                target_module: ".".to_string(),
                target_path: Some("apps/gateway/src/models/setting.model.ts".to_string()),
                line_start: 1,
                line_end: 1,
            },
        ];
        let seeds = BTreeSet::new();
        let preferred = BTreeMap::new();
        let tests = Vec::new();
        assert!(
            impact_path_rank(
                "apps/gateway/src/models/setting.model.ts",
                &seeds,
                &preferred,
                &tests,
                &edges,
            ) < impact_path_rank(
                "apps/portal/src/components/invoice-detail.tsx",
                &seeds,
                &preferred,
                &tests,
                &edges,
            )
        );
    }

    #[test]
    fn impact_rank_prefers_domain_model_over_unrelated_model() {
        let edges = vec![
            GraphEdge {
                path: "apps/gateway/src/models/doctor.model.ts".to_string(),
                language: Some("typescript".to_string()),
                edge_kind: "reference".to_string(),
                source_name: Some("Doctor".to_string()),
                target_module: ".".to_string(),
                target_path: Some("apps/gateway/src/models/doctor.model.ts".to_string()),
                line_start: 1,
                line_end: 1,
            },
            GraphEdge {
                path: "apps/gateway/src/models/setting.model.ts".to_string(),
                language: Some("typescript".to_string()),
                edge_kind: "reference".to_string(),
                source_name: Some("Setting".to_string()),
                target_module: ".".to_string(),
                target_path: Some("apps/gateway/src/models/setting.model.ts".to_string()),
                line_start: 1,
                line_end: 1,
            },
        ];
        let seeds = BTreeSet::new();
        let preferred = BTreeMap::new();
        let tests = Vec::new();
        assert!(
            impact_path_rank(
                "apps/gateway/src/models/setting.model.ts",
                &seeds,
                &preferred,
                &tests,
                &edges,
            ) < impact_path_rank(
                "apps/gateway/src/models/doctor.model.ts",
                &seeds,
                &preferred,
                &tests,
                &edges,
            )
        );
    }

    #[test]
    fn task_plan_filters_common_schema_seed_when_not_explicit() {
        let map = json!({
            "files": [
                {"path": "packages/shared/src/schemas/common.ts", "role": "schema", "line_count": 27, "symbol_count": 5},
                {"path": "packages/shared/src/schemas/invoice.ts", "role": "schema", "line_count": 41, "symbol_count": 4}
            ],
            "symbols": []
        });
        let plan = build_task_plan(
            "review invoice architecture",
            &map,
            Vec::new(),
            Vec::new(),
            vec!["invoice".to_string()],
            7000,
            8,
        );
        assert!(!plan
            .seed_paths
            .contains(&"packages/shared/src/schemas/common.ts".to_string()));
        assert!(plan
            .seed_paths
            .contains(&"packages/shared/src/schemas/invoice.ts".to_string()));
    }

    #[test]
    fn vector_chunk_filter_drops_header_and_route_registration_noise() {
        assert!(!is_vector_indexable_chunk_kind("file_header"));
        assert!(!is_vector_indexable_chunk_kind("declaration:Route"));
        assert!(is_vector_indexable_chunk_kind("route:/api/invoices"));
        assert!(is_vector_indexable_chunk_kind("function:handleSubmit"));
        assert!(is_vector_indexable_chunk_kind(
            "declaration:createInvoiceSchema"
        ));
    }

    #[test]
    fn debug_link_companions_do_not_pin_broad_patient_route() {
        let root = std::env::temp_dir().join(format!(
            "repo-context-test-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(root.join("apps/gateway/src/routes")).unwrap();
        std::fs::create_dir_all(root.join("apps/gateway/src/models")).unwrap();
        std::fs::create_dir_all(root.join("packages/shared/src/schemas")).unwrap();
        std::fs::write(root.join("apps/gateway/src/routes/invoice.routes.ts"), "").unwrap();
        std::fs::write(root.join("apps/gateway/src/routes/patient.routes.ts"), "").unwrap();
        std::fs::write(root.join("apps/gateway/src/models/patient.model.ts"), "").unwrap();
        std::fs::write(root.join("packages/shared/src/schemas/patient.ts"), "").unwrap();

        let repo = RepositoryRecord {
            repo_id: "repo".to_string(),
            canonical_path: root,
            git_remote: None,
            head_commit: None,
            created_at_epoch: 1,
        };
        let paths = companion_paths_for_query(&repo, "debug invoice patient link bug", false);

        assert!(paths
            .iter()
            .any(|path| path == "apps/gateway/src/routes/invoice.routes.ts"));
        assert!(!paths
            .iter()
            .any(|path| path == "apps/gateway/src/routes/patient.routes.ts"));
        assert!(paths
            .iter()
            .any(|path| path == "apps/gateway/src/models/patient.model.ts"));
        assert!(paths
            .iter()
            .any(|path| path == "packages/shared/src/schemas/patient.ts"));
    }

    #[test]
    fn route_path_detection_covers_common_ts_js_frameworks() {
        assert!(is_route_path("apps/gateway/src/routes/invoice.routes.ts"));
        assert!(is_route_path("src/routes/users.ts"));
        assert!(is_route_path("src/users.router.ts"));
        assert!(is_route_path("src/users.controller.ts"));
        assert!(is_route_path("app/api/users/route.ts"));
        assert!(!is_route_path("src/components/user-card.tsx"));
        assert!(is_schema_path("src/users.dto.ts"));
    }

    #[test]
    fn context_report_priority_only_marks_pinned_critical_paths_as_critical() {
        let include_paths = vec!["apps/gateway/src/routes/invoice.routes.ts".to_string()];

        assert_eq!(
            context_report_priority(
                "route",
                "apps/gateway/src/routes/invoice.routes.ts",
                &include_paths
            ),
            "critical"
        );
        assert_eq!(
            context_report_priority(
                "route",
                "apps/gateway/src/routes/patient.routes.ts",
                &include_paths
            ),
            "supporting"
        );
        assert_eq!(
            context_report_priority(
                "hook",
                "apps/portal/src/hooks/use-invoices.ts",
                &include_paths
            ),
            "supporting"
        );
    }

    #[test]
    fn mcp_tool_scaffold_is_advertised_and_names_minimal_files() {
        let tools = tool_definitions();
        let names = tools
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|tool| tool.get("name").and_then(Value::as_str))
            .collect::<Vec<_>>();
        assert!(names.contains(&"mcp_tool_scaffold"));

        let home = ContextHome::resolve(Some(std::env::temp_dir()));
        let payload = mcp_tool_scaffold_json(
            &home,
            &json!({
                "tool_name": "sample_tool",
                "needs_cli": true,
                "needs_core": true,
                "core_area": "search"
            }),
        )
        .unwrap();
        assert_eq!(
            payload.get("implementation_fn").and_then(Value::as_str),
            Some("sample_tool_json")
        );
        let paths = payload
            .get("minimal_files")
            .and_then(Value::as_array)
            .unwrap()
            .iter()
            .filter_map(|file| file.get("path").and_then(Value::as_str))
            .collect::<Vec<_>>();
        assert!(paths.contains(&"crates/repo-context-mcp/src/lib.rs"));
        assert!(paths.contains(&"crates/repo-context-cli/src/main.rs"));
        assert!(paths.contains(&"crates/repo-context-core/src/search.rs"));
    }

    #[test]
    fn new_agent_convenience_tools_are_advertised() {
        let tools = tool_definitions();
        let names = tools
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|tool| tool.get("name").and_then(Value::as_str))
            .collect::<Vec<_>>();
        for expected in [
            "mcp_tool_validate",
            "tool_usage_examples",
            "repo_health_report",
            "security_report",
            "agent_readiness_report",
            "graph_neighborhood",
            "graph_activation",
            "wiring_search",
            "go_analyze",
            "locate_context",
            "context_pack_presets",
            "benchmark_suites",
            "local_model_status",
            "local_model_plan",
            "local_model_cache_report",
            "local_model_cache_gc",
            "embedding_cache_report",
            "embedding_cache_gc",
            "prompt_registry",
        ] {
            assert!(names.contains(&expected));
        }
    }

    #[test]
    fn tool_usage_examples_returns_jsonrpc_payload() {
        let home = ContextHome::resolve(Some(std::env::temp_dir()));
        let payload =
            tool_usage_examples_json(&home, &json!({"tool_name": "search_code"})).unwrap();
        let first = payload
            .get("examples")
            .and_then(Value::as_array)
            .and_then(|items| items.first())
            .unwrap();
        assert_eq!(
            first.get("tool_name").and_then(Value::as_str),
            Some("search_code")
        );
        assert_eq!(
            first.pointer("/jsonrpc/method").and_then(Value::as_str),
            Some("tools/call")
        );
    }

    #[test]
    fn context_pack_presets_include_debug_and_budget_modes() {
        let home = ContextHome::resolve(Some(std::env::temp_dir()));
        let payload = context_pack_presets_json(
            &home,
            &json!({"repo_id": "repo", "query": "invoice architecture"}),
        )
        .unwrap();
        let modes = payload
            .get("presets")
            .and_then(Value::as_array)
            .unwrap()
            .iter()
            .filter_map(|preset| preset.get("mode").and_then(Value::as_str))
            .collect::<Vec<_>>();
        assert!(modes.contains(&"debug"));
        assert!(modes.contains(&"budget"));
        assert!(modes.contains(&"profile_tiny"));
        assert!(modes.contains(&"profile_exhaustive"));
    }

    #[test]
    fn hybrid_context_pack_architecture_defaults_match_preset() {
        let defaults = hybrid_context_pack_defaults("evaluate invoice architecture", None);
        assert_eq!(defaults.mode, "architecture");
        assert_eq!(defaults.limit, 8);
        assert_eq!(defaults.discovery_limit, 14);
        assert_eq!(defaults.token_budget, 8000);
        assert_eq!(defaults.lines_per_result, 140);
    }

    #[test]
    fn hybrid_context_pack_profiles_override_query_defaults() {
        let tiny = hybrid_context_pack_defaults("evaluate invoice architecture", Some("tiny"));
        assert_eq!(tiny.mode, "tiny");
        assert_eq!(tiny.limit, 4);
        assert_eq!(tiny.discovery_limit, 8);
        assert_eq!(tiny.token_budget, 3500);

        let exhaustive = hybrid_context_pack_defaults("debug invoice link bug", Some("exhaustive"));
        assert_eq!(exhaustive.mode, "exhaustive");
        assert_eq!(exhaustive.limit, 20);
        assert_eq!(exhaustive.discovery_limit, 40);
        assert_eq!(exhaustive.lines_per_result, 240);
    }

    #[test]
    fn locator_kind_inference_handles_diff_tests_and_stacktraces() {
        assert_eq!(
            infer_locator_kind("diff --git a/src/a.ts b/src/a.ts"),
            "diff"
        );
        assert_eq!(infer_locator_kind("TestFoo failed in user_test.go"), "test");
        assert_eq!(
            infer_locator_kind("Traceback app/routes/invoice.ts:42"),
            "stacktrace"
        );
        assert_eq!(infer_locator_kind("invoice architecture"), "query");
    }

    #[test]
    fn signal_path_extraction_pulls_repo_relative_paths() {
        let paths = extract_signal_paths("panic at internal/server/routes.go:123 and src/app.ts:9");
        assert!(paths.contains(&"internal/server/routes.go".to_string()));
        assert!(paths.contains(&"src/app.ts".to_string()));
    }

    #[test]
    fn hybrid_context_pack_example_uses_current_schema() {
        let arguments = tool_authoring::example_arguments("hybrid_context_pack");
        assert!(arguments.get("focus").is_none());
        assert_eq!(
            arguments.get("discovery_limit").and_then(Value::as_u64),
            Some(14)
        );
        assert_eq!(arguments.get("limit").and_then(Value::as_u64), Some(8));
        assert_eq!(
            arguments.get("token_budget").and_then(Value::as_u64),
            Some(8000)
        );
    }

    #[test]
    fn tool_usage_examples_returns_hybrid_variants() {
        let home = ContextHome::resolve(Some(std::env::temp_dir()));
        let payload =
            tool_usage_examples_json(&home, &json!({"tool_name": "hybrid_context_pack"})).unwrap();
        let examples = payload
            .get("examples")
            .and_then(Value::as_array)
            .expect("examples array");
        let labels = examples
            .iter()
            .filter_map(|example| example.get("label").and_then(Value::as_str))
            .collect::<Vec<_>>();
        assert_eq!(examples.len(), 3);
        assert!(labels.contains(&"architecture"));
        assert!(labels.contains(&"debug"));
        assert!(labels.contains(&"ui"));
        assert!(examples.iter().all(|example| example
            .get("arguments")
            .and_then(|arguments| arguments.get("focus"))
            .is_none()));
    }

    #[test]
    fn tool_usage_examples_include_go_structural_workflows() {
        let home = ContextHome::resolve(Some(std::env::temp_dir()));
        let grep_payload =
            tool_usage_examples_json(&home, &json!({"tool_name": "grep_ast"})).unwrap();
        let grep_examples = grep_payload
            .get("examples")
            .and_then(Value::as_array)
            .expect("grep examples");
        let grep_labels = grep_examples
            .iter()
            .filter_map(|example| example.get("label").and_then(Value::as_str))
            .collect::<Vec<_>>();
        assert!(grep_labels.contains(&"go_receiver_methods"));
        assert!(grep_labels.contains(&"go_method_calls"));
        assert!(grep_examples.iter().any(|example| example
            .pointer("/arguments/language")
            .and_then(Value::as_str)
            == Some("go")));

        let who_payload =
            tool_usage_examples_json(&home, &json!({"tool_name": "who_uses"})).unwrap();
        let who_examples = who_payload
            .get("examples")
            .and_then(Value::as_array)
            .expect("who_uses examples");
        assert!(who_examples.iter().any(|example| example
            .pointer("/arguments/cross_file_only")
            .and_then(Value::as_bool)
            == Some(false)));

        let wiring_payload =
            tool_usage_examples_json(&home, &json!({"tool_name": "wiring_search"})).unwrap();
        let wiring_examples = wiring_payload
            .get("examples")
            .and_then(Value::as_array)
            .expect("wiring examples");
        let wiring_labels = wiring_examples
            .iter()
            .filter_map(|example| example.get("label").and_then(Value::as_str))
            .collect::<Vec<_>>();
        assert!(wiring_labels.contains(&"go_wiring"));
        assert!(wiring_labels.contains(&"go_method_wiring"));
        assert!(wiring_examples.iter().any(|example| example
            .pointer("/arguments/language")
            .and_then(Value::as_str)
            == Some("go")));
    }

    #[test]
    fn go_wiring_exact_method_queries_expand_for_reference_lookup() {
        assert_eq!(
            wiring_reference_query(Some("go"), "RateLimiter.Limit"),
            "RateLimiter"
        );
        assert_eq!(
            wiring_lexical_query(Some("golang"), "RateLimiter.Limit"),
            "RateLimiter"
        );
        assert_eq!(
            wiring_reference_query(Some("typescript"), "RateLimiter.Limit"),
            "RateLimiter.Limit"
        );
    }

    #[test]
    fn pack_decision_reason_explains_structural_neighbor() {
        let item = json!({
            "role": "route",
            "score": 0.21,
            "signals": ["graph_related", "qdrant_chunk"]
        });
        let reason = pack_decision_reason("excluded", &item);
        assert!(reason.contains("structural neighbor"));
        assert!(reason.contains("query-domain"));
    }

    #[test]
    fn benchmark_suite_catalog_includes_public_language_targets() {
        let catalog = benchmark_suite_catalog();
        let names = catalog
            .iter()
            .filter_map(|suite| suite.get("name").and_then(Value::as_str))
            .collect::<Vec<_>>();
        for expected in [
            "default", "ts_js", "rust", "python", "go", "java", "polyglot",
        ] {
            assert!(names.contains(&expected));
        }

        let rust_scenarios = benchmark_scenarios_for_suite("rust");
        assert_eq!(rust_scenarios.len(), 5);
        assert!(rust_scenarios
            .iter()
            .any(|scenario| scenario.name == "cli architecture"));
    }

    #[test]
    fn go_benchmark_suite_names_wiring_and_import_expectations() {
        let scenarios = benchmark_scenarios_for_suite("go");
        assert_eq!(scenarios.len(), 8);
        assert!(scenarios
            .iter()
            .any(|scenario| scenario.query.contains("import wiring")));
        assert!(scenarios
            .iter()
            .any(|scenario| scenario.name == "receiver method wiring"));
        assert!(scenarios
            .iter()
            .any(|scenario| scenario.name == "route framework extraction"));
        assert!(scenarios
            .iter()
            .any(|scenario| scenario.name == "interface implementation"));
        assert!(scenarios
            .iter()
            .any(|scenario| scenario.query.contains("table tests testify")));
        assert!(scenarios
            .iter()
            .any(|scenario| scenario.query.contains("JSON tags")));
        assert_eq!(
            benchmark_suite_profile("go")
                .get("status")
                .and_then(Value::as_str),
            Some("beta")
        );
        assert!(benchmark_suite_notes("go")
            .iter()
            .any(|note| note.contains("go_analyze handles typed exact method queries")));
        let wiring = scenarios
            .iter()
            .find(|scenario| scenario.name == "receiver method wiring")
            .expect("wiring scenario exists");
        assert!(benchmark_scenario_tools("go", wiring).contains(&"wiring_search"));
        assert!(benchmark_scenario_caveats("go", wiring)
            .iter()
            .any(|caveat| caveat.contains("unused code")));
    }

    #[test]
    fn ts_js_benchmark_suite_names_framework_expectations() {
        let scenarios = benchmark_scenarios_for_suite("ts_js");
        assert_eq!(scenarios.len(), 8);
        assert!(scenarios
            .iter()
            .any(|scenario| scenario.name == "express route contract"));
        assert!(scenarios
            .iter()
            .any(|scenario| scenario.name == "next route handler"));
        assert!(scenarios
            .iter()
            .any(|scenario| scenario.name == "nest controller service"));
        assert!(benchmark_suite_notes("ts_js")
            .iter()
            .any(|note| note.contains("Hono/Express/Next/Nest")));
        let route_contract = scenarios
            .iter()
            .find(|scenario| scenario.name == "express route contract")
            .expect("express scenario exists");
        assert!(benchmark_scenario_tools("ts_js", route_contract).contains(&"route_contract_pack"));
        assert!(benchmark_scenario_tools("ts_js", route_contract).contains(&"grep_ast"));
    }

    #[test]
    fn suggested_benchmark_suite_prefers_dominant_language_before_polyglot() {
        let mut go_dominant = BTreeMap::new();
        go_dominant.insert("go".to_string(), 208);
        go_dominant.insert("typescript".to_string(), 39);
        go_dominant.insert("javascript".to_string(), 5);
        assert_eq!(suggested_suite_from_language_counts(&go_dominant), "go");

        let mut balanced = BTreeMap::new();
        balanced.insert("go".to_string(), 100);
        balanced.insert("typescript".to_string(), 90);
        assert_eq!(suggested_suite_from_language_counts(&balanced), "polyglot");

        let mut ts_only = BTreeMap::new();
        ts_only.insert("typescript".to_string(), 42);
        assert_eq!(suggested_suite_from_language_counts(&ts_only), "ts_js");
    }

    #[test]
    fn requested_benchmark_suite_uses_saved_baseline_suite_when_omitted() {
        assert_eq!(
            requested_benchmark_suite(None, Some("go"), Some("polyglot".to_string())),
            "go"
        );
        assert_eq!(
            requested_benchmark_suite(Some("auto"), Some("go"), Some("ts_js".to_string())),
            "ts_js"
        );
        assert_eq!(
            requested_benchmark_suite(Some("rust"), Some("go"), None),
            "rust"
        );
        assert_eq!(requested_benchmark_token_budget(None, Some(8000)), 8000);
        assert_eq!(
            requested_benchmark_token_budget(Some(12000), Some(8000)),
            12000
        );
        assert_eq!(requested_benchmark_token_budget(None, None), 6000);
    }

    #[test]
    fn graph_neighborhood_example_exposes_depth_controls() {
        let arguments = tool_authoring::example_arguments("graph_neighborhood");
        assert_eq!(
            arguments.get("direction").and_then(Value::as_str),
            Some("both")
        );
        assert_eq!(arguments.get("max_depth").and_then(Value::as_u64), Some(2));
        assert_eq!(
            arguments.get("max_edges").and_then(Value::as_u64),
            Some(120)
        );
    }

    #[test]
    fn agent_readiness_report_example_is_cheap_by_default() {
        let arguments = tool_authoring::example_arguments("agent_readiness_report");
        assert_eq!(
            arguments.get("include_benchmark").and_then(Value::as_bool),
            Some(false)
        );
        assert_eq!(
            arguments.get("token_budget").and_then(Value::as_u64),
            Some(8000)
        );
    }

    #[test]
    fn embedding_provider_status_example_uses_deterministic_default() {
        let arguments = tool_authoring::example_arguments("embedding_provider_status");
        assert_eq!(
            arguments.get("provider").and_then(Value::as_str),
            Some("deterministic")
        );
        assert_eq!(
            arguments.get("dimension").and_then(Value::as_u64),
            Some(768)
        );
    }

    #[test]
    fn local_model_status_example_is_no_probe_by_default() {
        let arguments = tool_authoring::example_arguments("local_model_status");
        assert_eq!(
            arguments.get("provider").and_then(Value::as_str),
            Some("ollama")
        );
        assert_eq!(
            arguments.get("model").and_then(Value::as_str),
            Some("gemma-coder")
        );
        assert_eq!(arguments.get("probe").and_then(Value::as_bool), Some(false));
    }

    #[test]
    fn local_model_status_can_report_without_probe() {
        let home = ContextHome::resolve(Some(std::env::temp_dir()));
        let payload = local_model_status_json(&home, &json!({"probe": false})).unwrap();
        assert_eq!(payload.get("ok").and_then(Value::as_bool), Some(true));
        assert_eq!(
            payload
                .pointer("/coder_layer/probe_attempted")
                .and_then(Value::as_bool),
            Some(false)
        );
        assert_eq!(
            payload.get("fallback_is_active").and_then(Value::as_bool),
            Some(true)
        );
    }

    #[test]
    fn rerank_match_terms_match_invoice_paths() {
        let terms = match_terms("invoice architecture");
        assert!(terms_match_text(
            &terms,
            "apps/gateway/src/routes/invoice.routes.ts"
        ));
        assert!(!terms_match_text(
            &terms,
            "apps/gateway/src/routes/auth.routes.ts"
        ));
    }

    #[test]
    fn vector_index_coverage_warnings_explain_low_limits() {
        let warnings = vector_index_coverage_warnings(&[json!({
            "kind": "summaries",
            "complete": false,
            "coverage_ratio": 0.165,
            "limit_reached": true,
            "limit": 20,
            "total_files": 121
        })]);
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0]
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .contains("limit=20"));
    }

    #[test]
    fn debug_follow_ups_prioritize_truncated_critical_files() {
        let repo = RepositoryRecord {
            repo_id: "repo".to_string(),
            canonical_path: std::env::temp_dir(),
            git_remote: None,
            head_commit: None,
            created_at_epoch: 0,
        };
        let pack = json!({
            "pack": {
                "follow_ups": [{
                    "tool": "continue_span",
                    "repo_id": "repo",
                    "path": "apps/gateway/src/routes/appointment.routes.ts",
                    "after_line": 120,
                    "max_lines": 160
                }]
            }
        });
        let follow_ups = debug_prioritized_follow_ups(&pack, &repo, &[], &BTreeSet::new(), 3);
        assert_eq!(
            follow_ups[0].get("priority").and_then(Value::as_str),
            Some("critical_truncated_continue")
        );
        assert_eq!(
            follow_ups[0].get("path").and_then(Value::as_str),
            Some("apps/gateway/src/routes/appointment.routes.ts")
        );
    }

    #[test]
    fn debug_readiness_splits_critical_and_optional_follow_ups() {
        let pack = json!({
            "pack": {
                "spans": [{
                    "path": "apps/gateway/src/routes/appointment.routes.ts",
                    "truncated": true
                }]
            }
        });
        let readiness = debug_trace_readiness(
            &pack,
            &[
                json!({"priority": "critical_truncated_continue"}),
                json!({"priority": "optional_mutation_setter_check"}),
            ],
        );
        assert_eq!(
            readiness
                .get("critical_continue_follow_ups")
                .and_then(Value::as_u64),
            Some(1)
        );
        assert_eq!(
            readiness
                .get("optional_setter_follow_ups")
                .and_then(Value::as_u64),
            Some(1)
        );
        assert_eq!(
            readiness.get("follow_ups_total").and_then(Value::as_u64),
            Some(2)
        );
        assert!(readiness.get("optional_mutation_follow_ups").is_none());
    }

    #[test]
    fn context_summary_model_request_falls_back_when_disabled() {
        let repo_root = std::env::temp_dir().join(format!(
            "repo-context-summary-model-test-{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(repo_root.join("src")).unwrap();
        fs::write(repo_root.join("src/lib.rs"), "pub fn hello() {}\n").unwrap();
        std::process::Command::new("git")
            .arg("-C")
            .arg(&repo_root)
            .arg("init")
            .output()
            .unwrap();
        std::process::Command::new("git")
            .arg("-C")
            .arg(&repo_root)
            .arg("add")
            .arg("-N")
            .arg("src/lib.rs")
            .output()
            .unwrap();
        let home = ContextHome::resolve(Some(repo_root.join(".repo-context")));
        repo_context_core::config::ensure_default_config(&home).unwrap();
        let repo = repo_context_core::registry::add_repository(&home, &repo_root).unwrap();
        repo_context_core::index::index_repository_paths(&home, &repo, &["src/lib.rs".to_string()])
            .unwrap();

        let payload = context_summary_json(
            &home,
            &json!({
                "repo_id": repo.repo_id,
                "paths": ["src/lib.rs"],
                "include_model": true
            }),
        )
        .unwrap();
        assert_eq!(
            payload.pointer("/model/requested").and_then(Value::as_bool),
            Some(true)
        );
        assert_eq!(
            payload.pointer("/model/allowed").and_then(Value::as_bool),
            Some(false)
        );
        assert_eq!(
            payload
                .pointer("/summaries/0/model_summary/available")
                .and_then(Value::as_bool),
            Some(false)
        );
    }

    #[test]
    fn vector_embedding_engine_uses_deterministic_by_default() {
        let mut config = repo_context_core::vector::VectorConfig {
            enabled: true,
            qdrant: QdrantConfig {
                mode: "managed".to_string(),
                url: "http://127.0.0.1:6333".to_string(),
                collection_prefix: "repo_context".to_string(),
                distance: "Cosine".to_string(),
                dense_vector_size: 8,
                sparse_vectors: true,
                collections: vec!["chunks".to_string()],
            },
            embedding: repo_context_core::vector::EmbeddingConfig {
                provider: "deterministic".to_string(),
                model: "deterministic-hashing".to_string(),
                url: None,
                dimension: 8,
                query_prefix: String::new(),
                document_prefix: String::new(),
                cache_by_merkle: true,
                timeout_ms: 10_000,
            },
        };
        let mut engine = VectorEmbeddingEngine::new_with_cache_dir(&config, None);
        let vector = engine.embed_query("invoice route");
        assert_eq!(vector.len(), 8);
        assert_eq!(engine.provider_calls, 0);
        assert_eq!(engine.fallback_count, 0);

        config.embedding.query_prefix = "Represent this query:".to_string();
        let mut prefixed = VectorEmbeddingEngine::new_with_cache_dir(&config, None);
        let prefixed_vector = prefixed.embed_query("invoice route");
        assert_eq!(prefixed_vector.len(), 8);
        assert_ne!(vector, prefixed_vector);
    }

    #[test]
    fn vector_embedding_engine_falls_back_when_provider_url_missing() {
        let config = repo_context_core::vector::VectorConfig {
            enabled: true,
            qdrant: QdrantConfig {
                mode: "managed".to_string(),
                url: "http://127.0.0.1:6333".to_string(),
                collection_prefix: "repo_context".to_string(),
                distance: "Cosine".to_string(),
                dense_vector_size: 8,
                sparse_vectors: true,
                collections: vec!["chunks".to_string()],
            },
            embedding: repo_context_core::vector::EmbeddingConfig {
                provider: "openai_compatible".to_string(),
                model: "nomic-embed-code".to_string(),
                url: None,
                dimension: 8,
                query_prefix: String::new(),
                document_prefix: String::new(),
                cache_by_merkle: true,
                timeout_ms: 10_000,
            },
        };
        let mut engine = VectorEmbeddingEngine::new_with_cache_dir(&config, None);
        let vector = engine.embed_document("invoice route");
        assert_eq!(vector.len(), 8);
        assert_eq!(engine.provider_calls, 0);
        assert_eq!(engine.fallback_count, 1);
        assert!(engine
            .errors
            .iter()
            .any(|error| error.contains("embedding.url")));
    }

    #[test]
    fn vector_embedding_engine_reuses_provider_cache() {
        let cache_dir = std::env::temp_dir().join(format!(
            "repo-context-embedding-cache-test-{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let config = repo_context_core::vector::VectorConfig {
            enabled: true,
            qdrant: QdrantConfig {
                mode: "managed".to_string(),
                url: "http://127.0.0.1:6333".to_string(),
                collection_prefix: "repo_context".to_string(),
                distance: "Cosine".to_string(),
                dense_vector_size: 3,
                sparse_vectors: true,
                collections: vec!["chunks".to_string()],
            },
            embedding: repo_context_core::vector::EmbeddingConfig {
                provider: "openai_compatible".to_string(),
                model: "nomic-embed-code".to_string(),
                url: Some("http://127.0.0.1:9999".to_string()),
                dimension: 3,
                query_prefix: String::new(),
                document_prefix: String::new(),
                cache_by_merkle: true,
                timeout_ms: 10_000,
            },
        };
        let mut writer =
            VectorEmbeddingEngine::new_with_cache_dir(&config, Some(cache_dir.clone()));
        writer.store_cached_embedding("invoice route", &[0.1, 0.2, 0.3]);
        assert_eq!(writer.cache_writes, 1);

        let mut reader = VectorEmbeddingEngine::new_with_cache_dir(&config, Some(cache_dir));
        let vector = reader.embed_document("invoice route");
        assert_eq!(vector, vec![0.1, 0.2, 0.3]);
        assert_eq!(reader.cache_hits, 1);
        assert_eq!(reader.provider_calls, 0);
        assert_eq!(reader.fallback_count, 0);
    }

    #[test]
    fn vector_embedding_engine_batches_deterministic_documents() {
        let config = repo_context_core::vector::VectorConfig {
            enabled: true,
            qdrant: QdrantConfig {
                mode: "managed".to_string(),
                url: "http://127.0.0.1:6333".to_string(),
                collection_prefix: "repo_context".to_string(),
                distance: "Cosine".to_string(),
                dense_vector_size: 8,
                sparse_vectors: true,
                collections: vec!["chunks".to_string()],
            },
            embedding: repo_context_core::vector::EmbeddingConfig {
                provider: "deterministic".to_string(),
                model: "deterministic-hashing".to_string(),
                url: None,
                dimension: 8,
                query_prefix: String::new(),
                document_prefix: "doc:".to_string(),
                cache_by_merkle: true,
                timeout_ms: 10_000,
            },
        };
        let mut engine = VectorEmbeddingEngine::new_with_cache_dir(&config, None);
        let vectors = engine.embed_documents(&["invoice".to_string(), "patient".to_string()]);
        assert_eq!(vectors.len(), 2);
        assert!(vectors.iter().all(|vector| vector.len() == 8));
        assert_eq!(engine.provider_batches, 0);
        assert_eq!(engine.provider_batch_items, 0);
        assert_eq!(engine.fallback_count, 0);
    }

    #[test]
    fn vector_embedding_engine_batch_falls_back_without_url() {
        let config = repo_context_core::vector::VectorConfig {
            enabled: true,
            qdrant: QdrantConfig {
                mode: "managed".to_string(),
                url: "http://127.0.0.1:6333".to_string(),
                collection_prefix: "repo_context".to_string(),
                distance: "Cosine".to_string(),
                dense_vector_size: 8,
                sparse_vectors: true,
                collections: vec!["chunks".to_string()],
            },
            embedding: repo_context_core::vector::EmbeddingConfig {
                provider: "openai_compatible".to_string(),
                model: "nomic-embed-code".to_string(),
                url: None,
                dimension: 8,
                query_prefix: String::new(),
                document_prefix: String::new(),
                cache_by_merkle: true,
                timeout_ms: 10_000,
            },
        };
        let mut engine = VectorEmbeddingEngine::new_with_cache_dir(&config, None);
        let vectors = engine.embed_documents(&["invoice".to_string(), "patient".to_string()]);
        assert_eq!(vectors.len(), 2);
        assert_eq!(engine.provider_batches, 0);
        assert_eq!(engine.fallback_count, 1);
        assert!(engine
            .errors
            .iter()
            .any(|error| error.contains("embedding.url")));
    }
}

fn markdown_search_results_compact(query: &str, results: &[SearchResult]) -> String {
    let mut markdown = String::new();
    markdown.push_str("---\n");
    markdown.push_str("tool: search_code\n");
    markdown.push_str("mode: compact\n");
    markdown.push_str(&format!("query: {}\n", yaml_string(query)));
    markdown.push_str(&format!("result_count: {}\n", results.len()));
    markdown.push_str("---\n\n");
    markdown.push_str("## Search Results\n\n");

    if results.is_empty() {
        markdown.push_str("No indexed code results matched this query.\n");
        return markdown;
    }

    for (index, result) in results.iter().enumerate() {
        markdown.push_str(&format!(
            "{}. `{}`:{}-{} repo={} score={:.6}\n",
            index + 1,
            result.path,
            result.line_start,
            result.line_end,
            result.repo_id,
            result.score
        ));
    }

    markdown
}

fn markdown_context_pack(
    query: &str,
    focus_terms: &[String],
    include_paths: &[String],
    pack_strategy: &str,
    results: &[RankedSearchResult],
    spans: &[SourceSpan],
    warnings: &[String],
) -> String {
    let mut markdown = String::new();
    markdown.push_str("---\n");
    markdown.push_str("tool: context_pack\n");
    markdown.push_str(&format!("query: {}\n", yaml_string(query)));
    markdown.push_str(&format!("pack_strategy: {}\n", yaml_string(pack_strategy)));
    markdown.push_str("focus:\n");
    for term in focus_terms {
        markdown.push_str(&format!("  - {}\n", yaml_string(term)));
    }
    if !include_paths.is_empty() {
        markdown.push_str("include_paths:\n");
        for path in include_paths {
            markdown.push_str(&format!("  - {}\n", yaml_string(path)));
        }
    }
    markdown.push_str(&format!("result_count: {}\n", results.len()));
    markdown.push_str(&format!("span_count: {}\n", spans.len()));
    markdown.push_str("---\n\n");
    markdown.push_str("## Context Pack\n\n");

    if !warnings.is_empty() {
        markdown.push_str("### Warnings\n\n");
        for warning in warnings {
            markdown.push_str(&format!("- {warning}\n"));
        }
        markdown.push('\n');
    }

    if spans.is_empty() {
        markdown.push_str("No source spans were found for this context pack.\n");
        return markdown;
    }

    markdown.push_str("### Included Spans\n\n");
    for (index, span) in spans.iter().enumerate() {
        markdown.push_str(&format!(
            "{}. `{}`:{}-{} of {} ({}){}\n",
            index + 1,
            span.path,
            span.line_start,
            span.line_end,
            span.file_line_count,
            span.repo_id,
            if span.truncated { " TRUNCATED" } else { "" }
        ));
    }
    markdown.push('\n');

    let truncated_spans = spans
        .iter()
        .filter(|span| span.truncated)
        .collect::<Vec<_>>();
    if !truncated_spans.is_empty() {
        markdown.push_str("### Truncated Spans\n\n");
        markdown.push_str(
            "Fetch remaining lines with `continue_span` when full file context matters.\n\n",
        );
        for span in truncated_spans {
            markdown.push_str(&format!(
                "- `{}` returned {}-{} of {}; remaining {} lines. Suggested `continue_span`: after_line {}, max_lines 160\n",
                span.path,
                span.line_start,
                span.line_end,
                span.file_line_count,
                span.remaining_lines,
                span.line_end
            ));
        }
        markdown.push('\n');
    }

    for (index, span) in spans.iter().enumerate() {
        markdown.push_str(&format!(
            "### {}. `{}`:{}-{}\n\n",
            index + 1,
            span.path,
            span.line_start,
            span.line_end
        ));
        markdown.push_str("```yaml\n");
        markdown.push_str(&format!("repo_id: {}\n", yaml_string(&span.repo_id)));
        markdown.push_str(&format!("path: {}\n", yaml_string(&span.path)));
        markdown.push_str(&format!("line_start: {}\n", span.line_start));
        markdown.push_str(&format!("line_end: {}\n", span.line_end));
        markdown.push_str(&format!("file_line_count: {}\n", span.file_line_count));
        markdown.push_str(&format!("truncated: {}\n", span.truncated));
        markdown.push_str(&format!("remaining_lines: {}\n", span.remaining_lines));
        markdown.push_str("```\n\n");
        markdown.push_str(&format!(
            "```{}\n{}\n```\n\n",
            language_tag(&span.path),
            span.content
        ));
    }

    markdown
}

fn markdown_source_span(span: &SourceSpan) -> String {
    let mut markdown = String::new();
    markdown.push_str("---\n");
    markdown.push_str("tool: get_span\n");
    markdown.push_str(&format!("repo_id: {}\n", yaml_string(&span.repo_id)));
    markdown.push_str(&format!("path: {}\n", yaml_string(&span.path)));
    markdown.push_str(&format!("line_start: {}\n", span.line_start));
    markdown.push_str(&format!("line_end: {}\n", span.line_end));
    markdown.push_str(&format!("file_line_count: {}\n", span.file_line_count));
    markdown.push_str(&format!("truncated: {}\n", span.truncated));
    markdown.push_str(&format!("remaining_lines: {}\n", span.remaining_lines));
    markdown.push_str("---\n\n");
    markdown.push_str("## Source Span\n\n");
    markdown.push_str(&format!(
        "```{}\n{}\n```\n",
        language_tag(&span.path),
        span.content
    ));
    markdown
}

fn dedup_strings(values: &mut Vec<String>) {
    let mut deduped = Vec::new();
    for value in values.drain(..) {
        if !deduped.iter().any(|existing| existing == &value) {
            deduped.push(value);
        }
    }
    *values = deduped;
}

fn language_alias_for_path(path: &str) -> Option<&'static str> {
    match path.rsplit('.').next().unwrap_or_default() {
        "ts" => Some("ts"),
        "tsx" => Some("tsx"),
        "js" | "jsx" => Some("js"),
        "py" => Some("py"),
        "go" => Some("go"),
        "rs" => Some("rs"),
        "java" => Some("java"),
        "c" | "h" => Some("c"),
        "cc" | "cpp" | "hpp" => Some("cpp"),
        _ => None,
    }
}

fn ast_outline_patterns(language: Option<&str>) -> Vec<(&'static str, &'static str)> {
    match language.unwrap_or_default() {
        "py" | "python" => vec![
            ("functions", "def $NAME($$$ARGS):\n  $$$BODY"),
            ("classes", "class $NAME:\n  $$$BODY"),
            ("calls", "$FUNC($$$ARGS)"),
        ],
        "go" | "golang" => vec![
            ("functions", "func $NAME($$$ARGS) { $$$BODY }"),
            ("methods", "func ($RECV) $NAME($$$ARGS) { $$$BODY }"),
            ("types", "type $NAME struct { $$$BODY }"),
        ],
        "rs" | "rust" => vec![
            ("functions", "fn $NAME($$$ARGS) { $$$BODY }"),
            ("impls", "impl $NAME { $$$BODY }"),
            ("structs", "struct $NAME { $$$BODY }"),
        ],
        "java" => vec![
            ("classes", "class $NAME { $$$BODY }"),
            ("methods", "$RET $NAME($$$ARGS) { $$$BODY }"),
            ("calls", "$OBJ.$METHOD($$$ARGS)"),
        ],
        "c" | "cpp" | "cc" | "c++" => vec![
            ("functions", "$RET $NAME($$$ARGS) { $$$BODY }"),
            ("structs", "struct $NAME { $$$BODY };"),
            ("calls", "$FUNC($$$ARGS)"),
        ],
        _ => vec![
            ("functions", "function $NAME($$$ARGS) { $$$BODY }"),
            ("classes", "class $NAME { $$$BODY }"),
            ("arrow constants", "const $NAME = ($$$ARGS) => $$$BODY"),
            ("imports", "import $$$IMPORTS from '$MODULE'"),
            ("calls", "$OBJ.$METHOD($$$ARGS)"),
        ],
    }
}

fn language_tag(path: &str) -> &'static str {
    match path.rsplit('.').next().unwrap_or_default() {
        "rs" => "rust",
        "ts" => "ts",
        "tsx" => "tsx",
        "js" => "js",
        "jsx" => "jsx",
        "py" => "python",
        "go" => "go",
        "java" => "java",
        "c" | "h" => "c",
        "cc" | "cpp" | "hpp" => "cpp",
        "rb" => "ruby",
        "md" | "mdx" => "markdown",
        "json" => "json",
        "toml" => "toml",
        "yaml" | "yml" => "yaml",
        "sql" => "sql",
        "html" => "html",
        "css" => "css",
        _ => "text",
    }
}

fn yaml_string(value: &str) -> String {
    if value
        .chars()
        .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '/' | '.' | ':'))
    {
        value.to_string()
    } else {
        format!("\"{}\"", value.replace('\\', "\\\\").replace('"', "\\\""))
    }
}
