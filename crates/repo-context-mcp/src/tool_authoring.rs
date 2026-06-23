use serde_json::{json, Value};
use std::fs;
use std::path::PathBuf;

pub fn core_path_for_area(core_area: &str) -> Option<&'static str> {
    match core_area {
        "search" => Some("crates/repo-context-core/src/search.rs"),
        "index" => Some("crates/repo-context-core/src/index.rs"),
        "parser" => Some("crates/repo-context-core/src/parser.rs"),
        "vector" => Some("crates/repo-context-core/src/vector.rs"),
        "graph" => Some("crates/repo-context-core/src/graph.rs"),
        "repo_map" => Some("crates/repo-context-core/src/repo_map.rs"),
        "merkle" => Some("crates/repo-context-core/src/merkle.rs"),
        "snapshot" => Some("crates/repo-context-core/src/snapshot.rs"),
        _ => None,
    }
}

pub fn scaffold_files(
    tool_name: &str,
    needs_cli: bool,
    needs_core: bool,
    core_area: &str,
) -> Vec<Value> {
    let implementation_fn = format!("{tool_name}_json");
    let mut files = vec![json!({
        "path": "crates/repo-context-mcp/src/lib.rs",
        "required": true,
        "why": "Advertise the MCP schema, dispatch JSON-RPC calls, support legacy JSON commands, and implement the tool payload.",
        "landmarks": [
            {"symbol": "tool_definitions", "action": "add the tool schema"},
            {"symbol": "call_tool", "action": "route tools/call to the implementation"},
            {"symbol": "handle_json_command", "action": "route legacy {command: ...} calls"},
            {"symbol": implementation_fn, "action": "add the implementation function near related tools"}
        ]
    })];
    if needs_cli {
        files.push(json!({
            "path": "crates/repo-context-cli/src/main.rs",
            "required": true,
            "why": "Expose the same capability as a repo-context CLI command.",
            "landmarks": [
                {"symbol": "run", "action": "add command parsing and dispatch"},
                {"symbol": "print_help", "action": "document the command syntax"}
            ]
        }));
    }
    if needs_core {
        files.push(json!({
            "path": core_path_for_area(core_area).unwrap_or("crates/repo-context-core/src/<area>.rs"),
            "required": true,
            "why": "Add reusable engine behavior only if existing MCP/core helpers cannot compose the result.",
            "core_area": core_area
        }));
    }
    files
}

pub fn validation_source_paths() -> Vec<(&'static str, PathBuf)> {
    let mcp_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = mcp_dir
        .parent()
        .and_then(|path| path.parent())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    vec![
        ("mcp", root.join("crates/repo-context-mcp/src/lib.rs")),
        ("cli", root.join("crates/repo-context-cli/src/main.rs")),
    ]
}

pub fn validate_tool_source(tool_name: &str, needs_cli: bool) -> Value {
    let implementation_fn = format!("{tool_name}_json");
    let source_paths = validation_source_paths();
    let mcp_source = source_paths
        .iter()
        .find(|(kind, _)| *kind == "mcp")
        .and_then(|(_, path)| fs::read_to_string(path).ok())
        .unwrap_or_default();
    let cli_source = source_paths
        .iter()
        .find(|(kind, _)| *kind == "cli")
        .and_then(|(_, path)| fs::read_to_string(path).ok())
        .unwrap_or_default();
    let dispatch_needle = format!("\"{tool_name}\" => {implementation_fn}(");
    let dispatch_count = mcp_source.matches(&dispatch_needle).count();

    let checks = vec![
        validation_check(
            "tool_definitions",
            mcp_source.contains(&format!("\"name\": \"{tool_name}\"")),
            "Tool schema is advertised to MCP clients.",
        ),
        validation_check(
            "call_tool",
            dispatch_count >= 2,
            "JSON-RPC tools/call dispatch is wired.",
        ),
        validation_check(
            "handle_json_command",
            dispatch_count >= 2,
            "Legacy JSON command dispatch is wired.",
        ),
        validation_check(
            "implementation_fn",
            mcp_source.contains(&format!("fn {implementation_fn}(")),
            "Implementation function exists.",
        ),
        validation_check(
            "strict_schema",
            schema_block_for_tool(&mcp_source, tool_name)
                .map(|block| block.contains("\"additionalProperties\": false"))
                .unwrap_or(false),
            "Schema rejects unknown input fields.",
        ),
        validation_check(
            "test_mentions_tool",
            mcp_source.contains(&format!("fn {tool_name}"))
                || mcp_source.contains(&format!("\"{tool_name}\"")),
            "At least one test/source assertion mentions the tool.",
        ),
        validation_check(
            "cli_wiring",
            !needs_cli || cli_source.contains(tool_name),
            "CLI command is wired when requested.",
        ),
    ];
    let passed = checks
        .iter()
        .filter(|check| check.get("ok").and_then(Value::as_bool) == Some(true))
        .count();
    let failed = checks.len().saturating_sub(passed);
    json!({
        "tool_name": tool_name,
        "implementation_fn": implementation_fn,
        "checks": checks,
        "summary": {
            "passed": passed,
            "failed": failed,
            "status": if failed == 0 { "pass" } else { "fail" }
        },
        "source_paths": source_paths.iter().map(|(kind, path)| json!({
            "kind": kind,
            "path": path.display().to_string(),
            "exists": path.exists()
        })).collect::<Vec<_>>()
    })
}

fn validation_check(name: &str, ok: bool, reason: &str) -> Value {
    json!({
        "name": name,
        "ok": ok,
        "reason": reason
    })
}

fn schema_block_for_tool<'a>(source: &'a str, tool_name: &str) -> Option<&'a str> {
    let start = source.find(&format!("\"name\": \"{tool_name}\""))?;
    let rest = &source[start..];
    let next_tool = rest.get(1..)?.find("\"name\": \"").map(|index| index + 1);
    Some(match next_tool {
        Some(end) => &rest[..end],
        None => rest,
    })
}

pub fn example_arguments(tool_name: &str) -> Value {
    match tool_name {
        "list_repos" | "workspace_map" | "vector_status" | "qdrant_collection_plan" => json!({}),
        "search_code" => {
            json!({"repo_id": "<repo_id>", "query": "invoice", "limit": 5, "mode": "compact"})
        }
        "get_span" => {
            json!({"repo_id": "<repo_id>", "path": "src/main.rs", "line_start": 1, "line_end": 80})
        }
        "continue_span" => {
            json!({"repo_id": "<repo_id>", "path": "src/main.rs", "after_line": 80, "max_lines": 160})
        }
        "context_pack" | "context_report" | "validation_report" => {
            json!({"repo_id": "<repo_id>", "query": "evaluate invoice architecture", "focus": ["invoice"], "token_budget": 6000})
        }
        "hybrid_context_pack" => {
            json!({"repo_id": "<repo_id>", "query": "evaluate invoice architecture", "discovery_limit": 14, "limit": 8, "lines_per_result": 140, "token_budget": 8000})
        }
        "debug_trace_pack" => {
            json!({"repo_id": "<repo_id>", "query": "debug invoice link mutation", "token_budget": 6000})
        }
        "repo_map" => {
            json!({"repo_id": "<repo_id>", "query": "invoice", "roles": ["route", "model", "schema"], "mode": "compact"})
        }
        "symbol_search" | "references" | "who_uses" | "symbol_story" => {
            json!({"repo_id": "<repo_id>", "query": "Invoice", "symbol": "Invoice"})
        }
        "wiring_search" => {
            json!({"repo_id": "<repo_id>", "query": "RateLimiter", "language": "go", "limit": 8, "token_budget": 6000})
        }
        "file_outline" | "dependency_map" | "ast_outline" | "chunk_report" => {
            json!({"repo_id": "<repo_id>", "path": "src/main.rs"})
        }
        "graph_neighborhood" => {
            json!({"repo_id": "<repo_id>", "paths": ["src/main.rs"], "direction": "both", "max_depth": 2, "max_edges": 120})
        }
        "budget_preview" | "context_compact" => {
            json!({"repo_id": "<repo_id>", "paths": ["src/main.rs"], "token_budget": 4000})
        }
        "grep_ast" => {
            json!({"repo_id": "<repo_id>", "pattern": "fn $NAME($$$ARGS) { $$$BODY }", "language": "rs"})
        }
        "pattern_pack" => {
            json!({"repo_id": "<repo_id>", "patterns": ["fn $NAME($$$ARGS) { $$$BODY }"], "language": "rs"})
        }
        "merkle_tree" | "merkle_compare" | "index_status" | "project_languages"
        | "language_coverage" | "security_report" => json!({"repo_id": "<repo_id>"}),
        "mcp_tool_scaffold" | "mcp_tool_validate" => {
            json!({"tool_name": "sample_tool", "needs_cli": false})
        }
        "tool_usage_examples" => json!({"tool_name": "search_code"}),
        "benchmark_suites" => json!({"repo_id": "<repo_id>"}),
        "agent_readiness_report" => {
            json!({"repo_id": "<repo_id>", "query": "evaluate invoice architecture", "include_benchmark": false, "token_budget": 8000})
        }
        "retrieval_benchmark" => {
            json!({"repo_id": "<repo_id>", "suite": "auto", "token_budget": 8000})
        }
        "embedding_provider_status" => {
            json!({"provider": "deterministic", "dimension": 768})
        }
        "local_model_status" => {
            json!({"provider": "ollama", "model": "gemma-coder", "probe": false})
        }
        "local_model_plan" => {
            json!({"task": "summarize and rerank repository context", "model": "gemma-coder"})
        }
        "local_model_cache_report" | "embedding_cache_report" | "prompt_registry" => json!({}),
        "local_model_cache_gc" | "embedding_cache_gc" => json!({"dry_run": true}),
        "repo_health_report" => json!({"repo_id": "<repo_id>"}),
        "context_pack_presets" | "task_presets" => {
            json!({"repo_id": "<repo_id>", "query": "invoice architecture"})
        }
        _ => json!({"repo_id": "<repo_id>", "query": "<task>"}),
    }
}

pub fn example_argument_variants(tool_name: &str) -> Vec<Value> {
    match tool_name {
        "hybrid_context_pack" => vec![
            json!({
                "label": "architecture",
                "arguments": {"repo_id": "<repo_id>", "query": "evaluate invoice architecture", "discovery_limit": 14, "limit": 8, "lines_per_result": 140, "token_budget": 8000}
            }),
            json!({
                "label": "debug",
                "arguments": {"repo_id": "<repo_id>", "query": "debug invoice link mutation", "discovery_limit": 16, "limit": 8, "lines_per_result": 120, "token_budget": 8000}
            }),
            json!({
                "label": "ui",
                "arguments": {"repo_id": "<repo_id>", "query": "invoice frontend component hook page", "discovery_limit": 18, "limit": 8, "lines_per_result": 120, "token_budget": 7500}
            }),
        ],
        "context_pack" => vec![
            json!({
                "label": "focused",
                "arguments": {"repo_id": "<repo_id>", "query": "evaluate invoice architecture", "focus": ["invoice", "patient"], "limit": 8, "lines_per_result": 140, "token_budget": 8000, "pack_strategy": "complete_critical"}
            }),
            json!({
                "label": "pinned_paths",
                "arguments": {"repo_id": "<repo_id>", "query": "validate selected files", "include_paths": ["src/main.rs"], "limit": 4, "lines_per_result": 160, "token_budget": 5000}
            }),
        ],
        "debug_trace_pack" => vec![json!({
            "label": "mutation_link",
            "arguments": {"repo_id": "<repo_id>", "query": "debug invoice patient link mutation", "discovery_limit": 16, "limit": 8, "max_follow_ups": 3, "token_budget": 8000}
        })],
        "grep_ast" => vec![
            json!({
                "label": "go_receiver_methods",
                "arguments": {"repo_id": "<repo_id>", "language": "go", "pattern": "func ($RECV *$TYPE) $METHOD($$$ARGS) $$$RET { $$$BODY }", "limit": 20, "max_excerpt_chars": 320}
            }),
            json!({
                "label": "go_method_calls",
                "arguments": {"repo_id": "<repo_id>", "language": "go", "pattern": "$RECV.$METHOD($$$ARGS)", "limit": 20, "max_excerpt_chars": 240}
            }),
            json!({
                "label": "go_structs",
                "arguments": {"repo_id": "<repo_id>", "language": "go", "pattern": "type $NAME struct { $$$FIELDS }", "limit": 20, "max_excerpt_chars": 320}
            }),
            json!({
                "label": "go_interfaces",
                "arguments": {"repo_id": "<repo_id>", "language": "go", "pattern": "type $NAME interface { $$$METHODS }", "limit": 20, "max_excerpt_chars": 320}
            }),
        ],
        "pattern_pack" => vec![json!({
            "label": "go_wiring",
            "arguments": {
                "repo_id": "<repo_id>",
                "language": "go",
                "patterns": [
                    "func ($RECV *$TYPE) $METHOD($$$ARGS) $$$RET { $$$BODY }",
                    "$RECV.$METHOD($$$ARGS)",
                    "type $NAME struct { $$$FIELDS }",
                    "type $NAME interface { $$$METHODS }"
                ],
                "limit_per_pattern": 12,
                "max_excerpt_chars": 260
            }
        })],
        "who_uses" => vec![
            json!({
                "label": "go_reference_default",
                "arguments": {"repo_id": "<repo_id>", "query": "RateLimiter", "edge_kinds": ["reference"], "limit": 20}
            }),
            json!({
                "label": "go_same_file_references",
                "arguments": {"repo_id": "<repo_id>", "query": "RateLimiter", "edge_kinds": ["reference"], "cross_file_only": false, "limit": 20}
            }),
        ],
        "wiring_search" => vec![
            json!({
                "label": "go_wiring",
                "arguments": {"repo_id": "<repo_id>", "query": "RateLimiter", "language": "go", "limit": 8, "context_lines": 6, "token_budget": 6000}
            }),
            json!({
                "label": "go_method_wiring",
                "arguments": {"repo_id": "<repo_id>", "query": "RateLimiter.Limit", "language": "go", "limit": 8, "context_lines": 6, "token_budget": 6000}
            }),
            json!({
                "label": "ts_js_service_wiring",
                "arguments": {"repo_id": "<repo_id>", "query": "InvoiceService", "language": "typescript", "limit": 8, "context_lines": 6, "token_budget": 6000}
            }),
        ],
        "go_analyze" => vec![
            json!({
                "label": "typed_symbol_facts",
                "arguments": {"repo_id": "<repo_id>", "symbol": "RateLimiter", "limit": 20}
            }),
            json!({
                "label": "typed_interface_check",
                "arguments": {"repo_id": "<repo_id>", "symbol": "Store", "limit": 30}
            }),
        ],
        _ => Vec::new(),
    }
}
