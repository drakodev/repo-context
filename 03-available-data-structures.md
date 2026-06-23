# Available Data Structures

## Overview

The system has three main data layers:

```text
Global Registry
  tracks all known repos, worktrees, trust policy, and snapshots

Per-Repo SQLite Index
  stores files, chunks, symbols, references, summaries, graph edges, and FTS

Qdrant Vector Collections
  stores embeddings with payloads linked back to SQLite and Git
```

Git remains the canonical source of file content and history.

## Global Registry Tables

### repositories

Tracks every known repository.

```sql
CREATE TABLE repositories (
  repo_id TEXT PRIMARY KEY,
  canonical_path TEXT NOT NULL,
  git_remote TEXT,
  default_branch TEXT,
  language_mix_json TEXT NOT NULL DEFAULT '{}',
  trust_policy TEXT NOT NULL DEFAULT 'local',
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  last_indexed_at TEXT
);
```

### worktrees

Tracks repo worktrees and branch state.

```sql
CREATE TABLE worktrees (
  worktree_id TEXT PRIMARY KEY,
  repo_id TEXT NOT NULL,
  path TEXT NOT NULL,
  branch TEXT,
  commit_sha TEXT,
  dirty_state TEXT NOT NULL DEFAULT 'unknown',
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  FOREIGN KEY (repo_id) REFERENCES repositories(repo_id)
);
```

### repo_dependencies

Tracks cross-repository relationships.

```sql
CREATE TABLE repo_dependencies (
  from_repo_id TEXT NOT NULL,
  to_repo_id TEXT NOT NULL,
  dependency_type TEXT NOT NULL,
  source TEXT NOT NULL,
  confidence REAL NOT NULL DEFAULT 1.0,
  created_at TEXT NOT NULL,
  PRIMARY KEY (from_repo_id, to_repo_id, dependency_type)
);
```

Dependency types:

```text
package_dependency
workspace_member
git_submodule
generated_client
schema_provider
runtime_service
test_target
documentation
```

### index_snapshots

Tracks rollback snapshots committed to the internal snapshot Git repo.

```sql
CREATE TABLE index_snapshots (
  snapshot_id TEXT PRIMARY KEY,
  repo_id TEXT NOT NULL,
  worktree_id TEXT,
  source_commit_sha TEXT,
  snapshot_git_commit_sha TEXT NOT NULL,
  indexer_version TEXT NOT NULL,
  schema_version INTEGER NOT NULL,
  embedding_model TEXT,
  manifest_path TEXT NOT NULL,
  created_at TEXT NOT NULL,
  reason TEXT NOT NULL,
  FOREIGN KEY (repo_id) REFERENCES repositories(repo_id)
);
```

## Per-Repo Index Tables

### files

Stores indexed file identity and Git provenance.

```sql
CREATE TABLE files (
  file_id TEXT PRIMARY KEY,
  repo_id TEXT NOT NULL,
  worktree_id TEXT NOT NULL,
  path TEXT NOT NULL,
  language TEXT,
  commit_sha TEXT,
  blob_sha TEXT,
  content_sha256 TEXT NOT NULL,
  size_bytes INTEGER NOT NULL,
  line_count INTEGER NOT NULL,
  is_binary INTEGER NOT NULL DEFAULT 0,
  indexed_at TEXT NOT NULL,
  UNIQUE (worktree_id, path, commit_sha)
);
```

### chunks

Stores retrieval chunks. Chunks should usually be symbol-aware, not fixed-size only.

```sql
CREATE TABLE chunks (
  chunk_id TEXT PRIMARY KEY,
  file_id TEXT NOT NULL,
  repo_id TEXT NOT NULL,
  path TEXT NOT NULL,
  chunk_kind TEXT NOT NULL,
  line_start INTEGER NOT NULL,
  line_end INTEGER NOT NULL,
  byte_start INTEGER NOT NULL,
  byte_end INTEGER NOT NULL,
  symbol_id TEXT,
  content_sha256 TEXT NOT NULL,
  token_estimate INTEGER,
  created_at TEXT NOT NULL,
  FOREIGN KEY (file_id) REFERENCES files(file_id)
);
```

Chunk kinds:

```text
file
file_header
function
class
method
struct
enum
test
doc_block
config_block
line_window
fallback_window
```

Current indexing behavior prefers semantic chunks over raw windows:

- If parsed symbols exist, chunks are cut from symbol line ranges.
- `function`, `method`, `route`, and `test` symbols keep their kind.
- `class`, `interface`, `struct`, `enum`, and `trait` symbols normalize to `type`.
- `constant`, `variable`, and type aliases normalize to `declaration`.
- Chunk kinds may include the symbol name, for example `function:createInvoice`.
- Structural chunks suppress nested declaration chunks that are fully contained inside the same route, function, method, type, or test span.
- Oversized symbols are split into stable `*_window` chunks.
- Files without reliable symbols fall back to `file` or `line_window` chunks.
- Qdrant chunk indexing skips low-semantic navigation chunks such as `file_header` and TanStack-style `declaration:Route`; those chunks remain in SQLite for exact source inspection but are not embedded as semantic vector points.

### chunk_text_fts

SQLite FTS5 table for exact and lexical search.

```sql
CREATE VIRTUAL TABLE chunk_text_fts USING fts5(
  chunk_id UNINDEXED,
  repo_id UNINDEXED,
  path,
  symbol_name,
  content,
  tokenize = 'unicode61'
);
```

### symbols

Stores parsed symbols.

```sql
CREATE TABLE symbols (
  symbol_id TEXT PRIMARY KEY,
  file_id TEXT NOT NULL,
  repo_id TEXT NOT NULL,
  path TEXT NOT NULL,
  language TEXT NOT NULL,
  symbol_kind TEXT NOT NULL,
  name TEXT NOT NULL,
  qualified_name TEXT,
  signature TEXT,
  line_start INTEGER NOT NULL,
  line_end INTEGER NOT NULL,
  byte_start INTEGER NOT NULL,
  byte_end INTEGER NOT NULL,
  parent_symbol_id TEXT,
  docstring_chunk_id TEXT,
  content_sha256 TEXT NOT NULL,
  FOREIGN KEY (file_id) REFERENCES files(file_id)
);
```

V1 uses a lightweight deterministic extractor for common declarations and route handlers. V2 should replace the extractor with Tree-sitter while preserving this table contract.

Symbol kinds:

```text
module
function
method
class
struct
enum
trait
interface
type
constant
variable
route
test
```

### references

Stores symbol references and call/import edges.

```sql
CREATE TABLE references (
  reference_id TEXT PRIMARY KEY,
  repo_id TEXT NOT NULL,
  source_file_id TEXT NOT NULL,
  source_symbol_id TEXT,
  target_symbol_id TEXT,
  reference_kind TEXT NOT NULL,
  name TEXT NOT NULL,
  line_start INTEGER NOT NULL,
  line_end INTEGER NOT NULL,
  confidence REAL NOT NULL DEFAULT 1.0
);
```

Reference kinds:

```text
call
import
export
inheritance
implementation
type_use
route_use
test_use
config_use
unknown
```

## Structural Search Result

`grep_ast` is an on-demand MCP result backed by `ast-grep-core`. It is intentionally not the primary index table in v1; it lets agents ask structural questions without forcing every possible pattern into SQLite.

```json
{
  "repo_id": "medbil-v2-50c5021ef1aae1ee",
  "backend": "ast-grep-core",
  "pattern": "Invoice.find($$$ARGS)",
  "files_scanned": 121,
  "unsupported_files": 2,
  "matches": [
    {
      "path": "apps/gateway/src/routes/invoice.routes.ts",
      "language": "TypeScript",
      "node_kind": "call_expression",
      "line_start": 31,
      "line_end": 31,
      "byte_start": 912,
      "byte_end": 936,
      "excerpt": "Invoice.find(query)"
    }
  ],
  "markdown": "...",
  "metrics": {}
}
```

Use `grep_ast` when an agent needs shape-aware evidence: function declarations, class declarations, call sites, route handlers, import forms, or framework idioms.

## Merkle Tree Result

`merkle_tree` returns SHA-256 identity for a whole repository or subtree. The root hash covers all selected files even when the response omits leaf hashes for token control.

```json
{
  "repo_id": "medbil-v2-50c5021ef1aae1ee",
  "path_prefix": "apps/gateway/src/routes",
  "root_hash": "b7c1...",
  "file_count": 12,
  "files": [
    {
      "path": "apps/gateway/src/routes/invoice.routes.ts",
      "hash": "6d2c...",
      "size_bytes": 8291
    }
  ],
  "omitted_files": 11,
  "markdown": "...",
  "metrics": {}
}
```

Use `merkle_tree` when an agent or client needs stable context identity, cache invalidation, freshness comparison, or snapshot manifests without spending tokens on source code.

## Qdrant Collections

Qdrant is the first vector provider.

Expected collections:

```text
repo_context_chunks
repo_context_symbols
repo_context_summaries
repo_context_docs
```

Each point should carry payload fields that let hybrid search filter without asking the model to reason from raw text:

```json
{
  "repo_id": "medbil-v2-50c5021ef1aae1ee",
  "path": "apps/gateway/src/routes/invoice.routes.ts",
  "language": "typescript",
  "role": "route",
  "symbol_kind": "route",
  "line_start": 23,
  "line_end": 51,
  "file_hash": "9c753...",
  "root_hash": "0660..."
}
```

The first vector indexing target should be summaries and symbols keyed by Merkle identity. Full chunk vectors can come after the embedding provider and cache invalidation path are stable.

Setup tools:

```text
qdrant_collection_plan
qdrant_ensure_collections
qdrant_ensure_payload_indexes
vector_index
hybrid_search
```

Payload indexes are created before upsert/search so vector results can be filtered by repository, path, language, role, symbol kind, and Merkle hash without spending model tokens on irrelevant candidates.

`vector_index` writes summary, symbol, and chunk points. Summaries provide file-level semantic navigation, symbols provide definition-level navigation, and chunks provide in-body semantic recall for larger files. The response includes coverage telemetry for each indexed kind: total items, indexed items, omitted items, coverage ratio, role counts, and a missing path sample for summaries. Real local embedding generation can replace deterministic vectors without changing the payload shape.

New retrieval validation structures:

- `score_breakdown`: per `hybrid_search` result, with lexical, vector, role, task companion, graph, and total score components.
- `tier`: per `hybrid_search` result, grouping candidates into primary, related, supporting, or excluded.
- `vector_probe`: query/path vector top-K diagnosis, including rank, focus classification, and recommended vector limit.
- `vector_gc`: dry-run or applied Qdrant deletion actions for repo/path/kind filters.
- `embedding_provider_status`: local provider/fallback status plus Ollama or OpenAI-compatible probe dimensions when configured.
- `agent_prompt_pack`: reusable Claude/Codex prompt templates.
- `hybrid_context_pack`: combined hybrid search payload plus packed source spans.
- `context_budget_optimize`: planned source inclusion modes under a token budget.
- `index_delta_plan`: changed paths, Merkle hashes, and refresh actions for incremental indexing.
- `index_delta_apply`: file-level SQLite refresh for changed source paths, unchanged-hash skip behavior, stale-record deletion for removed paths, and vector cleanup/refresh actions.
- `retrieval_benchmark`: benchmark rows with readiness, gaps, estimated tokens, elapsed time, and optional baseline regression rows.

Budget status values:

```text
within_budget
near_budget
over_budget
```

`near_budget` means the local token estimate is slightly above the requested budget but within estimator tolerance. It should be treated as acceptable for benchmark readiness when critical context is complete, while still being visible for tuning.

## MCP Context Pack Payload

`context_pack` returns a JSON envelope with Markdown-first model context and structured fields for client automation.

Input fields:

```json
{
  "query": "validate invoice architecture",
  "repo_id": "optional repo id",
  "focus": ["invoice", "patient", "schema"],
  "include_paths": ["apps/gateway/src/routes/invoice.routes.ts"],
  "exclude_paths": ["routeTree.gen", "package.json"],
  "token_budget": 5000,
  "pack_strategy": "complete_critical",
  "limit": 8,
  "per_query_limit": 4,
  "lines_per_result": 100
}
```

Important response fields:

```json
{
  "ok": true,
  "format": "json+markdown",
  "query": "validate invoice architecture",
  "focus": ["invoice"],
  "include_paths": ["apps/gateway/src/routes/invoice.routes.ts"],
  "exclude_paths": ["routeTree.gen", "package.json"],
  "token_budget": 5000,
  "pack_strategy": "complete_critical",
  "retrieval_queries": ["invoice", "bill", "invoice route"],
  "results": [],
  "spans": [],
  "follow_ups": [],
  "warnings": [],
  "markdown": "...",
  "metrics": {}
}
```

### spans

Each packed span contains exact source and line provenance.

```json
{
  "repo_id": "medbil-v2-50c5021ef1aae1ee",
  "path": "apps/gateway/src/routes/invoice.routes.ts",
  "line_start": 1,
  "line_end": 80,
  "file_line_count": 218,
  "truncated": true,
  "remaining_lines": 138,
  "content": "..."
}
```

### follow_ups

Each truncated span can emit a ready continuation request.

```json
{
  "tool": "continue_span",
  "repo_id": "medbil-v2-50c5021ef1aae1ee",
  "path": "apps/gateway/src/routes/invoice.routes.ts",
  "after_line": 80,
  "max_lines": 160,
  "remaining_lines": 138,
  "file_line_count": 218
}
```

### metrics

Metrics are intended to support test reports and token/call comparisons.

```json
{
  "elapsed_ms": 56,
  "markdown_chars": 19351,
  "estimated_tokens": 4838,
  "source_chars": 16400,
  "structured_json_bytes": 40729,
  "token_budget": 5000,
  "budget_status": "within_budget",
  "candidate_results": 84,
  "selected_results": 6,
  "spans": 6,
  "complete_spans": 3,
  "truncated_spans": 3,
  "follow_ups": 3,
  "completed_critical_spans": 1,
  "warnings": 0
}
```

These metrics do not claim exact provider billing tokens. They are a stable local estimate for comparing retrieval strategies across repeated runs.

Retrieval controls:

- `include_paths` increases accuracy by forcing known load-bearing files into the pack before ranked search results.
- `exclude_paths` reduces noise by filtering ranked retrieval paths that contain those substrings.
- `token_budget` improves TokenMaxing by skipping search-selected spans that would push the Markdown response beyond the approximate budget.
- `pack_strategy: "complete_critical"` improves architecture-review packs by completing truncated pinned route/model/schema/hook files before spending budget on lower-priority ranked results.
- Batched per-repo search opens each SQLite index once per `context_pack` call, then fans out across expanded retrieval queries.

## MCP Report And Map Payloads

### index_status

Reports whether indexed context is fresh enough to trust.

```json
{
  "repo_id": "medbil-v2-50c5021ef1aae1ee",
  "indexed_head": "3fe2010...",
  "current_head": "3fe2010...",
  "stale": false,
  "dirty": true,
  "dirty_files": 2,
  "dirty_paths": ["config.toml", "registry.tsv"],
  "files_indexed": 121,
  "chunks_indexed": 189,
  "symbols_indexed": 967
}
```

### repo_map

Summarizes the indexed repository by file role and symbol kind.

```json
{
  "mode": "compact",
  "focus": ["invoice"],
  "roles": ["route", "model", "schema", "hook", "component", "page"],
  "role_counts": {
    "route": 1,
    "model": 1,
    "schema": 1,
    "hook": 1,
    "component": 2,
    "page": 3
  },
  "symbol_counts": {
    "constant": 31,
    "route": 6,
    "interface": 3
  },
  "files": [],
  "symbols": []
}
```

`repo_map` supports `mode: "compact"`, `focus`, and `roles` so a model can ask for a domain-specific map without paying for a full-repository symbol sample. Focus matches both paths and symbol names, so cross-domain references such as an appointment route containing `invoice` can intentionally appear.

`query` is accepted as an alias for `focus` for clients that naturally send one search string:

```json
{
  "repo_id": "medbil-v2-50c5021ef1aae1ee",
  "query": "invoice",
  "roles": ["route", "model", "schema", "hook"],
  "mode": "compact",
  "symbol_limit": 40
}
```

### context_report

Wraps `context_pack` and returns an evaluation-oriented verdict.

```json
{
  "ready_for_architecture_review": true,
  "readiness": {
    "critical": "complete",
    "supporting": "partial",
    "comprehensive": "incomplete",
    "budget": "within_budget",
    "dirty_included_paths": 0
  },
  "coverage": [],
  "gaps": [],
  "recommended_next_calls": [],
  "conditional_next_calls": [],
  "auto_continued_spans": [],
  "dirty_include_paths": [],
  "pack_metrics": {
    "estimated_tokens": 4863,
    "budget_status": "within_budget",
    "completed_critical_spans": 1
  }
}
```

`ready_for_architecture_review` is true when there are no critical route/model/schema/hook gaps and the response is not over budget. Supporting UI gaps can remain if they do not block the requested architectural review.

`auto_continue: true` lets `context_report` fetch critical `follow_ups` inside remaining token budget. Non-critical gaps become `conditional_next_calls`, for example "fetch this component only for UI review."

Dirty include-path warnings are separate from Git HEAD staleness. `stale: false` means the index matches committed HEAD; `dirty_include_paths` warns when a requested file is modified in the worktree and the indexed context may not match the developer's unsaved or uncommitted edits.

### include_symbols

`context_pack` can pin symbols as well as files.

```json
{
  "query": "invoice schema symbol",
  "repo_id": "medbil-v2-50c5021ef1aae1ee",
  "include_symbols": ["createInvoiceSchema"],
  "token_budget": 2000,
  "limit": 2,
  "lines_per_result": 60
}
```

The resolver prefers exact symbol names over path/signature matches. For `createInvoiceSchema`, the first pinned span resolves to `packages/shared/src/schemas/invoice.ts`.

### references

Finds likely cross-file references using indexed symbols plus FTS.

```json
{
  "repo_id": "medbil-v2-50c5021ef1aae1ee",
  "symbol": "createInvoiceSchema",
  "limit": 8,
  "exclude_definition": true
}
```

Example result shape:

```json
{
  "definitions": [
    {
      "path": "packages/shared/src/schemas/invoice.ts",
      "symbol_kind": "constant",
      "name": "createInvoiceSchema",
      "line_start": 18
    }
  ],
  "references": [
    {
      "path": "apps/gateway/src/routes/invoice.routes.ts",
      "line_start": 1,
      "line_end": 218
    }
  ]
}
```

This is a lightweight reference layer, not a complete call graph. V2 should replace or augment it with Tree-sitter and language-server references.

### Heuristic reference edges

V1.5 also stores TS/JS in-body reference lines in `file_edges` with `edge_kind = "reference"`.

These edges are generated from imported names and locally indexed symbols. They are intentionally line-based and conservative:

- `dependency_map` remains import/export-only.
- `who_uses` can return import, export, and reference edges.
- `who_uses` defaults to `cross_file_only = true` to suppress within-file reference noise.
- `who_uses.edge_kinds` can filter to only `import`, `export`, or `reference` edges.
- `impact_context` can use richer `who_uses` results without turning every reference into a dependency.

This improves agent convenience for questions like "where is `Invoice` used?" while leaving full AST/LSP reference resolution for V2.

### reference_context

Returns usage/reference graph matches plus compact source spans around each matching line.

```json
{
  "repo_id": "medbil-v2-50c5021ef1aae1ee",
  "query": "Invoice",
  "limit": 12,
  "context_lines": 8,
  "cross_file_only": true,
  "edge_kinds": ["reference"],
  "token_budget": 4000
}
```

This is the agent-friendly version of `who_uses + get_span`.

Use it when the model needs to understand how a symbol is actually used without spending multiple tool calls manually fetching every matching file. It returns:

- graph matches
- source spans around each match
- token budget metrics
- omitted matches with reasons

### task_context

Builds an agent-ready context bundle for a natural-language coding task.

```json
{
  "repo_id": "medbil-v2-50c5021ef1aae1ee",
  "task": "review invoice architecture and identify risky change surfaces",
  "token_budget": 8000,
  "max_files": 12
}
```

This is the first high-level planner tool. It composes:

- `repo_map` for focused file and symbol discovery
- `impact_context` for dependency-aware source spans
- `reference_context` for real usage snippets

The planner derives:

- `task_kind`: review, change, debug, usage, or explore
- ranked focus terms from the natural-language task
- seed paths from role-aware repo map results
- seed symbols from indexed symbols rather than weak task verbs
- adaptive impact/reference budget split
- `wide_paths` for primary seed files so first-pass task context can keep subject files broad while retry-promoted risk files stay compact
- quality signals such as high-risk omitted paths and readiness

The goal is to reduce agent orchestration overhead. A model should not need to know which low-level retrieval tools to call first for common code-review and change-impact tasks.

### diff_context

Returns changed ranges and current source spans for review against a base ref.

```json
{
  "repo_id": "medbil-v2-50c5021ef1aae1ee",
  "base_ref": "HEAD",
  "context_lines": 3,
  "max_files": 20,
  "max_lines_per_file": 160,
  "include_untracked": true
}
```

This is intended for PR review, local dirty tracked changes, and "what changed since main?" workflows. With `include_untracked: true`, untracked text files from `git ls-files --others --exclude-standard` are returned as current source spans.

### dependency_edges

Stores graph edges inside and across repositories.

```sql
CREATE TABLE dependency_edges (
  edge_id TEXT PRIMARY KEY,
  repo_id TEXT NOT NULL,
  from_node_type TEXT NOT NULL,
  from_node_id TEXT NOT NULL,
  to_node_type TEXT NOT NULL,
  to_node_id TEXT NOT NULL,
  edge_kind TEXT NOT NULL,
  source TEXT NOT NULL,
  confidence REAL NOT NULL DEFAULT 1.0,
  created_at TEXT NOT NULL
);
```

Node types:

```text
repo
file
symbol
chunk
package
service
schema
test
```

### summaries

Stores summaries at multiple levels.

```sql
CREATE TABLE summaries (
  summary_id TEXT PRIMARY KEY,
  repo_id TEXT NOT NULL,
  target_type TEXT NOT NULL,
  target_id TEXT NOT NULL,
  summary_level TEXT NOT NULL,
  summary_text TEXT NOT NULL,
  source_commit_sha TEXT,
  source_content_sha256 TEXT,
  model_name TEXT,
  token_count INTEGER,
  created_at TEXT NOT NULL
);
```

Summary levels:

```text
chunk
symbol
file
directory
package
repo
cross_repo
```

### index_state

Tracks indexing status and schema versions.

```sql
CREATE TABLE index_state (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
```

Useful keys:

```text
schema_version
indexer_version
last_full_index_at
last_incremental_index_at
last_source_commit_sha
embedding_model
tree_sitter_versions
```

## Qdrant Payload Structures

### Code Chunk Point

```json
{
  "point_id": "chunk_01HF...",
  "vector": [0.012, -0.034],
  "payload": {
    "kind": "code_chunk",
    "repo_id": "billing-service",
    "worktree_id": "billing-service-main",
    "file_id": "file_01HF...",
    "chunk_id": "chunk_01HF...",
    "symbol_id": "sym_01HF...",
    "path": "src/invoices/cancel.rs",
    "language": "rust",
    "commit_sha": "abc123",
    "blob_sha": "9f8e7d",
    "line_start": 42,
    "line_end": 91,
    "chunk_kind": "function",
    "embedding_model": "text-embedding-model",
    "indexer_version": "0.1.0"
  }
}
```

### Summary Point

```json
{
  "point_id": "summary_01HF...",
  "vector": [0.045, 0.019],
  "payload": {
    "kind": "summary",
    "repo_id": "billing-service",
    "target_type": "directory",
    "target_id": "src/invoices",
    "summary_level": "directory",
    "commit_sha": "abc123",
    "embedding_model": "text-embedding-model"
  }
}
```

## MCP Data Contracts

### Search Result

```json
{
  "result_id": "result_01HF...",
  "score": 0.91,
  "source": "hybrid",
  "repo_id": "billing-service",
  "path": "src/invoices/cancel.rs",
  "commit_sha": "abc123",
  "blob_sha": "9f8e7d",
  "line_start": 42,
  "line_end": 91,
  "symbol": {
    "symbol_id": "sym_01HF...",
    "name": "cancel_invoice",
    "kind": "function"
  },
  "why": "Lexical match on cancel_invoice, semantic match for invoice cancellation, and graph proximity to related tests."
}
```

### Context Pack

```json
{
  "task": "Update invoice cancellation behavior and add tests",
  "budget_tokens": 18000,
  "used_tokens_estimate": 14300,
  "scope": {
    "repo_ids": ["billing-service"],
    "include_dependencies": true
  },
  "items": [
    {
      "item_type": "source_span",
      "repo_id": "billing-service",
      "path": "src/invoices/cancel.rs",
      "commit_sha": "abc123",
      "line_start": 42,
      "line_end": 91,
      "content": "...",
      "reason": "Primary implementation candidate."
    }
  ],
  "related_tests": [],
  "cross_repo_notes": [],
  "confidence": 0.86
}
```

## Snapshot Manifest

Each rollback snapshot should include a manifest.

```json
{
  "snapshot_id": "snap_2026_06_16_103000",
  "repo_id": "billing-service",
  "worktree_id": "billing-service-main",
  "source_commit_sha": "abc123",
  "snapshot_git_commit_sha": "def456",
  "indexer_version": "0.1.0",
  "schema_version": 1,
  "embedding_model": "text-embedding-model",
  "created_at": "2026-06-16T10:30:00Z",
  "reason": "full_index_completed",
  "files_indexed": 1842,
  "chunks_indexed": 9231,
  "symbols_indexed": 4812,
  "checksums": {
    "index_db_sha256": "..."
  }
}
```

## Data Structure Summary

Use SQLite for relational truth, FTS5, and local inspectability. Use Qdrant for semantic vectors. Use Git SHAs in every important record. Use a global registry for many repositories and per-repo indexes for isolation. Use snapshot manifests and internal Git commits for rollback.

## V2 Code Knowledge Graph

V2 should add a code knowledge graph built from Tree-sitter and, later, language-server data.

The graph should capture more than files and chunks. It should represent functions, classes, objects, variables, globals, imports, exports, scopes, and references.

Recommended V2 node types:

```text
repo
file
module
import
export
class
interface
type
struct
enum
function
method
constructor
parameter
local_variable
global_variable
object_literal
object_property
route_handler
test_case
config_key
schema
```

Recommended V2 edge types:

```text
contains
imports
exports
calls
references
assigns
reads
writes
extends
implements
validates_with_schema
handles_route
tests
uses_config
returns
throws
```

Tiered indexing strategy:

```text
Tier 1
  functions, classes, methods, interfaces, types, imports, exports, globals,
  route handlers, schemas, and tests.

Tier 2
  local variables, parameters, object properties, closures, callbacks, and
  inline object literals.

Tier 3
  control flow, data flow, type inference, runtime object shapes, and
  interprocedural call graphs.
```

Tier 1 should be surfaced directly in context packs. Tier 2 should be captured but surfaced selectively when it is relevant to a matched symbol, route, schema, or file. Tier 3 should wait until language-specific extraction is mature enough.

Suggested V2 tables:

```sql
CREATE TABLE scopes (
  scope_id TEXT PRIMARY KEY,
  repo_id TEXT NOT NULL,
  file_id TEXT NOT NULL,
  parent_scope_id TEXT,
  owner_symbol_id TEXT,
  scope_kind TEXT NOT NULL,
  line_start INTEGER NOT NULL,
  line_end INTEGER NOT NULL
);

CREATE TABLE symbol_graph_edges (
  edge_id TEXT PRIMARY KEY,
  repo_id TEXT NOT NULL,
  from_symbol_id TEXT NOT NULL,
  to_symbol_id TEXT NOT NULL,
  edge_kind TEXT NOT NULL,
  confidence REAL NOT NULL DEFAULT 1.0,
  line_start INTEGER,
  line_end INTEGER
);
```

The V2 goal is to let a coding model ask questions such as:

```text
Show all routes using the Invoice model.
Find frontend components calling invoice APIs.
Find schemas used by create/update invoice routes.
Find tests covering this route handler.
Build a context pack for changing invoice status behavior.
```
