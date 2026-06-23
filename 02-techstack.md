# Tech Stack

## Selected Stack

```text
Core language: Rust
Structured store: SQLite
Vector database: Qdrant
Parser layer: Tree-sitter
Structural search: ast-grep-core
Context identity: SHA-256 Merkle tree
MCP transport: stdio first, HTTP later
Git integration: git2 plus git CLI fallback
File watching: notify
HTTP server: Axum
Serialization: serde
Async runtime: Tokio
Packaging: single native binary
```

## Why Rust

Rust is the best default for a serious local context engine because it fits the main constraints:

- Fast indexing over large repositories
- Low memory footprint for always-on local tooling
- Strong safety for filesystem and concurrent indexing code
- Excellent Tree-sitter support
- Good SQLite support
- Easy single-binary distribution
- Strong fit for local developer tooling

The MCP server and the indexing engine should be separate crates:

```text
repo-context-core
  indexing, search, graph, Git provenance, context packs

repo-context-mcp
  MCP tools, resources, prompts, stdio transport

repo-context-http
  optional HTTP transport for team or remote mode

repo-context-cli
  local admin commands: index, snapshot, restore, list-repos
```

## Why SQLite

SQLite is the live metadata store.

It should own:

- Repository registry
- Worktree registry
- File metadata
- Chunks
- Symbols
- References
- Dependency edges
- Summaries
- Indexing state
- Snapshot manifests
- Lexical search using FTS5

SQLite is preferred over RocksDB as the default because this product needs joins, inspection, migrations, and structured queries more than raw key-value write throughput.

RocksDB can be added later for specialized cache shards, but it should not be the first system of record.

## Why Qdrant

Qdrant is the vector database.

It should own:

- Code chunk embeddings
- Symbol embeddings
- File summary embeddings
- Directory summary embeddings
- Documentation embeddings
- Cross-repo semantic retrieval

Qdrant is a good fit when the system grows beyond a tiny local prototype:

- Mature vector search
- Filtering by metadata
- Local Docker or native deployment
- Good performance for multi-repo collections
- Can later move to a central service

Qdrant is selected over ChromaDB for the first provider because repo-context already owns SQLite FTS, symbol search, graph traversal, AST search, and Merkle identity. Qdrant complements that stack with dense and sparse vector lanes plus payload filtering, while keeping the Rust/local-service architecture straightforward.

Current implementation status:

- `vector_status` reads local config and checks Qdrant reachability at `http://127.0.0.1:6333` by default.
- `qdrant_collection_plan` returns the expected collections, vector size, distance metric, sparse-vector setting, and payload indexes.
- `qdrant_ensure_collections` creates or verifies the four local Qdrant collections.
- `qdrant_ensure_payload_indexes` creates payload indexes for repo, path, language, role, symbol kind, and Merkle hash filters.
- `vector_index` upserts summary, symbol, and chunk embeddings into Qdrant using the configured embedding provider with deterministic fallback. It cleans existing repo points per kind before upsert and reports per-kind coverage so indexing caps are visible before agents depend on vector results.
- `vector_index` also supports chunk embeddings in `repo_context_chunks` for semantic in-body retrieval.
- `hybrid_search` executes BM25 + Qdrant summary/symbol/chunk retrieval, task companion expansion, graph-aware reranking, and returns merged low-token ranked candidates with score breakdowns.
- `vector_probe` checks vector top-K behavior for a query/path pair and classifies hits against task focus.
- `vector_gc` removes stale/noisy Qdrant points by filter so read-time filtering can be converted into storage hygiene.
- `embedding_provider_status` exposes the deterministic fallback and probes local Ollama or OpenAI-compatible embedding endpoints for vector dimension compatibility.
- `embedding_cache_report` and `embedding_cache_gc` inspect and clean provider-backed embedding cache.
- `local_model_status` and `local_model_plan` expose the optional Gemma Coder layer and VibeThinker future critique layer.
- `context_summary`, `rerank_context`, `context_pack`, and `debug_trace_pack` expose model hooks while keeping extractive summaries, deterministic ranking, and exact source spans authoritative.
- `local_model_cache_report`, `local_model_cache_gc`, and `prompt_registry` make generated model metadata inspectable and invalidatable.
- `agent_prompt_pack` returns repeatable Claude/Codex evaluation prompts.
- `hybrid_context_pack` fuses hybrid retrieval and span packing into a single agent call.
- `context_budget_optimize` plans full, partial, outline, and omitted context under a token budget.
- `index_delta_plan` uses Git diff plus Merkle hashes to identify paths that need incremental refresh.
- `index_delta_apply` refreshes changed source paths in SQLite at file granularity, removes stale SQLite records for deleted files, and then runs Qdrant cleanup/refresh.
- `retrieval_benchmark` provides a repeatable local validation suite before asking Claude or Codex to compare against direct file browsing, with optional baseline regression comparison.
- `hybrid_search_plan` remains available as a cheap planning/status call.
- Provider-backed embedding generation and optional local coder-model metadata are now first-class paths, with deterministic fallbacks preserved.

Suggested collection design:

```text
repo_context_chunks
repo_context_symbols
repo_context_summaries
repo_context_docs
```

All Qdrant points should include payload metadata that links back to SQLite and Git:

```json
{
  "repo_id": "billing-service",
  "worktree_id": "billing-service-main",
  "commit_sha": "abc123",
  "blob_sha": "9f8e7d",
  "path": "src/invoices/cancel.rs",
  "chunk_id": "chunk_01HF...",
  "symbol_id": "sym_01HF...",
  "language": "rust"
}
```

## Why Tree-sitter

Tree-sitter gives fast, incremental parsing across many languages.

It should extract:

- Functions
- Classes
- Structs
- Enums
- Methods
- Imports
- Exports
- Route handlers
- Test definitions
- Comments and doc blocks

Tree-sitter is not a full type checker. For languages where richer semantic information is needed, the system can later add language-server integrations.

Current chunking behavior:

- TS/TSX/JS/JSX use Tree-sitter-backed symbol extraction, then index function/class/type/route chunks from those line ranges.
- Python, Go, Rust, C, C++, and Java use deterministic symbol adapters as the first portable layer.
- Oversized symbols are split into stable overlapping symbol windows.
- Files with no reliable symbols fall back to full-file chunks for small files or stable line windows for large files.
- Incremental indexing compares content hashes before mutation, so unchanged paths are skipped instead of being deleted and reinserted.

## Why ast-grep-core

`ast-grep-core` gives agents an on-demand structural search path. It complements the persistent Tree-sitter index:

- Tree-sitter index: fast repository map, symbols, imports, references, and graph edges from stored SQLite data.
- ast-grep-core: precise ad hoc pattern search when the agent needs code shape, such as matching calls, functions, classes, handlers, or language-specific constructs.

Initial supported structural-search languages:

```text
TypeScript / TSX
JavaScript / JSX
Python
Go
Rust
C
C++
Java
```

The full `ast-grep` CLI is not required at runtime. The server links the Rust library directly and exposes it through MCP.

## Why Merkle Trees

Merkle fingerprints give the context store a cheap, deterministic identity layer.

Use cases:

- Detect whether a subtree's source identity changed.
- Build cache keys for context packs and summaries.
- Compare indexed context against current files without dumping full source.
- Store snapshot manifests that can be checked into the internal snapshot Git repo.
- Let agents ask for either structural output (`grep_ast`) or identity output (`merkle_tree`) depending on the task.

## MCP Integration

Start with stdio MCP because it is the simplest way to connect local tools to Codex and Claude Code.

Codex example:

```toml
[mcp_servers.repo_context]
command = "/Users/me/bin/repo-context-mcp"
args = ["serve", "stdio"]
startup_timeout_sec = 20
tool_timeout_sec = 60
default_tools_approval_mode = "auto"
```

Claude Code example:

```bash
claude mcp add --transport stdio repo-context -- /Users/me/bin/repo-context-mcp serve stdio
```

Add HTTP later for team mode:

```text
repo-context-mcp serve http --host 127.0.0.1 --port 4317
```

## Deployment Modes

### Local Developer Mode

```text
Rust binary
SQLite files under ~/.repo-context/
Qdrant local instance
MCP over stdio
```

### Local Team Mode

```text
Rust HTTP server
Shared Qdrant
Per-user or per-team SQLite registry
Bearer token auth
MCP over streamable HTTP
```

### CI/Automation Mode

```text
Rust CLI
Index specific commit
Produce context snapshot
Run impact analysis
Upload or cache artifacts
```

## Parser Architecture

The parser layer should be multi-language by design, with TypeScript validated first but not privileged in the storage or MCP API.

Core abstractions:

```text
ParserLanguage
LanguageAdapter
ParsedSymbol
ParsedReference
extract_symbols_for_file(path, content)
```

Initial language targets:

```text
TypeScript / TSX
JavaScript / JSX
Python
Go
Rust
C
C++
Java
```

Current v0.1 implementation:

- A language adapter registry exists in Rust.
- TS/TSX/JS/JSX use Tree-sitter-backed symbol extraction with heuristic fallback.
- TS/TSX/JS/JSX import/export graph edges are indexed for dependency lookup.
- Python/Go/Rust/C/C++/Java have heuristic symbol adapters behind the same API.
- The indexer depends on the language-neutral parser API.
- The SQLite `symbols` table is language-neutral.
- The SQLite `file_edges` table stores language-neutral import/export graph edges.

Planned parser expansion:

- Replace the remaining heuristic adapters with Tree-sitter-backed extraction.
- Keep heuristic fallback when a parser is unavailable or fails.
- Add package/workspace-aware module resolution for aliased imports.
- Add symbol-reference edges through the same adapter API.

## Recommended Dependencies

Rust crates:

```text
tokio
serde
serde_json
anyhow
thiserror
tracing
tracing-subscriber
rusqlite or sqlx
qdrant-client
tree-sitter
tree-sitter-rust
tree-sitter-typescript
tree-sitter-python
tree-sitter-go
git2
ignore
notify
walkdir
sha2
uuid or ulid
axum
clap
```

## Technology Decision Summary

Use Rust for the core engine and MCP server. Use SQLite as the structured live index and FTS engine. Use Qdrant for vector retrieval. Use Git as the content provenance and rollback anchor. Use Tree-sitter for symbol extraction. This combination gives strong local performance, exact source references, semantic search, and portable MCP integration without turning the storage layer into unnecessary infrastructure.
