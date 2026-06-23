# Local Repository Context MCP: Purpose, Goal, Application Example

## Purpose

Build a local-first, multi-repository context system that gives coding agents accurate, queryable, version-aware knowledge of a developer's codebases through MCP.

The system is not only a RAG layer. It is a context store that combines:

- Git-backed source provenance
- SQLite metadata and full-text search
- Qdrant vector retrieval
- Tree-sitter symbol indexing
- Cross-repository dependency awareness
- MCP tools, resources, and prompts

The goal is to let Codex, Claude Code, IDE agents, and other coding models ask precise questions about local repositories without relying only on current prompt context or lossy semantic chunks.

## Goal

Create a portable MCP server that can answer questions such as:

- Where is this feature implemented?
- Which tests are related to this file?
- What symbols reference this function?
- What other repos depend on this API?
- What context should an agent read before modifying this module?
- What changed between the current working tree and the last indexed commit?
- Can I restore the context index to a previous known-good state?

The system should support many repositories on one developer machine.

Core goals:

- Index multiple local Git repositories.
- Preserve exact file, commit, branch, and line-range provenance.
- Provide hybrid retrieval: lexical, semantic, symbol, graph, and Git-aware.
- Expose a stable MCP interface for multiple coding agents.
- Provide thin plugins/adapters for popular editors and coding-model clients so users can adopt the same local context service from their preferred workflow.
- Store live indexes locally and snapshot them into an internal Git repo for rollback.
- Keep indexes disposable and rebuildable from Git source state.

## Non-Goals

- Do not replace Git as the source-of-truth for code.
- Do not treat vector search as the only retrieval mechanism.
- Do not require cloud indexing for local repositories.
- Do not commit noisy live index updates after every small write.
- Do not expose write tools by default.

## Application Example

Assume a developer has these repositories:

```text
~/code/
  billing-service/
  frontend-app/
  shared-sdk/
  api-schemas/
  infra/
  e2e-tests/
```

The developer asks Codex:

```text
Update invoice cancellation behavior and add the right tests.
```

Codex calls the MCP server:

```text
context_pack(
  task = "Update invoice cancellation behavior and add the right tests",
  scope = {
    repo_ids = ["billing-service"],
    include_dependencies = true,
    include_sibling_repos = true
  },
  budget_tokens = 18000
)
```

The MCP server returns:

- Billing cancellation service files from `billing-service`
- API schema definitions from `api-schemas`
- Generated client usage from `shared-sdk`
- Frontend call sites from `frontend-app`
- Related end-to-end tests from `e2e-tests`
- Exact file paths, line ranges, commit SHAs, and symbol references
- A short explanation of why each item was selected

The agent can then make a smaller, safer change because it receives the relevant system context up front.

## Git-Native Provenance

Every indexed item should be tied to Git identity:

```json
{
  "repo_id": "billing-service",
  "worktree_id": "billing-service-main",
  "branch": "main",
  "commit_sha": "abc123",
  "path": "src/invoices/cancel.rs",
  "blob_sha": "9f8e7d",
  "line_start": 42,
  "line_end": 91
}
```

This makes retrieved context auditable and reproducible.

## Context Response Format

MCP tools should use JSON as the protocol envelope because it is stable, parseable, and easy for agents and IDEs to consume.

However, the model-facing context inside that envelope should prefer Markdown, with YAML-style metadata where useful.

Recommended response format:

```text
Transport envelope: JSON
Model-readable context: Markdown
Metadata blocks: YAML or YAML-like front matter
Source code: fenced Markdown code blocks with language tags
Large structured payloads: JSON arrays/objects
```

Example:

```json
{
  "ok": true,
  "format": "markdown",
  "content": "---\nrepo_id: medbil-v2\npath: apps/gateway/src/routes/invoice.routes.ts\nline_start: 1\nline_end: 12\n---\n\n## Source Span\n\n```ts\nimport { Hono } from 'hono';\n```\n"
}
```

For search and context-pack tools, responses should include both:

- Structured JSON fields for machine use
- Markdown content for direct LLM consumption

This keeps the MCP interface reliable while giving coding models context in a form they tend to read well: headings, short metadata blocks, and fenced code spans.

## Claude Validation Workflow

For practical testing with Claude Code or another MCP client, `context_pack` should support both retrieval-driven discovery and deterministic must-include files.

Example:

```json
{
  "query": "validate invoice architecture",
  "repo_id": "medbil-v2-50c5021ef1aae1ee",
  "focus": ["invoice"],
  "include_paths": [
    "apps/gateway/src/routes/invoice.routes.ts",
    "apps/gateway/src/models/invoice.model.ts",
    "packages/shared/src/schemas/invoice.ts",
    "apps/portal/src/hooks/use-invoices.ts"
  ],
  "exclude_paths": ["routeTree.gen", "package.json"],
  "token_budget": 5000,
  "pack_strategy": "complete_critical",
  "limit": 6,
  "per_query_limit": 5,
  "lines_per_result": 80
}
```

Expected behavior:

- `include_paths` are packed first so known critical files are never ranked out.
- Search-selected spans fill the remaining budget.
- `exclude_paths` removes known noisy generated or metadata files from ranked retrieval.
- `token_budget` keeps the pack under an approximate Markdown token ceiling when possible.
- `pack_strategy: "complete_critical"` spends budget completing truncated pinned route/model/schema/hook files before adding lower-priority ranked results.
- Truncated spans include `file_line_count`, `remaining_lines`, and structured `follow_ups`.
- `follow_ups` are ready-to-call `continue_span` requests.
- Metrics report elapsed time, token estimate, source size, complete spans, truncated spans, follow-up count, warnings, and structured JSON size.

This gives an evaluator enough evidence to compare repo-context against direct local-file browsing:

- Did the pack include the load-bearing files?
- Did it avoid noisy files?
- Did it tell the model exactly what to fetch next?
- How many calls, milliseconds, and estimated tokens did the workflow use?

## Current Validation Tools

Before sending Claude into a deeper repo evaluation, use these MCP tools:

- `index_status`: verifies the index HEAD matches the current Git HEAD and reports dirty worktree files.
- `repo_map`: returns indexed files grouped by role plus symbol counts and sampled symbols.
- `context_pack`: returns source spans under a token budget.
- `context_report`: wraps `context_pack` and returns coverage, gaps, recommended next calls, and a readiness verdict.

Recommended validation flow:

```text
index_status(repo_id)
repo_map(repo_id, symbol_limit = 40, focus = ["invoice"], roles = ["route","model","schema","hook","component","page"], mode = "compact")
context_report(query, repo_id, focus, include_paths, token_budget, pack_strategy = "complete_critical", auto_continue = true)
```

Use full `repo_map` only for broad repository orientation. For targeted feature evaluation, focused compact maps are preferred because they preserve symbol awareness while avoiding large token spend on unrelated alphabetical symbols.

Developer feedback improvements captured in V1:

- `index_status` returns dirty file paths, not only dirty file counts.
- `context_report` warns when an `include_paths` file is dirty in the worktree.
- `repo_map` supports `query`/`focus`, `roles`, and `mode: "compact"` for targeted low-token maps.
- `context_report` supports `auto_continue` for critical follow-ups when budget allows.
- `context_report` returns tiered readiness: critical, supporting, comprehensive, budget, and dirty included paths.
- FTS indexing expands camelCase and identifier parts so searches like `schema` can match identifiers such as `createPatientSchema`.

Tier 3 capability added as a lightweight v1.5 graph/diff layer:

- `references` finds likely cross-file references to a symbol, route, model, schema, or identifier.
- `diff_context` returns changed files and current source spans for a Git diff against a base ref.
- `include_symbols` lets `context_pack` pin symbol-level context such as `createInvoiceSchema` instead of only whole files.

These are intentionally built on the current SQLite symbol/FTS index. Tree-sitter remains the planned parser upgrade for deeper call graphs and precise symbol ranges.

Tier 4 retrieval and identity capability:

- `grep_ast` exposes `ast-grep-core` structural search through MCP for agents that need code-shape matches rather than lexical matches.
- `merkle_tree` exposes deterministic SHA-256 tree identity for a repository or subtree, so clients can compare context freshness and build cache keys without reading source.

This gives a model two ready outputs to choose from:

- Structural output when it asks, "where does this code pattern exist?"
- Identity output when it asks, "has this context changed since the last pack or snapshot?"

The active Cursor/Turbopuffer-level scanning roadmap is tracked in `04-10-iteration-scanning-roadmap.md`. The roadmap intentionally ships as small MCP-visible capabilities: low-token navigation first, then budget-aware reading, structural packs, change-aware context, multi-repo expansion, quality scoring, summaries, local model assist, editor plugins, and hybrid vector search.

Current v1.6 validation capabilities:

- `vector_index` upserts local deterministic summary and symbol vectors into Qdrant so the vector retrieval path is runnable before a local embedding model is added. It cleans existing repo points for each indexed kind before upsert by default and reports vector coverage by kind, role, indexed count, omitted count, and sample missing paths.
- `hybrid_search` merges SQLite BM25, Qdrant summary hits, Qdrant symbol hits, Qdrant chunk hits, role signals, task companions, graph-aware reranking, and ready `context_pack` follow-ups. Each result carries a score breakdown so agents can explain ranking decisions.
- `vector_probe` diagnoses whether a file is present in vector top-K for a query, classifies hits as domain-aligned/generic/noise/supporting, and recommends a larger vector limit when the file is indexed but not surfaced.
- `vector_gc` deletes noisy or stale Qdrant points by repo/path/kind filters, with dry-run support.
- `embedding_provider_status` reports the active deterministic fallback and can probe local Ollama or OpenAI-compatible embedding endpoints before they are used for production indexing.
- `agent_prompt_pack` returns ready Claude/Codex prompts for architecture, bug trace, refactor, UI review, and direct-file comparison.
- `hybrid_context_pack` runs hybrid search, applies recommendation filtering, and fetches source spans in one call.
- `context_budget_optimize` plans source retrieval under a token budget before fetching spans.
- `index_delta_plan` uses diff and Merkle data to name files that need SQLite and Qdrant refresh.
- `index_delta_apply` applies file-level SQLite refresh for changed source paths, deletes stale records for removed tracked files, and then performs Qdrant cleanup/refresh actions.
- `retrieval_benchmark` runs a compact validation suite for architecture, workflow, auth, UI, and bug-trace tasks, and can compare against a previous baseline.
- `snapshot_create`, `snapshot_list`, and `snapshot_restore` provide Git-backed rollback for per-repo SQLite indexes.
- `multi_repo_context` plans a task across all registered repositories and returns per-repo `context_pack` follow-ups.
- `validation_report` runs the compact Claude/Codex evaluation checklist in one call: index status, focused repo map, context report, vector/Qdrant status, and hybrid search.

ContextSlice reference learning:

- ContextSlice's strongest ideas are AST-shaped chunks, per-file content hashes, and file-level vector refresh through Chroma. repo-context now matches the file-level delta principle for SQLite and Qdrant refresh, while keeping its broader MCP surface: graph tools, source packing, Merkle identity, snapshots, multi-repo planning, validation reports, and Qdrant-backed hybrid search.
- The remaining high-value difference is deeper AST chunking across every target language. repo-context now uses parsed symbol ranges as chunk boundaries where they exist, including Tree-sitter-backed TS/JS symbols, then falls back to stable line windows when parser confidence is lower.

## Editor And Model Client Plugins

The core product should remain a local MCP server, but adoption should be helped by small client-specific plugins or setup adapters.

Candidate integrations:

- VS Code / Cursor extension: repository registration, index status, context report panel, one-click MCP config.
- JetBrains plugin: project indexing, stale-index warnings, context-pack preview.
- Neovim plugin: commands for `repo_map`, `context_report`, and selected-span insertion.
- Claude Code helper: install/update MCP config and provide slash-command style prompts.
- Codex helper: generate config snippets and recommended validation prompts.
- Generic MCP profile export: emit ready-to-paste configs for any MCP-compatible IDE or coding agent.

These plugins should not reimplement indexing or retrieval. They should call the local `repo-context` binary/MCP server, surface status and reports, and make the first-run experience smoother.

## Rollback Strategy

SQLite remains the live mutable index store. At meaningful boundaries, the system creates a snapshot and commits it into an internal snapshot Git repository.

Snapshot triggers:

- Full repo indexing completed
- Branch switch reindex completed
- Major context rewrite completed
- Embedding model changed
- Indexer version changed
- Manual snapshot command

Snapshot layout:

```text
~/.repo-context/
  live/
    registry.db
    repos/<repo_id>/index.db
  snapshots.git/
    repos/<repo_id>/snapshots/<snapshot_id>/
      index.db
      manifest.json
      checksums.json
      symbols.jsonl
      chunks.jsonl
      summaries.jsonl
```

Git is used for rollback and provenance of index states. It is not used as the primary query engine.

## First Page Summary

This project creates a Rust-based local context MCP server for coding agents. It indexes many Git repositories, stores structured metadata in SQLite, stores vectors in Qdrant, parses code with Tree-sitter, and exposes retrieval through MCP. Live indexes are mutable and fast; coherent index snapshots are checked into an internal Git repo for rollback. The result is a portable context layer for Codex, Claude Code, IDE agents, and future coding models.
