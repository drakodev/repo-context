# repo-context v0.1 Validation Build

## Purpose

This build validates the first useful product shape of `repo-context`: a local MCP server that gives coding agents fast, auditable, token-aware repository context.

The validation target was `medbil-v2`, using Claude Code as the external evaluator.

## Validated Capabilities

### Repository State

- `index_status` reports Git HEAD freshness.
- `index_status` reports dirty file count and dirty file paths.
- Dirty include-path checks warn when requested context may differ from worktree edits.

Validated result:

```text
stale=false
dirty=true
dirty_paths=["config.toml", "registry.tsv"]
```

### Focused Repo Map

- `repo_map` supports `query`/`focus`, `roles`, and `mode: compact`.
- Focused maps avoid broad alphabetical symbol dumps.
- Invoice-focused map reduced token cost by roughly 65% while returning relevant symbols.

Validated result:

```text
repo_map query=invoice roles=route/model/schema/hook mode=compact
files=4
symbols=40
```

### Context Readiness

- `context_report` wraps `context_pack`.
- `pack_strategy: complete_critical` completes pinned route/model/schema/hook files when budget allows.
- Tiered readiness distinguishes critical, supporting, comprehensive, budget, and dirty included-path status.
- Conditional next calls explain when optional supporting context should be fetched.

Validated result:

```text
ready_for_architecture_review=true
critical=complete
supporting=partial
comprehensive=incomplete
budget=within_budget
dirty_included_paths=0
```

### Symbol And Reference Context

- `include_symbols` pins symbol-level context.
- `references` separates exact definitions from likely references.
- `createInvoiceSchema` resolves to the shared schema definition and its server-side route usage.
- `Invoice` references surface cross-domain appointment-to-invoice linkage.
- `getNextSequence` references identify shared counter usage across patient and invoice routes.

Validated result:

```text
references(createInvoiceSchema)
definition: packages/shared/src/schemas/invoice.ts:18
reference: apps/gateway/src/routes/invoice.routes.ts
```

### Diff-Aware Context

- `diff_context` returns changed hunks and current source spans for Git diffs.
- `diff_context(HEAD~1)` produced precise single-commit review context.
- `diff_context(HEAD~3)` produced multi-commit PR-review quality context.
- `include_untracked: true` includes untracked text files as current spans.

Validated result:

```text
diff_context HEAD include_untracked=true
untracked_paths=["config.toml", "registry.tsv"]
```

### Search Quality

- FTS indexing expands camelCase and identifier parts.
- Searches such as `schema` match identifiers like `createPatientSchema`.
- Earlier `$schema`/metadata noise was removed from schema-oriented searches.

## Current MCP Tools

```text
list_repos
search_code
get_span
continue_span
context_pack
context_report
repo_map
index_status
references
dependency_map
who_uses
impact_context
diff_context
```

## Recommended Claude Validation Flow

```text
1. index_status(repo_id)

2. repo_map(
     repo_id,
     query = "invoice",
     roles = ["route", "model", "schema", "hook"],
     mode = "compact",
     symbol_limit = 40
   )

3. context_report(
     query = "validate invoice architecture",
     repo_id = "medbil-v2-50c5021ef1aae1ee",
     focus = ["invoice"],
     include_paths = [
       "apps/gateway/src/routes/invoice.routes.ts",
       "apps/gateway/src/models/invoice.model.ts",
       "packages/shared/src/schemas/invoice.ts",
       "apps/portal/src/hooks/use-invoices.ts"
     ],
     exclude_paths = ["routeTree.gen", "package.json"],
     token_budget = 5000,
     pack_strategy = "complete_critical",
     auto_continue = true
   )

4. references(repo_id, symbol = "Invoice")

5. diff_context(repo_id, base_ref = "HEAD~3", include_untracked = true)
```

## Known Limits

- TS/TSX/JS/JSX symbol extraction is Tree-sitter-backed with heuristic fallback.
- TS/TSX/JS/JSX import/export graph edges are indexed in SQLite and exposed through `dependency_map` and `who_uses`.
- `impact_context` builds one-hop graph impact context from explicit seed paths and symbols.
- `impact_context` uses role-aware span sizing: larger seed spans, full small files, and `continue_span` follow-ups for truncated files.
- `impact_context` can also seed from Git diffs with `base_ref` and optional `include_untracked`.
- `impact_context` supports symbol-local spans, token budgets, ranked impacted paths, omitted-path reporting, and likely test discovery.
- `impact_context` omitted paths include reason, role, edge count, line count, and risk.
- `who_uses` includes indexed import/export edges plus heuristic TS/JS in-body reference edges after reindexing.
- `who_uses` defaults to cross-file results and supports `edge_kinds` filtering to reduce reference noise.
- `reference_context` fuses `who_uses` with compact source spans so agents can inspect usages in one call.
- `task_context` composes `repo_map`, `impact_context`, and `reference_context` from a natural-language task.
- Python/Go/Rust/C/C++/Java symbol extraction is still heuristic.
- `references` is a lightweight FTS/symbol reference finder, not a complete language-server call graph.
- `dependency_map` and `who_uses` hide local self-export edges from dependent/usage views by default.
- In-body references are heuristic and line-based; Tree-sitter/LSP reference resolution remains a V2 precision upgrade.
- `diff_context` follows Git behavior for tracked diffs; untracked files require `include_untracked: true`.
- Vector search and Qdrant remain planned, not validated in this build.

## Next Milestone

The next milestone should focus on parser quality and graph precision:

- Parser adapter API is now the integration point for language support.
- Tree-sitter extraction for Python/Go/Rust/C/C++/Java.
- Workspace-aware import alias resolution.
- Higher-precision in-body reference edges.
- Deeper `who_uses` / `used_by` graph traversal.
- Better symbol ranges for large route files.
- Optional local model summaries with Gemma Coder.
