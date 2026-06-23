# 10 Iterations Toward Cursor-Level Code Scanning

This roadmap tracks small, compounding features that improve agent convenience, retrieval accuracy, performance, and token control.

## Iteration 1: Low-Token Navigation

Status: implemented

1. `symbol_search`
   - Direct indexed symbol lookup with optional kind and role filters.
   - Helps agents find definitions before reading source.

2. `file_outline`
   - Compact per-file outline with role, line count, symbols, Merkle file hash, and suggested follow-up calls.
   - Helps agents decide whether to fetch source, graph context, or skip the file.

## Iteration 2: Budget-Aware Reading

Status: implemented

3. `budget_preview`
   - Estimate token cost for a set of paths/ranges before fetching source.
   - Helps agents maximize useful context under model limits.

4. `context_compact`
   - Convert selected spans into outline-only, signatures-only, or source modes.
   - Lets agents trade detail for breadth.

## Iteration 3: Structural Index Upgrade

Status: implemented

5. `ast_outline`
   - Use `ast-grep-core` or parser data to return functions/classes/calls/imports by file.

6. `pattern_pack`
   - Run multiple `grep_ast` patterns and return a merged context bundle.

## Iteration 4: Change-Aware Context

Status: implemented

7. `merkle_compare`
   - Compare two Merkle roots or snapshots and name changed files.

8. `changed_symbols`
   - Map changed files/ranges to impacted symbols and dependents.

## Iteration 5: Multi-Repo Intelligence

Status: implemented

9. `workspace_map`
   - Summarize all registered repositories, languages, roles, freshness, and dependency hints.

10. `cross_repo_context`
   - Expand context across workspace dependencies, generated clients, schemas, and tests.

## Iteration 6: Retrieval Quality Scoring

Status: implemented

11. `result_explain`
   - Explain why each retrieved item was selected: lexical match, symbol match, graph edge, role, freshness, or AST pattern.

12. `miss_report`
   - Report likely missing context and ready next calls.

## Iteration 7: Summary And Cache Layer

Status: implemented

13. File summaries keyed by Merkle file hash.

14. Directory summaries keyed by Merkle subtree root.

## Iteration 8: Local Model Assist

Status: implemented

15. Gemma Coder local summary generation for files and directories.

16. Local reranker for BM25 + symbol + graph + AST candidates.

## Iteration 9: Editor/Agent Convenience

Status: implemented

17. MCP profile export for Claude Code, Codex, Cursor, VS Code, and JetBrains.

18. Editor plugin protocol: status, context preview, stale warnings, and one-click reindex.

## Iteration 10: Turbopuffer-Class Hybrid Search Option

Status: implemented

19. Vector provider abstraction: local Qdrant first, Turbopuffer-compatible provider later.
   - `vector_status` checks local Qdrant reachability.
   - `qdrant_collection_plan` names expected collections and payload indexes.
   - `qdrant_ensure_collections` and `qdrant_ensure_payload_indexes` prepare the local vector store.

20. Hybrid query planner: BM25 + vector + symbol + graph + AST with token-budget-aware packing.
   - `hybrid_search_plan` now includes live Qdrant status before vector execution is used.

11. Retrieval hardening for Claude/Codex validation
   - `hybrid_search` returns scoring breakdowns, intent, adaptive vector limit, chunk-vector hits, and graph rerank signals.
   - `vector_probe` explains whether a target file is present in vector top-K.
   - `context_budget_optimize` plans source retrieval before spending tokens.
   - `index_delta_plan` names changed files for incremental SQLite/Qdrant refresh.
   - `index_delta_apply` applies file-level SQLite refresh and Qdrant cleanup/refresh for changed source paths.
   - `retrieval_benchmark` runs a repeatable validation suite before comparing against direct file access.

## Reference Comparison: ContextSlice

ContextSlice is useful as a focused reference for two product ideas:

- AST-shaped chunking: function, method, and class chunks should become the default retrieval unit where language support exists.
- Per-file incremental refresh: changed file hashes should drive precise SQLite and vector updates instead of full-index rebuilds.

repo-context differs by keeping a wider local-agent surface: MCP-native graph tools, budget-aware source packs, Merkle identity, snapshots, multi-repo context, validation reports, and Qdrant hybrid search. The right direction is to absorb ContextSlice's sharper chunking/index-refresh mechanics without shrinking the agent workflow surface.

Absorbed now:

- Parsed symbol ranges are used as chunk boundaries before falling back to file or line-window chunks.
- Oversized symbols are split into stable symbol windows.
- Delta indexing checks the existing SQLite content hash and skips unchanged files before delete/reinsert.

## Validation Loop

After each iteration:

- Run `cargo fmt --check`
- Run `cargo test`
- Run `cargo build`
- Smoke tools through MCP against `example-ts-js-repo`
- Ask Claude to compare accuracy, latency, and token use against local file browsing
