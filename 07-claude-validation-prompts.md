# Claude Validation Prompts

Purpose: repeatable external validation prompts for repo-context MCP. These are meant to be pasted into Claude Code after the MCP server is attached.

## Baseline Repos

- medbil-v2: `medbil-v2-50c5021ef1aae1ee`
- repo-context self repo: `CodexProjects-773771db791d8147`

## CLI Under Test

- Binary: `/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context`
- Home: `/Users/abhay/Projects/abhay/RepoContexts`
- Help command: `/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context --help`
- Home-scoped help command: `/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context --home /Users/abhay/Projects/abhay/RepoContexts --help`

Use `--help` as the manual for the current binary. If a documented command is missing from help, treat that as a release-blocking documentation or CLI-discovery issue.

## Release Hardening Pass

```text
Use repo-context MCP and also review the local CLI validation output.

CLI binary:
/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context

Repo-context home:
/Users/abhay/Projects/abhay/RepoContexts

First run:
/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context --help
/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context --home /Users/abhay/Projects/abhay/RepoContexts doctor
/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context --home /Users/abhay/Projects/abhay/RepoContexts validate all
/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context --home /Users/abhay/Projects/abhay/RepoContexts validate beta --markdown

Validate the release-hardening pass:
1. Confirm `repo-context validate all` gives clear PASS/WARN/FAIL checks for both medbil-v2 and CodexProjects.
2. Confirm `repo-context validate beta --markdown` produces a paste-ready beta report with `usable_for_beta`.
3. Confirm the beta report includes `Next Commands` with copy-pasteable language-specific CLI smoke commands using the actual binary/home, plus paired MCP workflows such as `wiring_search` for Go and `hybrid_context_pack` for TS/JS.
4. Confirm `repo-context --help` documents setup, install, doctor, index, vector-index, verify, validate, repo, search, serve, snapshot, and bundle.
5. Confirm doctor reports Qdrant, embedding provider quality, coder layer state, and cache paths.
6. Confirm security warnings name sample env/risky paths or missing ignore patterns, not only counts.
7. Review 07-claude-validation-prompts.md for whether the prompts are reusable and precise.
8. Review 08-release-install-checklist.md for whether a new user can install, get help, index, vector-index, validate, and attach MCP.
9. Report any release-blocking ambiguity, missing command, misleading warning, or mismatch between help text and docs.
```

## Quick Health Pass

```text
Use repo-context MCP.

1. Run repo_health_report for repo medbil-v2-50c5021ef1aae1ee.
2. Run repo_health_report for repo CodexProjects-773771db791d8147.
3. Report PASS/WARN/FAIL for index freshness, dirty state, language coverage, vector status, Qdrant reachability, and recommended next calls.
4. Identify any warnings that would make an agent hesitate before editing.
```

Expected signal:

- Both repos should have non-empty indexes.
- Dirty paths should be named, not count-only.
- Deterministic embeddings should be called out as limited semantic quality unless a real provider is configured.

## Retrieval Architecture Pass

```text
Use repo-context MCP on repo medbil-v2-50c5021ef1aae1ee.

First review this CLI smoke output if the user provides it:
/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context --home /Users/abhay/Projects/abhay/RepoContexts validate tsjs medbil-v2-50c5021ef1aae1ee --symbol Invoice --path apps/gateway/src/routes/invoice.routes.ts --markdown

Run hybrid_context_pack with:
- query: "evaluate invoice architecture"
- discovery_limit: 12
- limit: 8
- token_budget: 8000
- lines_per_result: 160

Evaluate whether the pack includes invoice route, invoice model, patient model, shared invoice schema, shared patient schema, and relevant hooks/pages only if useful. Report critical misses, noisy inclusions, token estimate, elapsed time, and follow-up calls.
```

Expected signal:

- The CLI TS/JS smoke report should be PASS or have only non-blocking WARN items.
- Critical backend model/schema/route files should appear before UI/supporting files.
- Truncated files should have explicit continue_span follow-ups.
- Warnings should explain dropped or truncated critical files.
- On the current medbil fixture, expect roughly 5k-8k estimated tokens and sub-second local elapsed time. Treat large token growth, multi-second latency, or new critical misses as regressions.

## Debug Trace Pass

```text
Use repo-context MCP on repo medbil-v2-50c5021ef1aae1ee.

Run debug_trace_pack with:
- query: "appointment invoice link bug"
- token_budget: 3000
- lines_per_result: 80
- max_follow_ups: 3

Verify debug_readiness has critical_continue_follow_ups and optional_setter_follow_ups as separate fields. If critical_continue_follow_ups > 0, say those must be fetched first. Confirm no unrelated route like doctor.routes.ts is recommended before critical continues.
```

Expected signal:

- `critical_continue_follow_ups` should be greater than 0 with tight budgets.
- `optional_setter_follow_ups` should be 0 unless non-packed setter candidates are actually recommended.
- The older ambiguous `optional_mutation_follow_ups` field should not appear in `debug_readiness`.
- `over_budget` can be expected with tight debug budgets; do not treat it as a hard failure when `debug_readiness` explains the pack is usable and gives critical continue follow-ups.

## Self-Repo Tool Authoring Pass

```text
Use repo-context MCP on repo CodexProjects-773771db791d8147.

Run mcp_tool_scaffold for a hypothetical tool named "repo_release_report" with needs_core=false and needs_cli=true.
Then run minimal_edit_context or task_context for "add a new MCP tool".

Report the smallest file set needed, whether the scaffold agrees with retrieved code, and any missing tests or CLI wiring.
```

Expected signal:

- The answer should identify the MCP schema, dispatch, and implementation surface by role, then name the current file path it found.
- It should identify CLI wiring by role and path only if CLI exposure is requested.
- It should name tests in the MCP module.

## Vector Layer Pass

```text
Use repo-context MCP on repo medbil-v2-50c5021ef1aae1ee.

Run vector_status, embedding_provider_status, and vector_index with limit: 1 and clean_first: false.
Report whether vector_index emits coverage_warnings for summaries, symbols, and chunks. Explain whether deterministic embeddings are acceptable for lexical-ish smoke tests but not enough for semantic retrieval claims.
```

Expected signal:

- `coverage_warnings` should name each incomplete kind and a corrective no-limit or larger-limit action.
- `embedding_quality.semantic_similarity` should be limited when provider is deterministic.

## Go Reference Fallback Pass

```text
Use repo-context MCP on repo ai-sdr-go-e1a71554d8240d1c.

First review this CLI smoke output if the user provides it:
/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context --home /Users/abhay/Projects/abhay/RepoContexts validate go ai-sdr-go-e1a71554d8240d1c --symbol RateLimiter --markdown

Run:
1. dependency_map for internal/mcpserver/oauth/ratelimit.go.
2. tool_usage_examples for grep_ast.
3. tool_usage_examples for pattern_pack.
4. tool_usage_examples for who_uses.
5. repo_health_report.
6. wiring_search with query "RateLimiter" and language "go".
7. who_uses with query "RateLimiter", edge_kinds ["reference"], and default cross_file_only.
8. who_uses with query "RateLimiter", edge_kinds ["reference"], and cross_file_only false.
9. reference_context with query "RateLimiter", edge_kinds ["reference"], and cross_file_only false.

Report whether:
- the CLI Go smoke report is PASS or WARN and whether any warning is release-blocking
- Go import edges are visible in dependency_map
- Go structural search examples are discoverable
- wiring_search summarizes definitions, graph refs, same-file refs, structural fallback, lexical fallback, and limitations
- the health report clearly states Go graph/reference capability limits
- the default who_uses call avoids a silent empty result by warning that same-file Go references were filtered out
- recommended_next_calls includes a Go structural grep_ast fallback and a search_code fallback
- cross_file_only:false surfaces same-file Go references in ratelimit.go
- reference_context returns source spans for those same-file references
- the limitation remains explicit: Go cross-file method/type resolution is not yet compiler-aware
```

Expected signal:

- `dependency_map` on `ratelimit.go` should show Go imports such as `fmt`, `net/http`, Redis, and zap.
- Default `who_uses` may have `match_count: 0`, but it must include warnings and recommended next calls.
- `cross_file_only:false` should surface same-file references.
- `reference_context` should include source spans.
- Do not report this as full Go call graph support; cross-file wiring still requires `grep_ast` or `search_code`.

## Go Reference Minimal Pass

```text
Use repo-context MCP on repo ai-sdr-go-e1a71554d8240d1c.

Run:
1. who_uses with query "RateLimiter", edge_kinds ["reference"], and default cross_file_only.
2. who_uses with query "RateLimiter", edge_kinds ["reference"], and cross_file_only false.
3. reference_context with query "RateLimiter", edge_kinds ["reference"], and cross_file_only false.

Report whether:
- the default who_uses call avoids a silent empty result by warning that same-file Go references were filtered out
- recommended_next_calls includes a Go structural grep_ast fallback and a search_code fallback
- cross_file_only:false surfaces same-file Go references in ratelimit.go
- reference_context returns source spans for those same-file references
- the limitation remains explicit: Go cross-file method/type resolution is not yet compiler-aware
```

Expected signal:

- Default `who_uses` may have `match_count: 0`, but it must include warnings and recommended next calls.
- `cross_file_only:false` should surface same-file references.
- `reference_context` should include source spans.
- Do not report this as full Go call graph support; cross-file wiring still requires `grep_ast` or `search_code`.
