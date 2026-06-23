# repo-context Beta Handoff

Purpose: give a beta developer one short path from a binary to useful Claude Code, Codex, or IDE context on TypeScript/JavaScript and Go repositories.

## What They Are Testing

`repo-context` is a local repository context server. It indexes source code into SQLite, optionally mirrors retrieval data into Qdrant, and exposes MCP tools that agents can use instead of repeatedly scanning local files.

The beta question is practical:

- Does setup feel clear?
- Does the agent get useful context faster than local file browsing?
- Are important files missing?
- Are noisy files included?
- Are warnings and limitations honest enough to trust?

## Current v0.1 Capability

| Area | Status | Notes |
| --- | --- | --- |
| TypeScript / JavaScript | Strong | Symbols, imports, exports, reference graph, route/schema/model oriented context packs. |
| Go | Good beta | Symbols, imports, same-file references, `dependency_map`, `wiring_search`, `grep_ast`, and lexical fallback. |
| Go cross-file method/type resolution | Partial | Not compiler-aware yet. Agents should use `wiring_search`, `grep_ast`, and `search_code` for wiring questions. |
| Python / Rust / C / C++ / Java | Early | File chunks, symbols where supported, AST-grep oriented search, and source spans. |
| Qdrant | Supported | Local vector store for summaries, symbols, and chunks. |
| Embeddings | Usable fallback | Deterministic hashing works for smoke tests but has limited semantic quality. Real embedding providers are the next quality jump. |
| Coder model layer | Optional | Disabled is acceptable for v0.1; Gemma/VibeThinker style summarization/reranking is later. |

## Binary

Local development binary:

```bash
/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context --help
```

For beta distribution, the developer only needs the compiled binary. They do not need the full source tree unless they want to contribute or debug internals.

Create a handoff folder with the binary, release docs, README, and checksums:

```bash
/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context --home /Users/abhay/Projects/abhay/RepoContexts bundle beta /tmp/repo-context-beta
/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context bundle verify /tmp/repo-context-beta
/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context --home /Users/abhay/Projects/abhay/RepoContexts bundle self-test /tmp/repo-context-beta
/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context --home /Users/abhay/Projects/abhay/RepoContexts bundle self-test /tmp/repo-context-beta --strict
/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context version
```

The generated `README-beta.md` includes the paste-back checklist: bundle verification, `doctor`, `validate beta --markdown`, language smoke output, benchmark baseline summary, bundle-time validation snapshot, feedback template, and an agent comparison prompt. The generated `BASELINES.md` summarizes saved baselines and gives MCP calls to compare against them. The generated `VALIDATION.md` captures the source-machine beta readiness report for comparison after setup on the target machine. The generated `FEEDBACK.md` gives testers a structured report format. The generated `LANGUAGE-SMOKE.md` gives the shortest TS/JS and Go validation path, including MCP calls, pass criteria, and the Go cross-file reference caveat. The generated `LIMITATIONS.md` explains expected beta caveats before agents interpret WARNs. The generated `MCP-PROMPTS.md` gives paste-ready validation prompts for Claude Code, Codex, Cursor, and IDE agents.

`README-beta.md` is portable: commands use `<your-context-home>` for the beta tester's local context home. `VALIDATION.md` intentionally keeps the source-machine paths because it is evidence from the bundle builder.

The `validate beta --markdown` report also includes `Next Commands` so a beta tester can immediately run the right language smoke and paired MCP workflow. CLI commands use the actual binary path and context home from the current run.

- Go: `validate go ... --symbol ...` plus `wiring_search`
- TS/JS: `validate tsjs ... --symbol ...` plus `hybrid_context_pack`
- Single repo: `verify <repo-id-or-path>` gives readiness, required next actions, and optional refresh hints.

Use `validate beta --markdown --strict` before an external handoff. Normal beta validation may remain usable with WARNs; strict mode is the release gate for high-risk security findings, missing primary retrieval baselines, missing docs, unreachable Qdrant, or missing critical MCP tools. When strict security fails, the report includes remediation commands to ignore, untrack, reindex, vector-index, and rerun strict validation.

## Context Home

The context home stores repo-context state:

- config
- registry of registered repositories
- SQLite indexes
- cache/model/vector metadata
- Git-backed SQLite snapshots

Example:

```bash
/Users/abhay/Projects/abhay/RepoContexts
```

## Fast Setup

Run guided setup:

```bash
/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context setup
```

Recommended answers for local validation:

```text
Context home: /Users/abhay/Projects/abhay/RepoContexts
Repo path(s) or repo parent folder: /path/to/repo-or-parent
Language mode: auto
```

For a focused Go beta:

```text
Language mode: go
```

For a focused TS/JS beta:

```text
Language mode: typescript,javascript
```

Setup should register repos, index files, run validation, and print Claude/Codex MCP snippets.

## Manual Setup

Use this when guided setup is not enough:

```bash
/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context --home /Users/abhay/Projects/abhay/RepoContexts install
/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context --home /Users/abhay/Projects/abhay/RepoContexts doctor
/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context --home /Users/abhay/Projects/abhay/RepoContexts repo add /path/to/repo
/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context --home /Users/abhay/Projects/abhay/RepoContexts index <repo-id-or-path>
/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context --home /Users/abhay/Projects/abhay/RepoContexts vector-index <repo-id-or-path> --limit 5000
/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context --home /Users/abhay/Projects/abhay/RepoContexts validate beta
/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context --home /Users/abhay/Projects/abhay/RepoContexts validate beta --markdown
```

If a repo exposes generated files, initialize ignore rules before indexing:

```bash
/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context repo init-gitignore /path/to/repo
```

## Qdrant

Qdrant should be running on:

```text
http://127.0.0.1:6333
```

Smoke check:

```bash
curl http://127.0.0.1:6333/collections
```

If Qdrant is unavailable, the CLI should warn clearly. SQLite search and source spans should still be useful; vector retrieval quality will be limited.

## Attach Claude Code

```bash
claude mcp add --transport stdio repo-context -- /Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context --home /Users/abhay/Projects/abhay/RepoContexts serve stdio
```

Then run `/mcp` inside Claude Code and confirm repo-context tools appear.

## Attach Codex

```toml
[mcp_servers.repo_context]
command = "/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context"
args = ["--home", "/Users/abhay/Projects/abhay/RepoContexts", "serve", "stdio"]
```

## First Agent Prompts

General health:

```text
Use repo-context MCP. List registered repositories, run repo_health_report for the target repo, and report whether the index is fresh, Qdrant is reachable, embeddings are production-quality or fallback, and any dirty/security warnings matter.
```

TS/JS architecture:

```text
Use repo-context MCP on the TypeScript/JavaScript repo. Evaluate the invoice or main domain architecture using repo_health_report, repo_map, hybrid_context_pack, dependency_map, and context_report. Report critical files, missing context, token budget status, and whether local file browsing would still be needed.
```

Before the agent pass, produce a local TS/JS smoke report:

```bash
/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context --home /Users/abhay/Projects/abhay/RepoContexts validate tsjs <ts-js-repo-id-or-path> --symbol <important-ts-js-symbol> --path <representative-ts-js-file> --markdown
```

Go wiring:

```text
Use repo-context MCP on the Go repo. Investigate how RateLimiter or another important symbol is wired. Run wiring_search first, then dependency_map, who_uses with default cross_file_only, who_uses with cross_file_only false, reference_context with cross_file_only false, and grep_ast/search_code fallbacks if cross-file references are not compiler-aware. Report the limitation honestly.
```

Before the agent pass, produce a local Go smoke report:

```bash
/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context --home /Users/abhay/Projects/abhay/RepoContexts validate go <go-repo-id-or-path> --symbol <important-go-symbol> --markdown
```

Then run the Go retrieval benchmark through MCP:

```text
Use repo-context MCP. Run benchmark_suites for the Go repo, then retrieval_benchmark with suite "go" and token_budget 8000. Confirm the suite is beta, rows include recommended_follow_up_tools, and Go wiring/debug rows explicitly warn that cross-file method/type resolution is not compiler-aware yet.
```

For regression tracking, save and compare a golden baseline:

```text
Use repo-context MCP. Run retrieval_baseline_save for the Go repo with suite "go", name "go-beta-golden", and token_budget 8000. Then run retrieval_baseline_list and retrieval_benchmark with baseline_name "go-beta-golden" and no explicit suite or token budget. Confirm the comparison uses the saved Go suite and saved token budget, then reports regressions, token deltas, and latency deltas.
```

Repo-context vs local files:

```text
Compare repo-context MCP against direct local-file browsing for the same task. Measure call count, elapsed time if available, approximate tokens, critical misses, noisy files, and whether warnings were actionable.
```

## What PASS Looks Like

`validate beta` can return `WARN` and still be beta-usable.

Use `validate beta --markdown` when sending a report back. It prints a paste-ready summary with release checks, repo checks, `usable_for_beta`, and reviewer notes.

Expected acceptable warnings:

- deterministic embedding provider, semantic quality limited
- coder layer disabled
- dirty worktree with named paths
- Go cross-file method/type resolution not compiler-aware
- security warnings with named sample env/risky paths or missing ignore patterns

Blocking failures:

- index missing or empty for a normal source repo
- Qdrant configured but unreachable without clear warning
- generated folders like `target/` or `node_modules/` being indexed
- tracked `.env` secrets without security warning
- MCP tools unavailable after attach
- silent empty graph results where a known limitation should be explained

## Feedback To Send Back

Ask beta developers to paste:

- OS and shell
- binary path used
- context home path
- repo language and approximate size
- `doctor` output
- `validate beta` output
- agent prompt used
- whether the agent needed local file browsing afterward
- critical files missed
- noisy files included
- confusing warning or command
- one thing that made the agent feel faster
- one thing that made the agent feel less trustworthy

## Known Caveats

- Go reference indexing is first-pass. Same-file references are visible, but cross-file method/type resolution is not compiler-aware yet.
- `wiring_search` is the recommended Go escape hatch because it combines definitions, graph results, same-file refs, structural search, lexical fallback, and limitations.
- Deterministic embeddings are a fallback, not a semantic-quality finish line.
- Repos should have `.gitignore` rules for generated and dependency folders before indexing.
- Security warnings about `.env` files should be treated seriously before sharing context with external tools.

## Related Docs

- [07-claude-validation-prompts.md](/Users/abhay/Projects/abhay/CodexProjects/07-claude-validation-prompts.md)
- [08-release-install-checklist.md](/Users/abhay/Projects/abhay/CodexProjects/08-release-install-checklist.md)
- [09-v0.1-release-runbook.md](/Users/abhay/Projects/abhay/CodexProjects/09-v0.1-release-runbook.md)
- [10-v0.1-release-notes.md](/Users/abhay/Projects/abhay/CodexProjects/10-v0.1-release-notes.md)
