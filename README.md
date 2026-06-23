# repo-context

Local repository context for coding agents.

`repo-context` indexes local Git repositories into a local SQLite context store, optionally mirrors retrieval data into Qdrant, and exposes MCP tools for Claude Code, Codex, IDE agents, and other coding models. The goal is to give agents precise, source-backed context without forcing them to repeatedly browse entire worktrees.

## Why

Coding agents are only as good as the context they receive. Direct file browsing can be slow, noisy, token-heavy, and easy to repeat across sessions.

`repo-context` gives agents a local context layer with:

- multi-repository registry
- SQLite full-text search
- AST and symbol-aware chunks
- import/export/reference graph signals
- Merkle identity for index freshness and cache safety
- Qdrant vector indexing for summaries, symbols, and chunks
- Git-aware dirty/stale checks
- MCP stdio tools for Claude Code, Codex, and IDE clients
- beta validation and bundle commands for repeatable feedback

## Current Status

v0.1 is a beta-quality local binary.

Strongest current surfaces:

- TypeScript / JavaScript: symbols, imports, exports, reference graph, hybrid context packs
- Go: symbols, package-aware imports, same-file references, inferred receiver-method edges, AST fallback, lexical fallback, `wiring_search`
- Rust/Python/C/C++/Java: early chunk/symbol/AST-grep support
- Qdrant: local vector store integration
- Embedding layer: deterministic fallback plus OpenAI-compatible provider wiring
- Coder layer: optional/local-model path planned; disabled is acceptable for v0.1

Known Go caveat: package-aware imports and common receiver-method wiring are indexed, but full Go type-checker resolution is not enabled yet. Use `wiring_search`, `grep_ast`, and `search_code` for unresolved Go wiring questions.

## Build

```bash
cargo build
```

The local development binary is:

```bash
target/debug/repo-context
```

## Quick Start

Guided beta setup:

```bash
target/debug/repo-context setup
```

Manual flow:

```bash
target/debug/repo-context --home ~/.repo-context install
target/debug/repo-context --home ~/.repo-context doctor
target/debug/repo-context --home ~/.repo-context repo add /path/to/repo
target/debug/repo-context --home ~/.repo-context index <repo-id-or-path>
target/debug/repo-context --home ~/.repo-context vector-index <repo-id-or-path> --limit 5000
target/debug/repo-context --home ~/.repo-context validate beta --markdown
```

If indexing a fresh repo, initialize ignore rules before exposing generated files:

```bash
target/debug/repo-context repo init-gitignore /path/to/repo
```

## Qdrant

Qdrant is optional but recommended for vector retrieval.

Expected local endpoint:

```text
http://127.0.0.1:6333
```

Smoke check:

```bash
curl http://127.0.0.1:6333/collections
```

If Qdrant is unavailable, SQLite search and source spans still work; vector quality will be limited.

## MCP

Claude Code:

```bash
claude mcp add --transport stdio repo-context -- /path/to/repo-context --home /path/to/repo-context-home serve stdio
```

Codex:

```toml
[mcp_servers.repo_context]
command = "/path/to/repo-context"
args = ["--home", "/path/to/repo-context-home", "serve", "stdio"]
```

## Validation

Release readiness:

```bash
target/debug/repo-context version
target/debug/repo-context --home ~/.repo-context validate beta --markdown
target/debug/repo-context --home ~/.repo-context validate beta --markdown --strict
```

TypeScript / JavaScript smoke:

```bash
target/debug/repo-context --home ~/.repo-context validate tsjs <repo-id-or-path> --symbol <symbol> --markdown
```

Go smoke:

```bash
target/debug/repo-context --home ~/.repo-context validate go <repo-id-or-path> --symbol <symbol> --markdown
target/debug/repo-context --home ~/.repo-context go-analyze <repo-id-or-path> --symbol <symbol> --limit 20
target/debug/repo-context --home ~/.repo-context go-analyze <repo-id-or-path> --symbol RateLimiter.Limit --limit 30
```

`go-analyze` accepts exact method queries such as `Type.Method` and uses typed facts plus package-aware AST recovery to find common constructor-to-method wiring like `rl := oauth.NewRateLimiter(...)` followed by `rl.Limit(...)`.

Single-repo readiness:

```bash
target/debug/repo-context --home ~/.repo-context verify <repo-id-or-path>
```

`verify` prints `readiness`, required `next_action` lines, and lower-priority `optional_next_action` refresh hints.

`WARN` can be beta-usable when the warning is explicit and expected. `FAIL` should block trusted handoff.
Use `--strict` before sharing with external beta developers; it turns release-blocking caveats such as high-risk indexed security findings or missing primary language baselines into failing gates. Strict security failures include remediation commands to add ignores, untrack sensitive files, reindex, vector-index, and rerun strict validation.

## Beta Bundle

Create a shareable folder with the binary, docs, generated beta README, and checksums:

```bash
target/debug/repo-context --home ~/.repo-context bundle beta /tmp/repo-context-beta
target/debug/repo-context bundle verify /tmp/repo-context-beta
target/debug/repo-context --home ~/.repo-context bundle self-test /tmp/repo-context-beta
target/debug/repo-context --home ~/.repo-context bundle self-test /tmp/repo-context-beta --strict
```

The generated `README-beta.md` tells beta developers exactly what to run and paste back. The bundle also includes generated `BASELINES.md`, `VALIDATION.md`, `FEEDBACK.md`, `LANGUAGE-SMOKE.md`, `LIMITATIONS.md`, and `MCP-PROMPTS.md` artifacts from the source machine.

## Important Docs

- [01-purpose-goal-application-example.md](01-purpose-goal-application-example.md)
- [02-techstack.md](02-techstack.md)
- [03-available-data-structures.md](03-available-data-structures.md)
- [07-claude-validation-prompts.md](07-claude-validation-prompts.md)
- [08-release-install-checklist.md](08-release-install-checklist.md)
- [09-v0.1-release-runbook.md](09-v0.1-release-runbook.md)
- [10-v0.1-release-notes.md](10-v0.1-release-notes.md)
- [11-beta-handoff.md](11-beta-handoff.md)
- [CONTRIBUTING.md](CONTRIBUTING.md)
- [SECURITY.md](SECURITY.md)

## Development Checks

```bash
cargo fmt --check
cargo test
cargo build
```

## Feedback

Use the issue templates for beta reports and bugs:

- [.github/ISSUE_TEMPLATE/beta-feedback.md](.github/ISSUE_TEMPLATE/beta-feedback.md)
- [.github/ISSUE_TEMPLATE/bug-report.md](.github/ISSUE_TEMPLATE/bug-report.md)

For sensitive reports, read [SECURITY.md](SECURITY.md) first and avoid posting secrets or private source publicly.

## License

[MIT](LICENSE).
