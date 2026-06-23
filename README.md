# repo-context

Local, source-backed repository context for coding agents.

`repo-context` indexes local Git repositories into a SQLite context store, optionally mirrors retrieval data into Qdrant, and exposes MCP tools for Claude Code, Codex, Cursor, IDE agents, and other coding models.

It is built for one practical problem: agents waste time and tokens repeatedly rediscovering the same repo structure. `repo-context` gives them a local, inspectable context layer with search, source spans, symbols, graphs, freshness checks, and validation reports.

## Why It Exists

Coding agents are powerful, but direct file browsing is often:

- noisy across large monorepos
- expensive in tokens
- repetitive across sessions
- weak at explaining what context was omitted
- blind to stale indexes, dirty files, generated folders, and security risks

`repo-context` gives agents a tighter contract:

- search first
- fetch exact source spans
- prefer symbols, AST chunks, and graph edges over whole-file dumping
- report token estimates and omitted paths
- warn when context is stale, dirty, partial, or fallback-quality
- keep all repository data local by default

## What It Provides

- Multi-repository local registry
- SQLite full-text search
- AST and symbol-aware chunks
- Import/export/reference graph signals
- Go typed analyzer using `go list -deps -export`
- Merkle identity for freshness, cache safety, and rollback
- Git-aware dirty/stale checks
- Security checks for `.env`, secrets, generated folders, and heavy paths
- Qdrant vector indexing for summaries, symbols, and chunks
- Optional OpenAI-compatible or Ollama embedding provider configuration
- Optional local coder-model configuration
- MCP stdio server for agent clients
- Release/beta validation reports and feedback bundles

## Status

`v0.1` is beta-quality and ready for developer feedback.

Strongest surfaces:

| Area | Status | Notes |
| --- | --- | --- |
| TypeScript / JavaScript | Strong beta | Symbols, imports, exports, references, AST search, framework smoke for Hono/Express/Next/Nest-style surfaces. |
| Go | Strong beta | Symbols, imports, receiver methods, exact `Type.Method` analysis, package export data, route/framework smoke, AST fallback. |
| Rust | Early beta | Symbol/chunk indexing and AST search. |
| Python / C / C++ / Java | Experimental | File chunks, heuristic symbols, AST-grep search, and exact spans. |
| Qdrant | Supported | Local vector store for summaries, symbols, and chunks. |
| Embeddings | Configurable | Deterministic fallback by default; OpenAI-compatible and Ollama providers can be configured during setup. |
| Coder layer | Optional | Disabled by default; setup can configure local-model endpoints for summaries/reranking. |

Honest caveat: `repo-context` is not a replacement for a compiler, language server, or test suite. It is a context system for agents. It aims to make the agent’s first 5-10 context calls much better.

## Architecture

```text
Git repository/repositories
        |
        v
repo-context indexer
        |
        +-- SQLite
        |   +-- files
        |   +-- chunks
        |   +-- symbols
        |   +-- graph edges
        |   +-- Merkle identity
        |
        +-- Qdrant, optional
        |   +-- summaries
        |   +-- symbols
        |   +-- chunks
        |
        v
MCP stdio server
        |
        +-- Claude Code
        +-- Codex
        +-- Cursor / IDE agents
        +-- custom MCP clients
```

## Build

Requirements:

- Rust toolchain
- Git
- optional: Qdrant on `http://127.0.0.1:6333`
- optional for Go typed analysis: Go toolchain

Build the binary:

```bash
cargo build --release
```

The release binary is:

```bash
target/release/repo-context
```

Development binary:

```bash
target/debug/repo-context
```

## Quick Start

Guided setup:

```bash
target/release/repo-context setup
```

Setup asks for:

- context home
- repository path, comma-separated repositories, or a parent folder containing Git repos
- language mode, usually `auto`
- embedding provider, optional
- coder layer, optional

The selected context home is remembered in `~/.repo-context-home`, so future commands can omit `--home`.

Manual setup:

```bash
target/release/repo-context --home ~/.repo-context install
target/release/repo-context doctor
target/release/repo-context repo add /path/to/repo
target/release/repo-context index <repo-id-or-path>
target/release/repo-context vector-index <repo-id-or-path> --limit 5000
target/release/repo-context validate beta --markdown
```

Before indexing a fresh repository, add recommended ignore rules:

```bash
target/release/repo-context repo init-gitignore /path/to/repo
```

This helps avoid indexing `target/`, `node_modules/`, generated artifacts, `.env`, and other noisy or risky paths.

## Attach To Claude Code

```bash
claude mcp add --transport stdio repo-context -- /path/to/repo-context serve stdio
```

If you do not use the remembered home:

```bash
claude mcp add --transport stdio repo-context -- /path/to/repo-context --home /path/to/context-home serve stdio
```

Inside Claude Code, run:

```text
/mcp
```

Confirm `repo-context` tools are visible.

## Attach To Codex

```toml
[mcp_servers.repo_context]
command = "/path/to/repo-context"
args = ["serve", "stdio"]
```

Or with explicit home:

```toml
[mcp_servers.repo_context]
command = "/path/to/repo-context"
args = ["--home", "/path/to/context-home", "serve", "stdio"]
```

## Core CLI Commands

```bash
repo-context --help
repo-context version
repo-context setup
repo-context install
repo-context doctor
repo-context repo add /path/to/repo
repo-context repo list
repo-context index <repo-id-or-path>
repo-context vector-index <repo-id-or-path> --limit 5000
repo-context verify <repo-id-or-path>
repo-context validate beta --markdown
repo-context validate beta --markdown --strict
repo-context serve stdio
```

Language smoke tests:

```bash
repo-context validate tsjs <repo-id-or-path> --symbol <symbol> --markdown
repo-context validate go <repo-id-or-path> --symbol <symbol> --markdown
repo-context go-analyze <repo-id-or-path> --symbol Type.Method --limit 30
```

Example Go exact method analysis:

```bash
repo-context go-analyze <go-repo-id> --symbol RateLimiter.Limit --limit 30
```

`go-analyze` uses Go export data when available and can return typed definitions plus real method wiring references.

## MCP Tools

Common orientation:

- `list_repos`
- `repo_health_report`
- `validation_report`
- `language_coverage`
- `repo_map`
- `index_status`

Retrieval:

- `search_code`
- `get_span`
- `continue_span`
- `hybrid_search`
- `hybrid_context_pack`
- `context_report`
- `pack_decision_trace`

Graph and impact:

- `dependency_map`
- `who_uses`
- `reference_context`
- `impact_context`
- `task_context`
- `debug_trace_pack`
- `wiring_search`
- `go_analyze`

Vector and model layer:

- `vector_status`
- `vector_index`
- `vector_probe`
- `embedding_provider_status`
- `local_model_status`
- `context_summary`
- `rerank_context`

Tool authoring:

- `mcp_tool_scaffold`
- `mcp_tool_validate`
- `tool_usage_examples`

## Example Agent Prompts

Architecture review:

```text
Use repo-context MCP. List repositories, run repo_health_report for the target repo,
then use hybrid_context_pack for "evaluate the billing/invoice architecture".
Report critical files, missing context, token budget status, and whether local file
browsing is still needed.
```

Go wiring:

```text
Use repo-context MCP. Investigate how RateLimiter.Limit is wired.
Start with go_analyze for RateLimiter.Limit, then use wiring_search and
reference_context for source-backed spans. Report any remaining uncertainty.
```

Debug trace:

```text
Use repo-context MCP. Build a debug_trace_pack for this bug:
"invoice status changes in the UI do not persist after refresh".
Name likely source-of-truth files, mutation paths, truncated critical files,
and recommended follow-up calls.
```

## Qdrant

Qdrant is optional but recommended.

Expected local endpoint:

```text
http://127.0.0.1:6333
```

Smoke check:

```bash
curl http://127.0.0.1:6333/collections
```

If Qdrant is unavailable, SQLite search and source spans still work. Vector retrieval quality will be limited.

## Embeddings And Local Models

Default setup uses deterministic hashing so the system works offline. This is useful for infrastructure validation, but it is not high-quality semantic retrieval.

For better semantic search, configure an embedding provider during setup:

```text
Embedding provider: openai_compatible
Embedding URL: http://127.0.0.1:11434/v1
Embedding model: nomic-ai/CodeRankEmbed
```

or:

```text
Embedding provider: ollama
Embedding URL: http://127.0.0.1:11434
Embedding model: nomic-embed-text
```

The coder layer is optional. When enabled, it can support local summaries and reranking. Exact source, SQLite, Git metadata, and spans remain the source of truth.

## Validation

Run:

```bash
repo-context doctor
repo-context validate beta --markdown
repo-context validate beta --markdown --strict
```

Validation reports use:

- `PASS`: ready
- `WARN`: usable with caveats
- `FAIL`: fix before trusted handoff

Strict validation checks:

- docs present
- Qdrant reachable when vector validation is expected
- critical MCP tools available
- indexed security risk
- language baseline readiness
- repo freshness
- worktree dirtiness

## Beta Bundle

Create a shareable beta folder:

```bash
repo-context bundle beta /tmp/repo-context-beta
repo-context bundle verify /tmp/repo-context-beta
repo-context bundle self-test /tmp/repo-context-beta --strict
```

The bundle includes:

- binary
- checksums
- beta README
- validation snapshot
- baseline summary
- feedback template
- language smoke guide
- MCP prompt pack
- limitations

## Security Model

`repo-context` is local-first and indexes source code, so security hygiene matters.

Before sharing output:

- run `repo-context validate beta --markdown --strict`
- review `.env` and secret warnings
- avoid publishing private source snippets
- avoid indexing generated/heavy folders
- prefer `repo init-gitignore` before first index

Read [SECURITY.md](SECURITY.md) before reporting sensitive issues.

## Documentation

- [Purpose, Goal, Application Example](01-purpose-goal-application-example.md)
- [Tech Stack](02-techstack.md)
- [Available Data Structures](03-available-data-structures.md)
- [Deployment](04-deployment.md)
- [Claude Validation Prompts](07-claude-validation-prompts.md)
- [Release Install Checklist](08-release-install-checklist.md)
- [v0.1 Release Runbook](09-v0.1-release-runbook.md)
- [v0.1 Release Notes](10-v0.1-release-notes.md)
- [Beta Handoff](11-beta-handoff.md)
- [Contributing](CONTRIBUTING.md)
- [Security](SECURITY.md)

## Development

```bash
cargo fmt --check
cargo test
cargo build --release
```

Recommended release check:

```bash
repo-context validate beta --markdown --strict
repo-context bundle beta /tmp/repo-context-beta
repo-context bundle verify /tmp/repo-context-beta
repo-context bundle self-test /tmp/repo-context-beta --strict
```

## Contributing

Good contributions improve:

- retrieval accuracy
- token efficiency
- parser coverage
- graph quality
- language-specific validation
- security checks
- MCP ergonomics
- editor setup

Start with [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE)
