# Contributing to repo-context

Thanks for helping make local repository context better for coding agents.

This project is early, but the quality bar is serious: changes should make agent context more accurate, faster, smaller, easier to verify, or easier to trust.

## Development Setup

```bash
cargo build
cargo test
cargo fmt --check
```

Useful local smoke commands:

```bash
target/debug/repo-context --help
target/debug/repo-context --home ~/.repo-context doctor
target/debug/repo-context --home ~/.repo-context validate release --markdown
```

## Before Sending A Change

Run:

```bash
cargo fmt --check
cargo test
cargo build
```

If your change touches release or beta handoff behavior, also run:

```bash
target/debug/repo-context --home ~/.repo-context bundle beta /tmp/repo-context-beta
target/debug/repo-context bundle verify /tmp/repo-context-beta
```

If your change touches language support, run the relevant smoke:

```bash
target/debug/repo-context --home ~/.repo-context validate tsjs <repo-id-or-path> --symbol <symbol> --markdown
target/debug/repo-context --home ~/.repo-context validate go <repo-id-or-path> --symbol <symbol> --markdown
```

Use only the language smoke that applies.

## What Good Contributions Look Like

Good changes usually improve one of these:

- retrieval accuracy
- token efficiency
- latency
- source provenance
- index freshness
- dirty/security warnings
- AST/symbol/graph coverage
- Qdrant/vector quality
- MCP tool ergonomics
- beta setup and validation clarity

Prefer small, verifiable changes. Include command output or a short validation note when possible.

## Current Language Expectations

TypeScript/JavaScript:

- strong import/export/reference graph support
- useful architecture and debug context packs

Go:

- symbols, imports, same-file references, AST fallback, and lexical fallback are expected
- graph references are conservative; exact method analysis is available through `go_analyze`
- Go wiring tasks should route through `wiring_search`, `grep_ast`, and `search_code`

Other languages:

- support is earlier and should be described honestly

## Reporting Beta Feedback

Use the beta feedback issue template when filing public feedback:

- [.github/ISSUE_TEMPLATE/beta-feedback.md](.github/ISSUE_TEMPLATE/beta-feedback.md)

Please include:

- OS and shell
- repo language(s)
- repo size
- binary path
- context home path
- Qdrant status
- `doctor` output
- `validate release --markdown` output
- language smoke output if relevant
- the agent prompt used
- whether the agent still needed local file browsing
- critical files missed
- noisy files included
- confusing warnings or commands

## Security Notes

Do not paste secrets, real `.env` contents, private keys, access tokens, or proprietary source snippets into public issues.

`repo-context` intentionally warns about Git-visible `.env`, generated, and heavy paths. Treat those warnings as high-signal until reviewed.

For sensitive reports, see [SECURITY.md](SECURITY.md).

## Design Principles

- Local-first.
- Git is the source of truth.
- SQLite indexes are disposable and rebuildable.
- Vector search is useful, not sufficient by itself.
- Agents need precise spans, not giant context dumps.
- Warnings should be explicit and actionable.
- If a graph or language feature is partial, say so.
