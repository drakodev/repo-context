# Security Policy

`repo-context` is a local-first tool that indexes developer repositories and exposes source-backed context to coding agents through MCP. Security reports are taken seriously because the tool operates near source code, local indexes, `.env` files, vector stores, and agent workflows.

## Supported Versions

| Version | Status |
| --- | --- |
| v0.1 beta | Supported for security reports |

## What To Report

Please report security-sensitive issues such as:

- secrets, `.env` contents, private keys, tokens, or credentials exposed in CLI/MCP output
- unsafe default indexing of generated, dependency, cache, or secret-bearing paths
- MCP tools returning more source than requested
- index or bundle output leaking sensitive absolute paths beyond what commands already disclose
- bundle verification accepting corrupted or unexpected files
- Qdrant/vector payloads exposing data that should have been filtered
- misleading `PASS` output for a high-risk security condition

## What Not To Paste Publicly

Do not paste:

- real `.env` contents
- private keys
- access tokens
- customer data
- proprietary source snippets
- private repository URLs if they are sensitive

Redact values and keep enough structure to reproduce the issue.

## Reporting

For now, use the bug report template and clearly mark the title with `[security]`.

Include:

- OS and shell
- repo-context version or binary path
- command run
- whether the issue was CLI, MCP, indexing, vector indexing, bundle, or docs
- redacted output
- what you expected to be hidden or warned about
- whether the repo was public or private

If public reporting would expose sensitive data, share only the smallest redacted reproduction and state that private follow-up is needed.

## Local Safety Checklist

Before sharing beta logs:

```bash
repo-context bundle verify <bundle-dir>
repo-context --home <home> doctor
repo-context --home <home> validate release --markdown
```

Review output for:

- `.env` paths
- secret-like filenames
- private repository paths
- generated/heavy folders unexpectedly indexed
- source snippets that should not be public

## Project Security Posture

- Git remains the source of truth.
- SQLite indexes are local and rebuildable.
- Qdrant is expected to run locally for v0.1 beta.
- MCP tools are read-oriented by default.
- Security warnings should be explicit and actionable.
- `WARN` can be beta-usable, but security warnings should be reviewed before sharing output.
