# Deployment

## Deployment Goal

Ship the system as a single native binary that can install, initialize, run, and maintain the local repository context service.

The binary should provide:

- Local setup
- Dependency checks
- Optional dependency installation
- Repository registration
- Indexing
- MCP stdio serving
- Optional HTTP serving
- Snapshot creation and restore
- Health checks
- Upgrade and migration commands

Primary binary name:

```text
repo-context
```

## Distribution Model

The first production shape should be a single Rust binary per platform:

```text
repo-context-darwin-arm64
repo-context-darwin-x64
repo-context-linux-x64
repo-context-linux-arm64
repo-context-windows-x64.exe
```

The binary should not require users to clone the source repo or run a language-specific package manager.

Install examples:

```bash
repo-context install
repo-context doctor
repo-context serve stdio
```

Secondary distribution should provide thin editor/client plugins that install or configure the same binary:

```text
repo-context-vscode
repo-context-jetbrains
repo-context-neovim
repo-context-claude-code-helper
repo-context-codex-helper
```

Plugin responsibilities:

- Discover or install the `repo-context` binary.
- Configure MCP for the host editor or coding-model client.
- Show `index_status`, stale/dirty warnings, and repo registration state.
- Run `repo_map` and `context_report` from the editor UI.
- Provide copyable validation prompts for Claude Code, Codex, and generic MCP clients.

Plugins should be optional. The single binary remains the source of truth and must work without any editor integration.

## Local Directory Layout

Default home:

```text
~/.repo-context/
  config.toml
  registry.db
  live/
    repos/<repo_id>/index.db
  snapshots.git/
  logs/
  cache/
  qdrant/
  models/
```

The location should be configurable:

```bash
repo-context --home /custom/path doctor
```

Environment override:

```text
REPO_CONTEXT_HOME=/custom/path
```

## Dependency Strategy

The binary should manage required dependencies where practical.

### Built Into The Binary

These should be compiled into or directly handled by the Rust binary:

- MCP stdio server
- CLI
- SQLite access
- Tree-sitter parsers
- Git repository inspection
- File watching
- Snapshot orchestration
- Config loading
- Health checks

### Managed Local Services

Qdrant is the primary external runtime dependency.

The binary should support two modes:

```text
embedded-managed
  repo-context downloads/runs a local Qdrant binary or container

external
  repo-context connects to an already running Qdrant instance
```

Config:

```toml
[qdrant]
mode = "managed"
url = "http://127.0.0.1:6333"
data_dir = "~/.repo-context/qdrant"
```

For environments that do not allow service installation, the system should still run with semantic search disabled:

```toml
[features]
vector_search = false
```

## Install Command

`repo-context install` should:

1. Create `~/.repo-context/`.
2. Create default `config.toml`.
3. Initialize `registry.db`.
4. Initialize `snapshots.git`.
5. Check Git availability.
6. Check SQLite schema.
7. Install or connect to Qdrant.
8. Create Qdrant collections.
9. Register shell completions if requested.
10. Print MCP configuration snippets for Codex and Claude Code.

Example:

```bash
repo-context install --with-qdrant managed
```

Non-interactive:

```bash
repo-context install --yes --with-qdrant managed
```

## MCP Deployment

### Codex

Codex stdio config:

```toml
[mcp_servers.repo_context]
command = "/Users/me/bin/repo-context"
args = ["serve", "stdio"]
startup_timeout_sec = 20
tool_timeout_sec = 60
default_tools_approval_mode = "auto"
```

Current development config:

```toml
[mcp_servers.repo_context]
command = "/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context"
args = ["--home", "/Users/abhay/Projects/abhay/RepoContexts", "serve", "stdio"]
startup_timeout_sec = 20
tool_timeout_sec = 60
default_tools_approval_mode = "auto"
```

### Claude Code

Claude Code stdio config:

```bash
claude mcp add --transport stdio repo-context -- /Users/me/bin/repo-context serve stdio
```

Current development command:

```bash
claude mcp add --transport stdio repo-context -- /Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context --home /Users/abhay/Projects/abhay/RepoContexts serve stdio
```

### IDE Agents

Any IDE or coding agent that supports MCP stdio should start:

```bash
repo-context serve stdio
```

For HTTP-capable agents:

```bash
repo-context serve http --host 127.0.0.1 --port 4317
```

### Editor Plugin Roadmap

Editor integrations should be adapters over MCP and CLI commands, not separate context engines.

V1 plugin features:

- Configure MCP stdio command.
- Register the current workspace repository.
- Run `doctor`, `index_status`, `repo_map`, and `context_report`.
- Display token/performance metrics for context packs.
- Warn when the index is stale or the worktree is dirty.

V2 plugin features:

- Background indexing and file-watch notifications.
- Context-pack preview before sending to a model.
- Symbol graph browsing once Tree-sitter graph indexing lands.
- Team-shareable MCP profiles.

## Operational Commands

### Health Check

```bash
repo-context doctor
```

Checks:

- Config file exists
- Registry DB opens
- SQLite migrations are current
- Git is available
- Qdrant is reachable if vector search is enabled
- Qdrant collections exist
- Snapshot Git repo is valid
- Registered repos still exist
- Disk space is sufficient

### Register Repository

```bash
repo-context repo add /Users/me/code/billing-service
```

### Index Repository

```bash
repo-context index /Users/me/code/billing-service
```

### Index All Repositories

```bash
repo-context index --all
```

### Serve MCP

```bash
repo-context serve stdio
```

### Snapshot

```bash
repo-context snapshot create --repo billing-service --reason full_index_completed
```

### Restore

```bash
repo-context snapshot restore --repo billing-service --snapshot snap_2026_06_16_103000
```

## Upgrade Strategy

The binary should support safe upgrades:

```bash
repo-context upgrade
repo-context migrate
repo-context doctor
```

Upgrade flow:

1. Stop managed services.
2. Create emergency snapshot.
3. Run SQLite migrations.
4. Verify Qdrant collection schemas.
5. Reindex only if indexer version requires it.
6. Restart managed services.
7. Run health checks.

Indexes should be rebuildable from Git source state, so failed upgrades should be recoverable.

## Security Defaults

Default mode should be read-only.

The binary should:

- Require explicit repo registration.
- Respect `.gitignore`.
- Support `.contextignore`.
- Skip secrets and binary files by default.
- Avoid indexing `.env`, private keys, credentials, build outputs, and dependency folders.
- Bind HTTP mode to `127.0.0.1` by default.
- Require explicit config for remote HTTP access.
- Keep write-capable MCP tools disabled by default.

## Local Coder Model Layer

The local model layer is optional and sits above deterministic retrieval. Gemma Coder is the first practical target because it is directly useful for code summaries, rerank explanations, context compression, and debug labels. VibeThinker is a later second layer for deeper critique/planning after exact retrieval has already selected source context.

Purpose:

- Generate file and directory summaries locally.
- Improve context pack selection.
- Classify code areas.
- Extract higher-level architecture notes.
- Generate semantic labels for symbols and chunks.
- Reduce dependency on remote models for indexing-time enrichment.

This is model-provider pluggable, with Ollama/Gemma-family coder models as the first supported local path.

Config:

```toml
[local_model]
enabled = true
provider = "ollama"
url = "http://127.0.0.1:11434"
model = "gemma-coder"
usage = ["summaries", "context_rerank", "semantic_labels"]
max_tokens = 4096
timeout_ms = 30000
```

Provider options:

```text
ollama
llama.cpp
vllm
external_http
```

Important constraint:

The local coder model should not become the source of truth. It should enrich the index, while exact context still comes from Git, SQLite, Tree-sitter, and Qdrant provenance.

Current MCP surfaces:

- `local_model_status`
- `local_model_plan`
- `context_summary include_model=true`
- `rerank_context include_model=true`
- `context_pack include_model=true`
- `debug_trace_pack include_model=true`
- `local_model_cache_report`
- `local_model_cache_gc`
- `prompt_registry`

Data products:

```text
file_summary
directory_summary
symbol_label
context_pack_rationale
architecture_note
test_relevance_hint
```

All generated data should store:

- model name
- provider
- prompt version
- source commit SHA
- source content SHA
- created timestamp
- confidence score where applicable

## Deployment Summary

Deploy as a single Rust binary named `repo-context`. The binary installs and manages local configuration, SQLite schemas, Qdrant collections, repository registration, indexing, MCP serving, snapshots, restore, and health checks. Qdrant can be managed locally or connected externally. Version 2 adds optional Gemma-family coder model support for local summarization and context enrichment, while keeping Git and exact source provenance as the truth layer.
