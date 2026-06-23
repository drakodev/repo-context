# Release Install Checklist

Purpose: the shortest reliable path from a fresh binary to a trusted MCP connection in Claude Code, Codex, or an IDE.

## Build

```bash
cargo build
```

Expected:

```text
Finished `dev` profile
```

## Help

```bash
/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context --help
```

Expected:

- help lists `setup`
- help lists `install`
- help lists `doctor`
- help lists `index`
- help lists `vector-index`
- help lists `verify`
- help lists `validate`
- help lists `repo add`
- help lists `repo init-gitignore`
- help lists `repo list`
- help lists `search`
- help lists `serve stdio`
- help lists `snapshot init`
- help lists `bundle beta`
- help lists `bundle verify`
- help lists `bundle self-test`
- help lists `version`

Treat `--help` as the current manual. If this checklist documents a command that help does not list, update the CLI help or the checklist before release.

Optional beta handoff bundle:

```bash
/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context --home /Users/abhay/Projects/abhay/RepoContexts bundle beta /tmp/repo-context-beta
/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context bundle verify /tmp/repo-context-beta
/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context --home /Users/abhay/Projects/abhay/RepoContexts bundle self-test /tmp/repo-context-beta
/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context --home /Users/abhay/Projects/abhay/RepoContexts bundle self-test /tmp/repo-context-beta --strict
```

The bundle contains the current binary, root README, license, contributing/security guides, beta docs, generated `BASELINES.md`, generated `VALIDATION.md`, generated `FEEDBACK.md`, generated `LANGUAGE-SMOKE.md`, generated `LIMITATIONS.md`, generated `MCP-PROMPTS.md`, `README-beta.md`, and `BUNDLE-MANIFEST.txt` with SHA-256 checksums.

`README-beta.md` should be portable for beta testers: use `<your-context-home>` in target-machine commands, not the bundle builder's absolute context home. `VALIDATION.md` may include source-machine paths because it is a snapshot generated at bundle time.

Before sharing a bundle, run the beta validator:

```bash
/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context version
/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context --home /Users/abhay/Projects/abhay/RepoContexts validate beta --markdown
/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context --home /Users/abhay/Projects/abhay/RepoContexts validate beta --markdown --strict
```

Expected:

- root docs are present: README, license, contributing guide, security guide, beta prompts, checklist, runbook, release notes, and handoff
- release report includes binary version metadata
- release-critical MCP tools are present
- each registered TS/JS repo reports TS/JS graph and AST smoke guidance
- each registered Go repo reports Go AST fallback and Go wiring guidance
- `Next Commands` names copy-pasteable language-specific smoke commands with the actual binary/home and paired MCP workflows for TS/JS and Go repos
- security warnings name sample env/risky paths or missing ignore patterns, not only counts
- `usable_for_beta` is `true` unless a `FAIL` check appears
- strict mode fails on high-risk indexed security findings, missing release docs, unreachable Qdrant, missing MCP critical tools, or missing/incomplete primary TS/JS or Go baselines
- strict security failures include copy-paste remediation commands for `repo init-gitignore`, `git rm --cached`, `index`, `vector-index`, and strict revalidation

Single-repo verify should include `readiness`, required `next_action`, and lower-priority `optional_next_action` refresh lines:

```bash
/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context --home /Users/abhay/Projects/abhay/RepoContexts verify <repo-id-or-path>
```

## Guided Beta Setup

For beta testers, prefer the guided setup flow:

```bash
/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context setup
```

It asks for:

- context home: where repo-context stores config, registry, SQLite indexes, caches, snapshots, and vector/model metadata
- repo path(s) or repo parent folder: one repo, comma-separated repos, or a directory containing Git repos
- language mode: `auto` by default, or a comma list such as `typescript,javascript,python,go,rust,c,cpp,java`

Setup registers discovered repos, auto-detects languages, indexes source files, runs validation, and prints Claude/Codex MCP snippets.

## Install Local Home

Use the manual flow below when you want exact control over each setup step.

```bash
/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context --home /Users/abhay/Projects/abhay/RepoContexts install
```

Expected:

```text
repo-context installed at /Users/abhay/Projects/abhay/RepoContexts
config: created or already exists
registry: created or already exists
snapshot store: created or already exists
```

## Doctor

```bash
/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context --home /Users/abhay/Projects/abhay/RepoContexts doctor
```

Expected:

- `home`, `config`, `registry`, and `git` are ok.
- `qdrant` is ok when Qdrant is running at `http://127.0.0.1:6333`.
- `embedding provider` explicitly says whether deterministic hashing or a real provider is active.
- `coder layer` explicitly says enabled or disabled.

## Register Repositories

```bash
/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context --home /Users/abhay/Projects/abhay/RepoContexts repo add /Users/abhay/Projects/abhay/medbil-v2
/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context --home /Users/abhay/Projects/abhay/RepoContexts repo add /Users/abhay/Projects/abhay/CodexProjects
```

## Gitignore Preflight

Run this before `git add -N .` on fresh repositories:

```bash
/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context repo init-gitignore /path/to/repo
```

Generated/heavy paths such as `target/`, `node_modules/`, `dist/`, `build/`, `.qdrant/`, and local context stores should not be exposed to the indexer unless intentionally testing generated artifacts.

`git add -N .` is useful when a new repository has no commits yet: it makes source files visible to `git ls-files` without staging file contents. Run `repo init-gitignore` first so generated folders are not made visible to the indexer.

## Index

```bash
/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context --home /Users/abhay/Projects/abhay/RepoContexts index medbil-v2-50c5021ef1aae1ee
/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context --home /Users/abhay/Projects/abhay/RepoContexts index CodexProjects-773771db791d8147
```

Expected:

- files indexed > 0
- chunks indexed > 0
- symbols indexed > 0

Edges may be 0 for language surfaces where import/reference extraction is still limited.

## Vector Index

```bash
/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context --home /Users/abhay/Projects/abhay/RepoContexts vector-index medbil-v2-50c5021ef1aae1ee --limit 5000
/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context --home /Users/abhay/Projects/abhay/RepoContexts vector-index CodexProjects-773771db791d8147 --limit 5000
```

Expected:

- Qdrant reachable
- summaries, symbols, and chunks report points
- chunk coverage is measured against indexable chunks; low-value internal chunks may be skipped by design
- coverage warnings explain any incomplete indexable coverage or limit-related omissions

## Verify

Use `verify` when you want terse machine-checkable facts for one repository. Use `validate` when you want the fuller readiness report.

```bash
/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context --home /Users/abhay/Projects/abhay/RepoContexts verify medbil-v2-50c5021ef1aae1ee
```

Expected:

- index present
- files/chunks/symbols/edges counts
- stale and dirty status
- Merkle root
- Qdrant reachability

## Validate

Single repo:

```bash
/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context --home /Users/abhay/Projects/abhay/RepoContexts validate medbil-v2-50c5021ef1aae1ee --query "invoice architecture"
```

All repos:

```bash
/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context --home /Users/abhay/Projects/abhay/RepoContexts validate all
/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context --home /Users/abhay/Projects/abhay/RepoContexts validate beta --markdown
```

Expected:

- `index` PASS
- `freshness` PASS, or WARN when Git HEAD is unavailable and freshness tracking is skipped
- `languages` PASS
- `search smoke` PASS
- `embedding` may WARN when deterministic hashing is active
- `coder layer` may WARN when local model is disabled

WARN means usable with caveats. FAIL means fix before trusting agent context.

## Claude MCP

```bash
claude mcp add --transport stdio repo-context -- <your-repo-context-binary> --home <your-repo-context-home> serve stdio
```

Then run `/mcp` inside Claude Code and confirm repo-context tools are listed.

Local example:

```bash
claude mcp add --transport stdio repo-context -- /Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context --home /Users/abhay/Projects/abhay/RepoContexts serve stdio
```

## Codex MCP Snippet

```toml
[mcp_servers.repo_context]
command = "<your-repo-context-binary>"
args = ["--home", "<your-repo-context-home>", "serve", "stdio"]
```

Local example:

```toml
[mcp_servers.repo_context]
command = "/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context"
args = ["--home", "/Users/abhay/Projects/abhay/RepoContexts", "serve", "stdio"]
```

## Golden Validation

After attaching MCP, use:

- `07-claude-validation-prompts.md` for Claude validation.
- `/Users/abhay/Projects/abhay/CodexProjects/target/debug/repo-context --home /Users/abhay/Projects/abhay/RepoContexts validate all` for CLI validation.

The release is not ready if Claude finds critical misses, ambiguous follow-ups, or silent vector coverage gaps.
