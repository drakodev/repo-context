# repo-context Evaluation Script Suite

This suite is intentionally outside the `repo-context` CLI. It is for our own release validation loop: index repos, run MCP benchmark tools, generate prompts, optionally call Claude, and save every artifact for comparison.

## Quick Start

Generate a local config from registered repos:

```bash
cargo run -p xtask -- eval-config \
  --binary target/release/repo-context \
  --home /Users/abhay/Projects/abhay/RepoContexts \
  --output scripts/repo_eval_config.local.json
```

The generator lists existing registered repos, lets you include some or all of them, optionally registers new repo paths, infers benchmark suites from language coverage, and prints security/gitignore/env-file flags surfaced by `security_report`.

Run the generated config:

```bash
cargo run -p xtask -- eval \
  --config scripts/repo_eval_config.local.json \
  --binary target/release/repo-context \
  --home /Users/abhay/Projects/abhay/RepoContexts
```

Outputs go to `benchmark-runs/<timestamp>/` and are gitignored by default.

## Optional Claude Run

Calling Claude sends repo-derived benchmark output to an external service. Use it only when the repo owner is comfortable with that.

```bash
cargo run -p xtask -- eval \
  --config scripts/repo_eval_config.local.json \
  --binary target/release/repo-context \
  --home /Users/abhay/Projects/abhay/RepoContexts \
  --claude
```

The script writes:

- local MCP tool JSON for each repo
- a Claude prompt per repo
- Claude response per repo, when enabled
- a run summary markdown
- a run manifest JSON

## What It Runs

For each repo:

1. `repo-context index <repo_id>`
2. `repo-context vector-index <repo_id>`
3. MCP `repo_health_report`
4. MCP `language_coverage`
5. MCP `benchmark_suites`
6. MCP `retrieval_benchmark`
7. MCP `hybrid_context_pack`
8. MCP `validation_report`

The generated Claude prompt asks for release-blocking ambiguity, retrieval misses, token waste, speed concerns, and whether the result beats direct local-file browsing for the selected task.
