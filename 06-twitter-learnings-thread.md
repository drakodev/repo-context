# Repo Context MCP: Learnings Thread

Draft Twitter/X thread for promoting the project through build learnings.

## Thread

1/ I have been building a local `repo-context` MCP server for coding agents.

The goal is simple: give Claude Code, Codex, and IDE agents better repo context with fewer calls, fewer tokens, and more exact source references.

2/ The first lesson: plain file access is not enough.

An agent can read files, but it still has to discover which files matter. That discovery step burns time, tokens, and attention.

So the tool needs to answer: "what should the agent read first?"

3/ We started with:

- Rust single binary
- SQLite for local structured index
- SQLite FTS for search
- MCP stdio for Claude/Codex integration
- Git as provenance and rollback anchor

Simple, local, fast.

4/ Search was useful, but not sufficient.

`search_code("invoice")` finds files.

But architecture questions need relationships:

- what does this file import?
- who imports this file?
- where is this schema consumed?
- what changes if this symbol changes?

5/ So we added Tree-sitter for TS/JS parsing.

This gave us indexed symbols with real source ranges:

- functions
- classes
- interfaces
- types
- constants
- routes
- exports

Symbol count in the test repo jumped from 967 to 1161.

6/ Then we added graph edges.

Every import/export became a local graph edge:

```text
source file -> imported symbol/module -> resolved target path
```

That unlocked `dependency_map` and `who_uses`.

7/ The interesting bug: workspace packages.

`@medbil/shared` initially resolved to `null`.

But the imported symbol `createInvoiceSchema` existed in the index.

So we backfilled package imports by matching named imports to indexed package symbols.

8/ Result:

`createInvoiceSchema` now resolves from:

```text
apps/gateway/src/routes/invoice.routes.ts
```

to:

```text
packages/shared/src/schemas/invoice.ts
```

No FTS guessing needed.

9/ Another lesson: raw graph edges are not always model-friendly.

`export default invoices` is technically a self-edge.

Useful in `exports`.

Confusing in `dependents`.

So we hide self-export edges from usage/dependent views by default.

10/ The biggest unlock so far is `impact_context`.

Instead of asking an agent to run:

- search
- dependency map
- who uses
- get span
- continue span

it can ask one question:

```text
what context is impacted by this file or symbol?
```

11/ `impact_context` now supports:

- explicit seed paths
- seed symbols
- Git diff seeds via `base_ref`
- untracked files
- graph expansion
- role-aware source spans
- token budget
- omitted paths
- follow-up calls
- likely test discovery

12/ Example:

```text
impact_context(
  paths=["apps/gateway/src/routes/invoice.routes.ts"],
  token_budget=3500
)
```

Returns the route, schemas, models, utilities, graph edges, source spans, and a `continue_span` follow-up if needed.

13/ The key design principle:

Do not just dump more context.

Rank it.

Complete small important files.

Truncate large files intelligently.

Tell the agent what was omitted and how to fetch it.

14/ Metrics matter.

Every tool response includes timing and rough token estimates:

- elapsed_ms
- estimated_tokens
- result_count
- structured_json_bytes
- complete_spans
- truncated_spans
- omitted_paths

This lets us compare workflows instead of guessing.

15/ The surprising result:

For architecture review, graph-first context can be much better than search-first context.

Search finds mentions.

Graph shows wiring.

The best workflow is graph first, FTS second.

16/ Current stack:

- Rust
- SQLite
- SQLite FTS
- Tree-sitter
- Git
- MCP stdio

Planned:

- Qdrant vector search
- local reranker/summarizer
- richer multi-language AST support
- repo-level context graph

17/ The bigger thesis:

Coding agents do not just need "file access."

They need a local context engine that understands:

- repo structure
- symbols
- dependencies
- diffs
- tests
- token budgets

MCP is a great interface for that.

18/ Building this has changed how I think about agent tooling.

The goal is not to replace the model.

The goal is to give the model a better map before it starts walking.

That map should be local, fast, inspectable, and cheap.

## Short Post Variant

I have been building a local `repo-context` MCP server for Claude Code/Codex.

Big learning: agents do not just need file access. They need a context engine.

Current features:

- SQLite FTS search
- Tree-sitter symbols
- import/export graph
- workspace package resolution
- `dependency_map`
- `who_uses`
- `impact_context`
- token budgets
- smart source spans
- Git diff seeding

The best pattern so far:

```text
graph first, FTS second
```

Search finds mentions.
Graph shows wiring.
Impact context turns both into review-ready context.

## Demo Prompt

```text
Use repo-context MCP.

Run impact_context for:
paths=["apps/gateway/src/routes/invoice.routes.ts"]
token_budget=3500
include_tests=true

Evaluate whether this is enough for a first-pass architecture review.
```

