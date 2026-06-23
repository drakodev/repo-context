---
name: Bug report
about: Report a repo-context crash, incorrect result, or regression
title: "[bug] "
labels: bug
assignees: ""
---

## Summary

What failed?

## Expected Behavior

What should have happened?

## Actual Behavior

What happened instead?

## Reproduction

```bash

```

## Environment

- OS and shell:
- repo-context binary path:
- repo-context home:
- repository language(s):
- Qdrant running: yes/no

## Diagnostics

Paste relevant output:

```text
repo-context --help
repo-context --home <home> doctor
repo-context --home <home> validate release --markdown
```

If this is language-specific:

```text
repo-context --home <home> validate tsjs <repo-id-or-path> --symbol <symbol> --markdown
repo-context --home <home> validate go <repo-id-or-path> --symbol <symbol> --markdown
```

## Scope

- CLI
- MCP
- indexing
- AST/symbol extraction
- search/retrieval
- Qdrant/vector indexing
- bundle/release packaging
- docs/setup

## Logs Or Attachments

Do not paste secrets, `.env` contents, private keys, tokens, proprietary source snippets, or customer data.
