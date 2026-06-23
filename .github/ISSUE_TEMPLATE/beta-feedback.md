---
name: Beta feedback
about: Report how repo-context performed on a real repository
title: "[beta] "
labels: beta-feedback
assignees: ""
---

## Environment

- OS and shell:
- repo language(s):
- repo size:
- repo type/framework:
- repo-context binary path:
- repo-context home:
- Qdrant status:

## Commands Run

Paste relevant output:

```text
repo-context bundle verify <bundle-dir>
repo-context --home <home> doctor
repo-context --home <home> validate release --markdown
repo-context --home <home> validate tsjs <repo-id-or-path> --symbol <symbol> --markdown
repo-context --home <home> validate go <repo-id-or-path> --symbol <symbol> --markdown
```

Use only the language smoke that applies.

## Agent Test

- Agent/client used: Claude Code / Codex / IDE / other
- MCP attached successfully: yes/no
- Prompt used:

```text

```

## Result

- Did repo-context reduce local file browsing?
- Did it save tokens or calls?
- Did it feel faster?
- Did it make the agent more confident?

## Quality Notes

- Critical files missed:
- Noisy files included:
- Confusing warning or command:
- Misleading PASS/WARN/FAIL:
- Language/framework gap:
- Security/ignore warning feedback:

## Comparison

If you compared against direct local-file browsing, paste the short comparison:

- repo-context call count:
- local browsing call count:
- repo-context approximate tokens:
- local browsing approximate tokens:
- repo-context elapsed time:
- local browsing elapsed time:

## Screenshots Or Logs

Do not paste secrets, `.env` contents, private keys, tokens, proprietary source snippets, or customer data.
