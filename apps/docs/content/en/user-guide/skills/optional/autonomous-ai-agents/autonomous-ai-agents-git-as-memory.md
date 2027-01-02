---
title: "Git As Memory — Use Git refs as durable agent memory"
sidebar_label: "Git As Memory"
description: "Use Git refs as durable agent memory"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# Git As Memory

Use Git refs as durable agent memory.

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/autonomous-ai-agents/git-as-memory` |
| Path | `optional-skills/autonomous-ai-agents/git-as-memory` |
| Version | `1.0.0` |
| Author | femto (@femto) |
| License | MIT |
| Platforms | linux, macos, windows |
| Tags | `memory`, `git`, `agents`, `workflow`, `audit` |
| Related skills | [`hermes-agent`](../../bundled/autonomous-ai-agents/autonomous-ai-agents-hermes-agent.md), [`codex`](../../bundled/autonomous-ai-agents/autonomous-ai-agents-codex.md), [`claude-code`](../../bundled/autonomous-ai-agents/autonomous-ai-agents-claude-code.md) |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# Git as Memory Skill

Use Git as Memory when an agent needs durable, auditable memory that lives in a repository but does not modify the working tree. It stores compact memory entries in a dedicated Git ref so future agents can search, read, update, and audit what was remembered.

This skill does not replace source files, docs, issues, tests, or normal project history. Use it only for stable context that future agents should reuse.

## When to Use

- The user explicitly asks the agent to remember something in the current repo.
- A stable user preference, project convention, workflow, or decision is discovered.
- A recurring bug, workaround, tool behavior, or operational lesson should be retained.
- A session produces a compact conclusion that future agents should reuse.
- The user asks what the agent remembers about a repo, project, convention, or decision.

Do not use this skill for secrets, raw transcripts, noisy logs, one-off task details, or content that belongs in tracked project files.

## Prerequisites

- Run commands through `terminal` from inside a Git repository or pass `--repo /path/to/repo`.
- `git` must be on `PATH`. Either package below provides the `gam` command:

```bash
npm install -g git-as-memory
pip install git-as-memory
```

On macOS or Linux, the standalone installer puts `gam` on `PATH`. It installs with `uv tool`, `pipx`, a private Python venv, or `npm -g`, whichever it finds first:

```bash
curl -fsSL https://raw.githubusercontent.com/femto/git-as-memory/main/install.sh | bash
```

If the install directory is not already on `PATH`, the installer appends an `export PATH=...` line to the user's shell rc file. Ask the user before running it, or set `GAM_NO_MODIFY_PATH=1` so it only prints that line. The new `PATH` applies to new shells only. In the current `terminal` session, call `gam` by the full path printed on the installer's last line.

The rest of this skill writes `gam`. If neither package is installed globally, pick one entry point and substitute it for `gam` in every command:

| Entry point | Requirement | Example |
| --- | --- | --- |
| `gam` | either package installed | `gam list --repo .` |
| `npx git-as-memory` | Node.js with `npx`; nothing installed | `npx git-as-memory list --repo .` |
| `python -m git_as_memory.cli` | `pip install git-as-memory` in the active Python environment (for example a project venv) | `python -m git_as_memory.cli list --repo .` |

Every example below is a single line with no shell-specific syntax, so it runs the same in Bash, zsh, PowerShell, and `cmd.exe`. The only exception is multi-line writes, which have separate macOS/Linux and Windows commands under Write Memory.

In PowerShell, call the npm install as `gam.cmd`, not `gam`. Plain `gam` resolves to npm's `gam.ps1` shim, which the default `Restricted` execution policy on Windows 10/11 refuses to run. The pip install provides `gam.exe`, which is not affected.

Default memory ref:

```bash
refs/git-as-memory/memory/v1
```

## How to Run

Initialize memory once per repo. The command is idempotent.

```bash
gam init --repo /path/to/repo
```

If `--repo` is omitted, `gam` uses the current working repo.

## Quick Reference

| Task | Command |
| --- | --- |
| Search content | `gam search "release workflow" --repo /path/to/repo` |
| Read by key | `gam read entity/user-preference-concise-answers --repo /path/to/repo` |
| Show by id and type | `gam show user-preference-concise-answers --type entity --repo /path/to/repo` |
| List keys | `gam list --repo /path/to/repo` |
| Glob keys | `gam glob "entity/*" --repo /path/to/repo` |
| Inspect history | `gam history user-preference-concise-answers --type entity --repo /path/to/repo` |
| Soft delete | `gam delete user-preference-concise-answers --type entity --repo /path/to/repo` |
| Purge visible files | `gam purge user-preference-concise-answers --type entity --repo /path/to/repo` |

## Procedure

### Start a Task

When repo memory may matter, run a targeted search before acting:

```bash
gam search "<project tool user keywords>" --repo /path/to/repo
```

Read only relevant matches. Do not bulk-load all memory unless the user asks for an audit.

### Decide Whether to Write

Write memory only for stable, reusable information.

Write when:

- The user explicitly says to remember something.
- A stable user preference appears.
- A project convention, workflow, or decision is discovered.
- A recurring bug, workaround, tool behavior, or operational lesson is learned.
- A compact session conclusion will help future agents.

Do not write:

- Secrets, API keys, passwords, tokens, cookies, credentials, or private auth material.
- Large raw transcripts or noisy logs.
- One-off task details with no future value.
- Unverified guesses unless `--type hypothesis`.
- Content that belongs in source files, docs, issues, or tests instead of memory.

### Search Before Writing

Before writing a memory entry, search for related memory:

```bash
gam search "<keywords>" --repo /path/to/repo
```

If a related memory exists, update the same stable id instead of creating a duplicate. If no related memory exists, create a concise new memory.

Always include `--source` explaining where the memory came from.

### Choose a Type

Use a small, consistent type set:

- `entity`: user, project, organization, tool, or other entity preference/profile.
- `semantic`: durable fact, rule, convention, decision, or technical lesson.
- `episodic`: compact summary of a task, session, or event.
- `working`: short-lived task context that may be deleted later.
- `hypothesis`: unverified inference that should be confirmed before strong use.

### Choose an Id

Use stable kebab-case ids that future agents can guess.

Good ids:

```text
user-preference-concise-answers
project-release-workflow
openclaw-memory-policy
git-as-memory-storage-layout
```

Avoid random ids unless there is no stable concept.

### Write Memory

Short content goes in as a quoted argument:

```bash
gam write "User prefers concise technical answers with concrete commands." --repo /path/to/repo --type entity --id user-preference-concise-answers --tag user --tag preference --source "User corrected the agent for over-explaining and asked for practical output."
```

For multi-line content, feed the text to `--stdin`. The command depends on the platform.

macOS and Linux (Bash, zsh): pass the text in a quoted heredoc. The quoted `'EOF'` delimiter keeps `$`, backticks, and quotes literal:

```bash
gam write --stdin --repo /path/to/repo --type semantic --id project-decision-example --source "Summarized from the current implementation session." <<'EOF'
Decision: keep memory in refs/git-as-memory/memory/v1.
Reason: it never touches the working tree.
EOF
```

Windows: neither shell has a safe inline form. `cmd.exe` has no multi-line string syntax. Windows PowerShell 5.1 turns non-ASCII text into `?` when piping to a native command, and it strips double quotes from arguments. npm's `gam.cmd` cuts the command line at the first newline in an argument, which drops the rest of the text and every option after it, including `--repo`. Instead, first save the text with `write_file` to a file outside the repo, such as `memory-note.md` in the system temp directory, so the working tree stays clean. Then redirect that file into `gam`.

In `cmd.exe`:

```bat
gam write --stdin --repo C:\path\to\repo --type semantic --id project-decision-example --source "Summarized from the current implementation session." < memory-note.md
```

In PowerShell (5.1 and 7), which has no `<` operator, let `cmd` do the redirect:

```powershell
cmd /c 'gam write --stdin --repo C:\path\to\repo --type semantic --id project-decision-example --source "Summarized from the current implementation session." < memory-note.md'
```

After writing, report the memory key. The key is `<type>/<id>`. Take it from the `path` field in the write output (`memories/<type>/<id>/memory.json`), not from the flags you passed:

- `gam` sanitizes the id. It turns `/` and spaces into `-`, drops non-ASCII characters, and collapses repeated dashes, so `--id "User Pref/中文 v1"` is stored as `User-Pref-v1`.
- Without `--type`, the type is `semantic`.
- Without `--id`, `gam` generates `<timestamp>-<content hash>`, which no future agent can guess. Always pass a stable `--id`.

```text
Remembered: entity/user-preference-concise-answers
```

If you decide not to write memory, say why only when useful:

```text
Not writing memory: this is a one-off task detail.
```

### Read and Audit Memory

Use `read` when you know the key:

```bash
gam read entity/user-preference-concise-answers --repo /path/to/repo
```

Use `search` for content lookup:

```bash
gam search "release workflow" --repo /path/to/repo
gam search "concise answers" --repo /path/to/repo --json
```

Use `glob` for memory key lookup, not arbitrary working-tree files. It matches `<type>/<id>` and bare ids:

```bash
gam glob "entity/*" --repo /path/to/repo
gam glob "user-*" --repo /path/to/repo
gam glob "*release*" --repo /path/to/repo
```

Use direct Git inspection only when provenance or low-level audit matters:

```bash
git -C /path/to/repo log --oneline refs/git-as-memory/memory/v1
git -C /path/to/repo ls-tree -r --name-only refs/git-as-memory/memory/v1
```

## Pitfalls

- Writing secrets or auth material. Never store credentials in Git as Memory.
- Duplicating entries. Search first and update a stable id when possible.
- Treating hypotheses as facts. Use `--type hypothesis` and confirm before relying on them.
- Bulk-loading memory at task start. Search narrowly and read only relevant entries.
- Piping into `gam` from Windows PowerShell 5.1 (`Get-Content note.md | gam write --stdin`). Non-ASCII text is stored as `?`. Use the `cmd /c '... < file'` form instead.
- Using `purge` casually. Prefer `delete`; reserve `purge` for explicit requests to remove current visible files.

## Verification

- Confirm `gam init --repo /path/to/repo` prints `"ok": true` with the memory ref. Re-running it is safe.
- Confirm the write prints `"ok": true` and a `path` of `memories/<type>/<id>/memory.json`.
- Round trip: `gam read <type>/<id> --repo /path/to/repo` must print the stored content under a `## Source` section, and `gam search "<a phrase from the content>" --repo /path/to/repo` must list the same id.
- Confirm `git -C /path/to/repo status --porcelain` shows nothing new: memory lives in the ref, not the working tree.
- Confirm no secret, transient, or source-file-worthy content was written.
- For audit requests, confirm `gam history` or direct Git inspection shows the expected memory evolution.
