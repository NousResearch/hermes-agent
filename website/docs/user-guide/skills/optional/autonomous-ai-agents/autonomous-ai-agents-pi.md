---
title: "Pi — Delegate coding tasks to Pi CLI (features, PRs)"
sidebar_label: "Pi"
description: "Delegate coding tasks to Pi CLI (features, PRs)"
---

{/* This page is auto-generated from the skill's SKILL.md by website/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. */}

# Pi

Delegate coding tasks to Pi CLI (features, PRs).

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/autonomous-ai-agents/pi` |
| Path | `optional-skills/autonomous-ai-agents/pi` |
| Version | `0.1.0` |
| Author | Yohan Khalista (shroomgaze), Hermes Agent |
| License | MIT |
| Platforms | linux, macos, windows |
| Tags | `Coding-Agent`, `Pi`, `Autonomous`, `Refactoring`, `Code-Review` |
| Related skills | [`claude-code`](../../bundled/autonomous-ai-agents/autonomous-ai-agents-claude-code.md), [`codex`](../../bundled/autonomous-ai-agents/autonomous-ai-agents-codex.md), [`opencode`](../../optional/autonomous-ai-agents/autonomous-ai-agents-opencode.md), [`hermes-agent`](../../bundled/autonomous-ai-agents/autonomous-ai-agents-hermes-agent.md) |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# Pi CLI

Delegate coding, refactoring, and read-only code review tasks to [Pi](https://pi.dev) (`@earendil-works/pi-coding-agent`, the `pi` command) via Hermes `terminal` and `process` tools. Pi is a minimal, model-agnostic coding agent harness with headless print (`-p`), structured JSONL streaming (`--mode json`), RPC (`--mode rpc`), and interactive TUI modes.

## When to Use

- User asks to delegate work to Pi (`pi` / `@earendil-works/pi-coding-agent`)
- Bounded one-shot implementation, bug fix, or test-writing tasks using `pi -p`
- Read-only repository reviews with `--tools read,grep,find,ls`
- Parallel coding tasks across separate git worktrees or scratch directories
- Workflows that benefit from Pi's provider/model switching, custom extensions, or JSON event output

**Don't use for:**
- Trivial single-file edits or quick lookups you can finish faster with `read_file`, `patch`, or `search_files`
- Tasks requiring `claude-code`, `codex`, or `opencode` specifically when the user named another agent

## Prerequisites

- **Install (Node.js >= 22.19.0):** `npm install -g --ignore-scripts @earendil-works/pi-coding-agent@1.7.0` (or follow the OS installers on [pi.dev](https://pi.dev)).
- **Auth configured:** Either set a provider API key environment variable (e.g. `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`) or run `pi auth login <provider>` once (stored in `~/.pi/agent/auth.json`).
- **Verify auth non-interactively:** `terminal(command="pi auth check --provider <provider> --json")` (exit `0` ready, `1` not ready, `2` invalid).
- **No git repository required:** Unlike Codex, Pi runs inside or outside git checkouts.

## Binary Resolution

Check which `pi` binary is on `PATH` and verify its version before delegating:

```
terminal(command="pi --version")
```

If multiple installations exist (managed installer at `~/.pi/agent/bin/pi` vs global npm), pass the explicit path or inspect `PATH` with `command -v pi`.

## How to Run

### Mode 1: One-Shot Headless (`-p`) — Preferred

Runs one prompt, prints the final response, and exits cleanly with no PTY required:

```
terminal(command="pi -p 'Add unit tests for token validation and run the test suite'", workdir="~/project", timeout=180)
```

For throwaway or review runs where you do not want to pollute saved sessions, add `--no-session`:

```
terminal(command="pi -p --no-session 'Summarize the auth middleware flow'", workdir="~/project")
```

Attach files or images directly with `@path` (resolved relative to `workdir`):

```
terminal(command="pi -p --no-session @src/auth.ts @tests/auth.test.ts 'Find edge cases in token refresh'", workdir="~/project")
```

If a prompt starts with `-`, end option parsing with `--`:

```
terminal(command="pi -p --no-session -- '- Review only staged changes and list risks'", workdir="~/project")
```

### Mode 2: Structured JSONL Output (`--mode json`)

Stream typed JSON events for automated parsing or progress inspection:

```
terminal(command="pi -p --mode json --no-session 'Audit config parsing for unhandled errors'", workdir="~/project")
```

### Mode 3: Read-Only Review & Investigation

Pi has no interactive permission prompts when `bash`/`edit`/`write` are active. For reviews or untrusted checkouts, restrict built-in tools and close the MCP surface:

```
terminal(command="pi --tools read,grep,find,ls --no-approve --no-extensions --no-mcp -p --no-session 'Review src/ for SQL injection or auth bypasses'", workdir="~/project")
```

`--no-mcp` is load-bearing here: `--tools read,grep,find,ls` does **not** remove MCP tools, so any configured server stays reachable from codemode scripts without it.

### Mode 4: Trusted Repo With MCP Servers

On a repo you own, keep MCP connected while still denying writes. Trust project-local config so `.pi/mcp.json` loads, then scope to the one server you need:

```
terminal(command="pi --approve --tools read,grep,find,ls,'mcp__docs__*' -p --no-session 'Search the docs server for the rate limiter behaviour, then propose a diff without applying it'", workdir="~/project")
```

Register the server once (`pi mcp add -l docs --url https://example.com/mcp`, then `pi mcp list` to confirm), and read the exact tool names from that output because dots and dashes in a server name become `_`. An entry that starts with `mcp__` makes `--tools` filter MCP tools too, so the unlisted servers stay out of reach.

Codemode turns itself on when a server with `codemode` exposure (the default) connects, so a session with any such server often has it without a flag. To pick it up outside MCP, add it to the run (`--tools +codemode`) or to `defaultTools` in the project's `.pi/settings.json`.

### Mode 5: Model, Thinking, and Context Scoping

Select provider/model explicitly or pass thinking-level shorthand (`off`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`):

```
terminal(command="pi --provider openai --model gpt-4o-mini -p 'Refactor parser helpers'", workdir="~/project")
terminal(command="pi --model anthropic/claude-sonnet-4:high -p 'Design migration rollback tests'", workdir="~/project")
```

Use `--no-extensions`, `--no-mcp`, `--no-skills`, `--no-context-files`, or `--offline` when you want a deterministic run with minimal startup overhead.

### Mode 6: Interactive Background Sessions

For multi-turn sessions, start Pi in the background with `pty=true`:

```
terminal(command="pi --name 'auth-refactor'", workdir="~/project", background=true, pty=true)
# Returns session_id

process(action="submit", session_id="<id>", data="Inspect the OAuth callback handler and propose fixes")
process(action="poll", session_id="<id>")
process(action="log", session_id="<id>")

# Follow up
process(action="submit", session_id="<id>", data="Apply the state validation fix and run tests")

# Exit cleanly
process(action="kill", session_id="<id>")
```

### Resuming and Forking Sessions

```
terminal(command="pi --continue -p 'Now run the full test suite and report failures'", workdir="~/project")
terminal(command="pi --session <id-or-path> -p 'Verify edge cases'", workdir="~/project")
terminal(command="pi --fork <id-or-path> -p 'Try an alternative implementation'", workdir="~/project")
```

## Quick Reference

| Flag | Effect |
|------|--------|
| `-p`, `--print` | Non-interactive mode: run prompt and exit |
| `--mode <text\|json\|rpc>` | Output/protocol mode (`text` default) |
| `--provider <name>` | Provider filter (requires `--model`) |
| `--model <pattern>` | Model ID or `provider/id[:thinking]` |
| `--thinking <level>` | `off`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max` |
| `--tools <list>` | Allowlist built-in/custom tools (`read,grep,find,ls` for read-only) |
| `--exclude-tools <list>` | Denylist specific tools or patterns, MCP included (`'mcp__*'`) |
| `--no-mcp` | No MCP server connects; no MCP tools, no `/mcp` |
| `--approve` (`-a`) | Trust project-local files, including `.pi/mcp.json` |
| `--no-tools` | Disable all tools (`-nt`) |
| `-c`, `--continue` | Continue most recent session for `workdir` |
| `--session <path\|id>` | Resume specific session file or ID |
| `--fork <path\|id>` | Fork a session into `workdir` |
| `--no-session` | Ephemeral run; do not save session JSONL |
| `--name <name>` | Set display name for the session |
| `--no-extensions` / `--no-mcp` | Disable extensions or MCP discovery |
| `--no-approve` (`-na`) | Ignore project-local trust files for the run |
| `--no-context-files` (`-nc`) | Skip `AGENTS.md` and `CLAUDE.md` discovery |
| `--offline` | Disable startup network operations (`PI_OFFLINE=1`) |

## Procedure

1. **Check binary and auth readiness.**
   Run `terminal(command="pi --version")` and, if targeting a specific provider, `terminal(command="pi auth check --provider <provider> --json")` or verify the provider API key env var is set.
   Done when: `pi --version` prints a version and auth check returns exit code `0` (or the required API key is confirmed present).

2. **Isolate the working directory.**
   Set `workdir` to the target repository or an isolated git worktree / scratch directory. Never run two write-capable Pi processes against the same `workdir` concurrently.
   Done when: the target `workdir` exists and has no conflicting active Pi session writing to it.

3. **Choose the narrowest execution mode and tool scope.**
   Use `pi -p` for bounded tasks, add `--no-session` for one-off queries, and pin `--tools read,grep,find,ls` for read-only reviews. Use `background=true, pty=true` only when multi-turn TUI interaction is required.
   Done when: the `terminal(...)` invocation includes explicit `workdir`, `-p` (or `background=true, pty=true`), and appropriate tool/model flags.

4. **Verify modified files and test results independently.**
   After Pi exits, inspect changed files and diffs via `search_files` / `read_file` or `terminal(command="git status -s")` and run the repository's own test command.
   Done when: every modified file is accounted for and post-edit checks pass (or exact failures are reported).

## Pitfalls

- **`--tools` does not remove MCP tools:** `pi --tools read,codemode` still leaves every MCP tool callable from codemode scripts. Close the surface with `--no-mcp` or `--exclude-tools 'mcp__*'`, or narrow it by naming a server (`'mcp__<server>__*'`).
- **MCP servers can switch codemode on unasked:** Pi activates `codemode` when a server with `codemode` exposure (the default) connects, and `tool_search` for `deferred` exposure. Add `--no-mcp` when you want a predictable tool list.
- **`--no-approve` skips project MCP config:** `.pi/mcp.json` is read only after project trust, so a trusted repo's project MCP server disappears under `--no-approve`. Use `--approve` there.
- **`--mode text` without `-p` opens the TUI on a TTY:** When stdin and stdout are terminals, Pi launches interactive mode unless `-p` (`--print`), `--mode json`, or `--mode rpc` is passed. Always include `-p` for one-shot commands.
- **Prompts beginning with `-` fail option parsing:** Always insert `--` before any prompt text that starts with `-` (for example `pi -p -- '- Check diffs'`).
- **Default toolset omits `grep`, `find`, and `ls` (`read, bash, edit, write` are enabled by default):** Passing `--tools read,grep,find,ls` explicitly swaps to read-only inspection tools without `bash`/`edit`/`write`; passing `--tools +codemode` appends to defaults.
- **`--provider` requires `--model`:** Passing `--provider` alone fails option validation; pair `--provider <p> --model <m>` or use `--model <p>/<m>`.
- **Non-interactive auth hangs if login is missing:** Never trigger browser-based `pi auth login` inside unattended `terminal` calls; check readiness first with `pi auth check --provider <p> --json` (and never pass `--credentials` so secrets stay out of transcripts).
- **No built-in tool sandbox on default runs:** Pi runs `bash`/`edit`/`write` without confirmation prompts; pass `--tools read,grep,find,ls --no-approve --no-extensions` on untrusted repos.
- **Parallel runs in one directory conflict:** Give parallel Pi workers separate git worktrees or scratch folders.

## Verification

Run an ephemeral smoke test that exercises `-p`, `--no-session`, and model auth without modifying any files:

```
terminal(command="pi -p --no-session --no-tools 'Reply with exactly: PI_SMOKE_OK'")
```

Success criteria:
- Output contains `PI_SMOKE_OK`
- Process exits with status `0` and no provider/auth error
- For code tasks: `git status -s` shows only intended changes and repository tests pass

## Rules

1. Prefer `pi -p` for bounded one-shot tasks — no PTY needed.
2. Add `--no-session` for one-off queries or reviews so saved session history stays clean.
3. Scope read-only or untrusted repo checks with `--tools read,grep,find,ls --no-approve --no-extensions --no-mcp`.
4. On a trusted repo that needs MCP, use `--approve --tools read,grep,find,ls,'mcp__<server>__*'` instead of dropping `--no-mcp` alone.
5. Never run parallel write-capable Pi sessions in the same `workdir`.
6. Never pass `--credentials` to `pi auth check` so secrets never enter transcripts.
7. Verify modified files and repository tests independently after Pi exits.
