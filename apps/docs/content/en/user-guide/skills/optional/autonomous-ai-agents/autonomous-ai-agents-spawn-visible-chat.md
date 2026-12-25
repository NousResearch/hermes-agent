---
title: "Spawn Visible Chat — Use when breaking a subtask into a sidebar-visible chat"
sidebar_label: "Spawn Visible Chat"
description: "Use when breaking a subtask into a sidebar-visible chat"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# Spawn Visible Chat

Use when breaking a subtask into a sidebar-visible chat.

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/autonomous-ai-agents/spawn-visible-chat` |
| Path | `optional-skills/autonomous-ai-agents/spawn-visible-chat` |
| Version | `0.1.0` |
| Author | Rich Franco (demonllama16), Hermes Agent |
| License | MIT |
| Platforms | linux, macos, windows |
| Tags | `sessions`, `desktop`, `spawning`, `subtask`, `chat-list`, `state-db` |
| Related skills | [`hermes-agent`](../../bundled/autonomous-ai-agents/autonomous-ai-agents-hermes-agent.md) |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# Spawn a Visible Chat Skill

Break a subtask out of the current conversation into its own Hermes conversation that appears in the desktop app's left-hand chat list (and `hermes sessions list`), so the user can continue it directly while the spawning chat returns to its original task. Not for results that only need to return to you — that is `delegate_task`. Requires only the `hermes` CLI.

## When to Use

- The user asks to spawn a new conversation from a subtask and have it show up in the chat list so they can continue it directly.
- A one-shot or background run must be visible and follow-up-able in the sidebar (plain `hermes chat -q` sessions are hidden by design).
- An existing hidden session (`oneshot`, `tool`, or `subagent` source) must be surfaced for the user.

Don't use for quick parallel subtasks whose results only need to come back to you: `delegate_task` is hidden by design and its summary re-enters the parent conversation. Use this skill when the user wants a chat they can open and drive themselves.

## Prerequisites

- `hermes` CLI on PATH (ships with Hermes Agent). No gateway setup needed — `hermes chat` routes through the local gateway or runs standalone.
- For the re-tag fallback below: SQLite access through the `execute_code` tool (Python stdlib `sqlite3`). No external database client required.

## How to Run

Canonical spawn, framed through the `terminal` tool:

```
terminal(command="hermes chat --query-file <prompt-file> --source cli -Q", timeout=600)
```

`--query-file` reads the prompt from a file verbatim (no shell interpretation of quotes, `$(...)`, or backticks). `--source cli` is what makes the session visible from birth — see Procedure step 2.

## Quick Reference

- `hermes chat --query-file <file> --source cli -Q` — spawn a visible session; prints `session_id: local-…` on exit
- `hermes sessions rename <id> "<Title>"` — set the title (titles are UNIQUE)
- `hermes sessions list` — confirm visibility
- `hermes sessions delete -y <id>` — remove a throwaway session (`-y` avoids the interactive confirmation that hangs non-TTY runs)

## Procedure

1. **Write the handoff prompt to a file** — self-contained: repo/path, what is done, what is next, conventions, constraints. Never inline long prompts in `-q` shell quotes.
2. **Spawn with an explicit visible source tag** via `terminal(command="hermes chat --query-file <file> --source cli -Q")`. For long tasks run it with `terminal(background=true, notify=true)` — the session is visible the whole time. Capture the `session_id: local-…` line from the output; for background runs read it with `process_manage` (action=log).
   - `--source` accepts only `cli`, `tui`, `gui`, `acp`, `tool`, `oneshot`. `local` is rejected (not a surface key).
   - `cli`/`tui`/`gui` are stored as `source='local'`, a listed source → visible in the sidebar and `hermes sessions list` from birth. `tool`/`oneshot` keep hidden labels — never use them here.
3. **Give it a real title**: `terminal(command="hermes sessions rename <id> \"<Descriptive Title>\"")`. Titles are UNIQUE (`idx_sessions_title_unique`); duplicates fail.
4. **Optional — group into a sidebar project**: set `project_id` to an existing `p_…` id. Find candidates with `execute_code`: `SELECT DISTINCT project_id FROM sessions WHERE project_id IS NOT NULL`.
5. **Verify before telling the user** (both must pass): the id appears in `hermes sessions list`, and the DB row reads `source='local'` — check with `execute_code` (resolve the DB through `$HERMES_HOME`; profiles live at `~/.hermes/profiles/<name>/state.db`):

   ```python
   import sqlite3, os
   db = os.path.join(os.environ.get("HERMES_HOME") or os.path.expanduser("~/.hermes"), "state.db")
   con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
   print(con.execute("SELECT source, created_source, title FROM sessions WHERE id=?", ("<session-id>",)).fetchone())
   ```

6. **Tell the user** the chat is in their left-hand list (title + session ID), then return to the original task. If it does not appear, ask them to refresh or reopen the desktop app — DB writes bump `sessions_list_revision` (trigger), so the app picks the change up without a restart.

### Variant — interactive spawn

If the subtask needs live back-and-forth rather than a finished run, spawn an interactive session via the tmux recipe in the `hermes-agent` skill. Interactive CLI sessions default to `source='cli'` → stored `local` → visible without any re-tag.

## Fallback — surface an existing hidden session

For sessions already run hidden (`oneshot`, `tool`, `subagent` sources — e.g. a `delegate_task` child the user wants to continue), re-tag in `state.db` through `execute_code`:

```python
import sqlite3, os
db = os.path.join(os.environ.get("HERMES_HOME") or os.path.expanduser("~/.hermes"), "state.db")
con = sqlite3.connect(db)
con.execute("UPDATE sessions SET source='local' WHERE id=?", ("<session-id>",))
con.commit()
```

The `sessions_list_revision` trigger fires on UPDATE, so the app sees the change. Optionally set `project_id` in the same statement for sidebar grouping. Verify with `hermes sessions list`, then rename if the title is missing.

## Pitfalls

- `--source local` is rejected by the gateway create contract — valid values are `cli`, `tui`, `gui`, `acp`, `tool`, `oneshot`.
- `hermes sessions rename` fails on a duplicate title (UNIQUE index).
- Re-tag **only** sessions created as `oneshot`/`tool`/`subagent` — never messaging/gateway sessions (`telegram`, `discord`, …); their `source` is routing identity and the gateway re-stamps it.
- `state.db` is per profile — resolve through `$HERMES_HOME`, never hardcode an install path.
- `hermes sessions delete <id>` prompts for confirmation; without `-y` it hangs when run through `terminal` (non-TTY).
- On current builds `--resume` preserves the stored source tag; older builds re-stamped `source='oneshot'` on resume. If a chat vanishes from the picker after resuming on an older build, re-apply the re-tag.

## Verification

- `terminal(command="hermes sessions list")` shows the new session id.
- The `execute_code` DB check from Procedure step 5 returns `source='local'` (`created_source` keeps the creation label, e.g. `cli`).
- The desktop app's left-hand list shows the titled chat after a refresh.

## Related

- `hermes-agent` skill → "Spawning Additional Hermes Instances" (one-shot runs, tmux PTY sessions, multi-agent coordination), including its background-systems reference for delegation and cron.
