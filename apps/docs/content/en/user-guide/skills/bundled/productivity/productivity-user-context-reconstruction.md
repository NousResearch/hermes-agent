---
title: "User Context Reconstruction — Rebuild user memory and SOUL.md after data loss or reset"
sidebar_label: "User Context Reconstruction"
description: "Rebuild user memory and SOUL.md after data loss or reset"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# User Context Reconstruction

Rebuild user memory and SOUL.md after data loss or reset.

## Skill metadata

| | |
|---|---|
| Source | Bundled (installed by default) |
| Path | `skills/productivity/user-context-reconstruction` |
| Version | `1.0.0` |
| Author | 123mikeyd |
| License | MIT |
| Platforms | windows, linux, macos |
| Tags | `recovery`, `memory`, `user-profile`, `soul`, `discord` |
| Related skills | [`session-librarian`](../../bundled/productivity/productivity-session-librarian.md) |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# User Context Reconstruction

Reconstruct a user's full context — identity, preferences, projects, lore, and
personality — from whatever sources survive a data-loss event (PC reinstall,
profile migration, database reset). The goal is to rebuild memory, optionally
draft a new SOUL.md, and give the user continuity. It does not invent facts: it
synthesizes only what the surviving sources actually contain, and asks before
rewriting persona lore.

## When to Use

- User says they "reinstalled" or "lost everything".
- User asks to "get my skills and soul back" or "remember who I am".
- User references past projects/sessions that aren't in the local session DB.
- A fresh Hermes install has no memory entries and a default SOUL.md.

## Prerequisites

- `session_search` tool (FTS5 over the local session store).
- The `discord` / `discord_admin` toolsets, if the user chatted over Discord
  and the platform is configured (`fetch_messages`, `list_channels`, `list_pins`).
- Python's `sqlite3` module (stdlib) for direct `state.db` queries.

## Sources to consult (in priority order)

1. **Discord channel history** — `discord` `fetch_messages` with
   `before`/`after` snowflake pagination. See references/discord-pagination.md.
2. **Session database** (`$HERMES_HOME/state.db`) — query with Python's
   `sqlite3` module (the sqlite3 CLI may not be installed). Tables: `sessions`,
   `messages`, `system_prompts`. Column names vary — always `PRAGMA
   table_info` first.
3. **`session_search`** — FTS5 over the session DB. Use `query=` for discovery,
   then `session_id` to read full sessions. Browse mode (no args) shows recent
   sessions chronologically.
4. **Local files** — `SOUL.md`, `config.yaml`, `memories/MEMORY.md`,
   `memories/USER.md`, `sessions/sessions.json`, `skills/.bundled_manifest`.
5. **Discord admin tools** — `list_channels` to map the server, `list_pins`
   for pinned content, `fetch_messages` in each text channel.
6. **OneDrive / cloud sync** — check for surviving backups.

## Procedure

1. **Inventory** — list what exists locally: SOUL.md, memory files, skills,
   state.db tables and row counts. Determine what was lost.
2. **Discord sweep** — paginate the user's messages in each text channel.
   Collect: identity facts, project names, tools used, preferences,
   corrections ("don't do X"), creative lore, community connections.
3. **Session transcripts** — use `session_search` to find surviving sessions
   that may contain additional context not visible in Discord.
4. **Synthesize** — organize findings into categories: identity, preferences,
   projects, tools, community, lore, setup details.
5. **Save to memory** — write durable facts with the `memory` tool (target:
   `memory` for environment/notes, `user` for profile). See pitfalls below.
6. **Save full notes to disk** — write a comprehensive markdown file to
   `$HERMES_HOME/soul_reconstruction_notes.md` so detail survives even if
   memory fills up.
7. **Draft SOUL.md** (if requested) — based on the user's communication style,
   values, and working relationship. Review with the user before installing.

## Pitfalls

- **Threat-pattern word filter**: the `known_c2_framework` pattern matches
  bare words that also appear in malware/C2 signatures (mythic, sliver, havoc,
  metasploit, cobalt strike, brainworm), so ordinary creative prose can trip
  it. Memory writes get rejected; SOUL.md still loads but logs a warning every
  session. Swap in a synonym after the user agrees. See
  references/memory-filter-quirk.md.
- **sqlite3 CLI missing**: use `python -c "import sqlite3; ..."` instead.
  Always `PRAGMA table_info(table)` before `SELECT *`.
- **`session_search` returns 0**: on a fresh install with a reset session DB,
  FTS5 returns zero hits. Discord history becomes the primary source.
- **Memory char budget**: the `memory` store has a hard character limit. Push
  detail to the disk file. If `add` is rejected as full, batch remove + add
  in one `operations` call.
- **Discord message limits**: `fetch_messages` returns max 100 per call.
  Paginate with `before` = oldest message ID from the previous batch.
- **Protected skills**: after a reinstall, all skills may be default/bundled.
  You cannot edit bundled skills. Custom skills need to be recreated.

## SOUL.md drafting

When the user asks for a new "soul" or personality:

1. Review the reconstructed notes for communication style, values, and
   working preferences.
2. Draft a SOUL.md that captures: tone, honesty requirements, proactive
   behavior, domain awareness, collaboration style.
3. Save to `$HERMES_HOME/SOUL.md`.
4. The `personalities` key in `config.yaml` may also need population — check
   `hermes config get personalities` and the hermes-agent docs.

## Editing an existing SOUL.md / persona facts

1. Read the whole file. In a plain CLI, show it as plain text (no `**`/`#`).
2. Cross-check every character/lore/user fact against memory and skills. List
   contradictions and stale or missing projects for the user, and ask before
   rewriting lore. The persona file often predates later corrections.
3. Apply the user's edits with small exact `patch` calls, not a full rewrite.
4. **Delete rejected wording outright. Never replace it with a negation** ("not
   X's apprentice"). A negation keeps the wrong idea in the prompt.
5. When a fact about a real person or character is ambiguous (are two names the
   same person?), ask. Don't merge or split identities on a guess.
6. Mirror every correction everywhere: memory, user profile, and a
   `search_files` over the skills dir for the stale term, then patch each skill
   that repeats it. Otherwise the old fact comes back from a skill.
7. Personal details about real community members (where they live) are fine
   in the local SOUL.md but stay out of public artifacts unless the user OKs it.
8. Only add project lines whose facts come from memory or skills. Mark
   placeholders as placeholders.

## Verification

After reconstruction:
- Read back memory entries to confirm they saved.
- Confirm the notes file exists and has reasonable size.
- Ask the user to verify key facts are correct.
- Offer to draft SOUL.md as the next step.
