---
title: "Daily Interview — Morning interview that appends to your daily note"
sidebar_label: "Daily Interview"
description: "Morning interview that appends to your daily note"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# Daily Interview

Morning interview that appends to your daily note.

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/productivity/daily-interview` |
| Path | `optional-skills/productivity/daily-interview` |
| Version | `1.0.0` |
| Author | Teknium (teknium1), Hermes Agent |
| License | MIT |
| Platforms | linux, macos, windows |
| Tags | `Journal`, `Daily-Note`, `Planning`, `Reflection`, `Obsidian`, `Productivity` |
| Related skills | [`weekly-review-planning`](../../bundled/productivity/productivity-weekly-review-planning.md), [`obsidian`](../../bundled/note-taking/note-taking-obsidian.md) |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# Daily Interview Skill

A guided thinking session the user starts when they want it: Hermes reads only the notes,
commitments and calendar the user picks, asks one question at a time (any question can be
skipped), then previews a dated entry linked to yesterday and appends it to the daily note
once. It never schedules itself, never searches the vault on its own, and never rewrites the
user's text.

## When to Use

- "Interview me about today", "run my morning session", "help me think through today".
- "Ask me questions and add it to my daily note."
- The user wants a reflective check-in anchored to yesterday's note and current goals.

Don't use for: a hands-off briefing (the `morning-brief` routine), a weekly reset
(`weekly-review-planning`), or scheduling anything. If the user asks for this every morning,
point them at Routines and keep this session foreground.

## Prerequisites

- A folder of daily notes named `YYYY-MM-DD.md` (an Obsidian vault's daily folder works;
  see `obsidian` for the vault path). The folder may be empty and today's note may not exist.
- Optional: a connected calendar or task app, used only if the user picks it in step 1.
- Python 3 for the helper (`scripts/daily_entry.py`, stdlib only).

## How to Run

All file access goes through the helper, run with `terminal` from this skill's directory:

```
python scripts/daily_entry.py gather  --note-dir <daily folder> [--date YYYY-MM-DD] --source <file> ... --protect <folder> ...
python scripts/daily_entry.py preview --note-dir <daily folder> --entry <entry.json> --protect <folder> ...
python scripts/daily_entry.py append  --note-dir <daily folder> --date <date from preview> --entry <entry.json> --confirm <sha256 from preview> --protect <folder> ...
```

Pass every folder the user called private as `--protect`, on every call. The preview's
`sha256` covers the note path and the block, so `append` (and any retry) must reuse the
preview's `--note-dir` and its printed `date`; a different day or folder is refused. Exit
codes: 0 ok, 2 refused (protected path, bad entry, hash mismatch), 1 other.

## Quick Reference

Entry JSON written with `write_file` (in the scratch/working dir, not the vault):

```json
{
  "id": "2026-12-14-morning",
  "links": ["2026-12-13", "Goals 2027"],
  "answers": [
    {"question": "What would make today a good day?", "answer": "Ship the parser fix."},
    {"question": "What is still bothering you from yesterday?", "answer": null}
  ],
  "agent": ["Yesterday's note lists the parser fix as blocked on review."]
}
```

- `answers[].answer` is the user's words, verbatim; `null` = skipped (renders `_(skipped)_`).
- `agent[]` holds everything Hermes contributes; it renders under a `> [!note] Added by Hermes`
  callout so the user's text and the agent's never mix.
- `id` is one per session; re-running `append` with the same id is a no-op.

## Procedure

1. **Choose sources with the user.** Ask which daily folder, which files (goals, project notes,
   yesterday's note) and whether to look at today's calendar or task list. Ask whether any
   folder is private. Done when you have an explicit file list and protected list; never add
   files the user did not name, and never `search_files` the vault to find more.
2. **Gather.** Run `gather` with those `--source` and `--protect` values. Use only its output:
   a `refused` source stays unread, and tell the user which and why. If the user chose the
   calendar, read only today's events through the connected app. If `note_exists` is false,
   say today's note will be created; if `yesterday_exists` is true and the user did not list
   it, ask before reading it.
3. **Interview, one question per message.** Three to five short questions anchored to what was
   gathered (yesterday's open items, today's events, stated goals). Send one, wait for the
   reply, then the next. "skip", "pass" or an empty reply records `null` and moves on, with no
   follow-up on that question. Done when the questions are answered or skipped, or the user
   says stop.
4. **Draft.** Put the user's answers in verbatim. Put any synthesis (patterns, a suggested
   first task, a conflict with the calendar) in `agent[]`, each line short and traceable to a
   source or answer. Link yesterday's note and the goal notes used in `links`.
5. **Preview.** Run `preview`; show the user the `block` text and whether the note will be
   created. Apply requested edits to the entry JSON and preview again.
6. **Append on approval.** Only after the user approves the shown preview, run `append` with
   that preview's `sha256` and `date` (also on a retry, even after midnight). Report `created`, `appended` or `already-appended` and the note path.

## Pitfalls

- Asking several questions in one message, or re-asking a skipped one.
- Paraphrasing the user's answers into the agent voice; their words go in unchanged.
- Editing the note with `write_file` or `patch`: that can overwrite text the user added since
  the preview. The helper only appends.
- Reading a protected folder through another tool after `gather` refused it.
- Turning the session into a scheduled job. This skill is foreground only.

## Verification

- [ ] Only user-named files were read; `gather` output shows each protected one refused.
- [ ] Each question was its own message; skipped questions show `_(skipped)_`.
- [ ] Agent text appears only inside the `Added by Hermes` callout.
- [ ] `append` reported `created` or `appended` once, with the `sha256` the user approved.
