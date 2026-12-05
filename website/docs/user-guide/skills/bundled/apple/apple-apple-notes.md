---
title: "Apple Notes — List, read, and create notes in Notes.app"
sidebar_label: "Apple Notes"
description: "List, read, and create notes in Notes.app"
---

{/* This page is auto-generated from the skill's SKILL.md by website/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. */}

# Apple Notes

List, read, and create notes in Notes.app.

## Skill metadata

| | |
|---|---|
| Source | Bundled (installed by default) |
| Path | `skills/apple/apple-notes` |
| Version | `1.1.0` |
| Author | Hermes Agent |
| License | MIT |
| Platforms | macos |
| Tags | `Notes`, `Apple`, `macOS`, `note-taking` |
| Related skills | [`obsidian`](../../bundled/note-taking/note-taking-obsidian.md) |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# Apple Notes Skill

List and read Apple Notes with the `memo` CLI, and create notes with a bundled helper that needs no
editor or TTY, so it also works from the gateway and cron. Notes sync to iPhone/iPad via iCloud.
Editing, deleting, moving, searching and exporting are interactive in `memo` and are not automated here.

## When to Use

- User asks to list, read, or create Apple Notes, or wants something saved to Notes.app
- User wants a note to show up on their iPhone/iPad
- Not for Obsidian vaults (use the `obsidian` skill) or agent-internal notes (use the `memory` tool)

## Prerequisites

- macOS with Notes.app
- `memo` 0.4.0 or newer (for `-v`): `brew tap antoniorodr/memo && brew install antoniorodr/memo/memo`
- `python3` for the create helper. Stock macOS `/usr/bin/python3` is only a stub until the Xcode
  Command Line Tools are installed (`xcode-select --install`), or use Homebrew `python3`.
- On first use macOS asks to let the terminal (or the Hermes gateway) control Notes.app.
  Allow it under System Settings → Privacy & Security → Automation.

## How to Run

Run every command through the `terminal` tool. Commands below never wait for input.

## Quick Reference

```bash
memo notes                      # list all notes, numbered: "N. Folder - Title"
memo notes -f "Folder Name"     # list notes in one folder (numbers stay the same)
memo notes -fl                  # list folders (must be used alone)
memo notes -v 12                # print note 12 as Markdown
memo notes -nc                  # list, bypassing memo's 5-minute cache
python3 ${HERMES_SKILL_DIR}/scripts/add_note.py --title "Title" --body "Text" --folder "Notes"
```

## Procedure

**Find and read a note.** Run `memo notes` (or `memo notes -f "Folder"`), pick the matching
title from the output, then `memo notes -v N` with its number. To search by content, read the
candidate notes with `-v`; there is no non-interactive full-text search.

**Create a note.** For short text pass `--body`. For longer or multi-line text, write it to a file
with `write_file` and pass `--body-file /path/to/file`, which avoids shell quoting problems.
`--folder` is optional; without it the note goes to the default folder. The body is plain text:
each line becomes a paragraph and HTML is escaped.

```bash
python3 ${HERMES_SKILL_DIR}/scripts/add_note.py --title "Packing list" --body-file /path/to/list.txt --folder "Travel"
```

**Edit, delete, or move a note.** `memo notes -e`, `-d`, and `-m` prompt for a note number,
and `-e` opens `$EDITOR`. Do not run them from the gateway or cron. In an interactive CLI session
ask the user first, then run them in the `terminal` tool with `pty=true`.

## Pitfalls

- `memo notes -s` takes no query: it is a flag that opens an interactive `fzf` picker.
  `memo notes -s "query"` exits with `Got unexpected extra argument`.
- `memo notes -a` without `-f` fails (`--add must be used indicating a folder`), and with `-f` it
  opens `$EDITOR`. Use `scripts/add_note.py` instead.
- `memo` caches the note list for 5 minutes. After creating a note, list with `memo notes -nc`.
- Note numbers can shift when notes are added or removed. List again before using `-v N`.
- `memo notes -ex` (export) asks for confirmation and a path, so it is interactive too.
- `memo` cannot edit notes that contain images or attachments.
- `python3` without the Xcode Command Line Tools (or Homebrew python3) opens a GUI install dialog
  and fails, which nobody sees from the gateway. Install them first.
- If Notes.app is waiting on the Automation permission prompt, `osascript` hangs; the helper
  times out after 60 s. Ask the user to allow access on the Mac.

## Verification

```bash
python3 ${HERMES_SKILL_DIR}/scripts/add_note.py --title "Hermes test" --body "ok" && memo notes -nc
```

The new "Hermes test" note appears in the list and in Notes.app.
