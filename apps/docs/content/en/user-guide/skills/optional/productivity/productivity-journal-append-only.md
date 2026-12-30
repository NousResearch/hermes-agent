---
title: "Journal Append Only — Append dated journal entries without rewriting prior text"
sidebar_label: "Journal Append Only"
description: "Append dated journal entries without rewriting prior text"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# Journal Append Only

Append dated journal entries without rewriting prior text.

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/productivity/journal-append-only` |
| Path | `optional-skills/productivity/journal-append-only` |
| Version | `0.1.0` |
| Author | Anthony Meier (Different Breed Labs) |
| License | Apache-2.0 |
| Platforms | linux, macos, windows |
| Tags | `journal`, `append-only`, `provenance`, `backup`, `markdown` |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# Journal Append Only Skill

Adds a new dated entry to a canonical Markdown journal by backing it up with a
pure-Python exclusive-create copy, appending strictly at the end, and proving
prefix preservation with a chunked byte comparison. The only change ever made
to the log is adding bytes at its end. Corrections are new dated entries that
point to the original line or section; prior text is never rewritten.

## When to Use

- To add a new dated entry to a canonical journal.
- To record a receipt from another skill in a journal.
- To add a correction as a new dated entry.
- To check that a journal still begins with the bytes of an earlier backup.

Do not use it to edit, rewrite, reorder, or delete earlier entries; to fix a
typo in place; to append to a sealed file (a revision belongs in a new file);
or to write to a journal not designated append-only.

## Prerequisites

- Python 3.11 or newer, standard library only. Backups, the backup identity
  check, and the prefix check are pure Python, so no GNU coreutils are needed
  on Linux, macOS, or Windows.
- The bundled secret-scan rule set in `references/` and the bundled scanner
  `scripts/preflight_scan.py` for the entry scan.

Read-only default for earlier text: backups and forensic copies are created
only as brand-new files with an exclusive create (`O_CREAT | O_EXCL`) and are
never overwritten or deleted by the skill. Both the log and the entry file are
checked against the denylist before opening; the entry is read once into an
immutable snapshot that is scanned, appended, and hashed. A log listed in a
`SHA256SUMS` in its folder (text or binary mode, with or without `./`) is
refused with exit 6.

## How to Run

Invoke each script through the `terminal` tool. The skill is installed as
`skills/productivity/journal-append-only` under the Hermes home, and
`${HERMES_SKILL_DIR}` expands to that directory:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 python3 -B "${HERMES_SKILL_DIR}/scripts/journal_append.py" --log <path> --entry-file <path> [--backup-dir <dir>] [--profile internal-backup|public-publish] [--receipt-dir <dir>] [--dry-run]
PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 python3 -B "${HERMES_SKILL_DIR}/scripts/journal_check.py" --log <path> --backup <path> [--receipt-dir <dir>]
PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 python3 -B "${HERMES_SKILL_DIR}/scripts/preflight_scan.py" <entry-file> --profile internal-backup|public-publish
```

On Windows use `python` instead of `python3` and set the environment variables
with the shell's own syntax.

## Quick Reference

| Script | Purpose |
|---|---|
| `journal_append.py` | Scan, back up, append one dated entry, check the prefix |
| `journal_check.py` | Read-only check that a log still starts with a backup |
| `preflight_scan.py` | Secret and public-safety scan of files |

- Exit 0 appended and prefix check passed; 1 internal; 2 usage, undated entry,
  or unusable denylist; 3 prefix mismatch (forensic copy created, backups
  preserved, escalation required); 4 backup or receipt exists (checked before
  mutation); 5 log did not grow; 6 refused (missing/denylisted log, denylisted
  entry, or sealed log). Scanner exit codes 2/3 pass through with
  `stage: "append"` and `stage_note: "entry_scan"` so the caller can tell
  them apart.
- The entry's first line must start with an ISO-8601 calendar date
  (`YYYY-MM-DD`), optionally followed by a time and any time zone, for example
  `2026-12-22`, `2026-12-22T16:20:00Z`, or `2026-12-22 11:20 AM ET (UTC-5)`.
  No particular time zone is required.
- Receipt carries backup path, backup_n, orig_bytes, new_bytes, new_lines,
  new_sha256, entry_sha256, prefix_check, and forensic_copy, with UTC
  timestamps (`started_utc`, `finished_utc`, `finished_utc_iso`).
- Fail closed: if `references/denylist.json` is missing, unreadable, not valid
  JSON, has no `patterns` key, or `patterns` is not a list of non-empty
  strings, every script of this skill prints a JSON error receipt with
  exit_code 2 and exits 2 before opening any input; it never falls back to
  an empty denylist.

## Procedure

1. Prepare the entry file whose first line starts with an ISO-8601 date.
2. Run `journal_append.py`; it scans, backs up, appends, and checks.
3. On exit 3, stop; keep backups and the forensic copy; escalate.

## Pitfalls

- The backup is created with an exclusive create, so an existing backup is
  never overwritten; the script also checks the backup is byte-identical to
  the log before appending.
- When `--receipt-dir` is supplied, the destination is validated and reserved
  before the journal is mutated so a collision or bad directory never leaves
  a committed append without a receipt.
- A non-empty log without a trailing newline receives one newline before the
  entry; an empty (0-byte) log receives the entry bytes directly.
- `--dry-run` never creates the backup directory or the receipt directory.
- Never retry blindly after a prefix mismatch.

## Verification

- First append creates `.pre-append1` and exits 0; second creates
  `.pre-append2`, proving monotonic numbering.
- An existing next-numbered backup or receipt collision gives exit 4 without
  modifying the log.
- An undated entry is refused with exit 2; a fake `hf_` token in the entry is
  refused by the scan and the log is unchanged.
- `--dry-run` leaves the folder listing unchanged.
