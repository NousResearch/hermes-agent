---
title: "Data Checksum Seal — Seal folders with SHA-256 sums and verify copies"
sidebar_label: "Data Checksum Seal"
description: "Seal folders with SHA-256 sums and verify copies"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# Data Checksum Seal

Seal folders with SHA-256 sums and verify copies.

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/data-science/data-checksum-seal` |
| Path | `optional-skills/data-science/data-checksum-seal` |
| Version | `0.1.0` |
| Author | Anthony Meier (Different Breed Labs) |
| License | Apache-2.0 |
| Platforms | linux, macos, windows |
| Tags | `integrity`, `sha256`, `sealing`, `verification`, `read-only` |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# Data Checksum Seal Skill

Seals a folder of finished outputs with a `SHA256SUMS` manifest plus a
companion byte and line-count manifest, verifies a sealed folder for changes,
and proves a destination copy identical to its source. It only checks; it never
moves, copies, transfers, repairs, or regenerates files between hosts.

## When to Use

- When a folder of finished outputs must be sealed with a `SHA256SUMS` file.
- When a sealed folder must be checked for changes.
- When a copy or mirror must be proven identical before anyone calls it safe.
- When exact byte counts and line counts must be recorded for a handoff.

Do not use it to move, copy, or transfer files between hosts (this skill only
checks); to repair or rewrite an existing `SHA256SUMS` in place (revisions go
into a new `_r2` folder or a new sums name); to open or hash denylisted secret
files; or to decide whether content is safe to publish.

## Prerequisites

- Python 3.11 or newer, standard library only (`hashlib`, `os`, `json`,
  `argparse`). No third-party packages and no GNU coreutils are required.
- GNU coreutils `sha256sum` is optional: when it is installed, `copy_verify.py`
  and `seal_bundle.py --cross-check` add it as an extra independent check.

Read-only default: inputs are opened read-only. Every output is a brand-new
file written by the `.tmp` plus atomic no-clobber rule; an existing
`SHA256SUMS` or manifest is never overwritten (exit 4). Denylisted files
(including CLI-supplied `--sums-name`, `--manifest`, and `--exclude-file`
paths) are refused by path before any bytes are read (exit 6 unless explicitly
excluded during sealing).

## How to Run

Invoke each script through the `terminal` tool. The skill is installed as
`skills/data-science/data-checksum-seal` under the Hermes home, and
`${HERMES_SKILL_DIR}` expands to that directory:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 python3 -B "${HERMES_SKILL_DIR}/scripts/seal_bundle.py" --bundle <dir> [--sums-name SHA256SUMS] [--exclude <glob>]... [--exclude-file <path>] [--line-count-ext .md,.txt,.jsonl,.csv,.tsv,.json,.log] [--cross-check] [--receipt-dir <dir>] [--dry-run]
PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 python3 -B "${HERMES_SKILL_DIR}/scripts/verify_bundle.py" --bundle <dir> [--sums-name SHA256SUMS] [--manifest <json>] [--expect-sums-sha256 <hex>] [--allow-unlisted]
PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 python3 -B "${HERMES_SKILL_DIR}/scripts/copy_verify.py" --source <dir> --destination <dir> [--sums-name SHA256SUMS] [--receipt-dir <dir>]
```

On Windows use `python` instead of `python3` and set the environment variables
with the shell's own syntax.

## Quick Reference

| Script | Purpose | Writes |
|---|---|---|
| `seal_bundle.py` | Write manifests and `SHA256SUMS` for a folder | New files only |
| `verify_bundle.py` | Check a sealed folder for changes | Nothing |
| `copy_verify.py` | Prove a destination copy matches its sealed source | Receipt only |

- Exit 0 sealed / verified / copy verified; 1 internal; 2 usage, malformed
  manifest, symbolic link during sealing, or unusable denylist; 3 verification
  failure (`HASH_MISMATCH`, `MISSING`, `BYTE_COUNT_MISMATCH`,
  `LINE_COUNT_MISMATCH`, `SYMLINK_REFUSED`, unlisted file, source/destination
  mismatch, or sums hash different from expectation); 4 no-clobber; 6 refused
  (missing bundle or denylisted file present).
- `SHA256SUMS` lines are `<64-hex>  <relative-path>`, two spaces, LF endings,
  byte-order (`LC_ALL=C`) sorted by path, never listing itself. Paths are
  always relative and use forward slashes.
- The seal receipt carries `sums_sha256`, the SHA-256 of the `SHA256SUMS`
  file itself, which the handoff report must record.
- Receipts carry UTC timestamps (`started_utc`, `finished_utc`,
  `finished_utc_iso`).
- Fail closed: if `references/denylist.json` is missing, unreadable, not valid
  JSON, has no `patterns` key, or `patterns` is not a list of non-empty
  strings, every script of this skill prints a JSON error receipt with
  exit_code 2 and exits 2 before opening any input; it never falls back to
  an empty denylist.

## Procedure

1. Seal the finished folder with `seal_bundle.py --cross-check`.
2. Record `sums_sha256` in the handoff report or journal.
3. After any copy or move, run `copy_verify.py` against the sealed source and
   destination.
4. Before consuming a sealed folder later, run `verify_bundle.py` with
   `--expect-sums-sha256`.

## Pitfalls

- `SHA256SUMS` never lists itself; listing itself would make verification
  impossible.
- Symbolic links (files or directories) inside a bundle are refused rather
  than followed silently across sealing, verification, and copy verification.
- File names containing newlines, carriage returns, or backslashes are refused
  because `SHA256SUMS` is line-oriented.
- `--dry-run` never creates `--receipt-dir` or writes any file.

## Verification

- `seal_bundle.py` then `verify_bundle.py` returns `N/N OK` with exit 0.
- Flipping one byte in a sealed file makes `verify_bundle.py` return exit 3
  with `HASH_MISMATCH`.
- An unlisted file returns exit 3 unless `--allow-unlisted` is passed;
  `copy_verify.py` rejects unlisted destination files and source tampering.
- Re-running `seal_bundle.py` on an already-sealed folder returns exit 4 and
  leaves the original `SHA256SUMS` untouched.
