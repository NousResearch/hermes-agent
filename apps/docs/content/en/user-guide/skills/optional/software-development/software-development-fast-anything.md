---
title: "Fast Anything — Port hot functions to Rust, replay-verified; upstream-kept"
sidebar_label: "Fast Anything"
description: "Port hot functions to Rust, replay-verified; upstream-kept"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# Fast Anything

Port hot functions to Rust, replay-verified; upstream-kept.

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/software-development/fast-anything` |
| Path | `optional-skills/software-development/fast-anything` |
| Version | `1.0.0` |
| Author | EL4CTEO (EL4CTEO/fast-anything) |
| License | MIT OR Apache-2.0 |
| Platforms | linux, macos, windows |
| Tags | `performance`, `profiling`, `rust`, `pyo3`, `optimization`, `python`, `node`, `hot-path`, `benchmark` |
| Related skills | [`python-debugpy`](../../optional/software-development/software-development-python-debugpy.md), [`systematic-debugging`](../../bundled/software-development/software-development-systematic-debugging.md), [`test-driven-development`](../../bundled/software-development/software-development-test-driven-development.md) |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# fast-anything (upstream-maintained)

> **Catalog stub.** This entry is maintained upstream at
> [EL4CTEO/fast-anything](https://github.com/EL4CTEO/fast-anything)
> (MIT or Apache-2.0). `hermes skills install official/software-development/fast-anything`
> pulls the current `skills/fast-anything/SKILL.md` live from that repo
> (quarantined and scanned like any hub install), so this directory holds only
> the catalog metadata.

fast-anything speeds up a slow app without a rewrite. Its CLI profiles a real
workload and ranks the functions worth porting, records up to 500 real calls to
the chosen one, and generates a Rust crate stub plus a `TASK.md`. The agent
writes the Rust; `verify` builds it in release mode and replays every recorded
call (plus held-out, edge-case and derived inputs) against the original, and
only a passing port can be `enable`d. Enabling appends a marked swap block to
the original module, so `disable` (or `FAST_ANYTHING_DISABLE=1`) restores the
original code path. Python, Node/TypeScript, Ruby, Java, Kotlin, Go, PHP,
C/C++, C#, R and PowerShell apps are supported.

## When to Use

- "Make this Python/Node script faster", "what's the hot path?", "rewrite the
  slow part in Rust".
- A CPU-bound pure function dominates a profile (parsing, scoring, string
  distance, numeric loops).

Not for I/O-bound code, code using randomness or globals, or functions defined
in the entry script: the scan marks those `✗` with the reason.

## Prerequisites

- Rust 1.85+ (`cargo`) to port, verify and enable; `scan` works without it.
- The app's own runtime (Python 3.10+, Node, ...).
- The CLI: `cargo install --locked fast-anything` (or
  `npm i -g @el4cteo/fast-anything`); upstream releases often, so put
  `fast-anything --version` in the report. `fast-anything doctor` lists what is
  installed. The CLI makes no network calls of its own.

## Hermes notes

- Run the loop with the `terminal` tool from the project root: `scan -- <the
  command the user runs>`, `port <id>`, write `src/lib.rs` (or `src/port.rs`)
  per `TASK.md`, `verify <id>`, `enable <id>`, `bench`.
- `port` writes recorded argument/return values into `.fast/ports/<id>/`. When
  the workload touches private data, record with a sanitized input.
- `enable` edits the user's source file (an appended, marked block). Say so,
  and give the undo command with the speedup.
- Ignore the CLI's `--agent claude|codex` handoff and its "Have your coding
  agent follow TASK.md" line: in Hermes the current agent writes the Rust.
- `read_file` the generated `src/lib.rs` before `write_file` replaces it
  (Hermes refuses to overwrite a file it has not read).
- A helper marked `✗ nested function` is ported by porting its enclosing
  function. Python `str.lower()` maps to Rust `str::to_lowercase()`, not
  per-character lowercasing.
- `verify` checks single calls; also run the app before and after `enable` and
  diff the whole output (scan keeps the original run in `.fast/app.log`).

## Verification

`fast-anything verify <id>` prints `N/N calls give the same result` and the
per-call speedup; `fast-anything bench` prints the end-to-end ratio (median of
5 rotated rounds with an A/A noise figure). Report both, plus the program's own
output before and after.
