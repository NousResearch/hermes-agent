---
title: "Rust Anything — Port code or whole apps to Rust, diff-gated; upstream-kept"
sidebar_label: "Rust Anything"
description: "Port code or whole apps to Rust, diff-gated; upstream-kept"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# Rust Anything

Port code or whole apps to Rust, diff-gated; upstream-kept.

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/software-development/rust-anything` |
| Path | `optional-skills/software-development/rust-anything` |
| Version | `1.0.0` |
| Author | erkamyaman (erkamyaman/rust-anything) |
| License | MIT |
| Platforms | linux, macos, windows |
| Tags | `rust`, `migration`, `porting`, `performance`, `pyo3`, `profiling`, `rewrite`, `cli` |
| Related skills | [`python-debugpy`](../../optional/software-development/software-development-python-debugpy.md), [`systematic-debugging`](../../bundled/software-development/software-development-systematic-debugging.md), [`test-driven-development`](../../bundled/software-development/software-development-test-driven-development.md) |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# rust-anything (upstream-maintained)

> **Catalog stub.** This entry is maintained upstream at
> [erkamyaman/rust-anything](https://github.com/erkamyaman/rust-anything)
> (MIT). `hermes skills install official/software-development/rust-anything`
> pulls the current `skills/rust-anything/` (SKILL.md, `whole-app.md`,
> `new-app.md` and one `languages/<lang>.md` per source language) live from
> that repo, quarantined and scanned like any hub install, so this directory
> holds only the catalog metadata.

rust-anything moves code to Rust one unit at a time and only switches a unit
on once it is proven identical. Its CLI profiles a real workload, bridges the
hot function (PyO3, napi and friends), records generated and real calls,
writes a crate stub plus a `TASK.md`; the agent writes the Rust; `diff`
replays every recorded case, `gate` runs fmt, clippy, tests, an unsafe/API
check and a size budget, and `bench` must not show a slowdown. The same loop
scales from one hot function (`rust-anything go -- <command>`) to a whole
CLI, HTTP server or library lifted to a standalone Rust binary, and to new
CLI apps written spec-first. TypeScript/JavaScript, Python, Go, Ruby, Java,
Kotlin, C, PHP, C#, PowerShell and Swift sources are supported.

## When to Use

- "Rewrite / port / migrate this to Rust", "plan a Rust migration".
- "Make this slow script faster" when one CPU-bound function dominates.
- "Build a new command-line tool in Rust" with user-approved test cases.

## Prerequisites

- The CLI: `npm install -g rust-anything` (prebuilt binary) or
  `cargo install rust-anything`; `rust-anything doctor` lists what is missing
  and prints each fix. Upstream releases often, so put `rust-anything
  --version` in the report.
- Rust via rustup with `rustfmt` and `clippy` (`gate` runs both).
- The original app's own runtime (Python 3, Node, ...).
- No account and no telemetry (upstream `docs/privacy.md`); Cargo and the
  package managers fetch dependencies when a port builds.

## Notes for Hermes users

- The agent drives the loop with the `terminal` tool and writes
  `src/port.rs` itself; the CLI's `--agent` flag hands the port to another
  agent process and is not needed.
- `go` / `enable` edit the user's source module to route calls through the
  Rust build; `rust-anything disable <crate>` restores the original.
- Recorded cases hold real arguments and outputs from the workload: record
  against sanitized input when the app touches private data.
- Related optional skill `fast-anything` makes slow code faster, usually without
  changing its language; rust-anything moves a function or a whole app to Rust.

## Verification

`go` prints `diff: N/N cases match`, `gate passed`, the `bench` ratio, and
`switched on`; a wrong port stops at the diff line and the source stays
untouched. Report those lines plus the program's own output before and after.
