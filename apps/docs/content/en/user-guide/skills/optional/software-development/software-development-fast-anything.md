---
title: "Fast Anything — Profile a slow app and test speedups in private copies"
sidebar_label: "Fast Anything"
description: "Profile a slow app and test speedups in private copies"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# Fast Anything

Profile a slow app and test speedups in private copies.

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/software-development/fast-anything` |
| Path | `optional-skills/software-development/fast-anything` |
| Version | `1.0.0` |
| Author | EL4CTEO (EL4CTEO/fast-anything) |
| License | MIT OR Apache-2.0 |
| Platforms | linux, macos, windows |
| Tags | `performance`, `profiling`, `optimization`, `benchmark`, `mcp`, `python`, `node`, `memory`, `hot-path` |
| Related skills | [`python-debugpy`](../../optional/software-development/software-development-python-debugpy.md), [`systematic-debugging`](../../bundled/software-development/software-development-systematic-debugging.md), [`test-driven-development`](../../bundled/software-development/software-development-test-driven-development.md) |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# fast-anything (upstream-maintained)

> **Catalog stub.** This entry is maintained upstream at
> [EL4CTEO/fast-anything](https://github.com/EL4CTEO/fast-anything)
> (MIT or Apache-2.0). `hermes skills install official/software-development/fast-anything`
> pulls the current `skills/fast-anything/` folder live from that repo
> (quarantined and scanned like any hub install), so this directory holds only
> the catalog metadata and these setup notes.

fast-anything finds out why a program is slow and proves whether a change
helps. It profiles a command you already run, tries edits in a private copy of
the project, and compares each one with the original: repeated timings against
a noise control, peak memory, program output and your tests. Your files change
only when you ask for the winning edit to be applied, and an applied edit can
be undone. Most fixes stay in the same language; porting one function to Rust,
C++ or another compiled language is a separate, requested step.

The skill is a short router. The work happens in the **fast-anything MCP
server**, which you add yourself. Without it the skill has no tools to call.

## When to Use

- "Why is this script slow?", "make this command faster", "did my patch help?".
- Checking CPU, memory, I/O, leaks or build size of a repeatable command.

Not for commands that need live credentials or write to real services: the
private copy protects project files, but the command still runs as your user.

## Prerequisites

1. Node.js 24.14+ and Git, plus the app's own runtime. The prebuilt Linux
   binaries need glibc 2.39 or newer (Debian 13, Ubuntu 24.04); on an older
   system build from source.
2. The CLI, 4.5 or newer: `npm install --global @el4cteo/fast-anything`, then
   `fast-anything doctor`.
3. The MCP server, tied to one project for as long as it runs:

   ```bash
   hermes mcp add fast-anything -- fast-anything mcp --cwd /absolute/path/to/project
   ```

   To work on another project, add a second server under another name with its
   own `--cwd`.
4. Optional but recommended: the guides the skill refers to. They are separate
   skills, and this entry does not install them.

   ```bash
   hermes skills install EL4CTEO/fast-anything/skills/fast-optimize
   hermes skills install EL4CTEO/fast-anything/skills/fast-verify
   hermes skills install EL4CTEO/fast-anything/skills/fast-resources
   hermes skills install EL4CTEO/fast-anything/skills/fast-profile
   ```

   If you skip this, the server offers the same files as MCP resources, for
   example `fast-anything://skills/fast-optimize/SKILL.md`.

## How to Use

Name the skill, the exact command, the tests and a time budget:

> Use fast-anything. Make `python3 report.py` faster without changing its
> output. Tests: `python3 -m unittest`. Budget 300 seconds. Show me the diff
> before you apply it.

The usual path is `fast_diagnose` (profile and rank), `fast_verify` with the
edit (private trial), `fast_verify` with `confirm: true` and the attempt ID
(second measurement), then `fast_apply` once you agree. `fast_undo` with the
session ID reverses it.

## Notes for Hermes users

- A faster edit can still be rejected for using more memory. That is a result,
  not a failure: the agent can revise the edit and verify again.
- Session data (source copies, command output, recorded arguments) is kept in
  `.fast-anything` in your home folder, or in `FAST_ANYTHING_HOME`. Use
  synthetic input when the program handles private data.
- Upstream releases often and the install follows its default branch, so put
  `fast-anything --version` in any report.

## Verification

`hermes mcp test fast-anything` lists 15 `fast_*` tools. A finished run reports
the before and after times with an interval, the output and test checks, and the
session ID needed to undo.
