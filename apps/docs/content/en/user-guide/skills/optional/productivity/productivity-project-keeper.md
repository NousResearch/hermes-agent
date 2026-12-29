---
title: "Project Keeper — Create, file and index Hermes Projects as work appears"
sidebar_label: "Project Keeper"
description: "Create, file and index Hermes Projects as work appears"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# Project Keeper

Create, file and index Hermes Projects as work appears.

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/productivity/project-keeper` |
| Path | `optional-skills/productivity/project-keeper` |
| Version | `1.0.0` |
| Author | mphinance |
| License | MIT |
| Platforms | linux, macos |
| Tags | `Projects`, `Organization`, `Workspace`, `Productivity`, `Index` |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# Project Keeper Skill

Skills are how an agent remembers how to do a thing. Projects are how it remembers what it is doing.
This skill makes projects as automatic as skills: the agent creates one when work turns into a
project, files that work inside it, and keeps one card per project current. It builds on the native
`hermes project` registry and does not replace it. It does not manage tasks (use a kanban board)
and it does not move or delete existing folders.

A project here is a folder with a `PROJECT.md` card, registered as a native Hermes Project so it
shows up in `hermes project list` and in the Desktop sidebar.

## When to Use

Create a project, without asking first, as soon as one of these is true:

- The work has a name the user has used twice, or it will plainly outlive this session.
- You are about to write a third file for the same thing.
- A cron job, a delegated task or a handoff belongs to it.
- The user says "project", "track this", "let's build" or "ongoing".

Also use it when the user asks what is in progress, where something was put, or to file loose work.

Do not create a project for a one-shot answer, a single lookup or a single draft. Run `list` first:
if an existing project fits, use it. A duplicate project is worse than none.

## Prerequisites

- The `hermes` CLI on `PATH` (or `HERMES_BIN` set to it). The helper calls `hermes project create`.
- Python 3.9 or newer. No packages to install.
- The helper acts on the profile that `HERMES_HOME` names, the same one the session runs in.
  Profiles on one host share `<root>/projects.db`; the helper lists only the projects attached to
  the current profile, as `hermes project list` does. Slugs are unique across all of them, so a new
  slug may get a `-2` suffix. It opens the database read-only and writes through the CLI.

## How to Run

Invoke the helper through the `terminal` tool:

```bash
python3 ~/.hermes/skills/productivity/project-keeper/scripts/project_keeper.py list
```

New projects are created under `<HERMES_HOME>/projects/<slug>/`. Pass `--root DIR` before the
subcommand to keep them somewhere else. The index is `PROJECTS.md` in that root. It also lists this
profile's projects that live elsewhere (an adopted repo, for one), with their absolute path.

## Quick Reference

| Command | Effect |
|---|---|
| `list` | Rebuild `PROJECTS.md`, print status, slug, last touched and next step |
| `new "Name" --goal "one sentence"` | Folder, card and native registration. Safe to repeat. Prints `slug=` and `id=` |
| `adopt PATH [--name NAME]` | Register an existing folder or repo in place. Prints `slug=` and `id=` (the native project id) |
| `log SLUG "what changed"` | Append a dated line to the card |
| `status SLUG active\|paused\|done` | Set the card status. `done` archives the native project |
| `sweep` | Register every unfiled folder in the root |
| `sweep --sandbox` | Same, for a Docker terminal's `/workspace`, run from the host. Its index covers that folder only |

A `/workspace/...` path given to `new` or `adopt` also finds a project registered under its host
path, by trailing segments (`workspace/foo`), then by folder name. It prints `found:` with the
registered path and writes no card and registers nothing. If several projects match, it lists them
and stops. This needs the script to run where the project store is readable.

## Procedure

1. Run `list`. Pick the existing project that fits, or go to step 2.
2. Create it: `new "Name" --goal "one sentence saying what done looks like"`. Tell the user in one
   line that you did, with the folder path.
3. Read the card with `read_file` before working. It beats your memory of the last session.
4. Put every file for this work inside the project folder. Code that already lives in a repo stays
   there: use `adopt` on the repo, do not copy it.
5. When you stop, run `log SLUG "what changed"`, then use `patch` to set `next:` in the card's
   frontmatter to the single next step. If you cannot name it, write what is blocking.
6. Shipped or abandoned: `status SLUG done`. Waiting on someone for days: `status SLUG paused`.
7. If the project needs a task board, bind one: `hermes project bind-board SLUG BOARD`.

When the user asks what is going on, answer from `list`: active projects first, each with its next
step. Do not rebuild the list from memory.

### Profiles with a container terminal

A session whose terminal runs in a container cannot reach the `hermes` CLI, so it cannot register
anything. Give that agent one rule instead (for example in its memory): every thing it builds gets
its own folder directly under `/workspace`. Then schedule this on the host, with `HERMES_HOME` set
to that profile's home:

```bash
python3 ~/.hermes/skills/productivity/project-keeper/scripts/project_keeper.py sweep --sandbox
```

The sweep is plain file and CLI work, with no model call, so a cron entry or a systemd timer every
few minutes costs nothing.

The workspace is `<sandbox dir>/docker/<task id>/workspace`; the newest non-empty one is swept. The
sandbox dir is `<HERMES_HOME>/sandboxes`. If you moved it (`TERMINAL_SANDBOX_DIR`, or `sandbox_dir`
under `terminal` in `config.yaml`), set `TERMINAL_SANDBOX_DIR` in the scheduled job too. Pass
`--root DIR` before `sweep` to name a workspace yourself.

## Pitfalls

- An empty folder is not registered. `sweep` waits until it holds a file.
- An existing `PROJECT.md` is never overwritten. Delete the card yourself to regenerate it.
- Folders a container wrote as another user may not be writable from the host. The sweep still
  registers them and skips the card.
- A symlinked `PROJECT.md` or `PROJECTS.md` is never written through, and `sweep --sandbox` skips
  symlinked folders: a container must not be able to point the host at other files.
- `status SLUG done` archives the native project and keeps the folder. Nothing is deleted.
- Cards get pasted and read aloud. Keep secrets, tokens and private messages out of them.
- `PROJECTS.md` is regenerated on every `list`, `new`, `adopt`, `status` and `sweep`. Edit the cards, not the index.

## Verification

```bash
python3 ~/.hermes/skills/productivity/project-keeper/scripts/project_keeper.py list
```

It prints one line per project, or `no projects yet`.
