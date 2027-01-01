---
title: "Kanban Ticket System — Use when tracking work on Hermes Kanban as a ticket system"
sidebar_label: "Kanban Ticket System"
description: "Use when tracking work on Hermes Kanban as a ticket system"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# Kanban Ticket System

Use when tracking work on Hermes Kanban as a ticket system.

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/productivity/kanban-ticket-system` |
| Path | `optional-skills/productivity/kanban-ticket-system` |
| Version | `1.0.0` |
| Author | Jay Lucas (AtariCondition), Hermes Agent |
| License | MIT |
| Platforms | linux, macos |
| Tags | `kanban`, `tickets`, `issue-tracking`, `automation`, `hermes-agent` |
| Related skills | [`hermes-agent`](../../bundled/autonomous-ai-agents/autonomous-ai-agents-hermes-agent.md) |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# Kanban as a ticket system

Turns Hermes Kanban from "a place tasks sometimes go" into the automatic log of all work and a
ticket queue that answers back:

- every piece of work gets a card when it starts, and a Done card with a summary when it ends;
- a human comment on a card becomes action — a 5-minute monitor-script cron turns a comment on a
  `blocked` card into an `unblock` (a worker wakes and replies on the card), and reopens a `done`
  card when the comment actually asks for something. Zero LLM cost while nothing changed;
- a nightly sweep backfills work that happened without a card, prunes cards that a later decision
  superseded, and reports a short digest.

## When to use

- A user wants tickets, an issue tracker, or agent follow-through on a Kanban board.
- Work gets done in chat with nothing recorded, or comments on cards are being ignored.
- Setting up a fresh Hermes Kanban board to be the single record.

## The rules

1. **Card at start, card at finish.** Start in-chat work by making sure a card exists on the right
   board (create one if the user did not). Finish by completing it with a summary carrying three
   things: outcome, steps taken (what changed, where), verification. Details go in the body or a
   comment; the condensed result goes in `--result`/`--summary`; artifact paths in `--metadata` JSON.
2. **Backfill missed work the safe way.** Create with `--initial-status blocked` and complete in the
   same command chain — `complete` accepts `blocked`, and a card that never touched `ready` cannot
   be claimed by the dispatcher between the two calls. (Creating it `ready` races the dispatcher:
   it claims within seconds and `complete` fails with "a live worker is running it"; recover with
   `complete <id> --force`.)
3. **`ready` is live.** The gateway dispatcher claims a `ready` card within about a minute and spawns
   a worker on the assignee profile. Capture ideas for later as `--triage` or `--initial-status
   blocked`, never default status. `triage` is not an inert parking lot either: the specifier can
   rewrite a card into parent + subtask cards that do get dispatched. Move a card to `ready` only
   when the work is meant to run now.
4. **A human comment is an instruction and an approval for the action it names.** When a session
   reads a card with a human comment, act on it; the watcher (below) unblocks or reopens so a worker
   does. Agent authors (`default`, `hermes`, `auto-decomposer`, …) never trigger anything.
5. **Done vs cancelled.** `complete` = the work happened. To cancel, comment the reason, then
   `archive` — never `promote` a card just to close it (`ready` is live; a worker runs the cancelled
   task). Fold any still-valid requirement into a surviving card first.
6. **Boards are areas, not projects.** One board per durable area (personal ops, configuration,
   media…); a project gets cards with a `[Project]` title prefix and a body `**Project:**` line. Pass
   `--board <slug>` on every CLI/tool call once more than one board exists — the tool default is the
   active board, and a wrong-board create succeeds silently.
7. **Stale-card guard.** Before `unblock` or `promote` on a card 14+ days old, read its newest comment
   for a `SUPERSEDED BY …` line. No line and the work looks obsolete -> comment the reason and
   fold/archive instead. The nightly sweep writes those lines.
8. **The assignee is a profile, not a person.** `--assignee default` (or another Hermes profile) is
   the executing agent. Put the human owner in the card body (`**Owner:**`), not in the assignee.

Command-level traps (flag order, parent-edge direction, archiving the last child of a parent,
lock-proneness) are collected in `references/cli-operations.md`. Read it before scripting any board
changes.

## Automations

### 1. Comment -> action watcher (the ticket queue)

5-minute cron on the monitor-script pattern: the script prints one deterministic line per
non-archived card (`board|task_id|status|comment_count|last_comment_id|title`); the scheduler runs
the agent only when that snapshot changes, so idle ticks cost nothing.

Install:
- copy `scripts/kanban_activity_monitor.py` to the Hermes `scripts/` dir (sibling of `cron/`, e.g.
  `~/.hermes/scripts/` or `/opt/data/scripts/`) and `scripts/kanban_reopen.py` alongside it;
- `hermes cron create "*/5 * * * *" --name kanban-activity-watch --monitor-script
  kanban_activity_monitor.py --deliver local --timezone UTC` and paste the prompt from
  `references/cron-prompts.md` (watcher section). `--monitor-script` cannot be combined with
  `--no-agent`.

The watcher is a watcher only: it unblocks and reopens, never completes, edits, archives, comments
or creates. It returns `[SILENT]` when it took no action. Approval: creating this cron and its
auto-unblock behavior is a system change — put it to the user as a vote first.

### 2. Nightly sweep

Once a day (a quiet hour for the user), an agent run audits the last 24 hours of sessions (exclude
cron sessions), backfills Done cards for completed work and Triage cards for open loops, runs the
staleness/supersede pass over `todo`/`blocked` cards 14+ days old, and reports a &lt;=10-line digest to
wherever the user reads summaries. Prompt and exact steps: `references/cron-prompts.md` (sweep
section). Check for an existing sweep job before creating another one.

### 3. Reopening a done card

`hermes kanban` has no reopen verb (`unblock` handles `blocked`/`scheduled` only). Run
`<hermes-venv>/python scripts/kanban_reopen.py <board> <task_id> "<reason>"` — it mirrors the
dashboard's status write (status -> `ready`, or `todo` while parents are open, descendants re-gated,
`recompute_ready` so the dispatcher wakes a worker). Needs the Hermes venv interpreter so
`hermes_cli` imports; the script adds common Hermes roots to `sys.path`.
The watcher calls it only when a human comment on a `done` card actually asks for something; an
acknowledgement ("thanks", "noted") is not reopened.

## Card bodies

Done card (past tense — a worker reading it later must not redo it):

```
**Project:** <project> / <area>
**Outcome:** <what is now true>
**Completed:** <YYYY-MM-DD>

## Steps taken
1. <what changed, where>

## Verification
<what was actually checked, and the result>

## Where results live
- <file paths, URLs, services>
```

Open/triage card: Outcome, Next action, Blocker / why it is open, and (when the card can be
dispatched) its Mode line.

## Worker guardrails (optional, recommended)

Dispatched workers only see the card body plus their system prompt — not the chat where a
constraint was spoken. Write constraints where the worker reads them:

- First body line: `**Mode:** plan-only` (research/notes/answers only) or `**Mode:** build —
  allowed: <what>`. No Mode line = plan-only. Ideas default to plan-only.
- Unattended runs do low-risk work only; before downloads, installs, paid APIs, asset generation,
  anything outward, or writing outside the card workspace, the worker calls
  `kanban_block(kind="needs_input")` with the exact question.
- No scope invention: a plan-only card stays a plan; anything discovered becomes a comment, not a
  build.
- Pin cheap models on grunt-work cards (`--model` + `--provider`); a worker otherwise runs the
  assignee profile's main model. Leave design/hard cards unpinned.

## Files

- `references/cli-operations.md` — CLI flags, board scoping, safe-edit patterns, archive/cancel
  order, parent-edge direction, notification behavior.
- `references/cron-prompts.md` — watcher and sweep prompts, ready to adapt.
- `scripts/kanban_activity_monitor.py` — deterministic snapshot for the monitor-script cron.
- `scripts/kanban_reopen.py` — reopen helper (no CLI verb exists).

## Verification

- After any board write: `hermes kanban --board <slug> list` (and `--status archived --json` for
  archives) and confirm counts/titles — a wrong-board create is silent.
- After enabling the watcher: wait for one tick and read the job's newest output; baseline run must
  print the "armed" line, and an unchanged board must produce no agent run.
- A user watching the Webapp/Desktop must refresh: the view does not live-push CLI edits.
