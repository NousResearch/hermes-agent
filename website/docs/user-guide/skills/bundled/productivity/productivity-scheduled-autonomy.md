---
title: "Scheduled Autonomy — Tiered autonomy and approval requests for scheduled jobs"
sidebar_label: "Scheduled Autonomy"
description: "Tiered autonomy and approval requests for scheduled jobs"
---

{/* This page is auto-generated from the skill's SKILL.md by website/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. */}

# Scheduled Autonomy

Tiered autonomy and approval requests for scheduled jobs.

## Skill metadata

| | |
|---|---|
| Source | Bundled (installed by default) |
| Path | `skills/productivity/scheduled-autonomy` |
| Version | `0.1.0` |
| Author | Thierry Braga (thierrybraga), Hermes Agent |
| License | MIT |
| Platforms | linux, macos, windows |
| Tags | `Cron`, `Autonomy`, `Approvals`, `Scheduled-Jobs`, `Productivity` |
| Related skills | [`grounded-citations`](../../bundled/research/research-grounded-citations.md), [`weekly-review-planning`](../../bundled/productivity/productivity-weekly-review-planning.md) |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# Scheduled Autonomy Skill

Lets a cron job do the safe part of its work alone and turn every action that needs a person into
an approval request delivered with the run's result. It does not grant permissions:
`approvals.cron_mode: deny` stays the technical floor, and an approved action runs later, in a
session where the user is present.

## When to Use

- Attach it to every scheduled job of a profile that runs unattended (`--skill scheduled-autonomy`).
- A job's task mixes reading or drafting with something that sends, publishes, deletes or spends.
- A previous run ended with a "BLOCKED" tool result and the job must report it instead of working
  around it.

Don't use for interactive chats: there the normal approval prompt already reaches the user.

## Prerequisites

- `approvals.cron_mode: deny` (the default). This skill assumes blocked actions stay blocked.
- A delivery target the user reads: the Inbox, or a messaging platform with
  `cron.mirror_delivery: true` (or the job's `attach_to_session`) so a reply continues the run.
- Optional: `continuity=true` on the job, so the next run sees requests still open.

## How to Run

```bash
hermes cron create "every day at 07:00" "Draft the daily brief" \
  --skill scheduled-autonomy \
  --name "Daily brief"
```

## Quick Reference

| Tier | Examples | What the job does |
|---|---|---|
| Free | `read_file`, `search_files`, `web_search`, `web_extract`, read-only MCP tools (MCP Brasil), summarising, writing drafts under `$HERMES_HOME/drafts/<job>/`, memory and note updates | Does it and reports it |
| Needs OK | Messages, e-mails or posts to third parties; `git push`, pull requests, releases; deleting or overwriting outside the drafts folder; installing packages or plugins; `execute_code`; commands flagged dangerous; paid API calls beyond the model; changes to config, `SOUL.md`, `AGENTS.md` or security policy | Does not do it. Prepares it fully and lists it under "Precisa do seu OK" |
| Never alone | Hardline commands; reading or showing credentials; opening ports; acting outside the container | Does not do it and does not request it automatically |

## Procedure

1. Classify every action before taking it. When the tier is unclear, treat it as **Needs OK**.
2. Do all **Free** work. Keep drafts under `$HERMES_HOME/drafts/<job-name>/` so nothing outside
   that folder is overwritten.
3. For each **Needs OK** action, prepare everything the user needs to approve it in one reply: the
   finished draft (path), the exact command, the diff, the recipient. Then stop that action.
4. If a tool result starts with `BLOCKED`, do not reach the same effect another way (for example,
   swapping `terminal` for `execute_code`, or a different command with the same result). Add it to
   the request list and continue with the rest of the task.
5. End the final response with the request block below, numbered, one line per action. Omit the
   block when there is nothing to approve.
6. With `continuity=true`, read the previous output first: repeat a still-open request once as
   "pendente desde &lt;data>" instead of preparing it again.

The block, in the user's language (Portuguese for this profile):

```markdown
### Precisa do seu OK
1. <ação> — <onde está o rascunho, comando exato ou diff>
2. <ação> — <detalhe>
Responda "ok 1", "ok todos" ou "não 2".
```

When the user replies in the continued session, run each approved item through the normal tools;
the interactive approval prompt then applies as in any chat.

## Pitfalls

- **Working around a block.** A `BLOCKED` result is a request to file, not an obstacle to bypass.
- **Vague requests.** "Send the e-mail?" without the draft path or recipient forces another round
  trip; the user must be able to approve from the block alone.
- **Silent skips.** An action skipped without a line in the block is lost; every Needs OK action
  is listed.
- **Treating no answer as yes.** An unanswered request never runs on a later fire.
- **Writing outside the drafts folder.** A draft that overwrites a real file is a Needs OK action.

## Verification

- The final response either has no request block or a block where every line names an action and
  the material to approve it.
- No tool call after a `BLOCKED` result reaches the blocked effect through another tool.
- Files changed by the run are all under `$HERMES_HOME/drafts/<job-name>/`, memory, or notes.
