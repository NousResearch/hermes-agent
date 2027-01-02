---
title: "Weekly Review Planning — Weekly reset: commitments, stalled work, next-week plan"
sidebar_label: "Weekly Review Planning"
description: "Weekly reset: commitments, stalled work, next-week plan"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# Weekly Review Planning

Weekly reset: commitments, stalled work, next-week plan.

## Skill metadata

| | |
|---|---|
| Source | Bundled (installed by default) |
| Path | `skills/productivity/weekly-review-planning` |
| Version | `0.1.0` |
| Author | Ben Barclay (benbarclay), Hermes Agent |
| License | MIT |
| Platforms | linux, macos, windows |
| Tags | `Weekly-Review`, `Planning`, `Tasks`, `Calendar`, `Productivity` |
| Related skills | [`obsidian`](../../bundled/note-taking/note-taking-obsidian.md), [`email-inbox-triage`](../../bundled/email/email-email-inbox-triage.md) |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# Weekly Review and Planning

Run a bounded weekly reset across the user's chosen systems. This is a concrete recurring task, not a generic productivity methodology — the `weekly-review` Automation Blueprint schedules it as a cron job.

## When to Use

- "Run my weekly review."
- "What did I commit to and what is slipping?"
- "Plan next week from my calendar, tasks, and notes."
- "Find stale projects and waiting items."
- A cron tick fires for a scheduled weekly review.

Don't use for: daily briefs or single-inbox triage (`email-inbox-triage`).

## Procedure

### 1. Set systems and window

Confirm timezone, review period, planning horizon, authoritative task/project store, calendars, inboxes, and allowed writes. Default to recommendations/drafts, not mutations. Done when source-of-truth conflicts have a declared winner.

### 2. Review calendar evidence

Use the hosted Google Calendar/Outlook connector or the optional `google-workspace` skill. Inspect the completed week for meetings and commitments, then the next 1-2 weeks for deadlines, travel, preparation, and capacity. Capture follow-ups implied by past events and conflicts ahead. Done when both retrospective and horizon are covered.

### 3. Clear capture inboxes

Review the task inbox, notes (`obsidian`, Notion), flagged email (`email-inbox-triage` owns thread-level triage), and other declared capture points. Convert each item to next action, project, waiting, scheduled, someday, reference, archive, or delete proposal. Do not mutate until scope is approved. Done when remaining unprocessed items are counted and stated.

### 4. Reconcile active projects

For each project identify desired outcome, next action, owner, deadline, blocker, last meaningful activity, and source link. Flag projects with no next action, missed dates, duplicate records, or contradictory status. Done when every active project is actionable or explicitly paused.

### 4a. Reconcile budgets with the status (when a budget workbook is in scope)

Write the selected tasks (each with the workbook's `project_id`) to JSON with `write_file`, ask the user for the date the workbook figures describe, then run with `terminal`:

```bash
python scripts/project_status.py --workbook budget.xlsx --sheet Budget \
  --tasks tasks.json --as-of 2026-12-11   # .csv needs no extra packages
```

`.xlsx` needs `openpyxl`. On private-only work use only an interpreter that already has it (`python -c "import openpyxl"` succeeds) and never run a provisioning command: the microsoft-office Prerequisites block may download packages (`hermes pm environment`, or `pip install` in a sandbox), which is an unplanned network call. If no installed interpreter imports `openpyxl`, ask the user to save the sheet as `.csv` instead. Otherwise load the microsoft-office skill with `skill_view`, run its Prerequisites block in `terminal` to set `$PY`, and run the script with `"$PY"`; never `pip install` or build a venv yourself. Column names default to `Project ID`, `Project`, `Planned`, `Actual` (`--id-col` etc. to override). The script runs offline and joins on the exact project ID only; tasks with no or unknown IDs come back under `unmatched_tasks`, and duplicated IDs under `duplicate_project_ids`. A blank, non-numeric or uncalculated actual stays `unknown` with a reason. Use its `status_draft` verbatim, or quote its figures and cell references exactly; never round, infer, or fill an unknown. Done when every budget sentence in the review names its cell and the as-of date.

**Private-only work:** when the user marks the projects private, read the session's model endpoint with `hermes config get model.base_url` and pass it as `--private-only --route-base-url <url>`. Exit code 3 means the route is not on this machine or a private network (an unset key is never local): stop and tell the user; do not summarise the workbook through that route. If this session's model was switched with `/model`, the config value is not the live route: stop and ask.

### 5. Review waiting and commitments

Find promises made by the user and items owed by others. Propose follow-ups with dates and channels. Do not infer that silence means completion. Done when each waiting item has an owner and next review/follow-up date.

### 6. Build a capacity-aware plan

Estimate fixed calendar load and select a small set of weekly outcomes plus near-term next actions. Rank by consequence, deadline, dependency, and effort; do not fill every free hour. Done when the plan fits actual capacity and names deferred work.

### 7. Apply approved updates

Update tasks/projects, create calendar holds, archive processed items, and draft follow-ups only as approved. Read every changed record back from the provider. Done when verified writes match the review summary.

## Output Shape

1. Wins and completed commitments
2. Overdue or at risk
3. Waiting/follow-ups
4. Stalled or ambiguous projects
5. Next week's outcomes and calendar constraints
6. Proposed updates awaiting approval
7. Coverage gaps

## Pitfalls

- Planning from tasks without calendar capacity.
- Carrying every unfinished item forward as high priority.
- Marking projects active with no next action.
- Silently deleting or rescheduling personal commitments.
- Treating silence from others as completion.
- Matching budget rows by project name: similar names (`Website Redesign` vs `Website Redesign Phase 2`) are different projects.
- Writing a status amount from memory or a model's estimate instead of the cited cell.

## Verification

- [ ] Both the completed week and the planning horizon were covered, or gaps are stated.
- [ ] Every stalled/waiting flag traces to a specific record, event, or thread.
- [ ] No task, event, or note was mutated without approval; approved writes were read back.
- [ ] The plan names what was deferred, not just what was chosen.
- [ ] Every budget figure in the status matches its cited cell and as-of date; unknown actuals are stated as unknown.
