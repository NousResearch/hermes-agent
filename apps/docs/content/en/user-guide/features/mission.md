---
sidebar_position: 13
title: "Mission (Persistent Missions)"
description: "Run a goal continuously until put to sleep: an executor/evaluator session pair supervised without a scheduler"
---

# Mission — Persistent Missions [#mission--persistent-missions]

A persistent mission runs a goal continuously until it is put to sleep: an
**executor** session does the work across headless resume-cycles and can
swarm subagents; an **evaluator** session on a separate profile owns the
goal — it decomposes the goal into checkpoints, refines instructions,
redirects drift, re-verifies evidence with its own terminal, and detects
done. A **supervisor** state machine keeps both alive.

There is no scheduler involved: the supervisor reacts to process exits, file
changes and stalls only. Wall-clock appears solely in the stall watchdog and
per-cycle run budgets.

## Quick start [#quick-start]

```bash
# 1. create the mission (a NEW dated dir under ~/plans/YYYY-MM/ per init)
hermes mission init ship-the-thing --title "Ship the thing"

# 2. fill the charter: Goal / Constraints / Acceptance criteria / Done means
$EDITOR ~/plans/<month>/<...>_ship-the-thing/goal.md

# 3. one-time: the evaluator profile (cloned so providers carry over)
hermes profile create mission-evaluator --clone

# 4. start (default spine: systemd — reboot-proof, auto-restart)
hermes mission start ~/plans/<month>/<...>_ship-the-thing

# 5. steer; read at the next cycle boundary
hermes mission inbox ~/plans/<month>/<...>_ship-the-thing "prioritize X"

# 6. watch
hermes mission status  ~/plans/<month>/<...>_ship-the-thing
tail -f ~/plans/<month>/<...>_ship-the-thing/run/supervisor.log

# 7. put to sleep (clean drain at the cycle boundary)
hermes mission sleep   ~/plans/<month>/<...>_ship-the-thing
```

## The file protocol [#the-file-protocol]

Everything durable lives in the mission directory — sessions are disposable,
files are the state:

| Path | Owner | Content |
|---|---|---|
| `goal.md` | human | charter: constraints are hard rules for both roles |
| `plan.md` | evaluator | checkpoints, each with a verifiable acceptance command |
| `status.md` | executor | journal + in-cycle heartbeats (keeps the stall watchdog fed) |
| `log.md` | both | append-only history |
| `directives/NNNN-*.md` | evaluator | verdicts + instructions, numbered and append-only |
| `INBOX.md` | human | steering; acknowledged every cycle |
| `run/` | supervisor | `state.json`, `spine.json`, `SLEEP`/`PAUSE` flags, `ESCALATION.md`, per-run `logs/`, `supervisor.log` |
| `artifacts/` + `INDEX.md` | executor + swarm | worker outputs, indexed |

### Verdicts [#verdicts]

| Verdict | Effect |
|---|---|
| `CONTINUE` / `REDIRECT` | next executor cycle (instructions carry the refinement) |
| `GOAL_MET` | evaluator verified every criterion itself → sleep, clean exit |
| `ESCALATE` / `BLOCKED` | `run/ESCALATION.md` + pause + desktop notification; answer in `INBOX.md`, then `hermes mission resume <dir>` |

A verdict only counts when it is fresh: the evaluator must write the new
numbered directive during the run it is judging. Missing, stale, unknown or
conflicting verdicts are treated as evaluator failures — a mission halts
rather than continuing on an ambiguous instruction.

## Failure behavior [#failure-behavior]

| Failure | Response |
|---|---|
| executor cycle crash | evaluator crash-review → retry / redirect / escalate |
| 3 consecutive crashes | pause + escalation + notification |
| stall (status.md silent past `stall_minutes` while the executor lives) | watchdog kill, then pause for manual resume |
| evaluator failure | 2 attempts, then pause + escalation (a mission halts without instructions — fail-safe) |
| reboot / supervisor death | the systemd spine restarts everything; state is rebuilt from `run/state.json`; a pending evaluation runs before the next cycle; the executor session resumes by id |

## Tunables [#tunables]

`run/state.json` keys — `stall_minutes`, `eval_run_budget_seconds`,
`evaluator_profile` — are live-editable by you or the evaluator; the
supervisor merges disk edits before every save and re-reads them before
every cycle. CLI flags on `start` are applied to disk before the supervisor
loads. An interrupted turn never continues automatically: any stop by
signal (watchdog stall, hard timeout, an external kill, the gateway) leaves
the session's settlement unconfirmed, so the supervisor pauses durably with
an escalation; answer in `INBOX.md` and `hermes mission resume <dir>`. The
resume records the acknowledgement and queues an INBOX evaluation, which
may retune `stall_minutes` itself when the stall
shows the threshold is wrong for the mission's real cycle length.

`max_turns` and `run_budget_seconds` are frozen at executor-session creation
(the gateway rejects changed values on resume): they apply when a mission
starts its first cycle, and to a fresh session if the old one dies.

## Spines [#spines]

- **systemd** (default): user unit, `Restart=on-failure`; survives reboots
  when lingering is enabled; sleep leaves the unit inactive.
- **daemon**: detached process with a pidfile; simplest, no dependencies.
- **tmux**: supervisor inside an attachable session; live view, no reboot
  survival.

`hermes mission start <dir> --spine daemon|tmux` picks a different spine;
`hermes mission supervise <dir>` runs the supervisor in the foreground (what
the spines wrap).

Supervision requires a POSIX OS (advisory locks); the file verbs
(`init`, `inbox`, `status`, `sleep`, `pause`, `resume`, `list`) work
everywhere. `status` reads files only; its liveness probe depends on the
recorded spine (a systemd probe reports `unknown` where `systemctl` is
unavailable).

## Safety [#safety]

Executor cycles run with filesystem checkpoints enabled (rollback via
`/rollback`-style snapshots). Approval bypass (`--yolo`) is off by default
and frozen into the session's creation policy: it applies when a new
executor session is bootstrapped and cannot be flipped on a live session;
enable it only with intent. The executor prompt forbids irreversible
actions without an explicit authorizing directive, and the evaluator
escalates to the human rather than deciding outside the goal's envelope.
