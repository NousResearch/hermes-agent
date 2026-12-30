---
name: mission-mode
description: "Run persistent missions: an executor session does the work, an evaluator session owns the goal, a supervisor keeps both alive — no scheduler."
version: 1.0.0
author: Hermes Agent + Teknium
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [Automation, Missions, Evaluator, Executor, systemd, Long-Running]
    related_skills: [hermes-agent, codex]
---

# Mission mode

Run a goal continuously until it is done or put to sleep: an **executor**
session works in headless resume-cycles (and can swarm subagents), an
**evaluator** session on a separate profile owns the goal — decomposing it
into checkpoints, re-verifying evidence with its own terminal, and issuing
numbered directives — and a **supervisor** state machine keeps both alive
with no scheduler: it reacts to process exits, file changes and stalls.

Full reference: `hermes mission --help` and the user-guide "Mission" page.

## When to use

- A goal that needs many hours of unattended work in verifiable steps.
- Work you want periodically re-verified by a fresh-context session rather
  than one long drifting conversation.
- Long missions that must survive crashes, reboots and session loss with
  zero lost context (all durable state is files in the mission directory).

## Quick start

```bash
hermes mission init ship-the-thing --title "Ship the thing"
$EDITOR ~/plans/<month>/<...>_ship-the-thing/goal.md   # charter: constraints,
                                                       # acceptance criteria
hermes profile create mission-evaluator --clone        # once per machine
hermes mission start ~/plans/<month>/<...>_ship-the-thing
hermes mission inbox <dir> "prioritize X"              # steer at boundaries
hermes mission status <dir>
```

## Operating rules

- Write acceptance criteria that a terminal command can verify — the
  evaluator re-runs them itself before believing any checkpoint.
- `goal.md` Constraints are hard rules for BOTH roles; put resource limits
  (VM sizes, one heavy lane at a time) there so the evaluator enforces them.
- Verdicts fail closed: missing, stale or conflicting evaluator output halts
  the mission rather than continuing.
- `sleep` drains cleanly at the cycle boundary; `wake` restarts the exact
  recorded spine configuration.
- The default systemd spine survives reboots (enable lingering once:
  `loginctl enable-linger`).

## Steering a live mission

`hermes mission inbox <dir> "text"` for guidance; `pause`/`resume` for a
hard hold (INBOX is processed on resume); `sleep`/`wake` to stop and restart
cleanly; `run/supervisor.log` and `status.md` to see what is happening.
