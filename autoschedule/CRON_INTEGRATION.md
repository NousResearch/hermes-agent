# AutoSchedule → cron integration — design note (PROPOSED, NOT IMPLEMENTED)

Status: recommendation only. No production cron code was touched in this
iteration. Grounded in the actual seams below (queried 2026-11-30 against
`cron/jobs.py` and `cron/job_definition.py` at commit 8fc0374447).

## Goal

Run AutoSchedule's discovery→planning cycles as ordinary scheduled work inside
the existing cron system, so an operator enables it with config instead of a new
daemon — the module stays a library; cron owns execution, delivery, retries and
observability.

## Seam inventory (verified)

1. **Script job** — `cron.jobs.create_job(prompt=None, script=<abs .py>, schedule=<cron>, no_agent=True, ...)`:
   a `no_agent` script job whose stdout is delivered verbatim. No agent turn, no
   tool surface, no prompt. This is the minimal-risk seam.
2. **Shipped job definitions** — `cron.job_definition.import_job_definitions(shipped={...})`:
   how built-in jobs (e.g. the Morning briefing) ship and merge. The
   distribution-grade path, but it lands in the repo's shipped catalog (reviewed
   code, conformance tests) — heavier than a local installer command.
3. **Per-job knobs already available** — `paused`/`paused_reason`, `enabled_toolsets=[]`,
   `workdir`, `deliver`, `timezone`, `grace_minutes`, `catch_up`, budgets via
   `cron` config. Everything needed for a safe default exists; nothing new is
   required in the cron subsystem.

## Recommended shape (phase 1)

- New module `autoschedule/run_cycle.py`: `python -m autoschedule.run_cycle --dry-run`
  → discovers, normalizes, prioritizes, plans; prints a compact report
  (counts, top priorities, blocked-by-missing-skills). `--dry-run` prints and
  exits; without it, enqueues into the home-relative durable queue
  (`hermes_subpath`-backed jobs.db) and returns.
- Small installer helper (CLI or function): creates ONE cron job via
  `create_job(script=..., no_agent=True, schedule=config.scan_interval, paused=True,
  enabled_toolsets=[], deliver=<operator home>)`. The job ships PAUSED: turning
  on AutoSchedule is an explicit operator action (repo policy for new
  scheduled work).
- Execution stays behind AutoSchedule's own gates: `ExecutionConfig`
  (`allow_shell`/`allow_git_write`/`allow_deployment`, all default-false),
  verification blocking (a red suite fails the job), budget caps.
- Config: reuse `AutoScheduleConfig.enabled` + `mode` (already in
  `autoschedule/config/schema.py`); the cycle script no-ops when disabled.

## Phase 2 (later, out of scope here)

- Handoff of planned jobs to real execution: harness adapters instead of the
  current plan-only path, with the verification engine as the accept gate.
- Kanban/task bridge instead of cron-delivered text reports.

## Risks and mitigations

- Cron runs scripts with the profile's scope: the cycle script must resolve
  state via `hermes_subpath` (already true) and read no secrets directly.
- Discovery scans project trees: bounded by existing `max_scan_depth`,
  `file_size_limit_mb`, `excluded_dirs`; keep `scan_interval` ≥ 15 min default.
- A broken cycle script must never spam the chat: script jobs deliver stdout;
  keep stdout short and stable, failures go to the cron error path.

## Why not implement it in this iteration

The cron subsystem is 60+ modules with its own guards (ownership, delivery,
incidents). Wiring it deserves its own scoped run with the cron test suite in
the loop; this note fixes the target so that run starts with evidence, not
exploration.