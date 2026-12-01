# AutoSchedule → cron integration — design note (PHASE 1 IMPLEMENTED)

Status: phase 1 (below) is implemented and test-covered: `run_cycle.py` with
`--dry-run`/`--install`/`--status`, the PAUSED-job installer
(`tests/autoschedule/test_cron_install.py`, 5/5), and the cycle→tick execution
path behind the mode + ExecutionConfig gates. No production cron job is
ACTIVE — the installed job ships paused until an operator enables it explicitly.
Design grounded in the seams below (queried 2026-11-30 against `cron/jobs.py`
and `cron/job_definition.py` at commit 8fc0374447).

## Operator surface (added with phase 1)

- `python -m autoschedule.run_cycle --status` — read-only queue counts (fixed
  width, diff-able) plus the next runnable job exactly as `get_next_job()` would
  hand it to the tick. This is what a phase-1 monitor (or a human) reads; it
  consults no gate and writes nothing.
- `python -m autoschedule.run_cycle --jobs [--limit N]` — read-only job rows
  (all statuses) with the durable error collapsed to one line: the answer to
  "why is a job blocked", which counts alone cannot give.
- `python -m autoschedule.run_cycle --health` — the repo's own quality gates
  over THIS package (ruff check, ruff format, the `ty` type-gate) as one
  three-state verdict: [PASS] ran-and-clean, [FAIL] ran-and-red,
  [UNAVAILABLE] the tool is absent in the invoking interpreter. Unavailable
  stays non-green and exits non-zero (unverified ≠ green) but no longer reads
  as a code failure — a monitor chasing a nonexistent code bug is worse than
  no monitor. The argv a monitor job runs comes from
  `autoschedule.health.monitor_command()` — the doc and the job share that
  string instead of transcribing it.

## Phase-1 monitor (available, install stays an operator action)

The monitor is a SECOND cron job (script job, same seam as the cycle) whose
stdout is the health verdict and whose non-zero exit feeds the cron error path.
The docstring's one-job contract stays: a monitor job is created only when the
operator decides to, with the argv from `monitor_command()` and the same PAUSED
default — installing scheduled work is an operator action, not a side effect of
developing the feature.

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

## Phase 1 (implemented; each bullet verified by tests)

- `autoschedule/run_cycle.py` — `--dry-run` previews (plan without queue
  writes); without it the cycle enqueues into the home-relative durable queue
  (`hermes_subpath`-backed jobs.db) and prints the compact report. A failed
  cycle exits non-zero so the cron error path sees it.
- Installer — `python -m autoschedule.run_cycle --install` creates ONE cron job
  via `create_job(script=..., no_agent=True, schedule=config.scan_interval,
  paused=True, enabled_toolsets=[], deliver=<operator home>)`. Ships PAUSED:
  enabling scheduled autonomous work stays an explicit operator action. Covered
  by `tests/autoschedule/test_cron_install.py` (5/5).
- Execution stays behind AutoSchedule's own gates: the `mode` switch
  (`planning_only` executes nothing) plus `ExecutionConfig`
  (`allow_shell`/`allow_git_write`/`allow_deployment`, all default-false),
  verification blocking (a red suite fails the job), budget caps.
- Config: `AutoScheduleConfig.enabled` + `mode`; the cycle script no-ops when
  disabled. The per-tick execution, verification and recovery path is wired
  into the scheduler and covered by the autoschedule suite.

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

## Historical note — why phase 1 started as a recommendation

The first pass of this note deliberately shipped as a recommendation only: the
cron subsystem is 60+ modules with its own guards (ownership, delivery,
incidents), and wiring it deserved its own scoped run with the cron test suite
in the loop. That run happened afterwards; phase 1 above is its result, kept
here so the seam evidence (queried 2026-11-30) stays with the implementation.
