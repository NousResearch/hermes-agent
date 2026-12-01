# autoschedule

Autonomous planning→execution for project work: discover tasks in a project,
normalize/dedupe/prioritize them, plan executable jobs, and — behind explicit
gates — execute, verify and recover them.

The package is self-contained (stdlib only; no new runtime dependencies) and
resolves all state through the ACTIVE Hermes home (`autoschedule/paths.py`,
`hermes_subpath`), never a bare `expanduser()`.

## Pipeline

    discovery/        project + task discovery (TODO markers, planning files,
                      git analysis) → normalization + dedup
    intelligence/     prioritization, capability/skill resolution, harness and
                      model routing, per-home workload capacity
    scheduling/       job planning (plans carry gated command steps), the
                      durable queue (SQLite, per-home), and the scheduler tick
    execution/        gated execution (list commands, timeouts, project-root
                      pinned) + the one-job-per-tick runner
    verification/     checks per completed job; blocking unless configuration
                      says otherwise (fail-closed)
    recovery/         failure analysis → recovery decision → action (retry or
                      escalate), persisted
    api/, dashboard/  reserved surfaces (currently empty)

## CLI

    python -m autoschedule.run_cycle --dry-run     # plan, print, queue untouched
    python -m autoschedule.run_cycle               # one cycle; enqueue + report
    python -m autoschedule.run_cycle --status      # read-only queue overview
    python -m autoschedule.run_cycle --jobs [--limit N]  # read-only job rows + errors
    python -m autoschedule.run_cycle --health            # the quality gates, one verdict
    python -m autoschedule.run_cycle --install     # create the PAUSED cron job

Example `--status` output (real queue of a home with pending work):

    autoschedule queue: /home/x/.hermes/profiles/atlas-operator/autoschedule/jobs.db
      pending   : 7
      queued    : 0
      retrying  : 1
      running   : 0
      blocked   : 6
      completed : 0
      failed    : 2
      next runnable: job_e926c8641bc2 (task task_41ae7129158d, priority 19.0)

A failed cycle exits non-zero (cron error path sees it); a cycle while
AutoSchedule is disabled by config is a silent no-op (exit 0).

`--jobs` answers the question counts cannot: WHY is a job blocked? It lists the
recent rows (all statuses, priority first) with the job's durable error
collapsed to one line. On this home the six blocked jobs read
`No available agents with required skills` — the capacity condition, not a
data defect.

`--health` runs the repo's own gates over THIS package (ruff check, ruff
format, the `ty` type-gate) and returns one verdict in THREE states:
[PASS] the gate ran and the code is fine, [FAIL] the gate ran and the code is
red, [UNAVAILABLE] the gate could not run in the invoking interpreter at all
(no ruff/ty there). An unavailable gate is deliberately still not green — an
unverified check must never read as fine — and still exits non-zero, so the
monitor keeps failing loudly; it just no longer claims the code is broken.
Runner failures (timeout, OS error) isolate to their own gate, never the whole
report.

## Gates (all fail-closed by default)

- `mode`: `planning_only` executes nothing (no execution boundary consulted);
  `autonomous_with_approval` / `fully_autonomous` unlock the tick path.
- `ExecutionConfig`: `allow_shell`, `allow_network`, `allow_git_write`,
  `allow_deployment` — all default `False`; commands are list form, timeout-
  bounded, pinned to the project root. One ungranted gate refuses the job.
- Verification: a completed job re-runs its checks (pytest/lint/type-check as
  configured); a failed BLOCKING check fails the job.

## Tests

    scripts/run_tests.sh tests/autoschedule/                            # 69 tests, 13 files
    scripts/run_tests.sh tests/autoschedule/ tests/cron/test_jobs.py    # 182 tests, 14 files

## Design note

`CRON_INTEGRATION.md` — how the cycle runs as ordinary scheduled work (one
PAUSED cron script job, ship-status of phase 1, verified seams).