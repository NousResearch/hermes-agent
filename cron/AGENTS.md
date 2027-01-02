# cron/ (+ kanban) — scheduled jobs and the multi-agent work queue

Applies on top of the root `AGENTS.md`. Long-form: `apps/docs/content/en/developer-guide/cron-internals.md`;
user docs `apps/docs/content/en/user-guide/features/cron.md`, `kanban.md`.

## Cron

`cron/jobs.py` (job store) + `cron/scheduler.py` (tick loop; `scheduler_*.py` siblings). Agents
schedule via the `cronjob_manage` tool; users via `hermes cron list|add|edit|pause|resume|run|remove` or
`/cron`. Schedules: duration (`"30m"`, `"2h"`, `"1d"`), "every" phrase (`"every 2h"`, `"every monday
9am"`), 5-field cron (`"0 9 * * *"`), ISO one-shot (`"2026-06-01T09:00:00Z"`). Per-job fields:
`skills`, `model`/`provider` overrides, `script` (pre-run data-collection script whose stdout is
injected into the prompt; `no_agent=True` makes the script the whole job; always a FILE under
`HERMES_HOME/scripts/`, never a command line — `script='echo hi'` is refused at creation), `context_from` (chain job
A's last output into job B's prompt), `workdir` (run with that directory's `AGENTS.md`/`CLAUDE.md`
loaded), `timezone` (pin the cron expression's wall clock to an IANA zone; absent = the profile's
zone), `grace_minutes` (override the catch-up window; `0` = never catch up unless `catch_up` is true, cron only),
`catch_up` (missed-run policy), multi-platform delivery.

A new per-job option is wired through every surface meant to set it: `hermes_cli/subcommands/cron.py`,
`cronjob()` with `CRONJOB_SCHEMA` + `_HANDLER_FORWARDED_ARGS`, and `web_models.CronJobCreate` with
`web_server_cron._create_cron_job_sync` (an undeclared field is dropped with a 200). `model`, `provider`
and `base_url` stay out of the model tool: per-job inference pins belong to the user. A new schedule kind
adds its distinguishing field to `tools/cronjob_consent.py::schedule_key`.

Hardening invariants — each guards a real failure; don't weaken without answering for it:
- **Inactivity watchdog** on cron agent sessions (`_cron_inactivity_seconds()`): default 600s idle,
  `HERMES_CRON_TIMEOUT` overrides, `0` = unlimited. It is idle time, not wall-clock — a stalled
  session is hard-interrupted so it cannot monopolise the scheduler, while a long-but-active job
  is never cut off. Attached scripts (pre-run or `no_agent`) are bounded separately by the script
  timeout (`_DEFAULT_SCRIPT_TIMEOUT`, 3600s).
- Grace window = half the period, clamped to 120s–2h, or the job's `grace_minutes` (floor 120s). Past it a recurring
  job runs ONE catch-up by default; `catch_up` on the job decides first, then an explicit
  `grace_minutes` skips, then `cron.catch_up_missed` (`missed_runs.py::job_catches_up`). `0` = never
  catch up, a real value, never "unset" (`0 == False`). One-shots: 120s, then skipped
  unless `catch_up`; a gateway drain extends that grace, and one due during a store outage fires once on
  recovery (`missed_runs.py::retire_expired_oneshot`).
- **A pinned `timezone` owns the whole path, not just the compute.** `compute_next_run` resolves
  *job pin → profile zone*, and every `next_run_at` write site must pass the pin (`cron/jobs.py`
  call sites, `quota_hold.plan_hold`, `unreachable_retry.will_retry`, `extra_fire.settle`); one missed site is a burst
  re-run or a skipped slot. `_evaluate_due_job` normalizes the stored instant into the JOB's zone
  and **skips `_repair_timezone_shifted_cron`** for pinned jobs — that repair is for jobs that
  follow the profile zone, and on a pinned job its wall-clock predicate reads a due occurrence as
  future and re-anchors past it (job silently never fires). Knobs live in `cron/jobs_time.py`;
  `timezone`/`grace_minutes` must stay in `job_definition.JOB_DEFINITION_FIELDS` or a profile
  distribution strips them.
- Every recurring occurrence is accounted for: `tick()` advances `next_run_at` BEFORE dispatch
  (at-most-once across a mid-run crash) and stamps `pending_slot` in the same save; a scan that
  finds the stamp with a dead owner restores the instant ONCE (`cron/occurrences.py`), the
  executions ledger's `scheduled_instant` blocks a second fire, `cron.catch_up_missed: false`
  skips past-grace misses with a logged reason. Never drop a slot silently. Code that
  skips a stamped slot on purpose (pause, edit, refusal) drops `pending_slot` in the same save, or the
  next scan restores and fires it.
- Per-home tick lock `<home>/cron/.tick.lock` prevents duplicate ticks across processes for
  that profile's store; never a `~/.hermes/...` literal.
- **The ticker also wakes at the earliest stored due instant** (`scheduler_provider.py::
  _TickPacer`). The 60s tick is phased by the second the gateway booted, so sleeping to it alone
  fires a job up to one interval late. Only instants later than the START of the pass that just
  ran count, for jobs that may fire: an older one would spin, one that came due mid-pass means
  "go again now". The extra pass leaves the regular ticks where they were (#114467) unless it ran
  into one. After fd exhaustion on a pass of either kind the regular tick moves out by the backoff
  wait and no due instant shortens that sleep (#87644). The lookup contains a malformed job as the
  due scan does.
- **Headless ticks refuse, never spawn.** `hermes cron tick` (system crontab / external scheduler)
  calls `tick(headless=True)`; `cron/scheduler_gateway_gate.py` skips agent jobs unless a
  gateway answers `ready` for the home or `HERMES_TUI_GATEWAY_URL` names one (`last_fire_error` stamped, one warning per tick, due instant
  untouched) instead of letting `run_canonical_job → connect_gateway → ensure_gateway_runtime`
  spawn an unmanaged daemon. Same policy as approvals (headless/cron = refuse). The in-process
  ticker and `hermes cron run` are not headless.
- **The ticker binds each served profile's scope for the whole tick, including pre-loop code.**
  `scheduler_provider.py::_start_multiplex` is ONE ticker iterating `profiles_to_serve()`
  sequentially under `_profile_cron_scope(home)` (home + secret scope + terminal scope) — never N
  threads (module globals race). Everything per-profile lives inside that guard: store open, lock
  path, job env construction, heartbeat and tick-error records, and the `on_session_end` flush of a
  finished job; the failure backoff (`_note_tick_failure`) is one counter for the whole cycle. The loop
  re-enumerates homes every cycle; `scheduler_thread.py::SupervisedTickerThread` only respawns that one
  thread after a crash. Why: a store opened before the scope was entered wrote a secondary profile's run
  records into the launch profile's `jobs.json`.
- **Cron ownership is not gated on `gateway.multiplex_profiles`.** That flag gates ADAPTERS; one
  host gateway process ticks EVERY profile's store either way (`run.py::_cron_tick_profile_homes`).
  Gating the tick set on it left every non-launch profile's jobs in a store no ticker visited.
- **Per-profile process assumptions are the bug class.** One process ticks N homes, so anything
  keyed on "this process's profile" is wrong: in-flight state (`_running_job_ids`,
  `_running_since`, `_running_futures`, `_running_worker_pids`, `_running_fire_owners`,
  `_interrupted_job_ids`) is keyed by `_inflight_key(job_id)` = `(home key, job id)` — two
  profiles legitimately carry a `daily-brief`; the parallel pool is keyed by home
  (`cron.max_parallel_jobs` is per profile); and the stale-code yield gate asks
  `scheduler_ownership.owns_cron_tick_for(home)` / `live_gateway_ticking(home)` instead of the
  process-global runtime-lock boolean. Public accessors (`get_running_job_ids`,
  `get_running_job_details`, `get_wedged_job_ids`) still report the host-wide union of bare job
  ids for the shutdown drain, but LIVENESS consumers (`jobs.py::_job_running_in_this_process`,
  `tools/cronjob_tools`) ask `is_job_running(job_id, home=...)` — the union made profile A's
  running `daily-brief` answer for profile B's idle one.
- **A claim is released under the key it was registered with.** The cron scope is a ContextVar:
  `try_register_running_job` runs on the ticker thread inside `_profile_cron_scope`, while the
  pool worker's `finally` sits OUTSIDE `ctx.run` and resolves the LAUNCH home. Pass the
  registering home (`release_running_job(job_id, home=...)`), or every secondary profile's claim
  leaks — the job skips a fire window until the force-release backstop sweeps it, and the drain
  sees phantom work. Never rebuild a home from a key half (`Path(key[0])`): `hermes_home_key`
  normcases, so use `_inflight_home_path`.
- **Ticked-home state is reclaimed when a home leaves the set.** `register_ticked_homes` is
  republished every cycle and reaps the departed homes' parallel pools and store state; key new
  per-home state there too, or it leaks for every home ever ticked.
- **The host gateway stands down for a profile that runs its OWN gateway.** `run.py::
  _cron_profile_gate` (the same gate `hermes_cli/web_server.py` passes) keeps the launch process
  and a per-profile gateway off one store: the tick lock stops a simultaneous double-run but not
  the race, and when the launch process wins, delivery goes through `SharedRouteAdapters`/
  fail-closed instead of that profile's live adapters. The gate compares the liveness PID against
  `os.getpid()` — this process holds the launch `gateway.pid` AND publishes every served profile
  in `served_profiles`, so a bare liveness answer would stand cron down host-wide.
- **A secondary profile borrows the routed primary per platform.** The tick, `gateway/cron_fire.py`,
  and manual `cronjob` runs (`tools/cronjob_tools.py`, all via `profile_delivery_adapters`), plus
  the restart-safe drain, build the map through `scheduler_preflight.cron_delivery_adapters` (and
  `shared_route_serves` enforces the same per-platform ownership check): a platform the profile owns
  a bot on (live or dropped, `_profile_bot_platforms`) is served by its own adapter alone, every
  other platform rides the primary only for targets a route maps here — the same boundary as
  `_is_shared_bot_satellite(profile, platform)`. Deciding from "owns any bot" left a profile with
  e.g. its own Home Assistant adapter unable to post cron output to its routed chat.
- **The restart-safe external worker boots itself.** `_launch_external_cron_worker` pins the
  checkout — and, on a PM install, the committed generation's `site-packages` — on the child's
  `PYTHONPATH` and marks it `_HERMES_CRON_WORKER_BOOT`; the child's package entry
  (`cron/__init__.py` → `cron/worker_bootstrap.py`, ahead of the `cron.jobs` import — `-m
  cron.scheduler` runs the package first) then runs PM's `activate_dependencies`, which
  leases the committed generation for the worker's lifetime, runs its `.pth` files and
  activates it before the first third-party import. A generation built for another Python is
  instead dropped from the path: a venv worker keeps its own packages, PM's store Python
  refuses. A failed activation is fatal: the worker exits before its ownership ack (a reported
  dispatch failure) rather than run on an unleased
  generation the collector may delete. The worker's `__main__` imports `hermes_bootstrap`
  (`finish_worker_boot`) and runs `run_agent`'s interrupted-pull recovery before it reads the
  payload, and only then drops the marker: a source-update relaunch (`-I`, no `PYTHONPATH`) or a
  post-restore re-exec must replay the whole worker, never land after the ack with the payload
  gone and no dependency boot.
- Cron sets `skip_memory=False`; toolset restrictions hide memory tools, not stored context or
  providers. It skips background review and loads project files only with a workdir.
- Cron execution has its own session. Eligible continuable deliveries may mirror or seed the
  reply-facing conversation: origin, origin-less home fallback, user-written bare-platform home,
  or opted-in explicit targets. `all` expansions do not gain home mirror eligibility. Mirrored
  briefs are labelled user rows appended at once; the consecutive-user merge keeps roles valid.
- The gateway's ticker covers local Desktop. Only a Desktop-owned `serve` backend
  (`process_identity.is_desktop_owned_backend`: the SSH remote spawn) runs its own, and it skips homes a
  gateway ticks. `HERMES_DESKTOP=1` alone proves nothing: child shells inherit it.
- Background `delegate_task` is process-local; work that must survive restarts is a cron job or a
  `terminal(background=True, notify_on_complete=True)` process.

## Kanban (multi-agent work queue)

Durable SQLite-backed board letting multiple profiles/workers collaborate. Users: `hermes kanban
<verb>`; dispatcher-spawned workers use a dedicated `kanban_*` toolset so their schema footprint is
zero outside a kanban task (footprint ladder rung 3).

- **CLI:** `hermes_cli/kanban.py` facade + `kanban_*.py` siblings (`db`, `db_connect`, `db_dispatch`,
  `db_notify`, `db_graph` (task initialization and decomposition), ...). Verbs are declared in
  `kanban_parser.py`; dispatch must accept aliases (`list` and `ls`).
- **Toolset:** `tools/kanban_tools.py` — `kanban_show, kanban_complete, kanban_request_review,
  kanban_request_changes, kanban_block, kanban_schedule, kanban_heartbeat, kanban_comment,
  kanban_create, kanban_link,
  kanban_attach, kanban_attach_url, kanban_attachments`; platforms whose saved selection enables
  `kanban` (`hermes tools enable kanban --platform <p>`; default-off, in `CONFIGURABLE_TOOLSETS`) get
  the full set plus `kanban_list`/`kanban_unblock` for board routing. The check_fn reads the schema
  build's own selection (`tools/kanban_toolset_context.py`), never the legacy top-level `toolsets`
  key alone.
- **Dispatcher:** loop (default 60s) that reclaims stale claims, promotes ready tasks, atomically
  claims, and spawns `hermes_cli.kanban_worker_client`, which submits the task to the assignee's gateway.
  Runs **inside the gateway** (`kanban.dispatch_in_gateway: true`); the standalone systemd unit is
  deprecated. Manual entry points pass `kanban_db_dispatch.resolve_dispatch_caps()`: `dispatch_once`
  reads a missing cap as uncapped, and `max_spawn: 0` is a pause.
- **Plugin assets:** `plugins/kanban/dashboard/` (web UI) + systemd unit. `kanban_db.connect` is its
  own connection helper — do not alias it to `projects_db.connect` (a path-proximity generator did).

Isolation: **board** is the hard boundary — workers get `HERMES_KANBAN_BOARD` pinned in their env and
cannot see other boards; **tenant** is a soft namespace within a board: workers get
`HERMES_TENANT` and prefix their memory by convention; no code
enforces it. After `kanban.failure_limit` consecutive
non-success attempts on a task (default 2) the dispatcher auto-blocks it to stop spin loops; a
worker exit of 78 (`KANBAN_TERMINAL_PROVIDER_EXIT_CODE`: credential revoked, model gone) trips it on the
first attempt, sticky; 75 (`KANBAN_RATE_LIMIT_EXIT_CODE`) requeues without counting. Both come from the
turn's `failure_reason` or typed auth error (`hermes_cli/turn_exit.py`), never from error text.
Process-identity note: `kanban --preserve-cache` contains "serve" — never classify processes by argv
substring (root). Worker liveness is `(worker_pid, worker_started_at)` — the start-time fingerprint
(`gateway.status.get_process_start_time`) recorded at spawn — never bare PID existence, or a
recycled PID gets killed on reclaim.

- **Notifications leave through the task's owning profile.** Subscription rows carry it
  (`hermes_cli/kanban_db_notify.py`); `gateway/kanban_watchers_notifier.py::_adapter_for_subscription`
  delivers via that profile's own bot under its scope, and via the primary bot only when a route maps
  the chat to that profile. A row that can never deliver logs once at WARNING with the remedy, never a
  bare `continue`.
- **Worker env is an allowlist.** A worker for another profile gets the host names in
  `kanban_worker_env.py` plus its claim pins (`HERMES_HOME`, `HERMES_KANBAN_*`), never the launch
  profile's `.env`. A variable such a worker needs is added there.
- **Prompt injection sites gate on ownership, not tool access.** Tool access (`kanban_show` visible
  via a profile's toolset) and an inherited `HERMES_KANBAN_TASK` (delegate children, cron runs beside
  a worker) are not ownership. The kanban guidance (`agent_init`, `system_prompt` fallback) and the
  stop nudge resolve the task via `agent/delegation_context.py::owned_kanban_task()`; other readers
  pair their env read with `is_dispatcher_owned_worker_context()`.
- **Descendant fence is a path, not a flag.** A delegated child's Kanban marker
  (`agent/delegation_context.py::DELEGATED_CHILD_ENV_MARKER`) carries the fenced board ROOT;
  `kanban_path_is_fenced(path)` denies mutations only on the dispatcher-pinned `HERMES_KANBAN_DB`
  or under that root, so a child working against a scratch `HERMES_HOME` keeps a writable board.

## Tests

`tests/cron/`, `tests/hermes_cli/test_kanban*.py`, `tests/tools/test_kanban*.py`. Schedule parsing
and catch-up windows are pure functions — test them as data. Never assert on the verb list or
toolset size (root: no change-detectors). Time-based tests use loose bounds (≥ 2s) and event sync.
