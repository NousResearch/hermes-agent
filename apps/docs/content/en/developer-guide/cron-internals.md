---
sidebar_position: 11
title: "Cron Internals"
description: "How Hermes stores, schedules, edits, pauses, skill-loads, and delivers cron jobs"
---

# Cron Internals

The cron subsystem provides scheduled task execution — from simple one-shot delays to recurring cron-expression jobs with skill injection and cross-platform delivery.

## Key Files

| File | Purpose |
|------|---------|
| `cron/jobs.py` | Job model, storage, atomic read/write to `jobs.json` |
| `cron/jobs_time.py` | Per-job `timezone` / `grace_minutes` knobs: validation, tolerant reads, due-scan zone |
| `cron/scheduler.py` | Scheduler loop — due-job detection, execution, repeat tracking |
| `tools/cronjob_tools.py` | Model-facing `cronjob_manage` tool registration and handler |
| `gateway/run.py` | Gateway integration — cron ticking in the long-running loop |
| `hermes_cli/cron.py` | CLI `hermes cron` subcommands |

## Scheduling Model

Four schedule formats are supported:

| Format | Example | Behavior |
|--------|---------|----------|
| **Relative delay** | `30m`, `2h`, `1d` | One-shot, fires after the specified duration |
| **Interval** | `every 2h`, `every 30m` | Recurring, fires at regular intervals |
| **Cron expression** | `0 9 * * *` | Standard 5-field cron syntax (minute, hour, day, month, weekday) |
| **ISO timestamp** | `2025-01-15T09:00:00` | One-shot, fires at the exact time |

The model-facing surface is a single `cronjob_manage` tool with action-style operations: `create`, `list`, `update`, `pause`, `resume`, `run`, `remove`.

## Per-job timezone

`compute_next_run(schedule, last_run_at, *, timezone=...)` resolves the zone as *job pin → agent
`timezone` → base offset*, and **every** caller that advances `next_run_at` passes the job's pin
(the advance sites, the claim path, resume/re-arm, the recovery paths, and the quota/unreachable
planners). One missed site shows up as a burst re-run or a skipped slot, because the stored instant
and the expression would be interpreted in different zones.

The dispatch path needs the pin just as much as the compute does. `_evaluate_due_job` builds its
`_DueJob` with `_ensure_aware(raw, zone_for_job(job))`, which gives every downstream predicate the
job's clock; a job with a pinned zone **skips `_repair_timezone_shifted_cron` entirely**. That
repair exists for jobs that FOLLOW the agent zone across a zone change: for a pinned job its
stored offset legitimately differs from the agent's, and the repair's wall-clock comparison
(`_stored_wall_clock_is_future`) then reads a due occurrence as still-in-the-future and re-anchors
to the next one — the job silently never fires. This is why a fix to `compute_next_run` alone is
not enough.

`timezone` and `grace_minutes` are top-level record fields (not inside `schedule`), validated by
`jobs_time.normalize_*` at both the create and update door. A corrupt persisted value degrades to
the agent zone with one warning per value — the 60s scan must not die on one bad record. No
migration is needed: the keys simply do not exist in older stores, and every reader uses `.get()`.

## Job Storage

Jobs are stored in `~/.hermes/cron/jobs.json` with atomic write semantics (write to temp file, then rename). Each job record contains:

```json
{
  "id": "a1b2c3d4e5f6",
  "name": "Daily briefing",
  "prompt": "Summarize today's AI news and funding rounds",
  "schedule": {
    "kind": "cron",
    "expr": "0 9 * * *",
    "display": "0 9 * * *"
  },
  "skills": ["ai-funding-daily-report"],
  "deliver": "telegram:-1001234567890",
  "repeat": {
    "times": null,
    "completed": 42
  },
  "state": "scheduled",
  "enabled": true,
  "next_run_at": "2025-01-16T09:00:00Z",
  "last_run_at": "2025-01-15T09:00:00Z",
  "last_status": "ok",
  "created_at": "2025-01-01T00:00:00Z",
  "model": null,
  "provider": null,
  "script": null
}
```

### `last_status` literals

`last_status` is written by `cron.jobs.mark_job_run` when a run finishes and, for a
queued delivery, rewritten once by the delivery write-back below. Every renderer
(`hermes cron list`/`doctor`, the `cronjob_manage` tool, the web dashboard badge, the
Desktop routine inspector) maps each literal explicitly — a consumer must never test
`== "ok"` for "the user got their result":

| Literal | Meaning | Detail field |
|---------|---------|--------------|
| `ok` | Agent run succeeded and (if targeted) delivery was confirmed | — |
| `delivery_queued` | Agent run succeeded; its send was handed to the durable delivery queue and has not settled yet (transitional) | `last_delivery_queued` |
| `error` | Agent run failed | `last_error` |
| `delivery_failed` | Agent run succeeded, but the output never reached its target | `last_delivery_error` (`last_error` is `null`) |
| `blocked_config` | Pre-dispatch validation refused to burn a run | `last_error` |

### Queued delivery lifecycle and write-back

An agent run with a delivery target and an `execution_id` does not send inline: it
hands the content to `cron/delivery_queue.py` (the agent's `cron/deliveries.db`,
keyed by `execution_id`) and books `last_status = "delivery_queued"` with ledger
`delivery_outcome = "queued"`. A gateway's housekeeping tick drains the queue through
its live adapters (`scheduler.drain_delivery_queue`); each row is claimed at most once
(`pending → delivering → delivered | failed | suppressed`). A row whose claiming gateway
died mid-send is fenced `unknown` and never retried.

`cron/delivery_outcome.py::settle_queued_delivery` then writes the terminal outcome
back onto the run that queued it:

| Queue row | Ledger `delivery_outcome` | Job `last_status` / `last_delivery_error` |
|---|---|---|
| `delivered` | `delivered` | `ok` / `null` |
| `suppressed` | `suppressed` | `ok` / `null` |
| `failed` | `failed` | `delivery_failed` / the send error |
| `unknown` | `failed` | `delivery_failed` / "send outcome is unknown and was not retried" |

Both sides call it: the drain right after it terminalizes a row, and the run right after
its own bookkeeping, because a drain can finish before the run's `mark_job_run` lands.
Every write is fenced on the `execution_id` (it must still be the job's latest ledger
attempt and latest recorded completion), so the call is idempotent and never rewrites a
later run's status; the ledger only ever moves `queued` to a terminal outcome. Until a
gateway drains the row, `last_status` stays `delivery_queued` and `hermes cron list`
shows "finished; delivery is still in progress".

### Job Lifecycle States

| State | Meaning |
|-------|---------|
| `scheduled` | Active, will fire at next scheduled time |
| `paused` | Suspended — won't fire until resumed |
| `completed` | Repeat count exhausted or one-shot that has fired |
| `running` | Currently executing (transient state) |

### Backward Compatibility

Older jobs may have a single `skill` field instead of the `skills` array. The scheduler normalizes this at load time — single `skill` is promoted to `skills: [skill]`.

## Scheduler Runtime

### Tick Cycle

The scheduler runs on a periodic tick (default: every 60 seconds):

```text
tick()
  1. Acquire scheduler lock (prevents overlapping ticks)
  2. Load all jobs from jobs.json
  3. Filter to due jobs (next_run <= now AND state == "scheduled")
  4. For each due job:
     a. Set state to "running"
     b. Create fresh AIAgent session (no conversation history)
     c. Load attached skills in order (injected as user messages)
     d. Run the job prompt through the agent
     e. Deliver the response to the configured target
     f. Update run_count, compute next_run
     g. If repeat count exhausted → state = "completed"
     h. Otherwise → state = "scheduled"
  5. Write updated jobs back to jobs.json
  6. Release scheduler lock
```

### Missed-occurrence contract (restart gaps)

Recurring jobs are **at-most-once per occurrence, and every occurrence is
accounted for**: it either runs (one execution row carrying its
`scheduled_instant`), or its skip is logged with a reason. An occurrence is never
dropped silently. The mechanics, in the order the due scan applies them
(`cron/jobs.py::_evaluate_due_job`):

1. **Pre-dispatch advance is provisional.** `tick()` advances `next_run_at` past
   the due occurrence *before* dispatch so a crash mid-run cannot re-fire it on
   every restart. Because that leaves a window — advanced, but no fire claim yet
   (interpreter finalizing, executor refusing work, `SIGKILL`) — the due scan
   stamps `pending_slot = {scheduled_at, at, by}` on the record in the same
   save. `claim_job_for_fire` (the point after which side effects may exist)
   and `mark_job_run` clear it; an explicit `schedule` / `next_run_at` /
   `enabled` / `state` rewrite (edit, pause, resume, run-now) drops it.
2. **Restore once.** A later scan that finds a `pending_slot` whose owner is
   provably gone (this process and the job is not in its running set; another
   process past the 300 s fire-claim lease or with a dead pid) puts
   `scheduled_at` back as `next_run_at`, drops the stamp, and logs a WARNING
   (`cron/occurrences.py::unclaimed_pending_slot`). This happens at most once
   per lost occurrence — the restored instant then meets the ordinary rules
   below like any other overdue slot, so there is never a replay of N slots.
3. **Already fired → never twice.** `completed_occurrence()` consults the
   executions ledger for a `completed` row with that exact `scheduled_instant`
   before anything is due; a slot that ran before the restart advances without
   firing. `failed` / `unknown` rows do not count as completion, and neither
   does a `completed` row whose `finished_at` (else `claimed_at`) precedes the
   instant it is stamped with — a run cannot prove an occurrence that had not
   happened yet. Rows without a comparable timestamp keep counting.
   An occurrence identity is only claimable once it is due: `claim_job_for_fire`
   drops a `scheduled_instant` that is still in the future, so an off-tick fire
   (dashboard trigger, webhook, lease reclaim, misfire backstop) runs
   occurrence-free instead of consuming the next slot.
4. **Late within grace → fire late.** Grace = half the period clamped to
   `[120 s, 2 h]` (`_compute_grace_seconds`); the dispatch is stamped
   `last_dispatch.kind = late`.
5. **Past grace → collapse the backlog, fire once** (`kind = catch_up`), or skip
   with a logged reason when the operator set `cron.catch_up_missed: false`
   (planned downtime). One-shots past their 120 s grace are retired with a
   diagnostic, never resurrected.
6. **Paused / disabled / terminal jobs never fire**; the due scan drops them
   before any of the above, and pause/resume clears any pending slot. A
   recurring occurrence that came due *while paused* is not lost, though:
   `resume_job` keeps a past stored `next_run_at` as the due instant instead of
   re-anchoring from now (and logs that it did), so the first tick after
   resume applies rules 3–5 to it — one late/catch-up run, or a logged skip.
   One-shots and future instants recompute from now on resume.

The same store fields drive every topology: a standalone `hermes -p X gateway
run` and an agent served by the host gateway (`_start_multiplex` ticks each
home under `_profile_cron_scope`) evaluate the identical record. One gateway
process per host ticks *every* agent's store — `gateway.multiplex_profiles`
gates adapters, not cron — and per-run bookkeeping (in-flight claims, the
parallel worker pool, the stale-code yield decision) is keyed by agent home,
so two agents may carry identically named jobs without colliding. An agent
that runs its own gateway is skipped per tick, so the two processes never race
its store and its deliveries always leave through its own live adapters.

**Fire-claim lease during a run.** A firing run holds `fire_claim = {at, by}` and
a heartbeat thread refreshes `at` every 60 s (the lease is 300 s). A heartbeat
sample that reads the claim as someone else's is re-sampled once before it
counts: only a confirmed loss cancels the in-flight run. Even then the run's
outcome is decided against the store at completion, not against that latch —
a claim the store still validates records the run's real result (`ok`, or the
real error), while a genuinely re-owned claim discards the stale result and
never writes over the new owner. `Interrupted by shutdown before terminal
completion.` is therefore recorded only when a real transport cancel (gateway
drain) stops a run that still holds its claim.

### Gateway Integration

In gateway mode, the cron **trigger** (the part that decides *when* a due job
fires — "Axis B") is selected through a pluggable `CronScheduler` provider. The
gateway resolves the configured provider with `resolve_cron_scheduler()`, then
calls `effective_cron_scheduler()` to account for the profiles it serves. The
selected provider's `start()` runs on a dedicated thread alongside gateway housekeeping.

The active provider is chosen by the `cron.provider` config key:

- **empty (default)** → the built-in `InProcessCronScheduler`, which runs the
  historical in-process loop calling `scheduler.tick()` every 60 seconds. This
  is byte-identical to the pre-provider behavior.
- **a named provider** (e.g. `chronos`, a managed-cron provider for
  scale-to-zero deployments) → discovered from `plugins/cron_providers/<name>/` or
  `$HERMES_HOME/plugins/<name>/`.

If a named provider is missing, fails to load or reports `is_available() == False`,
the resolver logs a warning and falls back to the built-in ticker in
`cron/scheduler_provider.py`. That ticker runs only while the gateway is awake.
A separate case arises when an available provider hands off to the ticker
because several profiles share its registry. The provider can still
[wake the fallback ticker](#wake-the-fallback-ticker).

What "firing" *means* (job execution + delivery) is unchanged and shared by all
providers — it stays in `scheduler.run_job()` / `scheduler._deliver_result()`.
A provider only controls the trigger, never execution.

A ticker whose checkout was updated under it (boot revision ≠ disk revision) yields its tick
only to a gateway that can actually take it over: the runtime-lock holder must be a live gateway
whose `gateway_state.json` heartbeat is fresh and whose stamped `code_sha` is the on-disk revision.
A lock held by a process that is itself still running the pre-update code — the common case right
after `hermes update` with a single gateway — never counts as a fresh gateway, so the ticker keeps
dispatching instead of yielding every tick to nobody.

In CLI mode, cron jobs only fire when `hermes cron` commands are run or during active CLI sessions.

Upgrade notes for the gateway-owned runtime (the retired
`cron.bot_chat_delivery_timeout_seconds` key, legacy `cron/bot_chat_pending/` records,
and runs interrupted by the cutover restart) are in
[Updating](../getting-started/updating.md#upgrading-to-the-gateway-owned-session-runtime).

### Cron scheduler providers

`cron.scheduler_provider.CronScheduler` is an **experimental native provider
API**. Use [`services.cron`](./plugins/sdk-guide.md) to manage a plugin's own
jobs. Implement a scheduler only to control when jobs fire.

Create `$HERMES_HOME/plugins/alarm/plugin.yaml` with a name, version and
description. Use `kind: exclusive` for a provider selected by configuration.
Set `cron.provider` to the directory name (`alarm` here). Bundled names win
collisions. Put this registration in the package's `__init__.py`:

```python
from cron.scheduler_provider import CronScheduler

def register(ctx):
    ctx.register_cron_scheduler(Alarm())
```

Define `Alarm` as a `CronScheduler` subclass with a `name` property and
`start(self, stop_event, *, adapters=None, loop=None, interval=60)`.
The loader looks for `CronScheduler` or `register_cron_scheduler` in the first
8,192 characters of `__init__.py`. Bare subclass discovery is a runtime
fallback. Include `register(ctx)` for `hermes plugins validate`.

Use the default `plugins.isolation: in_process` for trusted schedulers that need
the live stop event, gateway adapters or event loop. The isolated plugin host
cannot pass those objects to the provider, even when the static plugin audit
reports host compatibility. Loading a provider alone does not test startup.

- **Startup and shutdown.** Keep `is_available()` local. Even if `start()`
  returns immediately, end background work when `stop_event` is set. The
  gateway can switch to the built-in ticker without calling `stop()`.
- **Creation and edits.** Hermes calls `register_job(job)` after saving an
  enabled job and `on_jobs_changed()` after edits, pauses, resumes or deletions.
  Either hook can run on a fresh instance without `start()`, even in another
  process. Initialize clients on demand, keep durable state outside the
  provider object and make registration safe to repeat. A registration error
  leaves the job saved and reports the failure. Change notification errors
  are logged at debug level. On multi-profile fallback, the gateway calls
  `unregister_job(job_id)` to disarm external job triggers.
- **Execution and delivery.** Use `fire_due()` or the split `claim_fire()` and
  `fire_claimed()` flow. Pass the gateway's `adapters` and `loop` to the method
  that runs the job. The `/api/cron/fire` endpoint verifies Chronos credentials.
  Other providers need their own authenticated trigger mechanism.
- **Recurring jobs.** Providers using one-shot alarms must arm the next
  occurrence after a run. Hermes sends no separate change notification then.
  Chronos overrides `fire_claimed()`, calls `super().fire_claimed(...)`, then
  rereads the saved job after execution and arms it only if still enabled with
  a next run. The claimed snapshot can be stale. Without a new alarm, recovery
  may wait for the misfire sweep. Its default grace is 10 minutes. Setting
  `cron.misfire_grace_minutes` to zero or below disables that sweep.

**API limitation.** Full reconciliation and re-arming require access to all
jobs and their updated records. The public SDK exposes only the calling
plugin's jobs. Chronos uses private `cron.jobs` helpers for those reads, and
`hermes plugins validate` warns about those imports in third-party plugins.

#### Wake the fallback ticker

A provider can **wake the instance without firing a job**. This is optional.
When the gateway falls back to the built-in ticker for multiple profiles, it
can ask the selected provider for a single alarm covering the whole instance.
The ticker still decides which jobs to run, in which profile and at what time.

To opt in, implement these synchronous members on your `CronScheduler` subclass.
The example assumes your own client can replace and cancel a durable alarm
outside the sleeping instance. Its client methods are illustrative.

```python
@property
def supports_ticker_wake(self) -> bool:
    return True

def register_ticker_wake(self, fire_at: str) -> bool:
    return self.client.replace_instance_alarm(fire_at).confirmed

def unregister_ticker_wake(self) -> None:
    self.client.cancel_instance_alarm()
```

- **Capability.** The property defaults to `False`. Return a stable boolean
  without I/O. The gateway may use the provider before its `start()` has ever
  run, or after handing its jobs to the ticker. If the property raises, Hermes
  logs a warning and continues with the ordinary ticker and sleep policy.
- **Lifetime.** Initialize the client on demand and set timeouts on registration
  and cancellation. A hung call stalls the idle watcher. Release resources
  within each call. A provider used only for waking may never receive `stop()`.
- **Registration.** `fire_at` is the requested wake time in ISO 8601 UTC,
  such as `2026-12-28T12:34:00+00:00`. Hermes has already applied the lead time.
  Repeating a request must be safe. A changed time or destination replaces
  the prior alarm, even when returning to a previously used value.
  Return `True` only after the external service confirms the wake. A different
  result or an exception keeps the gateway awake for this idle attempt.
- **Cancellation.** The gateway can cancel a known alarm when no runnable jobs
  remain. Treat an absent or expired alarm as success. A stale or retried wake
  must never claim, run or deliver a job.
- **Delivery.** Use a wake mechanism that resumes the host independently of the
  gateway. Keep the alarm separate from per-job registration and reconciliation.
  [Chronos](./chronos-managed-cron-contract.md#host-wake-for-the-built-in-ticker)
  uses a reserved callback ID. Other providers can use their own transport.

Test by scheduling a job on a secondary profile, moving it earlier, and then
pausing it. Check that the next idle attempts replace and clear the same alarm.
Repeat with registration denied and verify that the gateway stays awake.
A plain built-in ticker or a provider without the capability keeps its existing
sleep policy. There is no separate wake provider setting.

### Managed cron (Chronos) for scale-to-zero

With one profile, a hosted gateway can use **Chronos** (`cron.provider: chronos`)
to arm one managed alarm per job at its real next-fire time. At fire time Nous
calls the gateway over an authenticated webhook (`POST /api/cron/fire`). The
gateway runs the job through the shared `run_one_job` path and re-arms the next
alarm. Between fires the instance can sleep without a periodic timer.

With several profiles, Chronos instead [wakes the fallback ticker](#wake-the-fallback-ticker)
before the earliest job. Only the single-profile path below dispatches jobs
through the webhook.

The flow (the managed scheduler is provided by Nous; the agent holds no
scheduler credentials):

```
create/update a cron job
  → Chronos asks Nous to arm a one-shot at the job's next_run_at
      (authenticated with the agent's existing Nous token)
  → at fire time Nous calls the gateway: POST {callback_url}/api/cron/fire
      (authenticated with a short-lived, purpose-scoped Nous-minted JWT)
  → the gateway verifies the token, claims the job (store compare-and-set so
    multi-replica deployments fire at-most-once), runs it, and re-arms the next
    one-shot
```

On hosted instances that callback lands on the dashboard, which hands it to the
gateway over the gateway's local control socket (`cron-fire` verb,
`gateway/cron_fire.py`), so scheduled jobs keep firing with the API server
channel switched off. The verb admits fires only for the scheduler the gateway
actually started (on a multi-agent host that is the built-in ticker, which
takes no external fire), delivers a secondary agent's fire through that
agent's own bot, and counts each fire as running work from admission to the
end of its run, so a shutdown drain waits for a fire that is still being
claimed.

Config (all non-secret; on hosted agents Nous sets these at provision time, in the root
Hermes home's `config.yaml`, and every agent reads the `cron.chronos.*` keys from there):

| key | meaning |
|---|---|
| `cron.provider` | `chronos` to activate (empty = built-in ticker) |
| `cron.chronos.portal_url` | Nous base URL (arming + the fire-token issuer) |
| `cron.chronos.callback_url` | the gateway's own public base URL for inbound fires |
| `cron.chronos.expected_audience` | this agent's fire-token audience |
| `cron.chronos.nas_jwks_url` | key set for verifying the inbound fire token |

If Chronos is unavailable during provider selection, `resolve_cron_scheduler()`
logs a warning and uses the built-in ticker alone. In this case a suspended
instance still needs a separate way to wake. With managed job triggers,
recurring jobs re-arm after each fire and `repeat`-N jobs stop at their limit. The full
agent↔Nous wire contract lives in [Chronos managed-cron contract](chronos-managed-cron-contract.md).

### Fresh Session Isolation

Each cron job runs in a completely fresh agent session:

- No conversation history from previous runs
- No memory of previous cron executions (persistent memory — MEMORY.md /
  USER.md — does load, like any other agent run, so durable preferences and
  facts carry over; per-run conversation context does not)
- The prompt must be self-contained — cron jobs cannot ask clarifying questions
- The `cronjob` toolset is disabled (recursion guard)

## Skill-Backed Jobs

A cron job can attach one or more skills via the `skills` field. At execution time:

1. Skills are loaded in the specified order
2. Each skill's SKILL.md content is injected as context
3. The job's prompt is appended as the task instruction
4. The agent processes the combined skill context + prompt

This enables reusable, tested workflows without pasting full instructions into cron prompts. For example:

```
Create a daily funding report → attach "ai-funding-daily-report" skill
```

### Script-Backed Jobs

Jobs can also attach a Python script via the `script` field. The script runs *before* each agent turn, and its stdout is injected into the prompt as context. This enables data collection and change detection patterns:

```python
# ~/.hermes/scripts/check_competitors.py
import requests, json
# Fetch competitor release notes, diff against last run
# Print summary to stdout — agent analyzes and reports
```

The script timeout defaults to 3600 seconds (1 hour). `_get_script_timeout()` resolves the limit through a three-layer chain:

1. **Module-level override** — `_SCRIPT_TIMEOUT` (for tests/monkeypatching). Only used when it differs from the default.
2. **Environment variable** — `HERMES_CRON_SCRIPT_TIMEOUT`
3. **Config** — `cron.script_timeout_seconds` in `config.yaml` (read via `load_config()`)
4. **Default** — 3600 seconds (1 hour)

This timeout bounds the **pre-run script only**, not the agent. Skill-based / LLM-driven jobs run on a separate *inactivity*-based budget (`HERMES_CRON_TIMEOUT`, default 600s of idle time, `0` = unlimited) — they can run for hours as long as they keep calling tools or streaming tokens, and are only killed after the configured idle period with no activity. On platforms where Python's monotonic clock excludes suspend (macOS and Linux), time the host spends asleep does not count toward that idle period; Windows behavior is unchanged. Scripts are dispatched to a persistent thread pool (not held under the tick lock), so a long-running script does not block other due jobs from firing.

On timeout or ownership cancellation, `cron.scheduler_script` uses the shared
`agent.deadline.kill_process_tree` hard-kill path. On POSIX it briefly stops and
rescans the live tree before signalling descendants and their parent, including
children in separate sessions with no inherited output pipes. This closes the
fork-after-snapshot race. The stop wait is bounded; discovery or permission
failures still use best-effort group cleanup, not a sandbox guarantee. Any target
stopped by cleanup is resumed if termination fails; already-stopped targets keep
their original state. Explicit graceful signals do not suspend their recipients.
Windows continues to use `taskkill /F /T`.

### Provider Recovery

`run_job()` passes the user's configured fallback providers and credential pool into the `AIAgent` instance:

- **Fallback providers** — reads `fallback_providers` (list) or `fallback_model` (legacy dict) from `config.yaml`, matching the gateway's `_load_fallback_model()` pattern. Passed as `fallback_model=` to `AIAgent.__init__`, which normalizes both formats into a fallback chain. **Unpinned jobs only:** `_job_fallback_chain()` returns no chain for a job carrying its own `provider`, `model` or `base_url`, and the same answer feeds the credential-resolution walk in `_resolve_job_runtime()`, the pre-dispatch key check, and the mid-run ladder, so a pinned job never lands on a global chain entry (#100437). It shares `hermes_cli.fallback_config.scoped_fallback_chain()` with pinned delegation children.
- **Credential pool** — loads via `load_pool(provider)` from `agent.credential_pool` using the resolved runtime provider name. Only passed when the pool has credentials (`pool.has_credentials()`). Enables same-provider key rotation on 429/rate-limit errors.

This mirrors the gateway's behavior — without it, cron agents would fail on rate limits without attempting recovery.

## Delivery Model

Cron job results can be delivered to any supported platform.

A bare platform name (`slack`, `telegram`, …) delivers to that platform's configured **home channel**. To target a **specific** destination instead, append a target after a colon: `platform:<target>`. The target is resolved at fire time (not when the job is created), so a job can name a destination on a platform that isn't connected yet and start delivering once it comes online.

Most platforms also accept an optional thread/topic as a third segment: `platform:<chat_id>:<thread_id>`.

| Target | Syntax | Example |
|--------|--------|---------|
| Origin chat | `origin` | Deliver to the chat where the job was created |
| Local file | `local` | Save to `~/.hermes/cron/output/` |
| Telegram | `telegram`, `telegram:<chat_id>`, `telegram:<chat_id>:<thread_id>`, `telegram:@username` | `telegram:-1001234567890:17585` |
| Discord | `discord`, `discord:#channel`, `discord:<channel_id>`, `discord:<channel_id>:<thread_id>` | `discord:#engineering` |
| Slack | `slack`, `slack:#channel`, `slack:<channel_id>`, `slack:<channel_id>:<thread_ts>` | `slack:#engineering` |
| Matrix | `matrix`, `matrix:<!room_id:server>`, `matrix:<@user:server>` | `matrix:!abc123:example.org` |
| Feishu (catalog plugin) | `feishu`, `feishu:<chat_id>`, `feishu:<chat_id>:<thread_id>` | `feishu:oc_abc123def` |
| WhatsApp | `whatsapp`, `whatsapp:<jid>`, `whatsapp:+<E.164>` | `whatsapp:123456@g.us` |
| Signal | `signal`, `signal:group:<id>`, `signal:+<E.164>` | `signal:group:aBcD==` |
| SMS | `sms`, `sms:+<E.164>` | `sms:+<E.164 number>` |
| Email | `email`, `email:<address>` | `email:alerts@example.com` |
| Weixin (catalog plugin) | `weixin`, `weixin:<wxid>` | `weixin:wxid_abc123` |
| Mattermost | `mattermost` or `mattermost:<channel_id>` | Bare name delivers to Mattermost home |
| Home Assistant (plugin) | `homeassistant` or `homeassistant:<notify target>` | Bare name delivers to `HASS_HOME_CHANNEL`; needs the `homeassistant` catalog plugin |
| DingTalk (catalog plugin) | `dingtalk` or `dingtalk:<chat_id>` | Bare name delivers to DingTalk |
| WeCom (catalog plugin) | `wecom` or `wecom:<chat_id>` | Bare name delivers to WeCom |
| BlueBubbles | `bluebubbles` or `bluebubbles:<chat_guid>` | Bare name delivers to iMessage via BlueBubbles |
| QQ Bot (plugin) | `qqbot` or `qqbot:<chat_id>` | Bare name delivers to `QQBOT_HOME_CHANNEL`; from the official `qqbot` plugin (installed by default) |
| Bot Chat | `bot-chat` or `bot-chat:<profile>` | Inject into a local agent's canonical Bot Chat (the agent responds) |

Platforms in the first group have explicit, validated target syntax — named channels (`#channel`), topics/threads, room/user IDs, group IDs, or phone numbers. The remaining platforms accept the generic `platform:<chat_id>` form (the value after the colon is used verbatim as the destination ID); a bare platform name always delivers to the home channel.

**Named channels** (`slack:#engineering`, `discord:#engineering`, or a friendly name like `slack:engineering`) are resolved against the channel directory the gateway builds from connected adapters, so the gateway must have discovered the channel for name resolution to succeed; raw IDs (`slack:C0123ABCD45`) always work.

For **Telegram topics**, use `telegram:<chat_id>:<thread_id>` (e.g., `telegram:-1001234567890:17585`). For **Slack threads**, the third segment is the parent message's `thread_ts` (e.g., `slack:C0123ABCD45:1700000000.000100`), so it only applies when replying under an existing message.

**Bot Chat** (`bot-chat`, `bot-chat:<profile>`) is a machine-local pseudo-platform, not a gateway adapter. A mailbox-capable canonical live owner receives durable admission immediately (idle or busy); only that owner executes the incoming turn. `scheduler_delivery._deliver_to_bot_chat` resolves the target with `get_profile_dir` or the job's current `get_hermes_home`, derives the receipt ID from the source home, job ID, durable `execution_id`, and target home, and checks the receipt before discovering an owner. An agent with no Bot Chat yet gets one created by the authority on first delivery (the `--create-if-missing` semantics of the retired CLI lane). There is no local CLI fallback, and the scheduler never becomes a second writer to the agent's store. When nothing was admitted under the receipt ID (the authority is not ready, its dial fails before the request goes out, or it answers an owner-state refusal from `bots/failure_reasons.py::OWNER_STATE_REFUSALS` such as `runtime_draining`, `session_busy` or `queue_full`), `cron.bot_chat_legacy.defer` parks the payload under that same ID in `cron/bot_chat_pending/` and every tick's `drain_legacy_pending` resends it in parked order until the authority answers; the door is idempotent per ID, so a resend admits at most once (#141890). Any other refusal is final: `delivery_failed` with the reason in `last_delivery_error`. Delivery is a real inbound turn, not a transcript mirror. Queued/claimed receipts populate `last_delivery_queued` with receipt IDs. The delivery aggregator excludes admission notices from genuine errors and records execution `delivery_outcome=queued`; successful jobs use `last_status=delivery_queued`. Genuine errors on mixed targets take precedence as failed while retaining queued receipt metadata. The target agent’s durable receipt is authoritative for terminal completion. Queued is the historical admission outcome, not proof of delivery. When the Bot Chat send went through the gateway delivery queue (an agent run), the write-back above settles the cron run once the drain's send returns: `ok`/`delivered` then means the target's authority **accepted** the turn, and `last_delivery_queued` keeps the receipt IDs whose Bot Chat turn may still be running. A Bot Chat delivery made inline (a `no_agent` job, or a Bot-Chat-only external worker) is not on the queue, so its run keeps `last_status=delivery_queued` / `delivery_outcome=queued`; nothing writes the later receipt completion back into cron history. Bot-chat targets are excluded from `all` and credential preflight. Bot-chat-only external workers bypass the gateway delivery queue; mixed external-worker targets retain gateway handoff.

### Response Wrapping

By default (`cron.wrap_response: true`), cron deliveries are wrapped with:
- A header identifying the cron job name and task
- A footer noting the agent cannot see the delivered message in conversation

`_should_wrap_cron_response(job, user_cfg)` in `cron/scheduler_delivery.py` makes the decision: a bool `wrap_response` stored on the job overrides the global setting, and `None` (the default) inherits it. `normalize_wrap_response` in `cron/jobs_tristate.py` only ever stores true, false or None.

The `[SILENT]` prefix in a cron response suppresses delivery entirely — useful for jobs that only need to write to files or perform side effects.

### Session Isolation

Cron deliveries are NOT mirrored into gateway session conversation history. They exist only in the cron job's own session. This prevents message alternation violations in the target chat's conversation.

## Recursion Guard

Cron-run sessions have the `cronjob` toolset disabled. This prevents:
- A scheduled job from creating new cron jobs
- Recursive scheduling that could explode token usage
- Accidental mutation of the job schedule from within a job

## Locking

The scheduler uses cross-process file-based locking (`fcntl.flock` on Unix, `msvcrt.locking` on Windows) to prevent overlapping ticks from executing the same due-job batch twice — even between the gateway's in-process ticker and a standalone `hermes cron` / manual `tick()` call. If the lock cannot be acquired, `tick()` returns 0 immediately.

### Stale-code yield

Before the tick lock, a gateway whose checkout was updated under it (boot revision ≠ disk revision) yields the tick when another process holds the gateway runtime lock — a fresher gateway's ticker dispatches instead, and the stale one must not race it with mixed `sys.modules`. The yield is raised (`CronTickYielded`) and persisted as the ticker's last error, so `hermes cron status` reports **"Gateway is running STALE code — its cron ticker yields every tick and fires NOTHING"** with both revisions and the restart command, even though the liveness heartbeat keeps refreshing. `hermes update` closes the loop: a gateway the post-update fleet version matrix proves stale is handed to the drain-first `request_restart` path (SIGUSR1) instead of being left running; a supervised gateway respawns on the new code, a bare `gateway run` is stopped and listed under "Restart manually".

## CLI Interface

The `hermes cron` CLI provides direct job management:

```bash
hermes cron list                    # Show all jobs
hermes cron create                  # Interactive job creation (alias: add)
hermes cron edit <job_id>           # Edit job configuration
hermes cron pause <job_id>          # Pause a running job
hermes cron resume <job_id>         # Resume a paused job
hermes cron run <job_id>            # Trigger immediate execution
hermes cron remove <job_id>         # Delete a job
```

## Related Docs

- [Cron Feature Guide](../user-guide/features/cron.md)
- [Gateway Internals](./gateway-internals.md)
- [Agent Loop Internals](./agent-loop.md)
