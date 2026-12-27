---
title: "Gateway Monitoring"
description: "Health export, structured diagnostics, fleet queries and how to extend the monitoring plane"
---

# Gateway Monitoring

Service health monitoring plus structured operational diagnostics for the
Hermes gateway daemon, exported over OTLP/HTTP to an operator-configured
endpoint (OpenTelemetry Collector, DataDog, or any OTLP receiver).

This plane is content-free by construction. It exports gateway and cron
lifecycle state, platform connector health, and content-free warning/error
diagnostics. It never exports prompts, messages, tool arguments or results,
job names, destinations, schedules, raw errors, session history, usage
analytics, audit logs, or detailed execution traces. Run/model/tool trajectory
capture is a separate plane served by Hermes's native NeMo Relay SDK
integration and explicitly configured Relay subscribers or exporters.

## What gets exported

| Signal | OTLP route | Content |
| --- | --- | --- |
| Gateway gauges | `/v1/metrics` | `hermes.gateway.up/state/busy/drainable/active_agents/background_work/background_delegations/restart_requested`, `hermes.platform.up/degraded` with bounded `error_code` attributes |
| Health/lifecycle events | `/v1/traces` | `gateway.lifecycle` state transitions (`starting -> running -> draining -> stopped`, `startup_failed`, exit), `gateway.health_snapshot`, platform state changes |
| Diagnostics | `/v1/logs` | Warning/error gateway events with a constant body and bounded subsystem, severity, error class, and error code attributes; rendered log messages are never exported |
| Gateway memory gauges | `/v1/metrics` | `hermes.gateway.previous_exit` = 1 with `hermes.previous_exit` in `none`, `unclean`, `suspected_oom`, `oom_kill_host`, `watchdog`, `watchdog_memory_starved`, `oom_kill_cgroup`, `unknown` (the strongest evidence recorded on how the previous gateway life ended; one series per boot); `hermes.gateway.memory_pressure` = 1 with `hermes.memory_pressure` in `ok`, `elevated`, `critical`, `unknown` (live host pressure from the 30 s heartbeat) |
| Cron scheduler gauges | `/v1/metrics` | Ticker heartbeat and last-success age (omitted when unavailable), a monotonic catch-up-occurrence count from the scheduler's stale-window branch, enabled/running job counts, and overdue count derived from persisted `next_run_at` plus the scheduler's existing grace rule |
| Cron execution lifecycle | `/v1/traces` | Durable `claimed/running/completed/failed/unknown` states, bounded source and error class, opaque hashed job key, elapsed duration when timestamps exist, and delivery outcome when the scheduler knows it; terminal states make a fail-open flush attempt that can delay completion by up to one second |

Signals carry `service.name`, version, supervision mode, and a stable one-way
hash of the install id so an operator can distinguish instances without
exporting account/agent identity or the raw install identifier.

`hermes.gateway.active_agents`, `hermes.gateway.background_work`, and
`hermes.gateway.background_delegations` are complementary. `active_agents`
counts foreground message turns plus in-flight cron jobs plus API runs — the
work the gateway drains on shutdown. `background_work` counts detached work that
`active_agents` never includes: backgrounded `delegate_task` subagents,
`terminal(background=true)` processes, and kanban workers; it is
**task-granular** — a fan-out batch of N subagents counts as N — so it reflects
real concurrent subagent load. `background_delegations` counts only async
delegation **units** (each `delegate_task` dispatch is one, a fan-out batch is
one), matching the async pool's capacity accounting; alert it against
`delegation.max_concurrent_children` to see slot pressure. Sum `active_agents`
and `background_work` for total live work per instance; use
`background_delegations` for pool-saturation.

`hermes.gateway.previous_exit` and `hermes.gateway.memory_pressure` come from
the same lifecycle-ledger and heartbeat files as the `memory` block of
`/api/status`. `previous_exit` names the strongest evidence recorded on the
previous life, in this order:

- `oom_kill_cgroup`: the gateway died uncleanly and, between its last
  heartbeat and this boot, the kernel OOM-killed a process in the gateway's
  cgroup (the gateway itself or a tool subprocess there; the counter does not
  say which);
- `watchdog_memory_starved`: a watchdog killed it while host memory pressure
  was `critical`;
- `watchdog`;
- `oom_kill_host`: the gateway died uncleanly and, in that window, the kernel
  OOM-killed a process somewhere on the host (any process, not necessarily the
  gateway);
- `suspected_oom`: an unclean death whose last heartbeat already showed
  critical pressure;
- `unclean`;
- `none`: no adverse evidence recorded (this includes a first boot);
- `unknown`: this life has no ledger claim.

The OOM-kill scopes come from the kernel's `oom_kill` counters (cgroup v2
`memory.events`, `/proc/vmstat`), compared only when the dead life's last
heartbeat is from that same life and at most 15 minutes old. A systemd unit or
container restart recreates the cgroup with its counter at 0, so after a
supervisor restart the comparison is usually host-scoped (`oom_kill_host`);
`oom_kill_cgroup` applies only when the gateway restarts inside a surviving
cgroup. The value only changes on the next boot. Nothing is exported when a watchdog fires: the process
hard-exits right after and the emitter is asynchronous, so the record would
never leave; the next boot's `previous_exit` carries it. `memory_pressure`
reads `unknown` when the heartbeat is older than 150 s.

## Enabling

```yaml
# config.yaml
monitoring:
  gateway_health_export:
    enabled: true
  export:
    otlp:
      enabled: true
      endpoint: http://collector-host:4318/v1/traces   # metrics/logs derive
      headers_env: {}   # header name -> ENV VAR NAME (values never stored)
```

Check the posture any time:

```bash
hermes monitoring status
```

The OpenTelemetry SDK belongs to the `otlp` extra and installs on first use
when policy permits. To request it explicitly from a prepared checkout, run
`python -c "import pm; pm.sync_venv(['otlp'], explicit=True)"`. When the SDK is missing or the endpoint is down,
the gateway runs unaffected: metric collection and ordinary event export stay
off the hot path, while terminal cron events make one bounded fail-open flush
attempt of up to one second so the final state is less likely to be lost.

Works identically under systemd/launchd/s6 supervision, containers, tmux, or
a plain `hermes gateway run`: the exporter lives in the gateway process, so
no sidecar, agent, or collector is required on the host.

## Relay traces to your own collector (`telemetry.otlp`)

A second, opt-in plane exports this agent's NeMo Relay spans to an operator
collector. It is independent of the health plane above and of anonymous shared
metrics (enabling it never enables or sends `telemetry.shared_metrics`). It is
read once when the process starts Relay; a Remote Config change restarts the
gateway when idle (so does a `telemetry.shared_metrics` change while this plane
is enabled: the content fence is refused beside shared-metrics collection). An
explicit `HERMES_NEMO_RELAY_PLUGINS_TOML` file replaces the generated one: Hermes
logs a warning and `hermes doctor` reports the export as not active.

```yaml
telemetry:
  otlp:
    enabled: false                 # nothing leaves the host until true + endpoint
    endpoint: https://otel.example.com   # HTTPS; plain http only for loopback
    headers_env: {}                # header name -> ENV VAR NAME, never a value
    content_mode: fenced_metadata  # or full_traces (prompts, replies, tool payloads)
    include_shared_metrics_marks: false  # bounded approval / skill marks only
    resource_attributes: {}        # e.g. deployment.environment.name: prod
```

### Collector credentials

`headers_env` names the environment variables that hold header values
(`Authorization: BYO_COLLECTOR_TOKEN`). When it is empty, both this plane and
the health plane use the standard `OTEL_EXPORTER_OTLP_HEADERS` variable in
OpenTelemetry's format, `Name=url-encoded-value[,Name=value]`, for example
`Authorization=Bearer%20<token>` or `DD-API-KEY=<key>`. Portal's Secrets Plane
stores the collector credential under exactly that name.

NeMo Relay 0.11 refuses to register any exporter while
`OTEL_EXPORTER_OTLP_HEADERS` is in the process environment, so Hermes adopts
the variable when an export starts: it decodes the entries, removes the variable
from the process environment and keeps the headers in memory. Relay receives them
through per-header `HERMES_OTLP_HEADER_<n>` variable names (the generated
`plugins.toml` holds names only); the health exporter receives them as explicit
headers. A configured `headers_env` always wins. A malformed value disables the
Relay export with one warning that never quotes the value.

Once either plane is enabled (or Hermes has adopted the standard variable),
`OTEL_EXPORTER_OTLP_HEADERS`, `HERMES_OTLP_HEADER_<n>`, `HERMES_OTEL_AUTH_HEADER`
and every `headers_env` variable are stripped from terminal, cron, skill and other
subprocess environments, even with `inherit_credentials` or an env passthrough.
With both planes off, `OTEL_EXPORTER_OTLP_HEADERS` and `HERMES_OTEL_AUTH_HEADER`
are the user's own and reach children unchanged. Relay teardown removes the
`HERMES_OTLP_HEADER_<n>` copies from the process environment.
`hermes doctor` and `hermes monitoring status` report whether each one is set,
never its value; a `headers_env` entry that is not an env var NAME is shown as
`<invalid env var name (redacted)>`.

## Collecting into DataDog

Run a customer-owned OpenTelemetry Collector and forward:

```yaml
# otel-collector config
receivers:
  otlp:
    protocols:
      http:
exporters:
  datadog:
    api:
      key: ${env:DD_API_KEY}
service:
  pipelines:
    metrics:   {receivers: [otlp], exporters: [datadog]}
    traces:    {receivers: [otlp], exporters: [datadog]}
    logs:      {receivers: [otlp], exporters: [datadog]}
```

Point `monitoring.export.otlp.endpoint` at the collector. Alerts belong on
`hermes.gateway.up`, `hermes.platform.up`, and `hermes.platform.degraded`.

## Generic fleet queries and alerts

The exact syntax depends on the customer's observability backend. The examples
below use PromQL-style expressions and intentionally avoid vendor-specific
routing, destinations, or customer inventory.

Group fleet views by the opaque `service.instance.id` resource attribute. A
process that has died cannot emit its own zero, so every deployment needs both
explicit-state and missing-series detection.

```promql
# Explicit gateway failure.
hermes_gateway_up == 0

# Box disappeared or stopped exporting. Choose a window longer than the
# configured export interval and collector retry allowance.
absent_over_time(hermes_gateway_up[5m])

# Locally owned bridge is explicitly down.
hermes_platform_up == 0

# Scheduler thread is stale even though the gateway may still be alive.
hermes_cron_scheduler_heartbeat_age_seconds > 180

# Ticker loops but has not completed a successful tick recently.
hermes_cron_scheduler_last_success_age_seconds > 300

# One or more jobs are beyond their existing scheduler grace window.
hermes_cron_jobs_overdue > 0

# Catch-up counter increased, proving at least one stale occurrence was
# collapsed and run once after a delay.
increase(hermes_cron_scheduler_catch_up_occurrences[15m]) > 0

# The previous gateway life died uncleanly while the kernel OOM-killed a process
# in its cgroup, or a watchdog killed it while the host was out of memory.
hermes_gateway_previous_exit{hermes_previous_exit=~"oom_kill_cgroup|watchdog_memory_starved"} == 1
```

Collectors that front the exporter with a metric-name allowlist must add
`hermes.gateway.previous_exit` and `hermes.gateway.memory_pressure` (see step 4
of "Adding a new gauge/metric" below).

Cron execution lifecycle records arrive as `hermes.cron_execution` spans.
Alert or derive events from bounded attributes such as:

```text
hermes.status = failed|unknown
hermes.delivery_outcome = failed|not_configured
hermes.error_class = auth_failed|rate_limited|timeout|network_error|
                     dispatch_failed|interrupted|empty_response|
                     invalid_config|unknown
```

Recommended operator views:

1. one row per `service.instance.id` with gateway and configured local-platform
   state;
2. scheduler heartbeat, last-success age, running count, overdue count, and
   catch-up increase;
3. a cron lifecycle feed keyed only by opaque `hermes.job_key`;
4. separate alerts for box absence, local bridge down, scheduler stale, cron
   failed/unknown, delivery failure, and overdue/catch-up activity.

Keep alert thresholds and routing in deployment-owned configuration. Do not add
job names, prompts, outputs, schedules, destinations, raw errors, agent names,
or account identity merely to make a dashboard easier to read.

## Release-validation scenarios

Before accepting a deployment, force and verify all five cases through the real
collector and backend:

1. **Cron success:** observe `claimed -> running -> completed`, duration, and a
   truthful delivery outcome.
2. **Cron failure:** observe `failed` plus a bounded error class, with no raw
   exception or content in the decoded OTLP payload.
3. **Cron interruption:** stop the owning gateway during execution, restart it,
   and observe recovery to `unknown`.
4. **Locally owned bridge outage:** break one native connector, observe its
   bounded down/retrying/fatal state and recovery, and verify unaffected boxes
   remain healthy.
5. **Killed gateway:** terminate one canary, verify missing-series detection,
   restart it, and confirm the same opaque instance identity returns.

Hermes Agent-owned Relay transport health remains in scope. A separate gateway
or connector service remains authoritative for any shared connected-platform
state that it owns and should export that state through its own telemetry path.

For every scenario, verify the signal and alert clear on recovery, other boxes
remain unaffected, collector failure stays fail-open, and decoded metrics,
spans, logs, and resource attributes remain content-free.

## Local smoke test (no Docker)

```bash
# terminal 1: capture collector on :4318
python scripts/observability/otel_capture_collector.py \
  --host 127.0.0.1 --port 4318 --log ~/.hermes/cache/scratch/hermes_otel_capture.jsonl

# terminal 2: drive the real exporter through lifecycle transitions,
# a fatal platform, and a structured warning event, then flush
python scripts/observability/gateway_health_export_probe.py \
  --endpoint http://127.0.0.1:4318/v1/traces \
  --log ~/.hermes/cache/scratch/hermes_otel_capture.jsonl --wait 8
# exit 0 prints: {"requests": 6, "paths": ["/v1/logs", "/v1/metrics", "/v1/traces"]}
```

## Maintaining and extending this plane

This plane is a **fixed, enumerated, content-free vocabulary** by design. Adding
a signal is not just "emit a new metric" — every new name and attribute must be
declared in each layer that enforces the bounded vocabulary, or it is silently
dropped downstream. Follow the checklist for the change you are making. The
golden rule: **a new signal that is emitted but not declared in every layer
looks like a code bug but is a vocabulary-registration bug — nothing errors, the
signal just never arrives.**

### Content-free invariant (applies to every change)

Before adding anything, confirm it cannot carry content. Numbers, booleans,
ages, durations, monotonic counts, and one-way hashes are safe. **Never** add an
attribute that can hold a job name, prompt, output, schedule, destination, raw
exception text, file path, agent name, account id, or free-form string. When
you must key a record to a job/entity, hash it (`sha256(...)[:24]`, see
`_job_key` in `agent/monitoring/cron_health.py`) — never emit the raw id. All
string attributes that could touch user input must pass through
`redaction.redact_for_export` and be truncated (see `_span_attrs` in
`agent/monitoring/otlp_exporter.py`).

### Adding a new gauge/metric

1. Emit it in the snapshot builder (`agent/monitoring/gateway_health.py`
   `build_gateway_health_snapshot`, `cron_health.py` `build_cron_health_snapshot`,
   or a sibling reader wired into `_read_runtime_snapshot` in
   `gateway_health_export.py`). Best-effort: never let a reader raise into the
   collection loop — wrap it and log a **content-free WARNING with the exception
   TYPE name only** (the pattern the cron and background-work readers use), so a
   future regression is visible instead of silently dropping the signal.
2. Register the dotted metric name in the observable-gauge `metric_names` list in
   `gateway_health_export.py::_start_metric_provider`. **A gauge that is emitted
   in the snapshot but not registered here is never observed.**
3. Add the export-table row and an alert example in this file.
4. If the deployment fronts the exporter with an OpenTelemetry Collector that
   uses a metric-name allowlist (a `filter/...` processor with `name != "..."`
   guards), add the new name there too — otherwise the collector drops it before
   the backend. This is not repo code, but it is the single most common reason a
   correctly-emitted new metric never appears; call it out in the PR so the
   deploying operator updates their collector config.

### Adding a new subsystem (a new family of signals)

Mirror the cron pattern (`cron_health.py` + its wiring): put the read/projection
logic in its own module, expose one `build_<subsystem>_health_snapshot()` that
returns bounded `GatewayMetric`s (and events if any), and extend it into
`_read_runtime_snapshot` with the same best-effort try/except-WARNING guard.
Then do the "adding a metric" checklist for each new name, and the "adding an
attribute" checklist for each new event attribute. Add a release-validation
scenario below for the subsystem's failure mode.

### Extending the error-class / status / source / state vocabularies

These are the closed enums that keep the plane bounded. Extend the SET, then the
classifier, never one without the other:

- **Cron** (`agent/monitoring/cron_health.py`): `_KNOWN_STATUSES`,
  `_KNOWN_SOURCES`, `_KNOWN_DELIVERY_OUTCOMES`, and the `classify_cron_error`
  keyword buckets. Anything not in the set is coerced to `unknown` on the way
  out, so a new value that is not added to the set is invisible.
- **Gateway/platform** (`agent/monitoring/gateway_health.py`):
  `_KNOWN_GATEWAY_STATES`, `_KNOWN_PLATFORM_STATES`, and `classify_gateway_error`.

Rules: keep the vocabulary SMALL and operationally meaningful (an error class
should map to an operator action, not to an exception subclass); a new bucket
must match on a stable keyword, not on message text that could vary; update the
`hermes.error_class = ...` list in this file's alert section and the enum's unit
test so the contract is asserted, not frozen as a count.

### Adding a content-free attribute to an existing event/span

Add the key to the per-kind `_KEEP_BY_KIND` allowlist in
`agent/monitoring/otlp_exporter.py` (applied by `_span_attrs`; unlisted keys are dropped), run
it through redaction if it is ever string-shaped, and — as with metrics — if the
deployment's collector has a span-attribute `keep_keys(...)` allowlist, add the
attribute there too or it is stripped in transit.

### Verify the whole chain, not just emission

Emitting is necessary but not sufficient. Confirm the signal survives all the
way to the backend, because the enums, the `metric_names` registration, the
emitter attribute allowlist, and any collector allowlist each drop unlisted
values with no error:

```bash
hermes monitoring status                 # posture
python scripts/observability/gateway_health_export_probe.py \
  --endpoint http://127.0.0.1:4318/v1/traces \
  --log ~/.hermes/cache/scratch/cap.jsonl --wait 8          # drive the real exporter
```

Decode the captured OTLP payload and assert the new name/attribute is present
AND that no content leaked. When a real collector sits in front, add its
allowlist entries and re-verify against the backend, not just the local capture.

## Status reports to a deployment URL

Separate from the OTLP export above, and off unless the hosting deployment turns
it on. A deployment that wants to know its gateway is alive without polling it
stamps `GATEWAY_STATUS_REPORT_URL` into the gateway's launch environment. The
gateway then POSTs a small report to that URL about every two minutes (`beat`).
When it suspends its own machine under scale-to-zero, it starts one more
(`goodbye`) just before it asks for the suspend, and does not wait for it.
No beat follows a goodbye for up to a minute, so a late beat cannot contradict
it while the machine goes down. A gateway whose suspend was not accepted, or
that sees its wall clock jump as it does when its machine resumes, sends its
next beat without waiting out the minute.

- **Only the deployment can turn it on.** There is no default URL and no
  `config.yaml` key. The variable is launch-only: a value in an agent's `.env` or
  from a secret source is ignored, and the `.env` writers refuse it. A warm slot
  starts reporting only after claim, using the same launch URL on restart.
- **URL shape.** An absolute `https` URL whose `t` query parameter holds the
  credential, the shape of `GATEWAY_RELAY_SLEEP_URL`. The gateway moves the
  credential into `Authorization: Bearer` and sends to the URL without it. The
  URL and the credential are never logged.
- **One sender per machine and report URL.** Only the default agent's gateway
  reports, and it holds a machine-local lock for the URL while it does, so a host
  that runs one gateway per agent sends one stream of reports.
- **Not passed on.** The URL, like `GATEWAY_RELAY_SLEEP_URL`, is removed from
  the environment of the processes the gateway starts for the agent (the
  terminal tool, agent and delivery workers). A gateway it starts or restarts
  inherits the ones it was launched with, and so does `hermes update`, which
  restarts gateways. An agent's own `GATEWAY_RELAY_SLEEP_URL` still wins for that
  agent's gateway. A gateway started by hand from the terminal tool does not
  inherit either; it still loads a sleep URL set in its agent's `.env`.
- **Interval.** Two minutes with 10% jitter, unless the receiver sets another.
  A stored reply may carry `Report-Interval: <seconds>`, a positive whole
  number; the gateway then reports at that interval, kept within 60 and 600
  seconds, with the same jitter. A stored reply without a valid one sets the
  interval back to two minutes, and the header on any other reply is ignored.
  The interval is held in memory only, never in a file, `config.yaml` or the
  environment: every gateway process starts at two minutes and sends its first
  report at once.
- **Replies.** `2xx` is stored. `429`/`503` wait for `Retry-After`, at most 10
  minutes. `401`/`403` back off 2, 4, 8, 16, 32 and then 60 minutes until a
  report is stored again. A network error or another `5xx` gets one retry a few
  seconds later. A goodbye is never retried, but a wait asked for in its reply
  holds the next beat. The reply body is never read: a receiver can set the
  interval and ask for a wait, and cannot steer the gateway in any other way.
- **Stop.** A gateway that begins to stop, for a restart or for good, tries one
  last beat that says it is not running, with the state `draining`. One attempt
  with a three-second limit, never retried, and skipped while a wait or a
  back-off is running or within the silence after a goodbye. The stop does not
  wait for it; the process's exit does, so a stopped gateway can exit about
  three seconds later when the sender lock, the status read or the receiver is
  slow to answer. A gateway that ends
  without stopping (`SIGKILL`, a crash) sends none.

What a report carries, and nothing else:

| Field | Content |
| --- | --- |
| `v`, `kind`, `seq`, `boot_id` | Contract version `1`, `beat` or `goodbye`, a counter per process, a random id per gateway start |
| `status.gateway_running` | `true`; `false` in the last beat of a gateway that is stopping |
| `status.gateway_state` | Lifecycle state code |
| `status.gateway_exit_reason` | Bounded code or `null`, never free text |
| `status.gateway_platforms` | Per platform key: `state` and, when one is set, `error_code` |
| `status.nous_session_valid` | `valid`, `terminal` or `unknown`; absent when the gateway could not read it |
| `status.version` | The release version, as `/api/status` shows it; absent when it could not be read |
| `status.memory` | `pressure` (`ok`, `elevated`, `critical` or `unknown`), `system_total_mb`, `system_available_mb`, `last_boot_suspected_oom` and `boot_id` (when this gateway life started); absent when it could not be read |
| `status.disk` | `pressure` for the volume that holds the Hermes home, the same four levels; absent when it could not be read |

`status` is the form the dashboard's public `/api/status` body already has, cut
down to these fields. Platform keys are the ones that endpoint shows:
`<platform>`, or `<profile>:<platform>` for a platform the gateway serves for
another agent. `memory` and `disk` are the advisory readouts of that body
without their other numbers: no process size, swap, disk size or free space is
sent. No install id, agent list, session counts, messages, prompts, config,
error text, paths or commit are sent.

The contract and its test vectors are in `tests/fixtures/status_report/v1/`; the
code is `gateway/status_report/`.

## Boundaries and roadmap

The `hermes monitoring` CLI intentionally exposes `status` only. This first
release covers only Hermes Agent-owned service-health and operational-diagnostic
signals, including Hermes Agent-owned Relay transport health. Team Gateway's
authoritative shared connector/platform state is explicitly out of scope, as
are product analytics, audit/quality reporting, and detailed execution traces.
Shared client usage metrics and enterprise trace telemetry are being designed on
the NeMo Relay integration with their own consent, policy, and export
boundaries; this monitoring plane stays narrow so an operator can enable it
without touching any content-bearing signal. The telemetry surface may be
reorganized as that lands.
