---
sidebar_position: 5
title: "Scheduled Tasks (Cron)"
description: "Schedule automated tasks with natural language, manage them with one cron tool, and attach one or more skills"
---

# Scheduled Tasks (Cron)

Schedule tasks to run automatically with natural language or cron expressions. Hermes exposes cron management through a single `cronjob_manage` tool with action-style operations instead of separate schedule/list/remove tools.

## What cron can do now

Cron jobs can:

- schedule one-shot or recurring tasks
- pause, resume, edit, trigger, and remove jobs
- stop a run that is already in flight, without touching the job's schedule
- attach zero, one, or multiple skills to a job
- deliver results back to the origin chat, local files, or configured platform targets
- run in fresh agent sessions with the normal static tool list
- run in **no-agent mode** — a script on a schedule, its stdout delivered verbatim, zero LLM involvement (see the [no-agent mode](#no-agent-mode-script-only-jobs) section below)
- fire on **external events** — a webhook route with `cron_job` set fires the job the moment something happens (a PR gets feedback, a service posts an alert) instead of waiting for the next scheduled tick. See [Event-Triggered Cron Jobs](../messaging/webhooks.mdx#event-triggered-cron-jobs).

All of this is available to Hermes itself through the `cronjob_manage` tool, so you can create, pause, edit, and remove jobs by asking in plain language — no CLI required.

### Jobs Hermes schedules for you

Hermes is proactive with jobs: when you mention something time-bound or worth watching for yourself (an appointment, a trip, a deadline, a habit, a reply you owe, a price or page to re-check), it creates a job that would help, usually a one-shot or a few runs, and tells you in one line what it scheduled. How much it asks first depends on what the job can do, worked out from the job as it will be saved (its delivery target, any script, its toolsets) and from where the request came from, never from the model's own claim:

| Tier | What it is | What happens |
|---|---|---|
| You asked | Your own message this turn asked for it, and the job can only message you (your chat, Inbox or home channel; no script; read-only toolsets; not pinned to a model) | A quick review by the approval model (`auxiliary.approval`) checks your message against the job. On approval it saves without a card, and Hermes replies with one line naming the job and the undo command (`/cron remove <id>`). The Desktop app shows an Undo button under the reply instead of the command; when you use it, Hermes is told at your next message that the job is gone. Any other verdict, an error or no approval model shows the card instead; it never saves silently. Steering or correcting Hermes while it is still working on that message also brings the card, since you may have changed your mind. |
| Hermes suggested | Hermes proposed it, and it only messages you | Nothing is saved while Hermes works. When its reply is done, one card (**Schedule these jobs?** when it holds several) lists every job it proposed in that turn, however many steps it took. The CLI, TUI and Desktop give each job its own checkbox; on messaging platforms the buttons allow or deny the whole card. In the CLI, TUI and Desktop one line then says which jobs were saved, left out or could not be saved. Hermes learns your answer at your next message. A turn you stop or that fails shows no card: its proposals are dropped and Hermes is told so. |
| Acts outward | It can post somewhere other than your own chat, runs a script (its code is shown), or uses toolsets that write, run code or reach your apps | Its own card every time, with the reason it asks. **Always allow new jobs** never covers it. |

A job Hermes makes without naming toolsets, and that only messages you, runs with the read-only toolsets among `web`, `search`, `x_search`, `vision` and `session_search` that your `cron` platform has enabled (no MCP servers; none enabled means no tools), so its tier is true of the job that runs. Narrowing the `cron` platform later narrows these jobs too, and widening it never gives one more than you approved. Once you change a job's toolsets yourself, it runs with that list as is. One that needs more (terminal, files, a browser, an MCP server) has to name those toolsets, and then counts as acting outward. Each card says why it appeared (quoting what you said), when the job runs and when it stops (`1 run only`, `3 runs, last ...`, `runs until you stop it`), the model it runs on, and who sees the result.

**Deny** saves nothing. **Always allow new jobs** is permanent: it is stored as `cron_create` in `command_allowlist` in `config.yaml` and holds in every later session until you delete that entry (**Allow for this chat** lasts only for the session). It stops the *Hermes suggested* cards: those jobs save at once and Hermes says in one line what it saved. It still asks for jobs that act outward, and for every edit. **Change this job?** lists each change to an existing job's prompt, schedule, runs, delivery, monitor, script, toolsets, working directory or model as old → new, and also asks before Hermes resumes a job you paused; pausing, running and removing never ask. A card answered after the run time it showed has passed saves nothing; when that run comes before the card's own deadline, the card says *Answer before …*.

#### Repeating a task you just had done

In the CLI, TUI and Desktop app, Hermes can also offer to repeat a task it just finished: a morning news brief, a weekly report, an inbox digest, a price or status check. The offer comes on the same card, under the reply, with a schedule and instructions already filled in and *you just had this done once* as the reason. Nothing is saved unless you allow it. If the task used files, the terminal or your apps, the card says the job can use them too.

This is being tried out first: half of new installs that [share metrics](../../developer-guide/relay-shared-metrics.md) get it, chosen at random on your machine. Everyone else waits for the result.

Each task is offered once. If you deny the card, or type your next message instead of answering it, Hermes doesn't offer that task again, in this chat or a later one. A chat shows at most one such offer. There is none for one-off work (writing, translating, fixing something, looking up a fact), for a task one of your jobs already covers, in a scheduled run, a subagent, `hermes chat -q` or a messaging app, once you have chosen **Always allow new jobs**, or with a model on a local server.

To decide, Hermes asks your chat's model one short extra question after the reply, only when the task used tools and at most three times per chat. The question reuses the chat's prompt cache and appears in the session's usage as `routine_offer`.

#### Approvals and turning it off

Cards do not follow `approvals.mode`: with approvals off or yolo, new jobs and edits still ask. Where nobody can answer a card (a cron run that may schedule, `hermes chat -q`, kanban workers, the API server and other unattended platforms) jobs save at once, as before, and Hermes is not told to propose any. Jobs you create from the CLI, the dashboard or Desktop's Scheduled Jobs page never ask. Paused jobs are listed everywhere (`/cron list` in chat, `hermes cron list`, the dashboard), tagged paused.

To keep Hermes to the jobs you ask for:

```yaml
cron:
  proactive: false   # default: true
```

This withholds the instruction to propose jobs, starting with the next session. Asking for a reminder still works and goes through the tiers above. Offers to repeat a finished task stop at once.

It also stops new suggested automations (`/suggestions`) from being added on their own, for example when an installed skill offers a schedule or a plugin proposes one. The setting is read from the profile the suggestion would be saved to, at the moment it is saved, so an offer that started under another profile is not added after you switch. A value Hermes cannot read as on or off (`proactive: maybe`) counts as off until you fix it. `/suggestions catalog` still adds the starters you asked for, and pending suggestions stay listed.

:::tip
**Which model does a cron job run on?** Resolution at fire time is: per-job pin → `cron.model` in `config.yaml` → the main agent model from `hermes model`.

- **Per-job pin** — a job that carries its own model. Set it to a specific model via the dashboard, `hermes cron create/edit --model … --provider …`, or by editing `~/.hermes/cron/jobs.json`; or **lock in the current main model** with `hermes cron create/edit --pin` (the agent's `cronjob_manage` tool can do this too with `pinned=true`, but only when you ask it to). `--unpin` (`pinned=false`) releases the lock. The agent cannot point a job at a *different* model — inference pins are user-owned.
- **`cron.model` / `cron.model_provider`** — a cron-fleet default: every unpinned job runs on this model, independent of your chat model. Set it once (`hermes config set cron.model <name>`) and switching your chat model with `hermes model` or `/model` never touches your cron fleet.
- **Main agent model** — when neither of the above is set, a job runs on whatever `hermes model` / `/model` is set to **at the moment it fires**. Change your main model and every unpinned job follows on its next run.

Whichever provider a job resolves to, its provider-specific request settings (e.g. `request_overrides` such as `extra_body`/`extra_headers` for custom providers) carry into the scheduled run just like an interactive session.

`hermes setup --portal` is the lowest-friction option for unattended runs since OAuth refresh is automatic. See [Nous Portal](../../integrations/nous-portal.md).
:::

:::tip
**Per-job reasoning effort.** A job can pin its own thinking level, independent of the model pin: one of `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, `ultra`. When set, it overrides both the global `agent.reasoning_effort` and per-model `agent.reasoning_overrides` for that job's runs (`none` disables thinking). Set it via `hermes cron create/edit --reasoning-effort high`; pass an empty string on edit to clear the pin and follow config again. (It is deliberately not exposed on the agent's `cronjob_manage` tool — model configuration stays a user decision.) Levels a model doesn't support are clamped or omitted by the provider at request time — pinning `xhigh` on a model that caps at `high` runs at `high`. The pin has no effect on `no_agent` jobs (there is no LLM call to tune). Use it to run heavy scheduled analyses at `high` while cheap recurring jobs run at `minimal`, without touching your global default.
:::

:::warning
Cron-run sessions cannot recursively create more cron jobs. Hermes disables cron management tools inside cron executions to prevent runaway scheduling loops.
:::

## Admission recovery

Agent-backed runs retain their fire identity until output and a durable delivery handoff are recorded.
The scheduler reconciles unfinished receipts on each tick, including after an owner restart. A known
terminal result is handed to the delivery queue without running the agent again; duplicate handoffs
and bookkeeping use the original fire identity. Delivery interrupted after a send claim stays
unknown and is not retried automatically.

An interrupted execution or a prepared fire that cannot be found stays paused for operator review.
Recovery never creates another admission for it. Paused jobs are not automatically resumed, even
when their completed result is recovered. `hermes cron run` exits nonzero for a known synchronous
execution failure; background dispatch is not a terminal success/failure verdict.

## Remember a cursor between runs

Use a job's notepad for small pieces of state, such as the last processed issue ID. Use the **job ID** from `hermes cron list`, not its display name:

```bash
hermes cron notepad JOB_ID set cursor 42
hermes cron notepad JOB_ID get cursor
hermes cron notepad JOB_ID list
hermes cron notepad JOB_ID delete cursor
```

A scheduled agent sees nonempty notes in its prompt. Don't store secrets here. Advance the cursor only after processing succeeds. Each value can hold 16 KiB of UTF-8 text, with 64 KiB total per job including keys. Removing the job clears its notes.

The Markdown files under `cron/output/JOB_ID/` are separate from notes and execution history. Hermes keeps the newest 50 per job by default. Set `cron.output_retention` to a nonpositive number only if you manage cleanup yourself.

To re-arm a one-shot job, use `hermes cron resume JOB_ID --at 2030-01-01T09:00:00Z` with your desired future timestamp, **or** `hermes cron resume JOB_ID --run-now`. This changes the scheduled run, unlike a manual test fire.

## Creating scheduled tasks

### In chat with `/cron`

```bash
/cron add "in 30m" "Remind me to check the build"
/cron add "every 2h" "Check server status"
/cron add "every 1h" "Summarize new feed items" --skill blogwatcher
/cron add "every 1h" "Use both skills and combine the result" --skill blogwatcher --skill maps
```

### From the standalone CLI

```bash
hermes cron create "every 2h" "Check server status"
hermes cron create "every 1h" "Summarize new feed items" --skill blogwatcher
hermes cron create "every 1h" "Use both skills and combine the result" \
  --skill blogwatcher \
  --skill maps \
  --name "Skill combo"
```

### Through natural conversation

Ask Hermes normally:

```text
Every morning at 9am, check Hacker News for AI news and send me a summary on Telegram.
```

Hermes will use the unified `cronjob_manage` tool internally.

## Pre-dispatch configuration validation

Before constructing any agent machinery for a scheduled run, the scheduler
validates that the job's configuration can actually produce a successful run:

- the provider API key resolves (skipped for an unpinned job when a
  `fallback_providers` chain is configured, since the fallback path may rescue a
  missing primary key; a pinned job does not use that chain, so it is always
  checked),
- attached skills are ready (no missing required environment variables,
  commands, or credential files),
- delivery platform targets are known and have gateway credentials configured
  (`local`/`origin` targets are never checked),
- every MCP server the job names in its own `enabled_toolsets` resolved to at
  least one tool for this agent. A server that connected earlier in this
  gateway and is only reconnecting after a network blip (router reboot, DNS
  failure) does **not** block: the job runs with the tools that did resolve and
  the gateway log notes which servers were skipped (once per outage). A server
  that never connected for this agent (wrong URL or credentials, or a server
  another agent owns under a multiplexer), or one parked on a permanent error
  such as revoked credentials, blocks the run.

When validation fails, the job's `last_status` becomes `blocked_config`, ONE
alert is delivered (it is not repeated every tick), and **no LLM call is
made** — a misconfigured job never spends tokens. The next healthy run clears
the blocked state so a future configuration break alerts again.

A missing-credential verdict names the agent and `HERMES_HOME` the scheduler
read, e.g. `provider credential missing: No Codex credentials stored … [profile
'default', HERMES_HOME /opt/data]`. When an interactive session with "the same"
credential works, compare that path with the shell's `HERMES_HOME`: a gateway
started without the shell's environment (Docker `HOME` vs `HERMES_HOME`, a
service unit) or a multiplexed satellite agent reads a different `auth.json`
and `.env` than the shell does.

To disable the validation and restore the old behavior (the run proceeds and
fails during execution):

```yaml
cron:
  preflight: false
```

Or: `hermes config set cron.preflight false`

## Moving unpinned jobs to a new global default

An unpinned job follows the main agent model, so `hermes model` moves your cron fleet with it.
When you want a job to *stay* on a model:

```bash
hermes cron edit <job_id> --pin                                   # lock the current main model onto one job
hermes cron edit <job_id> --provider <provider> --model <model>   # pin an explicit model
hermes cron edit <job_id> --unpin                                 # follow the main model again
hermes config set cron.model <model>                              # every unpinned job, without touching chat
```

`hermes cron list` and the `cronjob_manage` tool report `pinned` per job.

## Skill-backed cron jobs

A cron job can load one or more skills before it runs the prompt. Each skill loads exactly as it does from `/skill-name` in a chat session, including the `[Skill config ...]` block with its resolved `metadata.hermes.config` values from `config.yaml`.

### Single skill

```python
cronjob_manage(
    action="create",
    skills=["blogwatcher"],
    prompt="Check the configured feeds and summarize anything new.",
    schedule="0 9 * * *",
    name="Morning feeds",
)
```

### Multiple skills

Skills are loaded in order. The prompt becomes the task instruction layered on top of those skills.

```python
cronjob_manage(
    action="create",
    skills=["blogwatcher", "maps"],
    prompt="Look for new local events and interesting nearby places, then combine them into one short brief.",
    schedule="every 6h",
    name="Local brief",
)
```

This is useful when you want a scheduled agent to inherit reusable workflows without stuffing the full skill text into the cron prompt itself.

## Running a job inside a project directory

Cron jobs default to running detached from any repo — no `AGENTS.md`, `CLAUDE.md`, or `.cursorrules` is loaded, and the terminal / file / code-exec tools run from whatever working directory the gateway started in. Pass `--workdir` (CLI) or `workdir=` (tool call) to change that:

```bash
# Standalone CLI (schedule and prompt are positional)
hermes cron create "0 9 * * *" \
  "Audit open PRs, summarize CI health, and post to #eng" \
  --workdir /home/me/projects/acme
```

```python
# From a chat, via the cronjob tool
cronjob_manage(
    action="create",
    schedule="0 9 * * *",
    workdir="/home/me/projects/acme",
    prompt="Audit open PRs, summarize CI health, and post to #eng",
)
```

When `workdir` is set:

- `AGENTS.md`, `CLAUDE.md`, and `.cursorrules` from that directory are injected into the system prompt (same discovery order as the interactive CLI)
- `terminal`, `read_file`, `write_file`, `patch`, `search_files`, and `execute_code` all use that directory as their working directory
- The path must be an absolute directory that exists — relative paths and missing directories are rejected at create / update time
- Pass `--workdir ""` (or `workdir=""` via the tool) on edit to clear it and restore the old behaviour

:::note[Isolation]
Each agent run binds its `workdir` to that run's unique task identity. Workdir jobs therefore use the normal parallel pool without mutating process-global terminal state or leaking paths between concurrent runs. Set `cron.max_parallel_jobs` if you want to limit total cron concurrency.
:::

## Per-job timezone

By default a job's cron expression is read in your agent's timezone (`timezone:` in `config.yaml`). A job can pin its own zone instead, so one agent can serve several markets:

```bash
hermes cron create "0 9 * * 1-5" --timezone Asia/Hong_Kong "HK market open brief"
hermes cron create "0 9 * * 1-5" --timezone America/New_York "US market open brief"
```

- The expression is the pinned zone's **wall clock**: `0 9 * * *` fires at 09:00 in that zone, and stays at 09:00 across that zone's DST changes.
- Omit it (or pass `--timezone ""` on edit) to inherit the agent timezone. A job without the field behaves exactly as before.
- An offset-less one-shot timestamp (`2026-06-01T09:00:00`) is also read in the job's zone; a timestamp that carries its own offset is already an instant.
- Changing the zone recomputes `next_run_at` immediately, so the next fire happens at the new zone's wall clock.
- An `interval` job has a fixed duration and no wall clock, so a pin has no effect on it.
- The run-time line the job's prompt carries (`[CURRENT RUN TIME: ...]`) is stated in the pinned zone, so a 09:00 New York job is told 09:00 EST, not the agent's local time. `hermes cron list`, `/cron list` and `cronjob_manage(action="list")` show the pinned zone next to the schedule.

### Pinned and local-time jobs in a shipped agent [#pinned-and-local-time-jobs-in-a-shipped-profile]

A [agent distribution](../profile-distributions.md) can ship both kinds of job in one `cron/jobs.json`. Jobs that pin `timezone` fire on that zone's wall clock for every installer. Jobs without it follow each user's own `timezone:` in their `config.yaml`. Leave `timezone:` out of the shipped `config.yaml` if users should keep their own zone: `hermes profile update` preserves a user's `config.yaml` by default.

```json
{
  "jobs": [
    {"id": "premarket0001", "name": "pre-market", "prompt": "US pre-market update before the 09:30 NYSE open.",
     "schedule": "0 9 * * 1-5", "timezone": "America/New_York", "deliver": "origin"},
    {"id": "morningbrf01", "name": "morning-brief", "prompt": "My personal morning brief.",
     "schedule": "0 7 * * *", "deliver": "origin"}
  ]
}
```

With this file a London user gets the pre-market update at 14:00 (13:00 during the week in between, when the UK has left summer time and the US has not), a Hong Kong user at 21:00 or 22:00, and a Los Angeles user at 06:00. All three get the morning brief at 07:00 their own time. Install and update reject a shipped job whose `timezone` is not an IANA zone and name the job, so a typo cannot silently become each user's local time. Write a job with `hermes cron create ... --timezone America/New_York` in the authoring agent and commit the resulting `cron/jobs.json`, or write it by hand: `schedule` may be the same string `hermes cron create` takes, and the scheduler fills in `next_run_at` and the runtime fields. Give every shipped job a stable `id`, because update matches on it.

## Catch-up window

A missed cron occurrence is run late only inside a catch-up window: half the job's period, clamped to 2 minutes–2 hours. `--grace-minutes` overrides that per job (0–1440):

```bash
hermes cron edit market-open --grace-minutes 0    # never catch up: skip a missed occurrence
hermes cron edit market-open --grace-minutes 180  # run up to 3h late
```

`0` means never catch up; `--grace-minutes ""` restores the computed window. It only applies to cron expressions — `once` and `interval` schedules have no missed wall clock to catch up on.

## Jitter

Jobs that share a cron schedule all start in the same second, which can trip a provider's rate limit. `--jitter-seconds N` (0–3600) starts each scheduled run of that job a fixed 0–N seconds after its slot:

```bash
hermes cron edit nightly-digest --jitter-seconds 300   # start somewhere in the first 5 minutes
hermes cron edit nightly-digest --jitter-seconds 0     # back to starting on time
```

The delay is never early and never moves the schedule: the 09:00 run is still the 09:00 run, the next one is still at its usual time, and each job keeps the same delay for a given slot across gateway restarts (it comes from the job, the slot and a random value stored once per profile). It is capped below the job's catch-up window, so a delayed run is never counted as missed. Until its delay passes the job simply is not due yet, so `hermes cron cancel` has nothing to stop and `hermes cron pause` still applies.

The agent sets the same thing with the `jitter_seconds` field of the `cronjob` tool. Only cron-expression schedules are spread: one-shot reminders and `every` intervals run exactly, manual runs (`hermes cron run`, Run now) start immediately, and a job fired by an external scheduler provider is not delayed again.

## Editing jobs

You do not need to delete and recreate jobs just to change them.

:::tip[Job reference]
The `<job_id>` placeholder below (and in [Lifecycle actions](#lifecycle-actions)) also accepts the job's name (case-insensitive) — handy when you remember `morning-digest` but not the hex ID. An exact job ID takes precedence over name matches; if the reference is not an ID and a name matches more than one job, the command refuses and prints the candidate IDs so you can disambiguate.
:::

### Chat

```bash
/cron edit <job_id> --schedule "every 4h"
/cron edit <job_id> --prompt "Use the revised task"
/cron edit <job_id> --skill blogwatcher --skill maps
/cron edit <job_id> --remove-skill blogwatcher
/cron edit <job_id> --clear-skills
```

### Standalone CLI

```bash
hermes cron edit <job_id> --schedule "every 4h"
hermes cron edit <job_id> --prompt "Use the revised task"
hermes cron edit <job_id> --skill blogwatcher --skill maps
hermes cron edit <job_id> --add-skill maps
hermes cron edit <job_id> --remove-skill blogwatcher
hermes cron edit <job_id> --clear-skills
```

Notes:

- repeated `--skill` replaces the job's attached skill list
- `--add-skill` appends to the existing list without replacing it
- `--remove-skill` removes specific attached skills
- `--clear-skills` removes all attached skills

## Lifecycle actions

Cron jobs now have a fuller lifecycle than just create/remove.

### Chat

```bash
/cron list
/cron pause <job_id>
/cron resume <job_id>
/cron run <job_id>
/cron remove <job_id>
```

### Standalone CLI

```bash
hermes cron list
hermes cron pause <job_id_or_name>
hermes cron resume <job_id_or_name>
hermes cron run <job_id_or_name>
hermes cron cancel <job_id_or_name>
hermes cron remove <job_id_or_name>
hermes cron edit <job_id_or_name> [...flags]
hermes cron status
hermes cron tick
```

What they do:

- `pause` — keep the job but stop scheduling it
- `resume` — re-enable the job. A recurring job whose slot came due while it was paused keeps that slot due, so the next tick fires one catch-up run (or logs the skip when `cron.catch_up_missed: false`) instead of silently jumping to the next occurrence; otherwise the next future run is computed
- `run` — request a manual run **now**, not a dry run. A local script can finish before the CLI returns, even without a running gateway. Check the reported outcome before retrying: a request can also be forwarded, queued or skipped. A manual run is an extra fire: the scheduled run still happens and the `repeat` count is not spent, so test-firing an `in 30m` reminder keeps the real one (a run once the slot is already due is that scheduled run)
- `cancel` — stop the job's **current** run (see [Stopping a run in flight](#stopping-a-run-in-flight-hermes-cron-cancel))
- `remove` — delete it entirely
- `edit` — modify schedule, prompt, delivery, etc.
- `tick` — run one scheduler pass and exit (for a system crontab or other external
  scheduler). **The gateway must be running:** agent jobs execute inside the gateway, and a
  tick never starts one. With no gateway up, agent jobs are skipped with a logged reason
  (`hermes cron list` shows it) and fire on the next tick after `hermes gateway start`; their
  schedule is not advanced or penalised. `no_agent` script jobs still run from a bare tick.

**Name-based lookup.** The mutating verbs (`pause`, `resume`, `run`, `cancel`, `remove`, `edit`) plus the agent's `cronjob_manage` tool now accept a job **name** (case-insensitive) in place of the hex ID. The agent and CLI both prefer an exact ID match if one exists; ambiguous name matches (multiple jobs sharing the same name) are refused with the full list of candidate IDs so you can pick one explicitly. Names are not unique, so this guard is load-bearing — it prevents silently mutating the wrong job when two share a name.

### Pausing everything: `hermes pause`

`hermes pause [--reason ...]` is the global emergency stop (`hermes resume` lifts it). While it is engaged no scheduled cron fire starts, whichever door it arrives through: the built-in ticker skips its dispatch, the managed-cron (hosted scheduler) fire webhook answers `503` with `Retry-After: 60` so the scheduler redelivers the fire after you resume, and the [misfire catch-up](#misfire-catch-up) sweep stays idle instead of force-firing everything that was held back. Runs already in flight are never killed, and nothing is lost: due work catches up on the first tick or sweep after `hermes resume`. Explicit manual runs (`hermes cron run`, the dashboard's Trigger button) are an operator override and still execute while paused.

### Stopping a run in flight: `hermes cron cancel`

`pause` only suppresses future fires — a run that is already executing keeps going until it
finishes or hits a timeout. When a run is wedged (a script blocked on network I/O, an agent
turn that will not end), stop just that run:

```bash
hermes cron cancel <job_id_or_name>
hermes cron cancel <job_id_or_name> --reason "wedged on the staging API"
```

The schedule is untouched: the job stays enabled and its next fire happens as planned. What
changes is the current run.

- **Script jobs** (`--script`, including [no-agent mode](#no-agent-mode-script-only-jobs)) get the
  whole process tree terminated — `SIGTERM` to the script's process group, escalating to
  `SIGKILL` after a grace period, and backgrounded grandchildren included. This is the same
  teardown a script timeout already performs, so nothing new is left running behind the job.
- **Agent jobs** have the in-flight turn interrupted at its next checkpoint.

The cancel is a *request*, not a kill: it is recorded against that run's execution id and picked
up at the run's next cancel check (well under a second for a script). The run then books a
`cancelled` row with its reason, so `hermes cron runs <job_id>` shows why it stopped instead of an
unexplained timeout or a bare failure. A cancelled run sends no failure notice and does not count
toward the job's failure streak. The same stop is available as `POST /api/cron/jobs/{id}/cancel`,
as the agent's `cronjob_manage` action `cancel`, and in the Desktop: a job with a run in flight
shows **Stop** in its header (it reads **Stopping…** until the run has booked its `cancelled`
row, then a *Run cancelled* toast confirms it).

**Removing a job stops its live run.** `hermes cron remove` (and the dashboard/Desktop delete or
the agent's `remove` action) cancels a run that is in flight, booked `cancelled` with the reason
"job removed while running", instead of letting it keep spending tokens on a result nothing
will keep.

Cancelling a job with nothing running is a safe no-op that says so, and a cancel that arrives
after the run has already finished changes nothing. A cancel cannot undo side effects the run
already performed — it stops the run, it does not roll it back.

### Creating a job paused (safe canary)

Create a canary without a create-then-pause scheduling race:

```bash
hermes cron create "every 1h" "Post the digest" --paused --paused-reason "Awaiting review"
hermes cron resume <job_id>
```

`--paused` stores `enabled: false`, `state: paused`, `next_run_at: null`, a pause
timestamp and an auditable reason in the first locked write, without registering a
trigger. Omit the reason to store "Created paused; awaiting operator approval."
Omit `--paused` to retain normal enabled creation. `--paused-reason` requires
`--paused`; invalid values are rejected before persistence.

The same `paused` boolean and optional `paused_reason` string are accepted by
`cron.jobs.create_job`, the cron management tool's `create` action, the gateway
`POST /api/jobs`, and the dashboard `POST /api/cron/jobs`. Resume schedules the next
future run.

In the desktop app, choose **Save paused** to review the routine before pressing
**Resume**. Desktop reads `GET /api/cron/jobs/paused/{draft_id}` to identify the
machine and the actual profile behind the selected agent, including a remote
alias. It sends `paused: true` in a single POST to the same route, guarded by
`expected_install` and `expected_profile`. If the destination changes or an
older server lacks the route, Desktop stops rather than creating an enabled
routine or sending the draft to another agent.

If the response is lost, retry **Save paused** in the same sheet on the same machine.
Pressing Enter also retries paused. An unchanged retry opens the original routine.
If you changed the draft after the server saved it, open the saved routine in
**Routines** to edit it instead. Closing the sheet and starting a new routine
creates a new draft, so check the list first. A retry cannot restore a deleted
or expired routine. The profile keeps an empty marker named by a hash of the
draft key, not the routine's name, instructions, or schedule.

To make a routine by typing, open **Routines** and write what should happen and when
in the field at the top, for example `every weekday at 8, summarize my unread mail`.
Enter opens a new chat with the agent you are using and sends the request. Hermes asks
for what is missing or suggests it, then shows a card with the name, the time and the
first run: Enter or **Allow** saves the routine, and it appears in **Routines**. Without a
connected model or machine nothing is sent, and the text stays in the field. **New routine** opens the form.

To change a routine in words instead of the form, open it in **Routines** and choose
**Ask agent to edit**. Desktop opens a new chat with that routine's own agent, on
the machine it lives on, and fills the composer with an unsent request naming the
routine and its job id, so another agent's routine with the same name is never the
one changed. Finish the sentence and send it when ready. The request also asks the
agent to say so, rather than create a new routine, if the job no longer exists.

Pausing prevents automatic fires, not operator overrides: existing
explicit **Run now** / force-run behavior remains available and can resume and run
the job. It is not a security boundary against an operator who can run jobs.

## Agent-managed scheduling (cron jobs that manage cron jobs)

By default, agents launched *by* the scheduler cannot use the `cronjob_manage` tool —
a scheduled job cannot create, edit, or remove other jobs. Opt in via
`config.yaml`:

```yaml
cron:
  allow_agent_scheduling: true   # default: false
```

Cron applies managed settings even when the profile has no `config.yaml`.
The exception is `cron.allow_agent_scheduling`: follow-up scheduling stays off
until the file exists. An empty mapping (`{}`) is enough to use the managed value.

When enabled, a scheduled agent can manage the cron table like any chat
session: schedule follow-up one-shots from within scheduled work, tune its own
cadence, or run a "cron librarian" job that reconciles the whole table
(list, then update/remove/create as needed). Two properties keep this sane:

- **One flat, user-owned table.** Jobs created from a cron run land in the
  same `jobs.json` as every other job with no special ownership — you can
  list, edit, or remove them exactly as if you had created them yourself.
- **No dangling delivery.** A cron run is ephemeral, so `deliver: origin`
  from inside one is resolved **at create time** to the creating job's own
  concrete target (`platform:chat_id[:thread_id]`, or `local` if the creating
  job delivers nowhere). A job created by a scheduled agent can never point
  its output at a session that no longer exists. Explicit targets
  (`local`, `all`, `telegram:<chat_id>`) are honored verbatim.
- **A job may remove itself and still report.** The "watch for X, tell me
  once, then stop" pattern — a recurring job whose run calls
  `cronjob_manage(action="remove", job_id=<its own id>)` and then answers — delivers
  that final response and records the run as `completed`; the job record and
  its `cron/output/<job_id>/` directory are gone afterwards and the final run
  is not written there. Deleting the record from *outside* the run (another
  process, or a replacement job reusing the id) still discards the stale
  run's output, as before.

Prefer prompts that update existing jobs (list first, then update by ID)
over ones that create new jobs each run.

## How it works

**Cron execution is handled by the gateway daemon.** The gateway ticks the scheduler every 60 seconds, running any due jobs in isolated agent sessions.

```bash
hermes gateway install     # Install as a user service
sudo hermes gateway install --system   # Linux: boot-time system service for servers
hermes gateway             # Or run in foreground

hermes cron list
hermes cron status
```

`hermes cron status` reports whether the scheduler is alive (gateway process, ticker heartbeat, last successful tick) and the soonest scheduled run across your active jobs, ordered by actual instant even when jobs store different UTC offsets. A `next_run_at` that is already more than 15 minutes in the past is never shown as an upcoming "Next run": `cron status` prints `⚠ Next run <time> is OVERDUE — passed 7h ago but the job has not fired`, `cron list` and the in-chat `/cron list` label the row `Overdue:`, the dashboard and the Desktop cron panel (including a Bot's Routines card) show `Overdue since`, and when the scheduler has stopped ticking `status` (with the gateway down) and the dashboard Cron page also say when it last ticked. That is the signature of a scheduler that stopped ticking — restart the gateway (`hermes gateway restart`) so the next tick picks the overdue job up, or run it right away with `hermes cron run <id>`.

For a named agent served by the default-agent multiplexer, `hermes cron status` names that scheduler host and reports the named agent's own heartbeat health. Missing or stale heartbeats point to `hermes --profile default gateway restart`. `cron list` and `cron create` also warn when that heartbeat is missing or stale; `cron status` additionally checks the last successful tick and reports tick errors.

#### Cron store not writable (full disk, read-only mount, permissions)

When the cron store (`~/.hermes/cron/`, or the agent's own `cron/` directory) can't be written, for example because the disk is full (`ENOSPC`), the mount is read-only (`EROFS`) or the permissions are wrong (`EACCES`), the scheduler does not run a job whose run it can't record. That prevents double fires after recovery. The ticker keeps running. It stops attempting the doomed writes and re-checks the store about once a minute. The outage shows up in four places:

- `hermes cron status` probes the store itself and leads with `⚠ Cron store is NOT writable — scheduled jobs are being skipped`. Below that it shows the store path, the OS error, the last successful write and how many due runs have not fired. `hermes cron list` prints a one-line banner.
- `hermes doctor` warns when the store is not writable, or when its filesystem has less than 100 MB free.
- The gateway posts one notice to the agent's home channels when the store becomes unwritable and one when it has stayed writable for an hour (a store that fails again within that hour posts nothing more, so the last notice always matches its state). Both respect `display.suppress_warning_notifications` and use the agent's `display.language`.
- Monitoring exports `hermes.cron.store.writable` (0 while any agent's store served by this gateway is unwritable, else 1) and `hermes.cron.store.skipped_runs` (summed over those stores).

To fix it, free disk space on the filesystem holding the store, remount it read-write, or fix the ownership and permissions of the store directory so the gateway user can write it. You don't need to restart anything. On the next tick that can write, each job that stayed due fires **once** under the normal [misfire catch-up](#misfire-catch-up) rules, not once per missed tick. A one-shot that came due during the outage fires once instead of expiring (unless the gateway restarts while the store is unwritable).

### Gateway scheduler behavior

On each tick Hermes:

1. loads jobs from `~/.hermes/cron/jobs.json`
2. checks `next_run_at` against the current time
3. starts a fresh `AIAgent` session for each due job
4. optionally injects one or more attached skills into that fresh session
5. runs the prompt to completion
6. delivers the final response
7. updates run metadata and the next scheduled time

A file lock at `~/.hermes/cron/.tick.lock` prevents overlapping scheduler ticks from double-running the same job batch.

### Restart-safe workers under systemd

When the gateway runs as a systemd service, each due job is handed to an external worker process launched in a transient user scope (`systemd-run --user --scope`), so restarting the gateway mid-job does not kill the job. Creating that scope needs a user systemd session; hosts without one (containers, minimal LXCs, a service user without linger) cannot provide it.

By default cron then **degrades**: the job still runs as a separate external process with the same execution handoff, but without cgroup isolation, so a gateway restart during the job kills it (the execution ledger records that). One warning is logged per gateway process. To fail closed instead — skip the job and record the error on the job row — set:

```yaml
cron:
  require_restart_safe_scope: true
```

The lasting fix is a user session for the gateway user: `sudo loginctl enable-linger <gateway-user>` (and `XDG_RUNTIME_DIR` / `DBUS_SESSION_BUS_ADDRESS` in the unit for system-level installs), then restart the gateway. Kanban workers always require a scope under the managed gateway regardless of this key: a spawn the host cannot scope is recorded on the card as an infrastructure failure and retried later, never charged to the card (see the [Kanban docs](kanban.md#workers-and-systemd-cgroups)).

The worker is the gateway's own interpreter running `python -m cron.scheduler`, with the gateway's checkout pinned on its `PYTHONPATH` (plus any entries the gateway itself was started with), so it imports the same Hermes tree the gateway runs — regardless of the venv's editable-install mapping, the unit's `WorkingDirectory`, or `PYTHONSAFEPATH` on the host. A worker that dies before acknowledging the handoff records its own stderr tail in the job's last error and in the execution ledger, so the failing import (or whatever killed it) is named instead of a bare exit code.

A worker (or a gateway) that spans an in-place `hermes update` keeps the code it booted on: the whole bookkeeping path that runs after a job finishes (status, next run, execution ledger, incidents, failure notice) is loaded when the cron package is imported, never on first use minutes later against a tree that has since moved on. Delivery targets are resolved once before the job body too (agent jobs in preflight, script-only jobs right before their script), so `deliver: telegram:<chat>` and other platform targets do not first import plugin or send code after the run. The finished run is therefore always recorded, and its delivery handed off, on the generation that started it; from the restart-safe worker the platform send itself is made by the gateway through the delivery queue.

### Execution history

Hermes records each claimed cron attempt in the agent-local
`~/.hermes/cron/executions.db` before executor or provider dispatch. Attempts
move through `claimed`, `running`, and one immutable terminal state:
`completed`, `failed`, or `unknown`. After restart — and before every manual
`hermes cron run` / `/cron run`, so a one-shot invocation with no scheduler
running heals the ledger too — Hermes marks an abandoned attempt `unknown` only
when the original PID and process-start fingerprint prove that its owner is
gone, or when a live owner has been **silent** for longer than the derived
stale bound (`max(3 × HERMES_CRON_TIMEOUT, script timeout, 2 h)`): the run
monitor stamps `progress_at` on the attempt while the agent is still calling
tools or streaming, so a healthy multi-hour job is never reclaimed mid-run, while
a worker deadlocked on a lock stops stamping and is released once the bound
passes. Unknown attempts are audit records and are never automatically rerun.

Inspect recent attempts with `hermes cron runs [job-id] --limit 20` (alias:
`history`); each row shows the run's status and what happened to its message
(`delivery=delivered`, `NOT delivered`, `nothing sent`, …). Terminal history is bounded: the newest
1,000 runs across all jobs, plus at least the newest 30 of every recurring job, so a
frequent job cannot push out a weekly one. Deleted and one-time jobs get no extra
share. Active attempts are never pruned. The
ledger is included in quick backups.

Scheduled attempts also record their exact scheduled instant, separately from
the time they were claimed. If an old `jobs.json` snapshot re-arms an occurrence
that the retained ledger records as completed, Hermes skips that replay and
re-anchors recurring jobs. This works even when the snapshot predates the
dispatch stamp or the original run started late. Explicit manual runs do not
consume a scheduled occurrence's identity.

This is not an exactly-once side-effect guarantee: legacy rows without an
identity, pruned history, unavailable ledgers, and interrupted attempts cannot
prove completion. Restoring the ledger itself to an older backup also removes
that evidence. External fire callbacks identify the currently accepted store
claim, not an upstream scheduled slot absent from the callback.

### Repeated-failure review nudge

Each job tracks a `failure_streak` — consecutive failed runs (delivery
failures don't count). A run that fails before the agent is reached at all —
a bad import after a half-applied update, a provider client that cannot be
constructed — counts and alerts the same as one the agent itself failed. When
a *recurring* job's streak reaches the threshold, the failure message
delivered to chat gains a review nudge telling you the job has failed N runs
in a row and suggesting you fix, pause (`hermes cron pause <job>`), or remove
it. Any successful run resets the streak, and `hermes cron list` shows the
streak alongside a failing job's last run. One-shot jobs never nudge.

```yaml
cron:
  failure_nudge_threshold: 3   # default; 0 disables the nudge
```

### Automatic re-runs when the model was unreachable

A recurring job whose run fails with a transient network or DNS error before
a single model call was made — the classic case is a fire right after the
computer wakes, while the VPN or Wi-Fi is still reconnecting — does not sit
out a whole period. The scheduler re-runs it automatically after **5, 15, and
30 minutes** (inspired by Claude Cowork's scheduled-task re-runs), then falls
back to the normal schedule. Because zero API calls were made, the re-run is
spend-neutral and cannot duplicate any side effect. Re-runs also do not count
toward a job's `repeat` limit: the occurrence they repeat already counted once.

The same ladder covers a provider outage before the first reply: when the
model's server answers every attempt with a 5xx error, an overload (529/503) or a
timeout, and the agent's own retries run out without a single completed model
call, the run is re-run on the same schedule. Rate limits and usage walls are
handled by the quota hold below; authentication, billing and policy refusals are
never re-run.

The same protection covers a narrower storage outage: if a turn fails closed
because the session store stayed locked **before any tool ran in that turn**,
it re-runs after **1 and 5 minutes**. A locked-store failure after a tool may
have run is never re-run automatically, because repeating it could duplicate
that tool's effects.

Jobs with a pre-run `script` are never re-run this way: the script already ran
before the failure and may have consumed its trigger (for example deleted a
readiness file), so a re-run could see `wakeAgent: false` and report a silent
success that did none of the work. The same goes for monitor jobs
(`monitor_script` / `monitor_url`), which record the changed output before the
agent runs, so a re-run would see "no change" and stay silent, and for manual
run-nows (`cronjob run`, dashboard Run), whose one-off prompt is used up by the
failed run and whose pending scheduled slot must stay in place. Their failure
alerts as usual.

A one-time job gets the same 5, 15 and 30 minute re-runs when the provider was
down, but only if it may run late (`--catch-up on`), and only for that cause.
Any other one-time job fails once and alerts. A run in which the model replied
even once is never repeated, so the task is not done twice.

While a re-run is pending, the interim failure notice is suppressed — you get
the real result when a re-run succeeds, or a normal failure alert once the
ladder is exhausted. Any run that gets past the transient gate (success or
failure) resets the ladder.
Retries never fire past the schedule's own next occurrence when that comes
sooner.

```yaml
cron:
  retry_unreachable: false   # default true; disables the automatic re-runs
```

### Holding a job through a closed provider usage window

The mirror case: the provider says exactly how long it will stay closed. When
the scheduler resolves a subscription provider (currently the OpenAI Codex
usage probe) and the provider reports its usage limit exhausted with a
`retry after <N>s` hint (often many hours), and the whole fallback chain is
unavailable, re-firing a sub-hourly job into that window is guaranteed to fail
identically on every tick — and to alert every time. A 429 the model API
returns mid-run is not held this way; it is retried on the normal cadence.

Instead, the scheduler **parks the job**: the one failure alert says the
window is closed and that the job is held. If the provider reopens well before
a **sparse** cron job's next natural occurrence (at least half a schedule
period early), a blocked scheduled occurrence retries once at that recovery
boundary; a second quota failure waits for the natural schedule. Dense
schedules, manual runs and interval jobs retain their natural next run.
Otherwise, missed occurrences are coalesced and
`next_run_at` moves to the first scheduled occurrence after the window. The
parked instant is stored as `quota_hold_until`; nothing fires or alerts before
it. Any run that reaches the model clears the hold. One-shot jobs are not held.

### Failure incidents: alert once, remind on a cooldown, acknowledge

A recurring job that keeps failing with the *same* error alerts you **once**,
not on every run. Each failure is recorded as a durable **incident**, keyed by
the job plus a normalized signature of the error text (case, whitespace and
measured durations such as `idle for 603s` are ignored), in the same per-agent
ledger database as the execution history; the first failure of a signature is
always delivered, and repeats are then withheld while the incident is `alerted`
(the run is still recorded — `hermes cron runs` and the failure streak see it,
only the ping is held back).

```yaml
cron:
  failure_repeat_alert_hours: 6   # still broken after this long → one reminder ping,
                                  # then silent again; 0 = alert on every failing run
```

Anything that changes the picture alerts immediately: a *different* error mints
its own incident and pings at once, and a successful run re-arms the signature
so the same error after a green run alerts again. If the incident ledger cannot
be read, the ping is delivered rather than swallowed.

```bash
hermes cron incidents                 # list incidents (newest activity first)
hermes cron incidents --state alerted # filter: detected | alerted | resolved | closed
hermes cron incidents ack <id>        # acknowledge — silence this signature for good
```

Acknowledging an incident silences the failure ping for that exact signature
only, reminders included. Nothing else changes: the run history still records
every failure, the failure streak keeps counting, and the moment the job starts
failing with a *different* error a new incident is minted and alerts fire
again.

A successful run marks every open incident for that job `resolved`, so the
list reflects current health rather than every failure the job ever had. If
the job later fails with the *same* error, the resolved incident re-opens as
`detected` and you are alerted again. Acknowledged (`closed`) incidents are
the exception: a success leaves them alone, and a repeat stays silent.

Incident lifecycle: `detected` (failure recorded) → `alerted` (at least one
failure ping reached delivery; `alerted_at` is the latest one and starts the
reminder cooldown) → `resolved` (the job ran OK afterwards; re-opens on a
repeat) or `closed` (acknowledged; terminal for that signature). Stored error
text is secret-redacted and truncated before it is written.

### Fleet health check: `hermes cron doctor`

`hermes cron doctor` is a read-only health check over every active job. It prints grouped, per-job issues and exits `1` while any finding stands, including historical late or catch-up dispatches (`0` when no findings remain).

A successful catch-up does not clear the lateness warning; the next on-time dispatch does. A watchdog such as `hermes cron doctor || alert` can therefore keep alerting for a full schedule interval after the host wakes, even if the catch-up succeeds.

```bash
hermes cron doctor
```

Checks per active job:

- last run failed (`last_status` not ok, with the recorded error). A run the pre-run check blocked for a missing provider login or API key is checked again: if the credential works now, doctor says it is fixed, when the job runs next, and that `hermes cron run <id>` runs it now (skill, delivery and MCP blocks keep the recorded error),
- last delivery failed (the output was produced but never reached you),
- last dispatch was late or caught up after a missed schedule (`last_dispatch`); this warning clears at the next on-time fire,
- a scheduled fire could not reach the runner (`last_fire_error`), with the recorded timestamp and a shortened reason; this warning clears after a successful run,
- `next_run_at` missing, or parked in the past beyond a 15-minute ticker
  grace window — the "job is silently not firing" signal (scheduler dead,
  gateway down, or a wedged fire-claim),
- script missing, not a file, or resolving outside `HERMES_HOME/scripts`,
- `no_agent` job with no script,
- configured `workdir` that no longer exists.

Doctor never mutates jobs or state — it only reports. Pair it with
`hermes cron incidents` (durable failure records) and `hermes cron runs`
(attempt ledger) when digging into a flagged job.

## Delivery options

When scheduling jobs, you specify where the output goes:

| Option | Description | Example |
|--------|-------------|---------|
| `"origin"` | Back to where the job was created | Default on messaging platforms |
| `"local"` | Save to local files only (`~/.hermes/cron/output/`) | Default on CLI |
| `"telegram"` | Telegram home channel | Uses `TELEGRAM_HOME_CHANNEL` |
| `"telegram:123456"` | Specific Telegram chat by ID | Direct delivery; on the job's own origin chat it keeps the topic the job was created in (Telegram and Slack only) |
| `"telegram:-100123:17585"` | Specific Telegram topic | `chat_id:thread_id` format |
| `"telegram:-100123:1"` | The forum's General topic | Posts top-level even when the job was created in a topic |
| `"discord"` | Discord home channel | Uses `DISCORD_HOME_CHANNEL` |
| `"discord:#engineering"` | Specific Discord channel | By channel name |
| `"slack"` | Slack home channel | |
| `"whatsapp"` | WhatsApp home | |
| `"signal"` | Signal | |
| `"matrix"` | Matrix home room | |
| `"mattermost"` | Mattermost home channel | |
| `"email"` | Email | |
| `"sms"` | SMS via Twilio | |
| `"homeassistant"` | Home Assistant (plugin) | Uses `HASS_HOME_CHANNEL`; requires the [`homeassistant` plugin](../messaging/homeassistant.md) |
| `"dingtalk"` | DingTalk | |
| `"feishu"` | Feishu/Lark | |
| `"wecom"` | WeCom | |
| `"weixin"` | Weixin (WeChat) | |
| `"bluebubbles"` | BlueBubbles (iMessage) | |
| `"qqbot"` | QQ Bot (Tencent QQ) (plugin) | Uses `QQBOT_HOME_CHANNEL`; requires the [`qqbot` plugin](../messaging/qqbot.md) |
| `"inbox"` | The Desktop/Web Inbox: the run's own session, unread, continuable | Default for jobs created in a Desktop/Web chat (not Bot Chat) |
| `"bot-chat"` | This agent's canonical Bot Chat — the bot reads the output and responds | Machine-local |
| `"bot-chat:research"` | Another local agent's Bot Chat | Validated at create time |
| `"all"` | Fan out to every connected home channel | Resolved at fire time |
| `"telegram,discord"` | Fan out to a specific set of channels | Comma-separated list |
| `"origin,all"` | Deliver to the origin **plus** every other connected channel | Combine any tokens |

The agent's final response is automatically delivered to the configured `deliver:` target — the agent does not send messages itself, so there is nothing to call in the cron prompt.

Delivered output is secret-redacted on the way out, on every lane: the platform message, the
session mirror (payload and the job name spliced around it), and a `bot-chat` turn. Credential
shapes (vendor-prefixed API keys, tokens, `KEY=value` assignments) are masked even when
`security.redact_secrets: false` — that setting governs your own logs, not what leaves the
machine — and a redactor failure replaces the payload rather than sending it unscanned.
Credential-named URL query parameters are not stripped (magic links and pre-signed URLs are
legitimate cron output), and user-chosen secrets with no recognisable shape are not detected.
The run document under `cron/output/<job_id>/` keeps the agent's response as written.

### Delivery failures are a distinct status

Execution and delivery are tracked separately. When the agent run succeeds but
the output never reaches the target (platform 5xx, rate limit, stale session,
adapter returned no positive evidence of a send), the job records
`last_status: delivery_failed` — never a plain `ok` — with the reason in
`last_delivery_error`. `hermes cron list` shows it in yellow as
`delivery_failed: <reason>`, `hermes cron doctor` reports it as a delivery
issue, and a manual `cronjob run` reports `success: false` with the delivery
error. A delivery failure does not count toward the job's `failure_streak`
(the agent did its job); the next fully successful run returns the status to
`ok`.

A failed delivery stays visible after later runs:

- **An incident, and a notice when there is somewhere else to send it.** Each
  failed send opens (or refreshes) one `delivery_failed` incident per job and
  target, listed by `hermes cron incidents`. One `ran, but delivering its
  result failed: <reason>` notice goes to the job's `failure_deliver` when set.
  Otherwise it goes to the home channel of the platform that refused, but only
  when that home is a different destination: the target that refused is never
  sent to again. With neither, nothing is sent and the failure stays in
  `hermes cron runs` and `hermes cron incidents`. The notice follows the same
  throttle as failure pings: a target that refuses every run sends one notice,
  then a reminder only after `cron.failure_repeat_alert_hours`. Acking the
  incident silences it. The next clean send resolves it. A notice that itself
  fails never triggers another notice. A refusal seen before any notice
  destination existed is notified on the next refusal after one is configured.
  A send cut off by a gateway exit may have arrived, so its notice says the
  result `may not have been delivered` instead.
- **`last_delivery_error` survives silent runs.** A `[SILENT]` or `no_change`
  tick sends nothing, so it keeps the previous send's error. Only a later send
  clears it.
- **`hermes cron runs` prints each run's delivery outcome**: `delivered`,
  `NOT delivered`, `unknown (may have arrived)` (a send cut off mid-way, which
  is never retried), `delivery pending`, `not delivered: no target`,
  `nothing sent` (a silent run) or `notice withheld`. When the delivery queue
  file exists but cannot be read, a failed send shows as
  `failed or cut off (queue unreadable)` and a warning in the log names the file.
- **Continuity says when the user never saw the last output.** With
  `continuity=true`, if the previous run's message was refused, had no target,
  or was never confirmed, the injected "previous output" block says so. The
  next run then doesn't treat it as already reported. When the send was cut off
  mid-way, the block says the message may already have arrived and that missing
  confirmation alone is no reason to resend it.

### Inbox delivery (`inbox`)

`inbox` files each run's own session (the transcript the scheduler already writes for that
fire) into the agent's **Inbox**, a sidebar entry in the Desktop app and the Web app with an
unread badge and a notification when a new result lands. Nothing is copied: the inbox item IS
the run session, and its read state is the session's normal unread watermark on the backend,
so every client sees the same unread items.

**A run that compressed is filed at its live tip.** Rotation gives the conversation a continuation
child and carries the inbox marker to it, so the item you open is the transcript that produced the
preview, not the truncated segment the fire started in. The listing reads the newest live marked
sessions under a cap, through an index on the marker, so its cost is the page rather than the
agent's history.

**Default.** A job created from a Desktop or Web chat that is not the canonical Bot Chat, with
`deliver` omitted or `origin`, delivers to `inbox`. Before this, such a job wrote its result
into the creating chat as a note. Jobs created in the Bot Chat keep Bot Chat delivery, and
CLI/TUI jobs keep the local-chat note. A script-only job (`no_agent`) writes no run session, so it
keeps its old default, and an explicit `inbox` target on one is refused when the job is created
or updated. A fire that fails before its run session exists has nothing to file, so its notice
goes to the chat that created the job, as `origin` did.

**Continuing.** Open an item and reply from the Desktop or the Web app. A run that finished becomes
an ordinary chat on the surface you reply from: on that first message the session's frozen cron
policy is rebuilt once as a fresh chat of that client (the Desktop gets its normal toolset,
`desktop_ui` included, and the Desktop platform hint), and the run's stored system prompt is
rebuilt for it. That one turn re-sends the prompt prefix uncached; afterwards the conversation is
cached like any other chat. A run that is still executing stays read-only until it finishes, and
a reply from the CLI or TUI keeps the run read-only.

### Replying in a job's chat

A job's chat only ever runs that job. Type a message into one that is not an Inbox item and it
continues in a new ordinary chat instead: the job's transcript is copied there, your message runs as
its next turn with your normal model and tools, in the job's `workdir` when it has one, and the job's
chat keeps a note saying so. The job is not run again, and each message you send from the job's chat
starts its own new chat, which the Desktop app opens for you. A reply from the CLI or TUI, which
cannot follow it there, keeps the run read-only, as does a message sent before a gateway restart
that was still waiting for the job to finish. A message with attachments is refused with a card
asking you to start a new chat, and so are messages no person typed, such as a `hermes chat -q` run.

### Bot Chat delivery (`bot-chat`)

`bot-chat` delivers the output **into an agent's canonical "Bot Chat" session as a real message**. Unlike every other target — where the recipient is a human reading a channel — the recipient here is the bot itself: it receives the output as an incoming message, acts on anything that needs action, and responds in its chat. Use it when scheduled output should be *processed*, not just posted.

- `bot-chat` (bare) targets the job's own agent.
- `bot-chat:<profile>` targets another agent **on the same machine**. Names are validated against `hermes profile list` when the job is created; agents on other gateways or machines can never be targeted, so same-named agents across machines are unambiguous.
- Each delivery costs the target bot one full agent turn — mind the schedule frequency.
- Composes with other targets (`bot-chat,telegram`) but is never included in `all`.
- If the canonical chat is open in a mailbox-capable Desktop/TUI backend, delivery is **durably queued immediately**, whether the bot is idle or busy. Only that live owner runs the incoming turn; cron does not start a competing CLI writer. An agent that has no Bot Chat yet gets one created on first delivery. If the target agent's gateway is not running, or refuses the delivery for its own state (draining for a restart or update, compression busy, a full queue), nothing was handed over: the output is parked under its receipt ID in `cron/bot_chat_pending/` and a later tick hands it to the gateway once (parked outputs go oldest first). The run shows `delivery_queued` meanwhile. Cron never starts its own Bot Chat turn. A refusal about the delivery itself (for example a permission error) is recorded `delivery_failed` with the reason and is not retried.
- **Queued is not completed.** Cron records receipt IDs and `queued`/`claimed` statuses in `last_delivery_queued`, with delivery outcome `queued` (neither delivered nor failed). A successful job shows `delivery_queued`; genuine errors on other targets still take precedence as delivery failures. The bot may complete later. The durable receipt in the target agent's `runtime/bot_live_delivery/<receipt-id>.json` is authoritative for the turn itself. For an agent job the send rides the gateway delivery queue, and once the gateway has handed it to the bot the run settles to `ok` (accepted, not answered) while `last_delivery_queued` keeps the receipt; a refused hand-off settles to `delivery_failed`. Script-only (`no_agent`) Bot Chat deliveries stay `delivery_queued`: cron never rewrites that history when the bot's turn later completes.
- Rechecking the same execution inspects its existing receipt, even if the owner has disappeared. It never falls back to another writer after acceptance. `failed`, `cancelled`, or `ambiguous` receipts are not automatically replayed; inspect the chat and receipt before intentionally starting new work. Each new cron execution has a distinct delivery ID.

### Routing intent (`all`)

`all` lets you ship one cron job to every messaging channel you have configured, without having to enumerate them by name. It is **resolved at fire time**, so a job created before you wired up Telegram will pick up Telegram on the next tick after you set `TELEGRAM_HOME_CHANNEL`.

Semantics: `all` expands to every platform with a configured home channel. Zero is fine; the job simply produces no delivery targets and is recorded as a delivery failure upstream.

A home channel saved in `config.yaml` for a platform whose plugin is not loaded in that agent (not installed, disabled, or a platform that moved out of core) cannot be reached by `all` or by the origin-less `origin` fallback. The run reports it in `last_delivery_error` and logs one warning naming the platform and the command that fixes it, instead of skipping it silently.

`all` composes with explicit targets. `origin,all` delivers to the origin chat *plus* every other connected home channel, de-duplicating by `(platform, chat_id, thread_id)`.

### Telegram cron topic (`TELEGRAM_CRON_THREAD_ID`)

When Telegram topic mode is enabled, the root DM is reserved as a system lobby — replies sent there are rebuffed with a lobby reminder and `reply_to_message_id` is dropped, so you cannot reply to a cron message that landed in the main chat.

Point cron at a dedicated forum topic instead:

1. In Telegram, open the bot DM and create a topic named e.g. `Cron`. Long-press the topic header → **Copy link**; the trailing integer is the topic's `message_thread_id`.
2. Set `TELEGRAM_CRON_THREAD_ID=<that id>` in your `.env`.

This applies only to cron deliveries. `TELEGRAM_HOME_CHANNEL_THREAD_ID` (used elsewhere, e.g. restart notifications) is unchanged. Explicit `deliver="telegram:chat_id:thread_id"` targets continue to win over the env var. Replies to cron messages now arrive in the existing topic session, so you can act on them directly.

### Response wrapping

By default, delivered cron output is wrapped with a header and footer so the recipient knows it came from a scheduled task:

```
Cronjob Response: Morning feeds
(job_id: <id>)
-------------

<agent output here>

To stop or manage this job, send me a new message (e.g. "stop reminder Morning feeds").
```

When you reply to a wrapped delivery, the agent receives the quoted report marked as a past
scheduled delivery for reference, so its action items are not treated as a new request unless
your reply asks for them. A long delivery split into several messages is marked on every part,
not only the first. Unwrapped deliveries (`wrap_response: false`) carry no marker and are
quoted like any other message.

To deliver the raw agent output without the wrapper, set `cron.wrap_response` to `false`:

```yaml
# ~/.hermes/config.yaml
cron:
  wrap_response: false
```

#### Per-job override

A single job can override the global setting, for example to get one briefing delivered clean while every other job keeps its header. An override set on the job always wins; a job without one follows `cron.wrap_response`.

From the CLI:

```bash
hermes cron create "0 8 * * *" "Morning briefing" --no-wrap-response   # deliver raw
hermes cron edit <job_id> --wrap-response                               # force the wrapper on
hermes cron edit <job_id> --inherit-wrap-response                       # follow the global setting again
```

Through the `cronjob_manage` tool, set `wrap_response` to `on`, `off` or `inherit`. Leaving it out keeps the job's current setting, and a new job inherits. The dashboard API accepts `true`, `false` or `null` (inherit); any other value, including the string `"false"`, is rejected rather than stored.

### Push notifications (`cron.delivery.notify`)

Cron output is a *final* delivery, not a progress message, so by default it is
sent with the platform's notification flag set — on Telegram this means the
brief triggers a push even when the adapter's notification mode is `important`
(which otherwise sends with `disable_notification=true`, and users report the
silent brief as "never delivered"). To restore silent deliveries:

```yaml
# ~/.hermes/config.yaml
cron:
  delivery:
    notify: false   # default: true
```

The flag rides both the text send and any media attachments, so a run never
pushes for one and stays silent for the other.

### Delivery confirmation and the `UNVERIFIED` state

A live-adapter delivery is logged as delivered only on positive evidence from
the adapter: an explicit `success` that is not a filtered drop
(`delivered: false`), plus a `message_id` or `raw_response`. A result carrying
`success` but neither piece of evidence — the shape Slack, Matrix and
Mattermost adapters return — is still accepted (it is not proof of failure),
but the run is recorded on the job as `last_delivery_unverified` and surfaces
in `hermes cron list`:

```
⚠ Delivery UNVERIFIED: adapter acked slack:C0123456 without message_id/raw_response
```

and in `hermes cron doctor` as `last delivery unverified (...)`. The marker is
cleared by the next run that delivers with evidence. An empty payload (no text
and no media) is never handed to an adapter; it fails closed and is reported in
`last_delivery_error` instead of being logged as delivered.

### Continuable jobs (reply to a cron delivery)

By default a cron delivery is fire-and-forget: the message is sent, but it does
not live in the chat's conversation history, so if you reply to it the agent
has no record of what it said. Set a job **continuable** and the delivered brief
becomes a conversation you can reply into — the agent has the brief in context
instead of asking "what is Task #2?".

Opt-in, **default off**. Enable globally in config, or per-job via the `cronjob_manage`
tool's `attach_to_session` (which overrides the global setting for that one job):

```yaml
# ~/.hermes/config.yaml
cron:
  mirror_delivery: false   # set true to make cron deliveries continuable
```

Behaviour is **thread-preferred**, scoped to the job's own conversation:

- **Thread-capable platforms** (Telegram topics, Discord/Slack/Matrix threads): each
  delivery opens its own dedicated thread and the brief is seeded into that
  thread's session, so a reply in-thread continues with full context. A
  recurring job (e.g. a daily brief) opens a fresh thread per run, keeping each
  delivery's follow-up discussion isolated.
  A job created *inside* a Telegram topic (or another thread) keeps delivering to
  that topic instead, since its origin pins it. To give such jobs a fresh thread
  per run too, set `platforms.telegram.extra.cron_fresh_thread_per_run: true`
  (Telegram forum topics; Discord cannot nest a thread inside the job's thread,
  so a Discord job created in a thread keeps delivering there). It only affects
  deliveries back to the job's own topic; an explicit `chat_id:thread_id` target
  is never overridden.
- **DM-only platforms** (WhatsApp, Signal, SMS): no threads exist, so the brief
  is mirrored into the target DM session instead (the origin DM, or the home DM
  for fallback and bare-platform jobs) — the DM itself is the continuation surface.

Only the job's **own conversation** is ever touched:

- the **origin chat** the job was created in;
- the **home-channel fallback** when `deliver: origin` captured no origin (jobs
  created by scripts, or from a session on the request/response `api_server`
  platform, which cannot receive a delivery) — the
  user's primary conversation standing in for the origin;
- a job's **single explicit `platform:chat` target**, but only when the job
  itself opts in with `attach_to_session: true` — the job author declares that
  target a conversation. The global `mirror_delivery` flag alone never makes an
  explicitly-addressed chat continuable.

Broadcast expansions (`all`) are never made continuable. A user-written bare
platform name (`deliver: slack`) addresses that platform's home channel
deliberately and follows the same rules as the home-channel fallback above.
After upgrading, existing `deliver: <platform>` jobs with `cron.mirror_delivery: true`
can open a new thread per run on thread-capable platforms. Set `attach_to_session: false`
on a job to opt out of this thread-per-run behaviour.

The mirror is written as a labelled user turn (`[Cron delivery: <task name>]`), which keeps
the conversation history alternation-safe across all model providers.

#### Flat, in-channel continuation (Slack)

The thread-preferred behaviour above mints a dedicated thread on every
delivery. If you'd rather have a continuable job land **flat in the channel
timeline** — no thread — set the Slack **continuable surface** to `in_channel`:

```yaml
# ~/.hermes/config.yaml
slack:
  cron_continuable_surface: in_channel   # default: thread
  reply_in_thread: false                 # required pairing (see below)
  require_mention: false                 # so a plain reply continues the job
```

In `in_channel` mode the brief is delivered as an ordinary top-level channel
message (no thread is opened), and your reply continues the job via the
channel's shared session. Three settings work together:

- **`cron_continuable_surface: in_channel`** — skips thread creation on delivery.
- **`reply_in_thread: false`** (required) — makes the bot answer your reply
  *flat* in the channel and key it to the same whole-channel session the brief
  was seeded into. Without it the continuation still works but arrives in a
  thread (it falls back safely to thread-style continuation, never a dropped
  reply — the gateway logs a warning at startup so you can spot the mismatch).
- **`require_mention: false`** (or add the channel to `free_response_channels`)
  — so you can reply with a plain message; otherwise the bot only wakes when you
  `@`-mention it on each reply.

Because the continuation is the **whole-channel** session, it is shared: other
chatter in the channel — and a second continuable in-channel job — join the same
rolling conversation. That is inherent to "flat in a channel" and is the same
tradeoff `reply_in_thread: false` users already accept; use the default
`thread` surface when you want each delivery's follow-up isolated.

This is a Slack capability today. Other platforms accept the key but fall back
to the `thread` surface (their continuation primitives differ); the choice is
per-platform, set under each platform's config. It's a gateway-side config flag
— a `/restart` picks it up; no Slack app reinstall is needed.

:::note[1:1 DMs]
`cron_continuable_surface` is a **channel** setting — a 1:1 DM has no
thread-vs-timeline split to choose between (the DM is already flat), so the key
has no effect there. What governs whether a DM cron delivery is continuable is
the separate, pre-existing knob **`slack.dm_top_level_threads_as_sessions`**:

- **`false`** — all top-level DMs share one rolling DM session, so a continuable
  cron brief and your reply land in the **same** session and the job continues in
  context. This is what you want for continuable cron in a DM.
- **`true`** (default) — each top-level DM message is its own session, so a reply
  to a delivered brief starts a *fresh* session that has no record of the brief.
  Continuation does not work in this mode (for cron or any other flat delivery).

So for a continuable cron job delivered to a 1:1 DM, set
`slack.dm_top_level_threads_as_sessions: false`. `cron_continuable_surface` is
not required (and is ignored) for DMs.
:::

### Silent suppression

For a successful run, return just `[SILENT]` to suppress delivery. The bracketed marker also works at the start of the response or on its own last line. A mention buried in a sentence, such as `Expected [SILENT] but found an error`, **does not** silence the alert. The output is still saved locally for audit (in `~/.hermes/cron/output/`), but no message is sent to the delivery target.

This is useful for monitoring jobs that should only report when something is wrong:

```text
Check if nginx is running. If everything is healthy, respond with only [SILENT].
Otherwise, report the issue.
```

A whole reply that is a damaged marker also stays silent: one dropped, extra, swapped or wrong letter (`[SLENT]`, `[SLIENT]`), a missing closing bracket, padding or invisible characters inside the brackets, code formatting (`` `[SILENT]` ``), or a reply cut off mid-marker (`[`, `[SIL`). A reply with any other words in it (`[SLENT] extra words`) or a different bracketed word (`[URGENT]`, `[SILVER]`) is delivered.

Failed jobs always deliver regardless of the `[SILENT]` marker — only successful runs can be silenced. For quiet monitoring jobs, prompt the agent to reply with only `[SILENT]` when there is nothing to report.

Hermes also tells the agent to report a check that failed or did not finish instead of staying silent, unless the job sets its own rule for failures. Smaller models can still miss this, so say it in the prompt when it matters (`Tell me if any check fails`). If you want fewer alerts, put your rule in the prompt, for example `Alert me only after 3 failures in a row` or `Ignore the staging site when it is unreachable`.

### Declaring a failed run

Runtime failures (exceptions, timeouts, an unreachable model) mark a run as failed. When the agent itself
finishes its turn but the work did not get done — for example a delegated subagent or a script it ran failed —
it can declare the run failed by putting `[CRON_FAILURE]` alone on the **first line** of its response, followed
by the explanation:

```text
[CRON_FAILURE]
The nightly export subagent exited with "disk full"; no report was produced.
```

The run is then recorded as failed (`last_status`, failure streak, `hermes cron runs` and `hermes cron incidents`
all reflect it) and the failure notice is delivered like any other failed run. The full response is still saved
under `~/.hermes/cron/output/` for triage. The marker is strict: mentioning or quoting `[CRON_FAILURE]` anywhere
else in a report leaves the run successful. Script-only (`no_agent`) jobs ignore it — a script signals failure
with a non-zero exit code.

A run in which every tool call was refused before it ran (by a plugin `pre_tool_call` block, a
guardrail or scope, or a terminal command the approval policy or a terminal guard refused) is recorded
as failed automatically. A run where at least one tool ran, or a text-only run, is unchanged; so is a
call that execution middleware answered without running the tool, since that may be a real result.
A call whose arguments were not valid JSON is not a refusal either. The failed run's line in
`cron/usage_audit.jsonl` still records the tokens the model used.

## Script timeout

Pre-run scripts (attached via the `script` parameter) have a default timeout of 3600 seconds (1 hour). This bounds the **script only** — skill-based / LLM-driven jobs run on a separate inactivity budget and are not capped by this value. If your scripts need a different limit, you can change it:

```yaml
# ~/.hermes/config.yaml
cron:
  script_timeout_seconds: 1800   # 30 minutes
```

Or set the `HERMES_CRON_SCRIPT_TIMEOUT` environment variable. The resolution order is: env var → config.yaml → 3600s default.

Cron also bounds post-run session and agent-resource cleanup. This happens after the LLM turn returns, so it is separate from the inactivity timeout. The default is 10 seconds per cleanup operation. If a storage or client finalizer stops returning, the scheduler logs an error, releases the job's in-flight guard, and allows later runs to dispatch instead of skipping that job forever.

```yaml
# ~/.hermes/config.yaml
cron:
  cleanup_timeout_seconds: 10
```

Set `cleanup_timeout_seconds: 0` only to restore the legacy unbounded cleanup behavior.

## Media send timeout

When a cron delivery includes media attachments (a generated PDF, TTS audio, an exported report) sent through a live gateway adapter, each attachment upload is bounded by a timeout — 300 seconds by default. Large files on slow uplinks can need more:

```yaml
# ~/.hermes/config.yaml
cron:
  media_send_timeout_seconds: 600   # 10 minutes per attachment
```

Or set the `HERMES_CRON_MEDIA_SEND_TIMEOUT` environment variable. The resolution order is: env var → config.yaml → 300s default. Each attachment's timeout then grows by 1.5x the time the file takes to upload at 128 KB/s (at most one hour), because a platform answers an upload only once the whole file has arrived. A timed-out attachment is recorded in the job's run status as a partial delivery failure (the text still delivers).

## Bot Chat delivery completion

A `bot-chat` delivery is admitted to the target agent's running gateway and executed there as a full agent turn. The job's run status records the admission receipt (`delivery_outcome=queued`) until the target's durable receipt settles; a retry of the same run reuses the same receipt and never re-admits. If the target agent's gateway is not running or briefly refuses the delivery, it is parked and admitted by a later tick under the same receipt; no local fallback turn is run.

## Standalone send timeout

When the live gateway adapter cannot deliver (or no gateway is running), a target is sent through the platform's standalone sender. That send is bounded by a wall-clock timeout — 60 seconds by default — so a transport that is mid-reconnect cannot pin the job run (and a pending restart drain behind it) indefinitely:

```yaml
# ~/.hermes/config.yaml
cron:
  standalone_send_timeout_seconds: 120
```

A delivery that carries attachments gets that timeout plus 1.5x the time its files take to upload at 128 KB/s (at most one hour), so a large file on a slow link is not reported as failed while it is still uploading. Text-only sends keep the configured value.

A timed-out send is recorded in `last_delivery_error` as `standalone send to <target> timed out after Ns`; the message may still land if the adapter had already accepted it.

## No-agent mode (script-only jobs)

For recurring jobs that don't need LLM reasoning — classic watchdogs, disk/memory alerts, heartbeats, CI pings — pass `no_agent=True` at creation time. The scheduler runs your script on schedule and delivers its stdout directly, skipping the agent entirely:

```bash
hermes cron create "every 5m" \
  --no-agent \
  --script memory-watchdog.sh \
  --deliver telegram \
  --name "memory-watchdog"
```

Semantics:

- Script stdout (trimmed) → delivered verbatim as the message.
- **Empty stdout → silent tick**, no delivery. This is the watchdog pattern: "only say something when something is wrong".
- Non-zero exit or timeout → an error alert is delivered, so a broken watchdog can't fail silently.
- `{"wakeAgent": false}` on the last line → silent tick (same gate LLM jobs use).
- No tokens, no model, no provider fallback — the job never touches the inference layer.

`.sh` / `.bash` files run under `bash` from `PATH` when available, otherwise `/bin/bash` (important on Windows Git Bash). Anything else runs under the current Python interpreter (`sys.executable`). `script` is always a **file**, never a command line: `--script "echo hi"` is refused at creation (write the command into `~/.hermes/scripts/hi.sh` and pass `hi.sh`). Scripts must resolve inside `$HERMES_HOME/scripts/` — relative names, absolute paths, and `~`-prefixed paths are accepted when the resolved target stays in that directory; paths that escape it are rejected. A Python `script` or `monitor_script` can also pin a user-managed venv (for packages the Hermes runtime doesn't carry) by passing `--interpreter ~/venvs/.../bin/python` at create/edit time — see [Using your own Python environment](../../guides/cron-script-only.md#using-your-own-python-environment). The Hermes-managed venv stays Hermes-owned; nothing is installed or restored automatically. The subprocess environment is sanitized (`_sanitize_subprocess_env`), so provider API credentials and other Hermes-managed secrets are **not** inherited by cron scripts.

#### Giving a script a credential

A script that must authenticate to an external service (an API token, a service-account key) gets it the same way terminal and `execute_code` children do — declare the variable name in the owning agent's `config.yaml` and define the value in that agent's `.env` (or an external [secret source](../secrets/index.md)):

```yaml
terminal:
  env_passthrough:
    - MY_SERVICE_TOKEN
```

The variable is forwarded into the script's environment with the **owning agent's** value: for a job that belongs to an agent served by a multi-agent gateway or the Desktop/dashboard backend, the value is resolved through that agent's secret scope, never the launch agent's process environment, and that agent's own `.env` credentials never reach another agent's scripts. Hermes-managed provider credentials (`OPENAI_API_KEY`, gateway tokens, …) cannot be declared — the sanitizer rejects them. On a single-agent install the script inherits what the gateway's `.env` put in the process environment, as before. Log presence (`set`/`MISSING`), never the value: script output is delivered verbatim.

### The agent sets these up for you

The `cronjob_manage` tool's schema exposes `no_agent` to Hermes directly, so you can describe a watchdog in chat and let the agent wire it up:

```text
Ping me on Telegram if RAM is over 85%, every 5 minutes.
```

Hermes will write the check script to `~/.hermes/scripts/` via `write_file`, then call:

```python
cronjob_manage(action="create", schedule="every 5m",
        script="memory-watchdog.sh", no_agent=True,
        deliver="telegram", name="memory-watchdog")
```

It picks `no_agent=True` automatically when the message content is fully determined by the script (watchdogs, threshold alerts, heartbeats). The same tool also lets the agent pause, resume, edit, and remove jobs — so the whole lifecycle is chat-driven without anyone touching the CLI.

See the [Script-Only Cron Jobs guide](../../guides/cron-script-only.md) for worked examples.

## Monitor mode (event-triggered jobs)

A monitor job attaches a cheap **source** to an LLM job. Every tick the scheduler runs the source first, hashes its exact output, and only wakes the agent when the output differs from the last agent-triggering tick. An unchanged tick costs no tokens and delivers nothing (it is recorded as a silent `no_change` run); a changed tick injects a `MONITOR CHANGE DETECTED` block — a capped unified diff plus the new output — into the prompt. The first tick always runs as the baseline. A source failure is an **error alert**, never a change, and the stored hash is left alone so a broken source cannot silently stop watching.

Three source kinds, mutually exclusive and incompatible with `--no-agent`:

| Source | Flag / tool field | What runs each tick |
|---|---|---|
| Script | `--monitor-script check.sh` / `monitor="check.sh"` | A script under `$HERMES_HOME/scripts/` (same containment and `--interpreter` rules as `--script`) |
| URL | `--monitor-url https://…` / `monitor="https://…"` | A bounded GET (30 s, 256 KiB) |
| Tool | `--monitor-tool 'NAME {json}'` / `monitor="tool:NAME {json}"` | One registered tool — a connector, an MCP tool, `web_extract`, … — dispatched with fixed arguments and no LLM |

The tool source is what makes a cron job react to events in connected services without spending a model call while it waits. Hosted connectors have no CLI, so a script cannot poll them; the tool source can:

```bash
# Wake the agent only when a new unread mail from the vendor shows up
hermes cron create "every 10m" \
  --monitor-tool 'connectors__gmail__search {"q": "from:vendor.example is:unread", "max_results": 5}' \
  --deliver telegram --name "vendor-decisions" \
  "A new email from the vendor arrived (see the monitor diff). Read the earlier correspondence in the thread, summarize the request and its deadline, and draft a reply for my review."
```

The same job from chat:

```python
cronjob(action="create", schedule="every 10m",
        monitor='tool:connectors__gmail__search {"q": "from:vendor.example is:unread", "max_results": 5}',
        prompt="A new email from the vendor arrived …", deliver="telegram")
```

Rules for the tool source:

- The tool runs through the normal dispatch path (hooks, approval rules, middleware), with the same toolset denylist a cron agent gets — `messaging`, `clarify`, `cronjob` (unless `cron.allow_agent_scheduling`) and `agent.disabled_toolsets` are refused up front. A headless approval refusal or any `{"error": …}` result is a source failure.
- JSON results are re-serialized with sorted keys before hashing, so key order cannot fake a change. Pick arguments whose result set is stable when nothing happened (a filtered search, a fixed page size, no `sort=random`); a result carrying timestamps or request IDs will look changed every tick.
- Pass `--monitor-tool ''` (or `monitor=""` from the tool) on edit to clear the source and turn the job back into a plain scheduled one.

Pair monitor mode with `--continuity` when the reaction should build on the previous reaction (a decision log, a running triage), or with the per-job notepad (`hermes cron notepad <job_id> set <key> <value>`, injected into every run's prompt) for cursors that must survive silent ticks. Connector tool names follow `connectors__<app>__<tool>` — run `tool_search` in chat (or `hermes tools list`) to find the exact one.

## Chaining jobs with `context_from`

Cron jobs run in isolated sessions with no memory of previous runs. But sometimes one job's output is exactly what the next job needs. The `context_from` parameter wires that connection automatically — Job B's prompt gets Job A's most recent output prepended as context at runtime.

```python
# Job 1: Collect raw data
cronjob_manage(
    action="create",
    prompt="Fetch the top 10 AI/ML stories from Hacker News. Save them to ~/.hermes/data/briefs/raw.md in markdown format with title, URL, and score.",
    schedule="0 7 * * *",
    name="AI News Collector",
)

# Job 2: Triage — receives Job 1's output as context
# Get Job 1's ID from: cronjob_manage(action="list")
cronjob_manage(
    action="create",
    prompt="Read ~/.hermes/data/briefs/raw.md. Score each story 1–10 for engagement potential and novelty. Output the top 5 to ~/.hermes/data/briefs/ranked.md.",
    schedule="30 7 * * *",
    context_from="<job1_id>",
    name="AI News Triage",
)

# Job 3: Ship — receives Job 2's output as context
cronjob_manage(
    action="create",
    prompt="Read ~/.hermes/data/briefs/ranked.md. Write 3 tweet drafts (hook + body + hashtags). Deliver to telegram:7976161601.",
    schedule="0 8 * * *",
    context_from="<job2_id>",
    name="AI News Brief",
)
```

**How it works:**

- When Job 2 fires, Hermes reads Job 1's most recent output from `~/.hermes/cron/output/{job1_id}/*.md`
- That output is prepended to Job 2's prompt automatically
- Job 2 doesn't need to hardcode "read this file" — it receives the content as context
- The chain can be any length: Job 1 → Job 2 → Job 3 → ...

**What `context_from` accepts:**

| Format | Example |
|--------|---------|
| Single job ID (string) | `context_from="a1b2c3d4"` |
| Multiple job IDs (list) | `context_from=["job_a", "job_b"]` |

Outputs are concatenated in the order listed.

**Continuity: carry the previous run's output**

Set `continuity=true` and the job injects its *own* most recent output into each run. Recurring jobs normally start every run with amnesia — a news scout re-reports the same stories, a monitor re-alerts on the same condition. With continuity on, the job wakes up seeing what it reported last time and can dedupe and continue where it left off:

```python
cronjob_manage(
    action="create",
    prompt="Scan HN and arXiv for new agent-tooling papers. Report only items NOT already covered in your previous run's output.",
    schedule="every 6h",
    continuity=True,
    name="Agent Tooling Scout",
)
```

The first run has no previous output, so the prompt runs as-is. Silent monitor ticks (`no_change`), empty output, and `wakeAgent=false` audit records are skipped when selecting context, so a quiet period preserves the latest substantive output. Audit files remain on disk. Error documents remain eligible to give the next run recovery context; this is not a success-only history filter. On later runs the previous output is prepended with continuity framing ("avoid repeating what was already reported"). It combines freely with upstream jobs (`context_from=["<other_job_id>"]` plus `continuity=true`), and `continuity=false` on update turns it off while preserving other `context_from` entries. Internally the flag is stored as the reserved `self` entry in `context_from`.

**Long text:** a source job's output, a pre-check script's output and a monitor's change block reach the prompt whole up to 100,000 characters (`context_from` sources share that, with at least 8,000 each). Beyond it the prompt keeps part of the text and names the file that holds all of it. Script output stays whole when the job has neither the `file` nor the `terminal` toolset.

From the CLI: `hermes cron create "every 6h" "Scan for news" --continuity`, and `hermes cron edit <job_id> --continuity` / `--no-continuity` to toggle it on an existing job. The same toggle appears in the dashboard's cron editor and the routine dialog in the desktop Agents pane.

**When to use it:**

- Multi-stage pipelines (collect → filter → format → deliver)
- Dependent tasks where step N's work depends on step N−1's output
- Fan-out/fan-in patterns where one job aggregates results from several others
- Recurring scouts/monitors that should dedupe against their own previous report (`continuity=true`)

## Provider recovery

If the primary API key is rate-limited or the provider returns an error, the cron agent can:

- **Rotate to the next credential** in your [credential pool](../configuration.mdx#credential-pool-strategies) for the same provider. This applies to every job, pinned or not.
- **Fall back to an alternate provider** from `fallback_providers` (or the legacy `fallback_model`) in `config.yaml` — **unpinned jobs only**. That covers a failure while resolving credentials before the run starts and a provider error mid-run.

A job with its own `provider`, `model` or `base_url` (set with `--provider` / `--model`, `--pin`, the dashboard, or `jobs.json`) never falls back to the global chain. The pin says which route the job runs on, and a fallback entry is a different provider and usually a different model, so when the pinned route fails the run fails and the failure alert says so. This is the same rule [subagent delegation](./delegation.md) applies to a pinned child. To keep fallback for a job, leave it unpinned: it follows `cron.model` / `cron.model_provider` (or the main model) and walks the chain like any other unpinned job.

Before this rule, a pinned job whose provider failed could run on the first working `fallback_providers` entry instead, with a one-line notice in its output. If you relied on that, unpin the job (`hermes cron edit <job_id> --unpin`) and set the model through `cron.model` instead.

A single rate-limited key therefore does not fail a run that has another credential for the same provider, and unpinned jobs still survive a provider outage when a chain is configured.

## Run failures (`last_error`)

A failed agent run records a concise `last_error`, visible in job listings and `/cron list`
with credential patterns and URL credentials redacted (including previously stored errors).
This is separate from `last_fire_error` (scheduler handoff) and `last_delivery_error` (delivery).
Those fields can correctly be empty when the agent itself failed.

For a failed script or monitor source, `last_error` is the script's own captured output. The CLI,
Desktop and the API show it as stored. The agent's `cronjob_manage` tool and the result of a
manual run it started show only a short line such as `Script exited with code 1` plus a pointer
to `hermes cron runs <job_id>`, because what the agent reads can end up in a chat reply.

For a connection failure, inspect the run document under `cron/output/<job_id>/` in the active
Hermes home. Its `## Error` section includes the chained traceback, with credential patterns
and URL credentials redacted. The file uses the existing private output-file permissions;
traceback locals are not captured. Delivery notices and `last_error` retain the concise error,
not the full traceback. Review diagnostics before sharing: redaction is not a guarantee that
arbitrary application data is non-sensitive.

## Missed scheduled fires (`last_fire_error`)

On hosted (managed-cron) deployments, a scheduled fire travels from the platform scheduler through the dashboard to the gateway's internal API server. If that final hand-off fails — the gateway process is down, or its API-server listener never started — the run never begins, so there is no execution record and no `last_status` to inspect. The tell-tale shape: the job works every time you trigger it manually, but never auto-fires.

These misses are stamped on the job record as `last_fire_error` (timestamp + reason) and surfaced by:

- `cronjob_manage` tool → `action: "list"` — the `last_fire_error` field
- `hermes cron list`: a red missed-fire warning under the job
- `hermes cron doctor`: a per-job missed-fire finding that makes the command exit `1`
- The dashboard job view

The stamp always reflects **current** auto-fire health: it is overwritten by newer misses and cleared automatically by the next successful run. If you see it, the job and its schedule are fine — the gateway side of the fire path needs attention (most commonly, restart the gateway through its supervisor so it loads the full agent environment: `hermes gateway restart`).

### Local missed-run policy

If the gateway was down (or restarting) when a recurring job's scheduled time
passed, the job **catches up once** when the scheduler is back: a slot missed
inside a restart gap fires exactly one time, a slot that already ran before the
restart is never run again, and a long outage collapses into a single run rather
than one run per missed slot. Paused jobs never catch up. Each catch-up shows in
`hermes cron list` as `⚠ late` / `⚠ catch-up after missed fire`.

To avoid that catch-up load after a planned gateway stop, set:

```yaml
cron:
  catch_up_missed: false   # default: true
```

Or run `hermes config set cron.catch_up_missed false`. With this opt-out, a recurring
job later than its existing grace window (half its period, clamped to 120 seconds–2
hours) is re-anchored to its next future occurrence without firing now. The skip is
logged. Jobs inside grace and explicit manual triggers still run normally; if the
next occurrence cannot be computed, the existing run-once fallback is preserved.
This does not change resume behavior or the hosted-provider sweep below.

**Per job.** A job can override the default with `catch_up`:

```bash
hermes cron create "0 7 * * 1-5" "Morning brief" --catch-up off   # a stale brief is useless: skip
hermes cron edit <job> --catch-up on                                # always run once on return
```

(`cronjob_manage` takes `catch_up: true|false`; the Desktop job editor has the same choice as
**Missed runs**: *Use the default*, *Run once when back*, *Skip them*.) Without it, recurring jobs
skip a miss past an explicit `--grace-minutes` and otherwise follow `cron.catch_up_missed`;
one-shots keep their 120-second grace: a reminder missed by more than
that is dropped. A one-shot with `--catch-up on` instead fires once, late, when the scheduler is
back. `--catch-up on` also beats `--grace-minutes`: the grace sets when a run counts as missed,
and the job still runs once for it.

**Missed runs are visible.** Every slot the scheduler passes over is booked as one `missed ×N`
row in the execution ledger: `missed ×3 (skipped, catch-up off; next run …)` for a skip, and
`missed ×2 (collapsed into one catch-up run)` beside the one run that caught up for three slots.
The rows show in `hermes cron runs <job>` and in the dashboard/Desktop run history.

### Misfire catch-up

When an external scheduler provider is active (managed cron on hosted deployments), the gateway also runs a catch-up sweep: a job whose scheduled time passed with no fire delivered — and whose grace window has elapsed — is claimed and run locally, so an outage in the fire hand-off costs minutes instead of the whole day. The sweep is de-duplicated against late scheduler retries by the same store claim used for normal fires.

When a profile is configured to use an external scheduler, the Desktop **Routines** page lists its active routines under **External scheduler** instead of **Scheduled**. This is not a warning: Hermes has no local record of whether that scheduler holds the next run. On a host with more than one profile the built-in scheduler runs the jobs, so they stay under **Scheduled**.

A routine whose last run failed, or whose result was not delivered, is listed under **Needs attention** on that page. A later successful run clears it. If you don't want to run it again, choose **Dismiss** (the × on its row, or the button on its page): the alert goes away on this computer, while the routine, its schedule and its run history stay as they are. The next failed run shows up again. Overdue routines, and routines that can no longer be scheduled, can't be dismissed.

```yaml
cron:
  misfire_grace_minutes: 10   # wait this long for the scheduler's own retries
                              # before catching up locally; 0 disables catch-up
```

Local (built-in ticker) deployments don't need this — the ticker already picks up past-due jobs on its next tick.

## Schedule formats

The agent's final response is automatically delivered to the job's `deliver:` target — the agent no longer fires messages itself, so the user-facing content simply goes in the final response. To deliver to **additional or different** targets, list multiple `deliver:` targets on the cron job (comma-separated, e.g. `deliver: "telegram,discord"`) rather than having the agent send them.

### Relative delays (one-shot)

```text
in 30m  → Run once in 30 minutes
in 2h   → Run once in 2 hours
in 1d   → Run once in 1 day
```

### Intervals (recurring)

```text
30m          → Every 30 minutes (bare durations are recurring)
every 30m    → Every 30 minutes
every 2h     → Every 2 hours
every 1d     → Every day
every hour   → Every hour (bare unit = 1)
```

### Natural day/time schedules (recurring)

```text
every monday 9am         → Weekly, Mondays at 9:00 AM
every day at 9am         → Daily at 9:00 AM
weekdays at 9am          → Weekdays at 9:00 AM
weekends at 10am         → Saturdays and Sundays at 10:00 AM
daily at 7am             → Daily at 7:00 AM
monday, wednesday at 9am → Mondays and Wednesdays at 9:00 AM
```

Times accept `9am`, `9:30pm`, `14:00`, bare 24-hour hours (`at 7`), `noon`, and `midnight`. These forms compile to cron expressions internally (they require the `croniter` package, installed by default).

### Cron expressions

```text
0 9 * * *       → Daily at 9:00 AM
0 9 * * 1-5     → Weekdays at 9:00 AM
0 9 * * MON-FRI → Weekdays at 9:00 AM (named weekdays/months accepted)
0 */6 * * *     → Every 6 hours
30 8 1 * *      → First of every month at 8:30 AM
0 0 * * 0       → Every Sunday at midnight
```

### ISO timestamps

```text
2026-03-15T09:00:00    → One-time at March 15, 2026 9:00 AM
```

## Repeat behavior

| Schedule type | Default repeat | Behavior |
|--------------|----------------|----------|
| One-shot (`in 30m`, timestamp) | 1 | Runs once |
| Interval (`every 2h`) | forever | Runs until removed |
| Cron expression | forever | Runs until removed |

You can override it:

```python
cronjob_manage(
    action="create",
    prompt="...",
    schedule="every 2h",
    repeat=5,
)
```

## Managing jobs programmatically

The agent uses `cronjob_manage`. These examples show tool arguments, not a Python import. Older sessions may use the alias `cronjob`.

```python
cronjob_manage(action="create", ...)
cronjob_manage(action="list")
cronjob_manage(action="update", job_id="...")
cronjob_manage(action="pause", job_id="...")
cronjob_manage(action="resume", job_id="...")
cronjob_manage(action="run", job_id="...")
cronjob_manage(action="cancel", job_id="...")
cronjob_manage(action="remove", job_id="...")
```

For `update`, pass `skills=[]` to remove all attached skills.

### Manual runs are asynchronous

In a chat that supports asynchronous replies, `cronjob_manage(action="run")` fires the job immediately **in the background** (like
`delegate_task`): the tool call returns at once with a handle, and the job's
outcome — success/failure, delivery target and next scheduled run — re-enters
the conversation as a new message when the run finishes. The output excerpt is
included only for `deliver: local` jobs and for runs whose delivery failed on every target: a
job that delivered to a chat already posted its output there, so the excerpt is
not copied into the conversation that ran it (which may be a different topic).
The agent (and you) can keep working in the meantime, and a job that is
already mid-run is refused with "already running" instead of double-firing.

You can also pass `prompt` with `action="run"` to inject transient per-run
context:

```python
cronjob_manage(action="run", job_id="...", prompt="CONTEXT: focus on the EU region today")
```

The context is appended to the job's stored prompt under a `## Run Context`
header for that single fire only — it is never persisted to the job
definition, and it passes the same prompt-injection scan as stored prompts.

Runtimes that can't receive detached results (one-shot `hermes -z`, `hermes
cron run` from the CLI, cron child sessions, Kanban workers) fall back to
synchronous execution automatically.

## Toolsets available to cron jobs

Cron runs each job in a fresh agent session with no chat platform attached. By default the cron agent gets **the toolset you configured for the `cron` platform in `hermes tools`** — not the CLI default, not everything under the sun. The exception is a job Hermes creates itself that only messages you: unless it names toolsets, it is saved with only the [read-only toolsets](#jobs-hermes-schedules-for-you) among those.

```bash
hermes tools
# → pick the "cron" platform in the curses UI
# → toggle toolsets on/off just like you would for Telegram/Discord/etc.
```

Tighter per-job control is available via the `enabled_toolsets` field on `cronjob.create` (or on an existing job via `cronjob.update`):

```text
cronjob_manage(action="create", name="weekly-news-summary",
        schedule="every sunday 9am",
        enabled_toolsets=["web", "file", "no_mcp"],  # just web + file, no terminal/browser/MCP
        prompt="Summarize this week's AI news: ...")
```

A non-empty list also gets every enabled MCP server, unless it names specific servers (then only those) or includes `no_mcp` (then none). An empty list (`[]`) means no tools at all.

When `enabled_toolsets` is set on a job it wins; otherwise the `hermes tools` cron-platform config wins; otherwise Hermes falls back to the built-in defaults. If the cron-platform toolset config cannot be read at all (for example a malformed `platform_toolsets` block in `config.yaml`), the run fails with a recorded error instead of quietly running with every tool — check `hermes cron list` / `hermes cron doctor`. This matters for cost control: carrying `browser`, `delegation` into every tiny "fetch news" job bloats the tool-schema prompt on every LLM call.

If the job drives a site you're logged into, the login has to be in place before the run — a scheduled tick has nobody to answer a prompt. [Scheduled and unattended runs](./browser.md#scheduled-and-unattended-runs) covers that setup.

### Skipping the agent entirely: `wakeAgent`

If your cron job attaches a pre-check script (via `script=`), the script can decide at runtime whether Hermes should even invoke the agent. Emit a final stdout line of the form:

```text
{"wakeAgent": false}
```

…and cron skips the agent run entirely for this tick. Useful for frequent polls (every 1–5 min) that only need to wake the LLM when state actually changed — otherwise you pay for zero-content agent turns over and over.

```python
# pre-check script
import json, sys
latest = fetch_latest_issue_count()
prev = read_state("issue_count")
if latest == prev:
    print(json.dumps({"wakeAgent": False}))   # skip this tick
    sys.exit(0)
write_state("issue_count", latest)
print(json.dumps({"wakeAgent": True, "context": {"new_issues": latest - prev}}))
```

When `wakeAgent` is omitted, the default is `true` (wake the agent as usual).

#### Recipes: cheap pre-run gates

The `wakeAgent` gate gives you a $0 way to decide whether a scheduled job should spend any LLM tokens at all. Three patterns cover most use cases.

**File-change gate** — only run when a watched file has new content since the last successful tick. The scheduler records each job's `last_run_at`; compare it against the file's mtime.

```bash
#!/usr/bin/env bash
# ~/.hermes/scripts/feed-changed.sh
FEED="$HOME/data/feed.json"
STATE="$HOME/.hermes/scripts/.feed-changed.last"
test -f "$FEED" || { echo '{"wakeAgent": false}'; exit 0; }
mtime=$(stat -c %Y "$FEED")
last=$(cat "$STATE" 2>/dev/null || echo 0)
if [ "$mtime" -le "$last" ]; then
  echo '{"wakeAgent": false}'
else
  echo "$mtime" > "$STATE"
  echo '{"wakeAgent": true}'
fi
```

```text
cronjob_manage(action="create", name="process-feed",
        schedule="every 30m",
        script="feed-changed.sh",
        prompt="A new ~/data/feed.json has landed. Summarize what changed.")
```

**External-flag gate** — only run when some other process has signalled readiness (e.g. a deploy hook drops a file, a CI job sets a value in your state store).

```bash
#!/usr/bin/env bash
# ~/.hermes/scripts/flag-ready.sh
if test -f ~/.hermes/cache/scratch/new-data-ready; then
  rm -f ~/.hermes/cache/scratch/new-data-ready
  echo '{"wakeAgent": true}'
else
  echo '{"wakeAgent": false}'
fi
```

```text
cronjob_manage(action="create", name="nightly-analysis",
        schedule="0 9 * * *",
        script="flag-ready.sh",
        prompt="Run the nightly analysis over today's batch.")
```

**SQL-count gate** — only run when there are new rows to process in your own database. The script can also pass the count through to the agent via `context`, so the agent knows how much it's looking at without re-querying.

```python
#!/usr/bin/env python
# ~/.hermes/scripts/new-rows.py
import json, sqlite3
conn = sqlite3.connect("/home/me/data/app.db")
n = conn.execute(
    "SELECT COUNT(*) FROM messages WHERE ts > strftime('%s','now','-2 hours')"
).fetchone()[0]
if n < 1:
    print(json.dumps({"wakeAgent": False}))
else:
    print(json.dumps({"wakeAgent": True, "context": {"new_rows": n}}))
```

```text
cronjob_manage(action="create", name="summarize-new-msgs",
        schedule="every 2h",
        script="new-rows.py",
        prompt="Summarize the new messages from the last 2 hours.")
```

The same pattern works for any data source you can query from a script — Postgres, an HTTP API, your own state store — without baking a SQL evaluator into the cron subsystem.

:::tip
Hermes's own `~/.hermes/state.db` is an internal schema that changes between releases. Don't query it from a pre-run gate — point at your own database or feed instead.
:::

Credit: this recipe set was prompted by @iankar8's exploration in [#2654](https://github.com/NousResearch/hermes-agent/pull/2654), which proposed adding sql/file/command triggers as a parallel mechanism. The `script` + `wakeAgent` gate already covers all three cases at $0, so the work landed as documentation instead.

### Chaining jobs: `context_from`

A cron job can consume the most recent successful output of one or more other jobs by listing their names (or IDs) in `context_from`:

```text
cronjob_manage(action="create", name="daily-digest",
        schedule="every day 7am",
        context_from=["ai-news-fetch", "github-prs-fetch"],
        prompt="Write the daily digest using the outputs above.")
```

The referenced jobs' most recent completed outputs are injected above the prompt as context for this run. Each upstream entry must be a valid job ID or name (see `cronjob action="list"`). Note: chaining reads the *most recent completed* output — it does not wait for upstream jobs that are running in the same tick.

## Job storage

Jobs are stored in `~/.hermes/cron/jobs.json`. Output from job runs is saved to `~/.hermes/cron/output/{job_id}/{timestamp}.md`.

Job definitions are plain JSON on disk: they survive `hermes update`, gateway restarts, and machine reboots. A job that was mid-run during a restart is marked `unknown` in the execution ledger — it is not automatically retried, but the job's next scheduled tick fires normally. See [Execution history](#execution-history) for details.

:::tip
Ask the agent to manage jobs through the `cronjob_manage` tool, `hermes cron edit`, or `/cron` — not by patching `jobs.json` directly. Direct edits can fail silently when [file write safety](../security.md#file-write-safety) blocks the path (for example when `HERMES_WRITE_SAFE_ROOT` is set).
:::

If a hand edit leaves `jobs.json` malformed, the scheduler repairs it on the next load instead of stopping: entries in the `jobs` list that are not JSON objects are dropped, and a `repeat.completed` that is not a non-negative integer is reset to a valid count (0 when it can't be read). Each repair is logged as a warning (value types only, never contents).

Jobs may store `model` and `provider` as `null`. When those fields are omitted, Hermes resolves them at execution time from the global configuration. They only appear in the job record when a per-job override is set.

A per-job `base_url` override needs an explicit `provider`. For a provider with a stored key (a named custom provider or a built-in one), the override must have the same origin as that provider's configured endpoint: the same scheme, host and port. Another scheme, port or subdomain is refused, so the stored key is only ever sent where you configured it. A bare `provider: custom` takes any `base_url` that no stored key goes with. When a stored key matches the URL's hostname (for example `DEEPSEEK_API_KEY` for `api.deepseek.com`), the same rule applies: the `base_url` must have the origin of an endpoint you configured or of a built-in provider.

The storage uses atomic file writes so interrupted writes do not leave a partially written job file behind.

## Self-contained prompts still matter

:::warning[Important]
Cron jobs run in a completely fresh agent session. The prompt must contain everything the agent needs that is not already provided by attached skills.
:::

**BAD:** `"Check on that server issue"`

**GOOD:** `"SSH into server 192.168.1.100 as user 'deploy', check if nginx is running with 'systemctl status nginx', and verify https://example.com returns HTTP 200."`

## Security

Scheduled task prompts are scanned for prompt-injection and credential-exfiltration patterns at creation and update time. Prompts containing invisible Unicode tricks, SSH backdoor attempts, or obvious secret-exfiltration payloads are blocked.

A `curl` that sends an `Authorization` header built from a secret variable is blocked for every host, `api.github.com` included. For GitHub API calls from a scheduled job, have the prompt use `gh api ...` (the `gh` CLI uses its own stored login; with a container or agent `HOME`, log in under that home), or put the request in a [script](#no-agent-mode-script-only-jobs) under `~/.hermes/scripts/` and give it a token through [`terminal.env_passthrough`](#giving-a-script-a-credential) under a name of your own (e.g. `MY_GITHUB_PAT`). `GITHUB_TOKEN` and `GH_TOKEN` are Hermes-managed credentials and are never passed through. Skill bodies attached with `--skill` get the looser assembled-prompt scan, so the bundled GitHub skills' authenticated `curl` examples still load.
