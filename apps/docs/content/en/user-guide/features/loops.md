---
sidebar_position: 17
title: "Recurring Loops"
description: "Re-run a prompt on a recurring interval inside your session — Hermes' take on Claude Code's /loop."
---

# Recurring Loops (`/loop`)

`/loop` re-runs a prompt (or a slash command) on a recurring cadence **inside your current session**. Each wakeup is a real agent turn: Hermes reads the current state fresh — the latest CI result, the newest queue depth, the file as it is now — does the work, reports back, and goes quiet until the next tick.

It's Hermes' take on **Claude Code's `/loop`**. Where [`/goal`](./goals.md) is judge-driven — "keep working until this objective is achieved" — `/loop` is timer-driven: "do this again every N minutes (or whenever it makes sense) until something says stop."

## When to use it

- **Polling external state.** "Watch the deploy / the CI run / the queue and tell me when it changes." The canonical use case.
- **Iterate-until-green.** "Run the tests, fix what fails, repeat until they pass."
- **Monitoring during a work session.** Keep an eye on error rates or a long job's progress while you do something else in the same conversation.
- **Periodic housekeeping.** Re-run a lint pass or a status summary every N minutes during a long session.

When the work should run **unattended** — overnight, on a real schedule, surviving restarts of your terminal — use a [cron job](./cron.md) instead. `/loop` lives inside a session; cron lives outside all of them. And when the task is a single objective with a definition of done, [`/goal`](./goals.md) is usually the better fit.

## Quick start

```
/loop 5m check the deploy status and tell me if it's live yet
```

What you'll see:

1. **Loop accepted** — `↻ Loop set (every 5m): check the deploy status…`
2. **First wakeup fires right away** — on the next idle poll (gateway: the next 5s watcher scan, the cadence heartbeats polled at), Hermes injects the wakeup and runs a normal turn against current state.
3. **Repeat** — every 5 minutes after that, until a stop condition fires or you stop it.

Add `--later` to skip the immediate first run: `/loop 5m check the deploy --later` first fires five minutes from now (a self-paced loop waits its starting delay).

While a loop stands, every surface keeps it in view with a live countdown to the next wakeup:

| Surface | Where |
|---|---|
| Classic CLI | A row in the live-work dock above the prompt: `↻ loop · every 5m · 2 runs · next in 4m · <prompt>` (minute steps, seconds in the last minute; `running now` during a wakeup; the pause reason when paused). Collapsed with Ctrl+R it shrinks to `↻ loop next in 4m`. |
| TUI | The same row under the goal bar. |
| Desktop | The loop card above the composer: `Loop active · 2 runs · next 00:04:12`, counting every second. Pause (or Resume) and Stop are buttons on the card. |

Loop a slash command just as easily:

```
/loop 10m /recap
```

## Attach files

Attach an image or file and send it with the command, for example a mockup with `/loop 10m compare the staging page with this mockup and fix one difference`. Hermes keeps a copy for as long as the loop is active or paused, and every run tells the agent where to open it. A new `/loop` replaces the old loop's files too. This works in the desktop app, the TUI, the classic CLI, and as the caption of a photo or file on a messaging platform.

A loop over a skill (`/loop 1h /my-skill`) takes files as well. Loops over other slash commands (`/loop 10m /recap`) and the controls (`/loop status`) have no use for them: the apps leave the file in the composer.

## The two cadence modes

**Fixed interval — you set the clock.** Give an interval (`30s`, `5m`, `2h`, `1h30m`, or the single-unit spellings `90sec`, `10min`, `1.5h`, `2hours`, `1d`; an optional `every` in front reads the same) and the loop fires on that schedule. Use it when the thing you're watching changes on its own timeline:

```
/loop 2m poll the build at ci.example.com/job/42 and ping me the moment it finishes
```

**Self-paced — Hermes sets the clock.** Omit the interval and the loop paces itself: it starts at the floor (1 minute by default), and while the agent's replies stop changing it backs off exponentially — 2m, 4m, 8m, up to the ceiling (15 minutes by default). The moment a reply differs from the last one, cadence snaps back to the floor. Change detection is a local digest comparison (timestamps are ignored), so idle waits cost nothing extra:

```
/loop keep an eye on the migration and summarize progress
```

The rule of thumb: **fixed interval when an external clock drives the work; self-paced when the work drives the rhythm.**

## Stop conditions

A loop ends when any of these fires:

| Condition | How |
|---|---|
| The agent decides it's done | The wakeup prompt teaches the agent to end its reply with `LOOP_COMPLETE` on its own line when the task is finished or moot. |
| A run cap | `--times N` — stop after N wakeups. |
| An evidence-based condition | `--until <condition>` — after each wakeup, the same auxiliary judge that powers `/goal` checks the reply against your condition. If the judge rules the condition unachievable, the loop **pauses** with the reason instead of re-firing until the tick budget (fail-open: a broken judge never wedges the loop). |
| You | `/loop stop` (or `/loop pause` to keep it around). |
| The backstop budget | `loops.max_ticks` (default 100) pauses the loop so an unattended session can't burn tokens forever. `0` = unlimited; `--forever` lifts it for one loop. |

Examples:

```
/loop 2m poll CI --times 30
/loop 5m watch the queue --until queue depth reaches zero
/loop 30m check the inbox and flag anything urgent --forever
```

`--forever` drops the backstop budget for that loop: it runs until the agent says `LOOP_COMPLETE`, an `--until` condition is met, or you stop it. `--times N` still caps a `--forever` loop if you give both.

## Pacing a loop

**`--later` / `--delay`** hold the first wakeup — two spellings of one flag. Bare (either one) waits one
interval; with a value the first fire is that far away — a duration (`--delay 3h`) or a clock time
(`--delay 22:00`, today or tomorrow, whichever comes first; add a zone with `22:00Z` for UTC or an
offset like `22:00+02:00`, otherwise it is the machine's local time). Later wakeups follow the normal
cadence; the delay only moves the first one, and `--grace` never defers it.

```
/loop 30m check the deploy --delay 3h      # first look three hours from now
/loop 30m check the deploy --later 22:00   # first look at 22:00
```

**`--grace`** makes the loop yield to you. When a due tick comes up and a human message landed inside
the grace window just before it, the wakeup is pushed to `message + wait` instead of firing — the loop
waits for you to finish, then resumes on the same cadence.

| Form | Window |
|---|---|
| `--grace` (bare) | The whole wait — any message since the last tick restarts it. |
| `--grace 15m` | Only messages in the last 15 minutes before the due time. |
| no `--grace` | Off — the tick fires on schedule, as without the flag. |

Grace never cancels a tick, it only defers it (never past one full wait from the due time, so a chatty
window cannot starve the loop forever), and it never defers a loop's **first** wakeup — `--later` /
`--delay` stay absolute. `/loop now` ignores it for one tick: the next wakeup fires immediately and the
cadence re-anchors from there.

> **Flags go last.** `--later` / `--delay`, `--grace`, `--times` and `--until` are read out of the line
> wherever they appear, so a prompt that itself contains one is silently eaten:
> `/loop 30m write a --grace 15m note` becomes the prompt "write a note" with a 15-minute grace.
> Put the flags at the end and keep flag-shaped text out of the prompt.

## Commands

| Command | What it does |
|---|---|
| `/loop [interval] <prompt> [--times N] [--forever] [--later] [--until <cond>]` | Start (or replace) the loop for this session. The first wakeup fires immediately (with `--later`, after one interval); later ones follow the cadence. |
| `/loop` or `/loop status` | Show cadence, ticks fired, and time to the next wakeup. |
| `/loop pause` | Stop firing without losing the loop. |
| `/loop resume` | Pick it back up. In a chat with an [admin list](../messaging/index.md), a loop over a slash command is resumed only by the member who set it or by an admin. |
| `/loop stop` (or `/loop off`) | End the loop. |
| `/loop file <interval> [path]` | Run the loop's orders from a file, re-read **fresh on every wakeup** (see [Standing orders from a file](#standing-orders-from-a-file)). |
| `/loop … [--grace [<duration>]] [--later [<duration>\|HH:MM]]` | Pace the wakeups: `--grace` restarts the wait when a human message lands just before a due tick; `--later`/`--delay` holds the first wakeup (see [Pacing a loop](#pacing-a-loop)). |
| `/loop again` (or `/loop last`) | Restore the last loop set in this profile — every field, in another session too. |
| `/loop save [--force] <name>` | Snapshot the running loop into `~/.hermes/loops/<name>.md` (see [Saved loop files](#saved-loop-files)). An existing file is only replaced with `--force`. |
| `/loop load <name>` (or `/loop recall <name>`) | Start a saved loop file. `/loop load` alone lists them. |
| `/loop list` | List the saved loop files. |
| `/loop now` (or `/loop fire`) | Fire the next wakeup immediately — even inside a grace window; the cadence re-anchors from that tick. Refused while a wakeup is already running, while the loop is paused (`/loop resume`), or on a finished loop (`/loop again` restarts the last loop). A pending `--later` / `--delay` hold is consumed by firing early and the reply says so, with the flag to rearm it. |
| `/loop realign` | Move the next wakeup to `now + the cadence` — no tick fires. For when the schedule has drifted (a long pause, a clock jump) and you want to re-anchor it without firing. |

Works on the CLI, the TUI (`hermes --tui`), the web dashboard chat, the desktop app, and every gateway platform (Telegram, Discord, Slack, WhatsApp, …). On messaging platforms the gateway fires wakeups even between your messages — the loop belongs to the chat's session, and its results arrive as ordinary replies — also when that session is open in the TUI / Desktop app, which leaves the routed wakeup to the gateway.

In the desktop app and dashboard chat, the backend keeps firing an active loop after you close the window or the app disconnects: a session with an active `/loop` (or a saved heartbeat) is exempt from the disconnected-session reaper, so the wakeups and their results are waiting when you reopen it. The exemption ends when the loop stops, pauses, or reaches its tick budget, and the session is then collected normally. The backend process itself must keep running: if it exits with the app, nothing fires until it is back. For unattended loops, run the session on a long-lived backend (a remote `hermes serve`, or the dashboard).

A loop set from the classic CLI is fired by that CLI while it stays open. If the CLI goes away without ending the session (a reboot, a killed terminal) and the conversation stays open elsewhere, such as in the desktop app, the gateway picks the loop up and keeps firing it there. Quitting the CLI normally ends the session, and its loop stays stopped.

## Mixing with `/goal`

Both features inject synthetic turns at idle boundaries, so they follow one rule: **an active goal owns the session.** While a `/goal` is actively driving (judge saying "continue"), loop wakeups defer. The loop resumes using idle time as soon as the goal finishes, pauses, or parks itself on a wait barrier (`/goal wait`, or the judge's automatic WAIT verdict). A parked goal plus a `/loop` is a natural combo: the goal waits on the big async thing while the loop keeps a heartbeat on something else.

A real user message always wins over both — a wakeup never interrupts a running reply.

**When a wakeup comes due mid-reply.** A fixed-interval loop whose tick comes due while a reply is running waits its turn behind that reply: in the messaging gateway it is queued in the chat's durable admission queue, in order with anything else waiting there, and runs as soon as the running reply finishes, instead of waiting for the chat to go fully idle. A self-paced loop keeps the idle-only behaviour: it fires at the next idle poll.

## Behavior details

- **A wakeup is a normal user-role turn.** No system-prompt mutation, no toolset swap — prompt caching stays intact. In the messaging gateway a wakeup is not a reply to the message that set the loop, so its output is posted to the chat/topic without quoting that message.
- **Survives `/resume` and compression.** Loop state persists per session and migrates across context-compression boundaries, same as `/goal`.
- **One loop per session.** Setting a new `/loop` replaces the old one. Run several loops by running several sessions (or use cron for a fleet of schedules).
- **A chat that stays although it no longer fits its model pauses its loop**, with one notice, instead of failing on every run: a chat in the desktop app or a terminal, or a messaging chat you switched to a model that is too small for it. Switch to a model with a bigger context window or try `/compress`, then use `/loop resume`.
- **Interrupting a wakeup turn (Ctrl+C) pauses the loop** — recoverable with `/loop resume`, so cancel actually means cancel.
- **Token cost scales with cadence.** Every tick is a full agent turn. Match the interval to how often the state actually changes; prefer self-pacing for idle waits.

## Standing orders from a file

A loop's prompt is normally stored in the session state, so changing the instructions means re-issuing the
command. `/loop file` keeps the schedule in the session and the **orders in a file** instead: every wakeup
reads the file as it is right now.

```
/loop file 60m              # orders from ~/.hermes/HEARTBEAT.md
/loop file 30m notes/team.md  # or from a path of your choice (relative paths anchor at the Hermes home)
```

| Situation | What happens |
|---|---|
| File exists, has content | Each wakeup injects the current contents as the task. Edit the file and the **next** wakeup obeys the new text — no re-issue, no schedule change, no state rewrite. |
| File exists, blank | The loop stays armed and **silent**: no wakeup fires and no tick is recorded. Refill the file and the loop picks up on its next due time. A blank file is deliberate idling, not an error and not a stopped loop. |
| File missing at set time | **Set-time error.** The file is never auto-created: it is a document you maintain, so a missing one is reported immediately (and a running loop survives the failed attempt untouched). |
| File missing or unreadable at fire time | The wakeup is delivered with an explicit failure naming the file, so a deleted file cannot pass as "nothing to do". |
| File larger than 32 KiB | Rejected, at set time and at fire time. These are orders, not a manuscript. |

The file form arms like a heartbeat — the first wakeup comes one interval out, with no run limit — because
standing orders are meant to outlast a session's attention. `--times N` still caps it, and `--until`
still applies. Status shows the file's name (`File loaded: HEARTBEAT.md`, plus `(blank — idle)` when it is
empty), never the absolute path.

## Saved loop files

`/loop save <name>` snapshots the running loop — prompt, cadence and every flag — into
`~/.hermes/loops/<name>.md`, and `/loop load <name>` starts it again later (in this session or another).
`/loop list` shows what is saved; `/loop again` re-runs the last loop you set, saved or not.

```
/loop save deploy            # writes ~/.hermes/loops/deploy.md
/loop list
/loop load deploy            # starts it — live, see below
/loop now                    # fire it right away the first time
```

The file is a small `key: value` header, a `---` line, and the orders body:

```markdown
interval: 30m
grace: 15m
---
Check the deploy queue and report anything new.
```

| Key | Meaning |
|---|---|
| `interval` | `30m`, `1h`, … — or `self-paced` for a self-paced loop. |
| `times`, `until`, `forever`, `later` | The loop's [stop conditions](#stop-conditions) and first-wakeup flag, as in the command. |
| `grace`, `delay` | See [Pacing a loop](#pacing-a-loop). `grace: on` is the bare form. |
| `live` | `true` (default): the loop's prompt is `file:<this file>` and the **body is re-read on every wakeup** — edit the file and the next tick obeys it. `false`: the body is frozen into the loop at load time. |
| `orders` | Path to an **external** orders file instead of the body (anything `file:` accepts). |

A header is only a header when every non-blank line above the `---` is a known `key: value` — a plain
orders file that happens to contain a `---` rule is read whole, heading and all. The body may begin
with `/` (a saved slash-command loop). Attached files are not part of a saved spec: a loop loaded from
a file starts without attachments. `/loop save` refuses an existing name unless you add `--force`
(`/loop save --force deploy`). A value the loader cannot read is reported and nothing starts:
`Loop file 'deploy' is broken: interval 'banana' is not a duration like 30m (or 'self-paced') — nothing
started, the running loop was left alone.`

Overrides for one start: a leading interval and any flags after the name beat the header for that load
only — the file is never rewritten by a load:

```
/loop load deploy --delay 30m      # start it, first wake in 30m instead of whatever the header says
/loop 15m load deploy              # this run every 15m
/loop 15m load deploy --grace 5m   # both
```

`/loop save --force deploy` afterwards bakes the overrides into the file and prints the parameters it
wrote (`every 15m, grace 5m, delay 30m`). A loop still holding its first wake saves that hold as a
`delay:` line, so the hold survives a save/load round trip.

## Heartbeats are loops now

`/heartbeat` (alias `/hb`) and `/proactive` retired into `/loop`. Typing one runs nothing and answers with the new form.

| Old | New |
|---|---|
| `/heartbeat every 10m <prompt>` | `/loop 10m <prompt> --later --forever` |
| `/heartbeat status` / `pause` / `resume` | `/loop status` / `pause` / `resume` |
| `/heartbeat clear` | `/loop stop` (or `/loop off`) |
| `/proactive …` | `/loop …` |

`--later --forever` reproduces a heartbeat exactly: the first run waits one interval, there is no run limit, and each run is delivered as quietly as a heartbeat was (no typing indicator, tool progress or status notices, only the reply). Other loops keep showing progress.

Heartbeats saved before the change keep firing, uncapped, on their old schedule. `/loop status` lists one as `↻ Loop (active, every 10m, no limit, next in …): <prompt>`, and `/loop pause`, `/loop resume` and `/loop stop` act on it while the session has no `/loop` of its own. A new `/loop` does not replace a saved heartbeat — both run, and `/loop status` lists both. While both exist, the controls act on the `/loop`; once it is stopped, `/loop stop` ends the heartbeat.

## Configuration

```yaml
# ~/.hermes/config.yaml
loops:
  min_interval_seconds: 30       # floor for fixed intervals
  max_ticks: 100                 # backstop budget (0 = unlimited)
  self_paced_floor_seconds: 60   # self-paced starting cadence
  self_paced_ceiling_seconds: 900  # self-paced max backoff
```

The `--until` judge routes through the `goal_judge` auxiliary task, so `auxiliary.goal_judge.*` routing overrides (provider, model) apply to loop conditions too.

## `/loop` vs `/goal` vs cron

| | `/loop` | `/goal` | cron |
|---|---|---|---|
| **Trigger** | Timer (or self-paced) | Judge verdict after each turn | Schedule, outside any session |
| **Lives in** | Your current session | Your current session | Its own session per run |
| **Ends when** | Stop condition / caps / you | Goal achieved / budget / you | You remove the job |
| **Best for** | Polling, monitoring, periodic re-runs | One objective, iterate until done | Unattended, long-horizon schedules |
