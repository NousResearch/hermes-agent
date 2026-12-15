---
name: hermes-macos-gateway-launchd
description: Use when scheduling delayed Hermes jobs or restarting the macOS gateway.
version: 1.0.0
author: Hermes Agent
license: MIT
platforms: [macos]
metadata:
  hermes:
    tags: [launchd, gateway, cron, reset, macos]
    category: devops
    related_skills: [hermes-agent]
---

# Hermes gateway on macOS launchd: delayed jobs, restarts, and the traps

## When to Use
- Scheduling a delayed or one-off Hermes job on macOS (a kickstart after N seconds, a daily reset)
- `hermes gateway` restarts repeatedly, or a `launchctl` job shows up that nobody remembers creating
- The gateway must be restarted but the agent is running inside it
- A scheduled job fires more than once after downtime

## Traps (each one was hit in production)

### 1. Never use `launchctl submit` for a delayed job
A submitted job does **not** unregister when it exits — launchd relaunches it every time it
exits. `launchctl submit -l <label> -- /bin/bash -c 'sleep 75; launchctl kickstart -k gui/$(id -u)/<target>'`
becomes a 75-second restart loop that survives until `launchctl bootout gui/$(id -u)/<label>`.
Detect it: `launchctl list | grep -i <label>` (unexpected labels) and
`launchctl print gui/$(id -u)/<label> | grep -E 'type =|runs ='` — a submitted job stays
`type = Submitted` while `runs` climbs.

Do it instead:
- Put the delay inside a registered plist's script (`sleep` in the script), or `StartInterval` /
  `StartCalendarInterval` on the plist, and trigger it with `launchctl kickstart -k`.
- For a true one-shot, bootstrap a plist with `KeepAlive=false` + `RunAtLoad=true`, and have the
  script remove its own plist and `launchctl bootout` itself at the end.
- After any launchd change, read `runs` twice a minute apart. If it moved, you built a loop.

### 2. `restart_drain_timeout` is read at gateway start, and macOS caps the stop at 60 s
`agent.restart_drain_timeout` defaults to 0: SIGTERM interrupts in-flight turns at once.
launchd's stop timeout is 60 s, and drain must fit inside it including teardown — so 45
(≤50) is the usable ceiling; 60 gets SIGKILLed mid-drain. The value is read when the gateway
starts, so a config change is not live until the next gateway start.

### 3. Amplifiers that keep a loop quiet
KeepAlive on the gateway plist plus any restart watcher respawns a killed gateway within
seconds, and the restart-loop guard suppresses notifications after 3. **No notification is not
evidence of health** — check `launchctl print … | grep runs`, not the chat.

### 4. `cron.catch_up_missed: true`
Recurring cron jobs missed during downtime are run late on startup. After a long outage,
expect double fires.

## Stopping every session and restarting the gateway (two-job pattern)
`hermes gateway stop` can take the caller down with it, so the restorer must be a separate
launchd label started *before* the stop:

1. `restorer` job (own label, `KeepAlive=false`, no schedule): waits until the gateway is down
   (poll `launchctl print`), waits 2 s, then `hermes gateway start`, then polls until running and
   reports failure to Telegram.
2. `main` job (schedule or kickstart): kickstart the restorer, kill agent processes, mark routes
   suspended, then `hermes gateway stop`.
3. Mark sessions for reset with `gateway_routing.suspended=1` in `state.db`; deleting the row
   lets the gateway pick the same session again on boot
   (`gateway/session_lifecycle.py` reads `suspended`).

Verify: log shows the restorer's `gateway up after Ns`, `launchctl list` has no stray labels,
and the next scheduled fire happens exactly once.

## Restarting the gateway when you are inside it
An agent running inside the gateway is refused `launchctl kickstart/bootstrap/bootout`,
`osascript … do script`, and `hermes gateway restart` by design (self-kill and loop guard).
`hermes update`'s restart phase can also end as "did not finish" because the updater is a
child of the gateway and the drain waits for the running turn to end.

From outside the gateway process, one command is enough:

    launchctl kickstart -k gui/$(id -u)/ai.hermes.gateway

Then confirm with `launchctl print gui/$(id -u)/ai.hermes.gateway | grep -E 'pid =|runs ='`
and `hermes --version`.
