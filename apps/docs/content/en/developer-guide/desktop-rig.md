---
sidebar_position: 6
title: "Desktop Rig: Before/After Screenshots and Live Tests"
description: "One command that starts headless Desktop legs at any git ref, fake remote machines at any version and a spend-free model, drives scenario scripts over CDP and publishes the shots"
---

# Desktop Rig

`just desktop-rig` builds the rig every Desktop before/after screenshot or live test needs, keeps
the slow parts warm between runs, and tears down exactly what it started.

Use it when a Desktop change needs evidence from the real app talking to real backends: a PR's
`main | head` screenshots, a click-through that crosses the Electron bridge, or a check that the
app behaves against an older Hermes on a remote machine. For renderer-only checks the Vitest and
Playwright suites in `apps/desktop` stay cheaper.

## What one run is

- **App legs**: one headless Electron + Vite dev server per leg, each at a git ref (`origin/main`,
  a sha, `<sha>~2`, `v1.0.2`, `pr:<number>`) or an existing checkout path. Each leg has its own
  fake `HOME`/`HERMES_HOME`/XDG dirs, its own Electron `userData`, and a CDP port.
- **Fake machines**: a `hermes gateway run` + `hermes serve` pair per machine, at any ref or tag
  (`HEAD` means the last leg's tree). Every leg gets its own copy of each machine, pre-saved as a
  token connection, because a backend trusts exactly one dev-renderer origin
  (`HERMES_DESKTOP_DEV_SERVER`), and because one leg's update checks or chats must not leak into
  the other leg's evidence.
- **Fake model**: a loopback OpenAI-compatible server every home is configured for; every turn
  answers `done` and is logged to `<run>/requests.jsonl`. Nothing is billed.

## Commands

```bash
# Start a run (prints ports, CDP endpoints and per-step timings as JSON)
just desktop-rig up --leg main=origin/main --leg head=. \
    --machine "Studio box=HEAD" --machine "Cloud box=v1.0.2"

# Run a scenario against every leg, assert recorded values, save full-window PNGs
just desktop-rig shoot scripts/desktop_rig/scenarios/about_updates.py \
    --expect "main.window_machine_row=Cloud box" --expect "head.window_machine_row=Cloud box"

# Upload the shots to a new public gist (or --gist <id>), verify raw URLs, print a main|head table;
# --pr <N> also writes the table into that PR's body between desktop-rig markers. It uploads only
# the shots of the last `shoot` that finished with every `--expect` met, never PNGs a failed or
# older attempt left behind
just desktop-rig publish --legs main,head

just desktop-rig down          # stop the newest run (or --run <id>)
just desktop-rig status        # live runs; --all includes stopped ones
just desktop-rig gc --days 7   # drop cached trees and run dirs unused for 7 days
```

`up` runs `down` on its own failure, so a half-started run leaves nothing behind.

## Scenarios

A scenario is a Python file with `run(leg)`. `leg` drives one CDP page session:

| Call | Does |
|---|---|
| `goto(route)` | sets the hash route, e.g. `goto("/settings?tab=about")` |
| `switch_machine(label)` | puts the window on the saved connection named `label` (`None`: This device) |
| `click(text)` / `click(selector=css)` | trusted mouse click on a visible control |
| `wait_text(text)`, `wait_for(js_expr)` | poll until true |
| `dom_text(selector)`, `eval(js_expr)` | read the DOM |
| `assert_redesign_shell()` | `html[data-shell=portal]` and `[data-slot=global-nav]` |
| `shot(name)` | full-window PNG `<run>/shots/<leg>-<name>.png`; refuses outside the redesign shell |
| `record(key, value)` | a value `shoot --expect leg.key=value` asserts |

Before `run(leg)`, `shoot` waits for the redesign shell and clicks through first-run cards. The
viewport is 1440 x 900: headless Electron lays out at a few hundred pixels until a CDP metrics
override, and the override lives only as long as one socket, so a scenario drives and shoots in
one session. `scripts/desktop_rig/scenarios/about_updates.py` is the worked example.

When a case needs the Electron main process to misbehave (a failed or slow IPC read) without
touching the renderer, start the run with `DESKTOP_RIG_ELECTRON_REQUIRE=<file.cjs>` set inline on
`up`: each leg's Electron loads that file through `NODE_OPTIONS=--require` and gets
`DESKTOP_RIG_FIXTURE_DIR=<run>/legs/<leg>/fixture` for its control files.
`scenarios/fixtures/review_diff_gate.cjs` (used by `review_reread_guard.py`) rejects or holds the
review-diff read of chosen files and logs every call.

## Caches and where things live

| What | Where | Reused by |
|---|---|---|
| Leg and machine checkouts | `<hermes home>/cache/desktop-rig/trees/<slot>` (detached worktrees) | the next run in that slot: `git checkout --detach` keeps `node_modules` |
| Node packages | pnpm's own content-addressed store | `scripts/build/node-deps.mjs --reuse` (`--frozen-lockfile`, prefer offline) |
| Electron binary | `@electron/get`'s download cache | the repo's `electron-runtime` preparation inside `node-deps.mjs` |
| Python envs | each tree's own PM env (its activation) | every run of that tree |
| One run | `<hermes home>/cache/scratch/desktop-rig-<run>/` | `state.json`, logs, fake homes, shots |

Slots are named per leg (`leg-main`, `leg-head`) and per machine ref (`machine-v1.0.2-<hash>`,
the hash of the exact ref, so refs that slug alike never share a tree), so a run at a new sha
re-links only what the lockfile changed. Nothing is symlinked between checkouts: a
borrowed `node_modules` or `.venv` is re-pointed by the next `pm sync` in the other checkout.

**Why not the old "borrow an Electron dist" trick:** since Electron 42 the package never
downloads its binary at `require` time, so a plain `pnpm install` leaves
`node_modules/electron/dist` empty. `node-deps.mjs` runs the explicit `electron-runtime`
preparation after the install, which unpacks the lock-pinned binary from the download cache.

**Python:** app legs run their tree's own activation (`scripts/hermes-python`), which syncs that
tree's PM env and stages `<tree>/.hermes/bin/hermes`; Electron's backend then runs on that env's
`venv/bin/python`. Machines use the venv of the env `desktop-rig` itself runs in
(`--machine-python` overrides). A fake home needs a venv interpreter: PM's store Python with a
site-packages `PYTHONPATH` refuses to start without a committed env for the fake home.

**About's "Desktop app" version:** a dev (unpackaged) Electron has no install stamp, so the row
comes from `<tree>/.hermes/bin/hermes --version` run with the app's `HERMES_HOME`. That launcher
finds its env through `<HERMES_HOME>/installs/<key>`, which a fake home lacks, so the row would
read "Version unavailable". The rig links the fake home's `installs/<key>` to the tree's own
record so legs show their real version.

## Teardown guarantees

Every process the rig starts runs in its own session and carries `DESKTOP_RIG_RUN=<run id>` in
its environment. `down`:

1. stops recorded roots newest-first, each **root first**: SIGTERM the root alone, wait for it to
   reap its own tree, and only then signal surviving members of its process group. Chromium
   treats the death of its zygote or GPU child as fatal and dumps core, so a children-first sweep
   turns an ordinary exit into a crash (the order the desktop hang-repro harness adopted);
2. sweeps live processes whose environment carries the run tag (the backend an Electron leg
   starts in its own session), TERM then KILL;
3. checks every recorded port is free and deletes the run's socket dir.

Nothing is matched by command-line substring, no `hermes gateway stop`, no service manager: the
user's own gateway and app carry no run tag and are out of reach.

Chromium puts unix sockets under `TMPDIR`, and a socket path is capped at 108 bytes, so legs use a
short per-run socket dir directly under the system temp root; `down` removes it.

## Not covered

Linux only (`/proc` for process records, headless Ozone). Real-provider turns are not wired:
homes always point at the fake model. Packaged-build legs (DMG, MSIX, AppImage) are out of scope;
use the release smoke jobs for those.
