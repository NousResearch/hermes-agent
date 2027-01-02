# Desktop perf harness

One systematized way to measure desktop rendering/interaction performance,
diff it against a committed baseline, and fail on regressions. It replaces the
dozen one-off `measure-*` / `profile-*` scripts that each reinvented the CDP
client, arg parsing, stats, and output (and never had a baseline).

## Quick start

```bash
# Isolated instance (recommended) — no running app or LLM credits needed.
# Its own --user-data-dir + HERMES_HOME means it never collides with `hgui`.
pnpm run perf --spawn

# Or: launch an isolated instance once, attach repeatedly (faster iteration).
pnpm run perf:serve            # leaves an instance on :9222
pnpm run perf                  # attaches, runs the CI suite, gates on baseline

# One scenario, with a CPU profile:
pnpm run perf stream --cpuprofile --tokens 800

# Representative PRODUCTION numbers (minified React, not the ~3x-slower dev build):
pnpm run perf cold-start stream keystroke transcript --spawn --prod

# Re-capture the baseline on your reference device, then commit baseline.json:
pnpm run perf cold-start stream keystroke transcript --spawn --prod --update-baseline
```

## Profiling an existing workspace

```bash
node scripts/perf/run.mjs live-window --seconds 15 --json ~/.hermes/cache/scratch/live-window.json
# Attribution is a separate pass, not an FPS comparison:
node scripts/perf/run.mjs live-window --seconds 10 --cpuprofile ~/.hermes/cache/scratch
```

`live-window` never opens/closes tabs, seeds messages, moves focus, or forces GC.
It records frame intervals, long tasks, visible/mounted transcript counts, and
heap/DOM counters. Keep the same panes and workload for before/after captures.
Record restarts, HMR, and code updates separately: a fresh renderer is not a
valid after measurement for a long-running renderer. Heap counters alone do not
prove a leak. Heavy render/atom counters must be stopped before timing.

## Dev vs prod

By default the harness measures the **dev** renderer (fast to spin up, good for
relative regression checks). Pass `--prod` (with `--spawn`) to build a
production renderer *with the probe included* (`VITE_PERF_PROBE=1`) and measure
minified React — the representative shipped numbers. The committed baseline is
captured with `--prod`.

## Baselines are per-platform

Every number in `baseline.json` is a property of the machine that measured it —
spawn, parse and mount costs are CPU- and disk-bound — so the file keeps one
bucket per `platform-arch` and a run only gates against its OWN bucket. A
machine with no bucket of its own prints `no <platform> baseline committed` and
reports its metrics **without** gating, instead of being judged against another
platform's numbers:

```bash
# Capture THIS machine's bucket (e.g. win32-x64 on a Windows laptop):
npm run perf -- cold-start stream keystroke transcript --spawn --prod --update-baseline
```

`--update-baseline` writes only your own bucket — other platforms' numbers are
preserved, so updating on a Windows box cannot take the reference away from the
Mac CI gates against. Re-baseline a machine when you mean to re-baseline *that*
machine. The tuned `tolerances` at the top of the file belong to the scenarios and
serve every platform.

## Why isolation matters

The measurement this harness exists to run was historically blocked: a running
`hgui` holds the Electron single-instance lock, so a second instance quit
immediately. `--spawn` / `perf:serve` launch with their own `--user-data-dir`
(separate lock scope), their own `HERMES_HOME` (separate backend + sessions),
and their own `--remote-debugging-port`. Synthetic scenarios drive `$messages`
directly via `window.__PERF_DRIVE__`, so no LLM credits are spent.

The isolated home is seeded from `~/.hermes` (`config.yaml`, `.env`, `auth.json`)
so it skips onboarding, with every messaging platform written back as
`enabled: false` in canonical and overriding shorthand blocks (`lib/seed-home.mjs`),
without changing unrelated YAML scalar values. Its gateway must never open a second
Telegram/Discord/iMessage connection: a platform sidecar on a fixed port would
reap the live gateway's and steal inbound messages. The first Electron spawn uses
Desktop's normal display selector, including NVIDIA, X11 overrides and forwarded
displays, so a platform-selection relaunch cannot contend for the CDP port.

## Scenarios

| scenario | tier | measures | replaces |
|---|---|---|---|
| `stream` | ci | streaming longtasks, frame p95/p99, mutation cadence | measure-synthetic-stream, profile-synth-stream, profile-long-stream |
| `stream --real` | backend | same, from a real LLM stream | measure-real-stream, profile-real-stream |
| `keystroke` | ci | composer keystroke → paint latency | measure-latency, profile-typing, leak-typing |
| `transcript` | ci | large-transcript mount + paint cost | (new) |
| `render-churn` | ci | per-component render attribution + store churn while N tabs stream | (new) |
| `idle-poll` | ci | quiet (non-streaming) idle commits, renders, unexpected mounts/remounts, atom churn, and long tasks across poll + focus-return | (new) |
| `scroll` | ci | transcript scroll frame pacing (p95/p99, slow frames) + scroll & composer (`ChatBar`/`PortalComposer`) render attribution | (new) |
| `idle-cost` | report | busy-but-silent tiles: idle commit rate, + fps while resizing / typing | (new) |
| `idle-burn` | report | per-process CPU-time deltas (main / gpu / renderer / …) at quiet and with busy-but-silent tiles (#128134) | (new) |
| `right-pane` | report | file tree + persistent xterm tabs under chat/terminal output and split dragging | (new) |
| `cold-start` | cold | launch → CDP → driver → first paint (fresh spawn/run) | (new) |
| `first-token` | backend | Enter → first assistant token painted (TTFT) | (new) |
| `submit` | backend | Enter → cleared → user msg painted, scroll jump | measure-submit, measure-jump |
| `session-switch` | backend | route → first-paint → settle | profile-session-switch |
| `session-load` | backend | how far a session's transcript moves after first paint | (new) |
| `profile-switch` | backend | rail click → sidebar settled | measure-profile-switch |

`ci` + `cold` scenarios need no backend/credits and are gated against
`baseline.json` (`cold-start` requires `--spawn` since it measures a fresh
launch, and must be run in its own invocation). `backend` scenarios need a live
backend (and `--spawn` or a real session/credits) and are report-only.

CPU profiling is a cross-cutting `--cpuprofile` flag on any scenario (it wraps
the run in `Profiler.start/stop` and prints a top-self-time table), replacing
every standalone `profile-*` script.

## Adding a scenario

Create `scenarios/<name>.mjs` exporting `{ name, tier, description, run(cdp, opts) }`
where `run` returns `{ metrics, detail }` (metrics = flat numbers, lower is
better), then register it in `scenarios/index.mjs`. If it's `ci`, add a
`baseline.json` entry (or run `--update-baseline`).

## Layout

- `lib/cdp.mjs` — the one CDP client + target discovery + typing + CPU-profile wrapper + DOM selectors.
- `lib/stats.mjs` — percentiles, histograms, CPU-profile self-time ranking.
- `lib/baseline.mjs` — load/compare/update the baseline + regression gate.
- `lib/launch.mjs` — attach, or spawn a fully isolated instance.
- `lib/processes.mjs` — per-process CPU sampling via CDP `SystemInfo.getProcessInfo`.
- `scenarios/` — one module per measurement.
- `run.mjs` — entrypoint. `serve.mjs` — standalone isolated launcher.

## Not migrated (kept as dev utilities)

`eval.mjs`, `reload.mjs`, `reload-renderer.mjs`, `probe-renderer.mjs`,
`probe-thread.mjs`, `click-session.mjs`, `diag-*.mjs` are interactive dev
helpers, not benchmarks. They can adopt `lib/cdp.mjs` in a follow-up.

## Offline unread sidebar comparison

Use two trusted, dependency-provisioned checkouts. From the candidate's
`apps/desktop`, point `BASE` at the other checkout's `apps/desktop` folder.
Both builds need the existing session-tiles probe. The fixture starts its
own hidden Electron windows and clicks **Mark all as read** on synthetic
sessions. Never point a destructive replay at a live workspace.

```sh
BASE=/absolute/path/to/baseline/apps/desktop
for app in "$BASE" "$PWD"; do
  (cd "$app" && VITE_PERF_PROBE=1 node_modules/.bin/vite build &&
    node scripts/bundle-electron-main.mjs --dev) || exit 1
done
node scripts/perf/unread-bench.mjs "$BASE" "$PWD" 7 > paired.jsonl
```

The runner uses the candidate's Electron binary for both arms. Each arm gets
a fresh temporary home and user-data directory, a sandboxed renderer, the
corresponding build's preload, no gateway or platform services, and HTTP(S)
and WebSocket requests blocked. The dev flag bundles the Electron bridge
without packaging. The Vite renderer uses production React. The fixture
expects the English sidebar. Run on a graphical desktop.

Each pair alternates launch order. Within a window, cases run in order and
share the accumulated storage history. Fifty rows is the usual page size.
The larger lists exercise accumulated history and the 2,000-count pruning
threshold. The 5,000-row all-unread case is a stress test. The replay checks
sidebar text, button state, live row count and persisted counts, and fails
if session and watermark digests diverge within or across pairs.

Compare the per-case medians and pair wins on stderr. Stdout holds the
untrimmed pairs. Both times start immediately before the action. `sync`
ends on return from the store action or DOM click. `frames` includes that
work and ends in the second animation-frame callback. Neither includes
fixture setup, result validation, network delivery or physical presentation.
Frame timing is quantized and sensitive to preceding work. Recheck apparent
regressions with repeated identical refreshes and a quiet machine.
