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

A production renderer loads from `file://`, with no Vite server: scenario code that runs in the page
reaches the app only through `window.__PERF_DRIVE__` (`src/app/chat/perf-probe.tsx`, in the bundle only
when `VITE_PERF_PROBE=1`), never by importing `/src/...` modules. A scenario checks up front that the
methods it uses are there and refuses a renderer without them (a normal production build, or one built
from an older tree) before it types anything.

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
| `busy-workspace` | backend | type, switch chats twice, reopen the pending review: busy (code stream + background output) vs quiet in one run; fails if the draft, active chat or scroll pin is lost | (new) |
| `first-progress` | backend | Enter → acknowledgement, first evidence of the work, complete answer, paint lag (tool-first replay) | (new) |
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

## First useful progress

`first-token` stops at the first growth of an assistant row, and a "Waiting for …" placeholder
satisfies that in ~100 ms however long the real work takes. `first-progress` replays a tool-first
turn and reports, per fixture, durations only:

- `ack` — the new turn first painted (the echo, a waiting row): the app heard the user;
- `evidence` — first frame showing, in the transcript viewport, text only this turn's work produces (the
  tool row naming the replayed command, or the answer); placeholders never count, and mounted is not seen
  (below);
- `final` — the complete answer painted where the user can see it (below); `paint_lag` — how long after the model finished
  (`--provider-log`, stamped when the answer's last text chunk was written), so a held delivery
  is never read as a slow model; `paint_lag_raw` is the same difference unfloored, so a negative
  value exposes a clock or log offset instead of reading as zero;
- `blank_episodes` / `blank_ms` — how often, and for how long in total, the new turn vanished again
  after it was acknowledged.

Only the measured turn is sampled: its chat is the session of the app's own `prompt.submit` carrying
the turn's generated `[turn:<id>]` tag, its pair is the one whose user message holds that tag, read only
while that chat is in front, and "working" is that session's own busy state. Another chat in front (even
one with the same prompt and answer) or a newer pair is never read in its place; switching away shows
nothing of the turn until it is back in front. `final` is the answer in the assistant's reply text, never
a tool row, status line or reasoning that happens to hold the same text (that is `evidence`). Which reply
text is the final answer is decided once the turn has settled: the turn's last text part, after its last
tool call, identified by the turn's message parts in the app's store (not by its text). Each frame records
what it painted (which reply parts of which message held the answer); once the turn settles each frame is
mapped to segments with the latest part structure seen for its message (the store can lag the paint), and
`final` is the first frame that painted the final segment, so a note written before a tool call (folded into "Worked for" once the turn settles) is never
credited, even when it says the same thing as the final text. Painted is not seen: the transcript keeps recent turns
mounted off screen and holds a reader's scroll, so a frame counts as `final` only when the final segment's answer text
itself is in the transcript viewport (its line boxes inside the viewport and every clipping ancestor, and a hit test
landing on it, so a covering composer or sticky bubble does not count; a layer whose own box paints nothing there,
like the wheel-scroll shield or the composer dock's transparent padding, is looked through). `evidence` goes through
the same decision: a frame counts only when an evidence marker's own text (in the deepest element holding it, so a
long reply or a folded block intersecting the viewport never stands in for it) is in the viewport; a tool row
mounted while the reader is scrolled away, clipped by a folded block or covered is credited when it comes into
view, and with the answer as the only marker both are credited at the same frame. The answer always qualifies as
evidence, so a tool row folded into "Worked for" before the reader returned leaves the evidence at the first sight of
the answer. Scrolling and resizes are sampled
as well as DOM changes, so text that comes into view without any DOM change is credited when it does; the probe never
scrolls. A turn whose evidence or final answer was painted where its visibility could not be established (no
viewport, the text not found, a hidden document) before that text was seen is rejected, as is one whose answer never
came into view. A tag that
reached `prompt.submit` more than once or in more than one chat, or two pairs holding it, rejects the turn.

Fixtures: `cold` (a new chat's first turn), `warm`, `reconnect` (right after the Reconnect action's
re-dial) and opt-in `stalled` (the re-dialled socket holds the turn's own answer frames `--hold-ms`; a
sample whose hold never fired on that answer is rejected).
A failed turn (deadline, missing completion, a log read) is rejected only after the app is idle again:
it may settle for `--cleanup-ms` (default 90000); if it is still mid-turn, the scenario stops its own
run and waits `--stop-wait-ms` (default 30000). Its run is the one the gateway started for the admission
of the tagged `prompt.submit` (its `message.start` carries the execution generation); the stop is
`session.interrupt` fenced to that generation, without `hold_queue`, sent on the submitting socket in the
same renderer task as the check, so a later run in that chat (the user's follow-up) is refused by the
gateway and the chat's queue is never parked. Once that run ended, a later run started, or the chat got
other input, nothing is stopped. Anything else, or work still live after that, fails as
`cleanup failed, the app is NOT idle: …`, naming the original failure (`lib/owned-turn.mjs`).
An isolated instance's teardown then kills whatever Electron's quit guard still holds 5 s after SIGTERM.
Spend-free against a `just desktop-rig` leg, whose fake model replays `[replay:tool-first]`:

```bash
node scripts/perf/run.mjs first-progress --port <leg cdp> --dev-port <leg vite> \
  --provider-log <rig run dir>/requests.jsonl --fixtures cold,warm,reconnect,stalled
```

The messaging twin, through the real gateway and a fake platform, is
`tests/e2e/core/delivery/_progress_timeline.py` (same definitions; typing and generic heartbeats
are acknowledgement, a rate-limited final send is delivery stall).

## Busy workspace

`busy-workspace` runs one action sequence twice in the same run, `quiet` then `busy`: type a draft
into chat A, switch to chat B and back, then reopen the pending review (⌘G's path, until the
uncommitted file in `--review-cwd` is listed). In `busy`, chat A is streaming a long code block
from the backend and two right-pane terminals receive output every 50 ms. Per mode it reports
keystroke → paint latency, frame-interval p50/p95/p99 and frames over 50 ms, each action's time,
and whether the exact draft, the active chat and A's scroll pin survived; losing any of those
fails the run. Use an isolated `just desktop-rig` leg with the tool-heavy replay provider. Set
`RIG_DIR` to the run directory printed by `up`, `LEG` to its leg name and `CDP_PORT` and `VITE_PORT`
to that leg's ports. The second local profile must be visible in the sidebar before measuring.
Use the profile directory name, not its display label. From `apps/desktop`:

```bash
: "${RIG_DIR:?}" "${LEG:?}" "${CDP_PORT:?}" "${VITE_PORT:?}"
LEG_HOME="$RIG_DIR/legs/$LEG/home/.hermes"
test -d "$LEG_HOME" || exit 1
mkdir -p "$LEG_HOME/profiles/second"
test -f "$LEG_HOME/profiles/second/config.yaml" || cp "$LEG_HOME/config.yaml" "$LEG_HOME/profiles/second/config.yaml"
# Reload the rig window so the sidebar lists the new profile.
REVIEW=$(mktemp -d "$RIG_DIR/review.XXXXXX")
git init -q "$REVIEW"
mkdir "$REVIEW/src"
printf 'export const sample = 1\n' > "$REVIEW/src/pending-change.ts"
git -C "$REVIEW" add src/pending-change.ts
git -C "$REVIEW" -c user.name=Fixture -c user.email=fixture@example.invalid commit -qm baseline
printf 'export const sample = 2\n' > "$REVIEW/src/pending-change.ts"
node scripts/perf/run.mjs busy-workspace --port "$CDP_PORT" --dev-port "$VITE_PORT" \
  --review-cwd "$REVIEW" --profile second --provider-log "$RIG_DIR/requests.jsonl"
```

Timing tails are report-only: on a shared host one run in five showed a 3x busy tail that the next
runs did not reproduce. Repeat and compare quiet vs busy within each run before calling a regression.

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
