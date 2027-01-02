# Desktop engineering: the long form

The reasoning and worked detail behind the summarized sections of [`AGENTS.md`](./AGENTS.md). The
rules themselves are in `AGENTS.md`, which agents load automatically; this file is read on purpose.

## Identity is not incidental

Sessions have more than one identity, and conflating them is a recurring source
of "session not found" and vanishing history. Reason about which identity a
surface needs: durable navigation and anything the user pins or persists key off
the stable/durable identity; live streaming keys off the runtime identity; state
that must outlive compression keys off the lineage root. Keep the mapping between
them explicit and translate at the boundary rather than passing the wrong id
inward.

Two guarantees follow from this (#111868). The user's message is durable at
send: `prompt.submit` writes the session row AND the user row before the agent
build starts, and the turn adopts that row (`_adopt_submit_user_row` →
`agent._pending_cli_user_message`) instead of appending a second one, so a
freeze or force-quit during a slow first build leaves a resumable transcript
(user message present, no reply). And renderer state keyed by profile name —
persisted tabs (`tilesByProfile`), Bot tile owner routes, cached transcript
tails, remembered session/route, session owner hints — follows a profile
rename via `migrateTilesForProfile(old, new)` (`store/session-states.ts`), the
rename sibling of `dropTilesForProfile`. Add any new profile-keyed localStorage
family to BOTH, or a rename leaves it pointing at a backend that no longer
exists ("Couldn't open this session" on every restore).
Explicitly scoped local renames follow that same migration path; supplying a
scope object does not make a local agent remote.
The settings rename continuation follows the visible owner route, not a
history-entry key: state-only replacements must not strand the old name.
Leaving that destination or unmounting still cancels the continuation.

Deletion is scoped by machine and profile as well as stored ID. A copied ID
on another owner must not clear the active conversation's runtime, queues,
tiles, or cached history, including when navigation changes during the request.
Failed deletions restore rows to their canonical sidebar slice without
overwriting newer rows or restoring messaging/schedule chats into recents.

Tile rotation stays coordinated by `store/session-states.ts`; its owner-profile projection,
owner comparisons and placement-preserving merge live in `store/session-tile-identity.ts`. Matching
stored ids alone must not merge tiles from different backend routes or Bot owners.
Live-turn silence deadlines use the same monotonic clock as their latest-event
stamp. A timer armed before newer activity waits out the remaining silence window
instead of probing a turn that is still producing events.

When an id is verifiably gone anyway (`goneSessionVerdict` → `'draft'`), the
window drops to a fresh draft without toasting or looping — and the unsent
text stashed under the dead key follows it: the verdict calls
`announceGoneSessionDraft(id)` and the composer's swap onto the fresh scope
consumes it once (`adoptGoneSessionDraft`, `store/composer.ts`), seeding the
composer and publishing the inline, undoable `$restoredDraftNotice`. Offer,
don't hijack: no navigation beyond the drop itself, no focus steal, no toast,
and an already non-empty fresh draft is never clobbered.

## Server truth is cached, not owned

The renderer paints from a cache of backend truth, so it must reconcile, not
assume:

- **Merge, don't clobber.** A refresh is new information layered over what you
  already know, not a replacement that can drop live or pinned rows.
- **Be optimistic, then honest.** Direct manipulation should paint immediately
  from a snapshot; a failed write rolls back visibly and an authoritative
  refresh gets the last word.
- **Guard against the past.** Async results can arrive out of order; a stale
  response must never overwrite newer intent. Generation counters and request
  tokens exist for this.
- **Isolate the foreground.** Only the surface the user is looking at may publish
  into the shared view; background work updates its own cache quietly.
- **Coalesce noise, flush signal.** Batch high-frequency cosmetic updates, but
  let terminal transitions (a turn finishing, needing input, failing) reach the
  user immediately. Frame-batched console logs follow the bottom in the same
  layout commit, before another append can mistake DOM growth for a user scroll.
  Clear publishes immediately; a queued append frame must not revive cleared rows.
- **Preserve reference identity on no-ops.** Handing React a fresh array that
  contains the same data re-renders expensive trees for nothing.

In `use-message-stream`, stream-row lookup probes the tail before searching sealed
history; unchanged parts and pending state preserve the original transcript reference.
`gateway-event/session-info.ts` reconciles foreground preferences separately from
workspace ownership and per-runtime turn state. A terminal running=false still
flushes owned queued text before settling. Watchdog deadlines use the monotonic
clock for both activity stamps and remaining-delay calculations.

### An expired schedule suggestion has one outcome

An approval card belongs to one chat. A warning from `notify` appears across
Desktop, even if another chat is active. Keep the gateway's `optional: true`
flag when `canonicalPromptParams` decodes a live or restored prompt. Only a
`schedule` approval with that flag is a suggestion. The job name, the number
of jobs, and the choices on the card do not tell you whether it is optional.

On `approval.settled` with `reason: timeout`, `withdrawApproval` still removes
the matching card and checks whether the chat needs input. For a suggestion,
`tools/cronjob_turn_proposals.py` reports the result separately in a
`status.update` with `kind: schedule_outcome`. `gateway-event/status.ts` keeps
that line in the originating chat. Do not add a second transcript line or a
global warning. Required approvals, including job edits and schedules without
the flag, keep their timeout notices.

## Voice detection follows audio, not paint

Microphone endpointing and barge-in detection use `voice-level-meter.ts` and its
AudioWorklet's audio timestamps. Never put functional detection back on
`requestAnimationFrame`, or keep a whole window painting to make voice work.
The worklet reports at 60 Hz and preserves the 256-sample byte-domain RMS scale
used by existing sensitivity preferences. Its output is silent; it does not
play microphone input through the speakers. Hidden windows skip cosmetic
meter-state updates, not speech detection or PCM capture.

Do not report listening or start MediaRecorder until the meter's `ready` promise
settles. Cancellation settles pending readiness immediately and cannot restart
capture or reacquire a dictation lease. A turn that becomes busy during startup
re-arms listening when it returns idle.

The capture owner closes its AudioContext through `mic-meter-context.ts`.
Stopping the meter fences pending module loads and queued samples. A failed
meter must release a pending conversation capture without transcribing a
potentially truncated command; explicit cancellation delivers nothing.
Detach recorder handlers even after `stop()` has made the recorder inactive:
its final events can still be queued.
Resume an initially suspended context independently of worklet loading so a
failed meter preserves manual recording and the PCM fallback. Once running,
a suspended audio clock is a meter failure: release a pending barge capture
without submitting partial audio rather than waiting for silence that cannot arrive.

Process queued audio levels in order, including historical speech. Rotate quiet
pre-roll or end capture only when the audio clock is still inside that sample's
reporting interval. The worklet supplies the next report timestamp, including
frame rounding; a delayed quiet sample must not discard already-recorded speech
that its queued successors have not reported yet. Cancellation and meter-failure
cleanup do not wait for a fresh sample.
Playback state is observed at delivery time: use the current audio clock for
playback-onset grace and gap bookkeeping, never a queued sample's historical
timestamp. Queued samples preceding the observed stop retain the playback
threshold; new quiet-room speech uses the ordinary lower threshold. Speech
windows still use capture time. Forward that capture-phase playback flag to the
conversation's echo guard, which must still reject speaker bleed delivered
during a later sentence gap without discarding genuine interruptions.

The worklet is a Vite-emitted local asset, not a blob/data-URL fallback or a
reason to weaken CSP. This removes a paint-clock dependency, not the main
thread's role in handling voice messages. It does not change native window
scheduling or establish a GPU/battery improvement percentage.

## Switching context is a re-home, not a reboot

Changing profile, connection, or mode is a workspace switch, not a cold start.
The shell and whatever the user was doing stay put; only the gateway-bound view
is cleared and repopulated, and the previous context must not leak into the next
one. Reserve the full-screen boot/connecting experience for a genuinely unusable
backend.

There are three distinct switch shapes, and conflating them is the classic bug:

- A **connection/mode apply** (local ↔ remote ↔ cloud) is the soft re-home:
  shell mounted, gateway-bound stores explicitly wiped, then reconnect. Query
  invalidation alone cannot evict live session stores — wipe them.
- A **runtime home change** (switching the underlying `HERMES_HOME` profile) is
  a hard re-home: the window legitimately reloads and state resets by remount.
- A **live profile swap** in the same window activates another profile's socket
  while background profiles keep streaming; lists merge rather than wipe, and
  only an explicit user selection starts a fresh foreground draft.
  Failed rail picks, including registry-owned profiles, offer Retry without replacing
  that draft. Automatic stored-session resume is not a new user selection and must
  not cancel launch restoration.

Treating a soft switch as hard flickers the app; treating a hard one as soft
strands stale rows. After any swap, the active socket, active profile, and
connection atoms must agree, or REST and filesystem calls route to the wrong
backend.

## Plugin scoping

A unified plugin package has two halves, and each one has a single scope:

- **The desktop half is app-level.** The app runs exactly one copy of a package's
  `plugin.js`, the copy in `<root>/desktop-plugins/<name>/`, whichever agent is on
  screen. Panes never appear, disappear or re-scope when you switch agents. The copy
  keeps following the package it was taken from while that package is installed. A
  name with no copy yet takes the first home that has it, the default home first
  (`reconcilePass` in `electron/desktop-plugins-root.ts` and its Python twin in
  `hermes_cli/desktop_plugin_halves.py`). So once a copy comes from an agent (taken
  first, or adopted with "Use vX in the app"), a later install of the same package
  in the default home does not take it over; it shows as a mismatch instead. When
  the followed package's new half is refused (the plain-tree check), the app keeps
  the copy it has and the plugin's detail sheet names the refusal. Only an
  uninstalled package, or one with no desktop half left, hands the name to the next
  home.
- **The agent half is per agent.** Each agent runs the `plugin.yaml` package
  installed in its own home.
- **"The current agent" is the agent the plugin is being used for.** That is the
  owner of the focused chat, or a draft's agent, else the window's own agent. A chat
  listed without a machine belongs to the one the window talks to; a chat that several
  machines or agents claim is never guessed and counts as the window's agent. While
  nothing names the chat in front (a list drops its row before the next one has it, or
  compression gave it a new id), its last known owner stands. It is
  never the socket's home: one multiplexed backend serves every agent, so the socket
  stays where it was when you open another agent's chat. `store/focused-agent.ts` is
  the one derivation, fallbacks included (`$pluginAgent`). `host.state.profile` and
  `focusedSessionProfile` read it, and so do a plugin request's `windowServesProfile`,
  `ctx.rest` and `ctx.socket` (a plugin's
  backend calls carry that agent's profile and connection; every plugin socket URL
  names it as `?profile=` through `pluginSocketPathFor`, whatever credential the dial
  rides on). A plugin that has to
  fence work to the socket reads `host.state.gatewayProfile` with `connectionId` and
  `gateway`.
- **A page installed from Git for an agent on another machine follows that agent.** Its
  package is out of reach here, so `plugins.manage list` reports the commit it is at
  (`installed_source`, `installed_sha`) and the app moves its copy to that commit on
  connect, hourly, and after an update (`electron/desktop-plugin-follow.ts`). It follows
  one agent (`follows` in the marker), only within the repository it was installed from,
  and never installs or enables anything new. Every other difference is a mismatch:
- **A mismatch is shown, never resolved silently.** When an agent's installed package
  (its manifest's version, or the catalog commit when both name one) differs from
  the app's copy (the package marker stamps both), the plugin's detail sheet and
  that agent's Plugins row say so: "work has v2.0.0 · the app is running v1.0.0". The
  only way to switch copies is the explicit "Use v2.0.0 in the app". It re-copies
  through the same reconcile copy and marker (`adoptDesktopHalf`), and later passes
  keep following that choice. Both sides read the version the manifest declares, as
  written (`declared_version` in `hermes_cli/plugins_manifest.py`; Electron's
  marker writer parses the same text with YAML's failsafe schema), so an unquoted
  `version: 1.10` is `1.10` on both and never a mismatch with itself. A native
  window's remote backend keeps its packages on another machine, so that case keeps
  saying "unavailable (remote backend)".

## Cross everything as an observable ladder

Desktop lives at the seams: versions, profiles, local vs remote vs cloud,
partially installed runtimes, stale caches, older backends. The durable technique
for all of it is the same — an ordered ladder of candidates:

1. Precedence is written down, in one place, as data or a pure function.
2. A candidate is trusted only after it is validated at the right boundary.
   Existence is not proof; probe what you're about to rely on.
3. A failed _read_ falls to the next rung; a failed _authoritative write_
   surfaces or rolls back rather than silently retargeting.
4. A missing capability and a transient failure are different: the first may
   enable a compatibility path or a disabled state; the second should retry.
5. Retries are bounded and end in a real recovery affordance — never an infinite
   spinner or a hot loop.
   Background callers back off a failed local owner-route probe; foreground retries and
   remote primaries bypass it. Local owner bring-up gets the source-switch budget, not the shorter remote probe budget.
6. One resolver owns each policy so every caller gets the same answer. Scatter is
   how two call sites drift apart.

This is the shape of backend discovery, command/version fallbacks, connection and
auth resolution, workspace-cwd selection, capability detection, and preview
normalization alike. Learn the shape, not a snapshot of the current rungs.

Two auth-flavored corollaries worth naming because they are easy to get wrong:

- **One-time credentials are never reused.** An OAuth gateway connection mints a
  fresh WebSocket ticket on every dial and never falls back to the cached URL.
  Only a confirmed 401/403 (or an explicitly tagged auth rejection) means
  reauthentication; timeout, network, malformed-response, and server failures
  remain connectivity errors. Only long-lived token/local auth may reuse a
  cached URL as a lower rung.
- **A connection test must exercise the leg you'll actually use.** An HTTP
  status probe passing while the WebSocket/auth leg fails is a false positive
  that ships as "it said connected but nothing works."
- **Cookie-jar partition names contain nothing Electron percent-escapes.** A
  `persist:` partition becomes a `Partitions/<escaped name>` folder; a folder
  name with `%3A` (an escaped `:`) gets a cookie store Windows can neither read
  nor write, so the session silently never persists. `electron/oauth-partition.ts`
  pins the invariant; renaming a partition signs its users out once — say so.

## Guest content never opens anything by itself

Untrusted HTML runs in two places: sandboxed `allow-scripts` iframes (artifact
previews) and the preview pane's `<webview>` (`persist:hermes-preview`). Neither
may drive the OS browser without the user's hand on it (GHSA-9f4c-93c8-jc8g):
app windows' `setWindowOpenHandler` denies everything and never opens a URL as a
side effect (`electron/window-open-policy.ts`).

In-app Browser pages do open things, through `electron/preview-guest-popups.ts`:

- Electron's handler details do not say whether the user clicked, or in which
  frame, so `electron/preview-guest-gesture.ts` keeps its own record. The press
  comes from `before-mouse-event` and `before-input-event` in main; the pressed
  frame from our isolated preload, which runs in every frame and is identified
  by `senderFrame`. (`focusedFrame` is no evidence: an ad can `window.focus()`.)
- A press counts for the frame that got it, the frames around it and frames of
  its origin, as in Chromium. The asking frame is known by the request's
  referrer, which Chromium fills from that frame's address. A page can blank it
  but not name another origin; a blank one passes only when every frame in the
  page qualifies, or for the very link the user clicked.
- A stalled ad can deliver its report during a later press, so a report carries
  its event's own time and counts only between the previous input main saw and
  this press. No tolerance would do: main itself can lag by hundreds of ms.
- One press admits one opening by any route, expires after Chromium's own 5
  seconds (counted from the release of that same button or key), and is dropped
  when the page navigates. A refusal spends nothing.
- A popup with window features becomes a real child window: `window.opener`,
  the cookie partition and the preview permission policy stay the page's, there
  is no Node and no preload, and it closes with its tab. We build that window
  ourselves, because Electron also reads `frame=no` and `kiosk=yes` from the
  page's feature string. The title is always the origin, never the page's title.
  A blank popup and a `_blank` form also get a window: a tab could not keep the
  opener's handle or the form's body. To the rest of the app it is no Hermes
  window: `focusedAppWindow()` answers with its parent, and app broadcasts sent
  to it go nowhere.
- Any other request becomes a Browser tab beside its opener
  (`src/store/preview-page-tab.ts`). `pageIsInFront()` there decides whether a
  tab or popup may come to the front: only when the page's own chat is on screen,
  even if the page is pinned. Ctrl/Cmd+click and middle-click go to the
  system browser through `openExternalUrl`. The click kind is Chromium's
  `disposition`, taken from the input event, so a synthetic Ctrl-click has none.
  Ctrl/Cmd+Shift+click looks like a plain new tab there, so the guest preload
  hands over that one **trusted** click (`electron/preview-guest-preload.ts`)
  after spending the press in main.
- `main.ts` installs the handler on every `<webview>` guest; one outside the
  preview partitions is denied everything. `will-attach-webview` keeps
  `webSecurity` on, installs our preload on those partitions only, and drops one
  named in the element's own attributes.

## Rendering work follows visibility and ownership

- Live transcript navigation reads the session store; the shared navigation
  context carries only the selected historical page, not every streamed delta.
- Stable markdown adapters preserve block identity when streaming finishes.
  Rich-fence error boundaries must retry on that transition even when the source
  is unchanged: listing cards deliberately reject incomplete streamed input.
- Hidden terminals stay mounted and keep parsing output. Suppress only their
  DOM rows, not the measurable host/helpers or terminal state. Do not reduce
  scrollback or replace parser state to save painting work. Unchanged retained
  snapshots must not republish the terminal store.
  Register an agent-terminal writer before recovering its matching process
  snapshot. A quiet tab can reopen after cold eviction without any new registry
  notification; recovery must not duplicate live output or exempt cold entries
  from the retention budget.
- Root geometry variables are not theme changes. Authored custom CSS can depend
  on those variables, so it must retain full repaint notifications.
- Streaming keeps visible native windows painting even while blurred or occluded.
  Hidden/minimized windows retain default throttling; show/restore reapplies the
  current stream policy. Do not use focus as visibility or stop background data
  delivery. Native activity leases can wake a hidden owner without restoring it.
  Only window-local live voice conversations retain streaming paint: their speech
  output still consumes frame-published text, even though microphone detection
  follows the audio clock. The shared read-aloud preference is not ownership.
  Completed interim replies publish without waiting for a frame so read-aloud
  can speak tool-progress narration while hidden; partial text stays coalesced.
  Live voice owners also bypass the hidden-window delta batching floor.
  Interims and finals that arrive before ownership IPC settles share the pending
  turn claim; message claims stay distinct so only the newest eligible reply plays.
- Functional stream deadlines are not display loops. Delta coalescing and the
  400 ms post-commit journal debounce use `src/lib/stream-work-clock.ts`, racing
  the ordinary renderer timer with one pending native wake per owning renderer.
  Incoming events can also drain overdue work; they cannot finish a quiet tail.
  Do not replace the native fallback with rAF or re-enable hidden painting.
- `electron/stream-work-clock.ts` accepts only bounded relative delays from the
  owning window's main frame. Cancellation/generation tokens fence late wakes;
  navigation, renderer loss and destruction clear native work. No pending work
  means no wake timer. This preserves coalescing, not a real-time crash-loss bound
  through blocked event loops, storage failures or OS sleep.
- Stop commits already-received queued deltas before marking the turn interrupted.
  Journal snapshots must continue advancing while display callbacks are parked.
  Verify the quiet tail with the provider paused, not only a continuously arriving
  stream that can hide a throttled-timer bug.
- Idle preview guests use Chromium's background throttling. Owned activity
  leases wake the guest and its embedding window; the window controller still
  arbitrates streaming and Wayland fullscreen policy. One operation finishing
  must not suspend overlapping work.
  Registration belongs in `electron/preview-guest-ipc.ts`; `main.ts` only binds
  the owner-window wake callback. Keep validation and ownership checks at that IPC boundary.
- Main owns script readiness, dispatch and document cancellation. Work queued
  during navigation belongs to the incoming page; a promise abandoned in the
  old document must release its lease. The first lease owns a navigation listener
  that re-wakes replacement widgets until the last lease ends, even without a
  new script. Reapply again at script dispatch after loading as a backstop:
  Electron's stored throttling flag does not prove a replacement widget is awake.
  Preserve the existing script completion-value contract and plugin consent.
  Registered preview reads must use the same owned script lease; a direct
  `webview.executeJavaScript` call bypasses hidden-window readiness guarantees.
  First-party page reads have an eight-second deadline and abort when their
  reader registration is removed, so a stalled page cannot retain a wake hold.
- Capture leases cover paint waits and image capture, not waiting for a user's
  next annotation. Keep action acquisition cancellable and bounded without
  imposing an arbitrary deadline on approved plugin scripts or long typing.
  Annotation capture shares one eight-second deadline across acquisition, paint,
  viewport lookup, native capture and cleanup. Stop, conversation changes and
  committed document navigation abort that lifetime and fence late drafts.
  A cancelled load or download keeps the existing document's annotation session.
  Overlay installation shares that abort lifetime; guest-side session ownership
  fences queued installation and teardown so cancellation cannot leave an
  invisible click interceptor or remove a replacement annotation session.
- Approved plugin scripts deliberately retain the guest **and owner window**
  wake exemption for their entire pending result. A promise that never settles
  can therefore keep the hidden app at full timer cadence indefinitely. There
  is no wake cap: dropping the wake while preserving the pending result could
  strand legitimate scripts waiting for rAF. Settlement or cancellation releases
  the lease; committed guest navigation cancels dispatched old-document scripts,
  pane unmount cancels its runner, and owner navigation or either renderer's
  destruction/crash retires the affected leases. Hiding a pane alone is not cancellation.

Verify scheduling changes with native hidden/minimized windows and real preview
navigation, typing and capture. Browser automation's focus emulation can keep
hidden frames awake and conceal regressions; disable it for these checks.
Software-rendered VM timings are not hardware GPU or battery measurements.
With a graphical session (or Xvfb), `pnpm --dir apps/desktop run
test:preview-activity-native` exercises real hidden-frame navigation (including
lease-only rAF and capture), overlapping operations, cancellation and plugin
completion values in a disposable profile. Add `--minimized` with a running
window manager to exercise actual iconification rather than hiding the window.

## Nous free tier: state is pulled, never latched in the renderer

The free tier (a Nous identity with no account, `hermes_cli/anon_auth.py`) reaches the renderer
through one JSON-RPC pair: `free_tier.status` (has_guest, enabled, available,
notice_pending, model, label) read from local auth state with zero network, and
`free_tier.ack_notice`, which persists the one-time notice flag on the identity itself. The
first-launch ready screen and the own-key strip are the SAME state rendered for two situations,
keyed on `notice_pending`; there is no localStorage latch, so the CLI and the desktop cannot
disagree about whether the notice was shown. Sign-in goes through the existing
`POST /api/providers/oauth/nous/start` + poll route, which the dialog long-polls (`?wait=`: the
backend answers once the session leaves `pending`; the loop never asks again sooner than 2 s, so an
older backend that answers at once is not hammered). On completion it reports `reason`,
`account_email`, `model` and `handoff_status` (what the replaced free tier's apps did, with the
backend's own copy in `lines`); a move still retrying is followed through the
`/api/providers/oauth/nous/handoff` long-poll until it settles or the dialog closes. Every entry
point (Billing, status chip, ready screen) opens the one free-tier sign-in dialog, and a Nous sign-in
from the onboarding picker that moved apps shows the same result screen once onboarding leaves the
screen (onboarding paints above every dialog). Never branch on
provider display names: the picker row carries `free_tier_row`, status cards carry `free_tier`.
