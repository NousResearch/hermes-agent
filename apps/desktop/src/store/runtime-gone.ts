import { $activeSessionId, requestSessionResume } from './session'
import {
  healsByStoredId,
  isSessionGone,
  isSessionGoneForBackgroundPolling,
  latchSessionGone,
  resetBackgroundPollingGuard,
  resetBackgroundPollingGuardAfterRebind
} from './session-gone-latch'
import { $sessionStates, $sessionTiles, dropSessionState, unbindTileRuntime } from './session-states'

export {
  isSessionGone,
  isSessionGoneForBackgroundPolling,
  resetBackgroundPollingGuard,
  resetBackgroundPollingGuardAfterRebind
}

/** Latch `sid` off and heal the bound view. Safe to call on every 4001. */
export function markSessionGone(sid: string): void {
  if (!sid) {
    return
  }

  latchSessionGone(sid)
  markRuntimeGone(sid)
}

/** Heal a session view whose bound runtime id the gateway no longer holds.
 *
 *  The desktop learns a runtime is gone through two channels:
 *
 *  - PUSH — `session.reclaimed`. `gateway-event/lifecycle.ts` calls
 *    {@link markRuntimeGone} (same levers as the pull path) before dropping
 *    the cached state, so the primary chat resumes instead of sitting on the
 *    dead runtime until the user types.
 *  - PULL — a session-scoped RPC rejected `4001 "session not found"`. The
 *    gateway logs "client should resume the stored session" precisely because
 *    this is the terminal verdict; `_sess_nowait` has no other way to say it.
 *
 *  Every user action already honours the pull verdict: submit, slash, rewind,
 *  interrupt and the attaches run through `withSessionNotFoundResume`, which
 *  resumes the stored id and rebinds. The background pollers — the only callers
 *  that run while the user is NOT acting — did not. They either re-sent the dead
 *  id forever or (with the gone-latch) went silent against it, and in both cases
 *  the view stayed bound to a phantom runtime for the rest of its life.
 *
 *  The pull channel is the only notice when the client missed the broadcast
 *  (boot-restore, disconnect, remote gateway). Both surfaces that can hold a
 *  binding get their existing re-arm lever pulled:
 *
 *  - Tiles: `unbindTileRuntime` (SessionTilePane's resume effect refires).
 *  - The primary chat: `requestSessionResume`, the explicit-request lever. Its
 *    route-resume effect skips on `alreadyActive` — route === selected and the
 *    cached runtime === the active one — which stays true forever against a
 *    dead id, and only `explicitlyRequested` bypasses it without a reconnect.
 */

/** Runtime ids already healed. A reaped runtime id is dead permanently, and a
 *  successful heal binds a NEW one, so this never needs clearing: a second heal
 *  for the same id could only come from a duplicate report of the same death. */
const healedRuntimes = new Set<string>()

/** Consecutive heals per stored session id live in `session-gone-latch`
 *  (`healsByStoredId`), reset by {@link noteRuntimeAlive} and by a successful
 *  rebind. A backend that reaps as fast as we resume would otherwise turn this
 *  into the very storm it exists to stop — one resume per poll tick, forever.
 *  Cap it and let the user's next action (which carries its own recovery)
 *  take over. */

/** Enough to ride out a reap that races a resume, low enough that a backend
 *  reaping on sight cannot be turned into a resume loop. */
const MAX_CONSECUTIVE_HEALS = 3

/** Resolve the durable identity behind a runtime id. The cached session state is
 *  authoritative; a tile that resumed before the state landed is the fallback.
 *  `markRuntimeGone`'s payload id is offered only after both miss — a conflicting
 *  payload must never override the identity this window already resolved. */
function storedIdForRuntime(runtimeId: string): null | string {
  const cached = $sessionStates.get()[runtimeId]?.storedSessionId

  if (cached) {
    return cached
  }

  return $sessionTiles.get().find(tile => tile.runtimeId === runtimeId)?.storedSessionId ?? null
}

/** A poll against `runtimeId` succeeded — the binding is healthy, so the stored
 *  session's heal budget is spent on real deaths only, not on one bad stretch. */
export function noteRuntimeAlive(runtimeId: string): void {
  if (healsByStoredId.size === 0) {
    return
  }

  const storedId = storedIdForRuntime(runtimeId)

  if (storedId) {
    healsByStoredId.delete(storedId)
  }
}

/** Report the gateway's terminal verdict for `runtimeId` and re-arm whichever
 *  surface holds the binding. Returns true when a recovery was requested.
 *
 *  Safe to call on every 4001: it is idempotent per runtime id, and the levers
 *  it pulls are themselves bounded (the tile resume effect single-flights
 *  through `resumingRef` and latches its own terminal errors; the route resume
 *  backs off over `MAX_RESUME_RETRIES`). */
export function markRuntimeGone(runtimeId: string, knownStoredId?: string | null): boolean {
  if (!runtimeId || healedRuntimes.has(runtimeId)) {
    return false
  }

  healedRuntimes.add(runtimeId)

  const storedId = storedIdForRuntime(runtimeId) || knownStoredId?.trim()

  if (!storedId) {
    // No durable identity to resume from — a never-persisted draft, or a
    // runtime whose view is already gone. Latching alone is the whole fix.
    return false
  }

  const heals = healsByStoredId.get(storedId) ?? 0

  if (heals >= MAX_CONSECUTIVE_HEALS) {
    return false
  }

  healsByStoredId.set(storedId, heals + 1)

  // Tiles: clearing the binding re-arms the resume effect. A no-op when no tile
  // holds this runtime.
  unbindTileRuntime(runtimeId)

  // The primary chat: only an explicit request gets past its `alreadyActive`
  // skip. Scoped to the runtime the primary is actually showing, so a tile's
  // dead runtime never navigates the main view.
  if ($activeSessionId.get() === runtimeId) {
    requestSessionResume(storedId)
  }

  return true
}

/** Tests only: forget every heal so cases start from a clean slate. */
export function resetRuntimeGoneHealing(): void {
  healedRuntimes.clear()
  healsByStoredId.clear()
}

/** Runtimes whose transcript `session.reclaimed` kept on screen while the
 *  durable resume was in flight (#122507). The backend re-mints a fresh runtime
 *  id on resume and never publishes against the reclaimed one again, so the
 *  publish-time eviction in `session-states` can never reach it — it would
 *  otherwise park one full transcript per idle-timeout of the visible chat
 *  until a gateway switch.
 *
 *  Dropped the moment the atom leaves the runtime: the primary view resolves
 *  only `$sessionStates[$activeSessionId]`, so once the atom moves the slice is
 *  unreachable from every surface and this is memory, not pixels. A warm switch
 *  onto a sibling is untouched — the gate is retention membership, not "the
 *  previous atom value".
 *
 *  shortcut: retained while `$activeSessionId` never moves — a reclaim whose
 *  resume is declined (no durable id, heal budget spent, tombstoned, or a
 *  request the route-resume effect cannot consume) holds its transcript until
 *  the user leaves the chat. Bounded by window lifetime; upgrade if reclaim can
 *  be cancelled or durable resume guaranteed without keeping the full transcript. */
const retainedAfterReclaim = new Set<string>()

/** Keep `runtimeId`'s transcript visible through a reclaim, until the resume
 *  that replaces it rebinds the pane. Callers must already have decided the
 *  runtime is the atom-visible one; nothing here re-derives that. */
export function retainAfterReclaim(runtimeId: string): void {
  if (runtimeId) {
    retainedAfterReclaim.add(runtimeId)
  }
}

/** Is `runtimeId` currently reclaim-retained? The publish-time eviction gate in
 *  `session-states` asks, and so does the gateway wipe below. */
export function isReclaimRetained(runtimeId: string): boolean {
  return retainedAfterReclaim.has(runtimeId)
}

/** A gateway wipe re-mints every runtime id, so drop every retention entry:
 *  a stale one would make a same-id runtime minted after the switch look
 *  reclaim-retained. Called by `clearAllSessionStates`. */
export function clearReclaimRetentions(): void {
  retainedAfterReclaim.clear()
}

/** Named subscriber, not folded into `syncPreviewScope`: that one also runs on
 *  initial mount (above) and owns rail scope, not session-state lifetime. */
$activeSessionId.subscribe(() => {
  if (retainedAfterReclaim.size === 0) {
    return
  }

  const live = $activeSessionId.get()

  for (const runtimeId of Array.from(retainedAfterReclaim)) {
    if (runtimeId === live) {
      continue
    }

    retainedAfterReclaim.delete(runtimeId)
    dropSessionState(runtimeId)
  }
})
