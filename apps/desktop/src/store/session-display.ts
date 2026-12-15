/**
 * When is an opened session actually on screen? A click selects a chat at once, but its transcript
 * arrives with the resume that binds a runtime to it, and that resume can fail, be abandoned for
 * another chat, or answer for a same-id session of another profile. Read receipts (the sidebar's
 * persisted unread clear, the Inbox's `inbox.read`) wait here for the display, never the click.
 *
 * Kept out of `session.ts`: the focus and tile stores this reads import `session.ts` at module
 * evaluation, so `session.ts` only announces a selection (`onStoredSessionSelected`) and the
 * sidebar's clear is wired at boot (`watchOpenedSessionReads`).
 */
import { normalizeProfileKey } from './profile'
import { $activeSessionId, $sessions, lineageAliases, onStoredSessionSelected } from './session'
import { $focusedSessionIsTile, $focusedStoredSessionId } from './session-focus'
import type { SessionOwnerScope } from './session-request-router'
import { $sessionStates, $sessionTiles } from './session-states'
import { clearUnreadOnOpen } from './session-unread-remote'

// An open that never shows its transcript (gateway gone, resume refused) stops waiting after this.
const DISPLAY_WAIT_MS = 60_000
const displayWaiters = new Map<string, () => void>()

/** Who a session was opened as: a display only counts when the runtime showing it reports that
 *  profile (a same-id session of another profile is a different result). */
export interface DisplayOwner {
  profile: string
}

function ownerProfile(owner: SessionOwnerScope): null | string {
  if (!owner) {
    return null
  }

  return typeof owner === 'string' ? owner : owner.profile
}

/** Is `storedId` (any compression alias) the session on screen? The focused pane must name it and the
 *  runtime it shows must be bound to it: a focused tile with its own runtime, or the main pane whose
 *  active runtime's mirror carries this stored id (a resume publishes it with the loaded transcript).
 *  A selection whose runtime is still the previous chat's, or none, is not a display. */
export function isSessionDisplayed(storedId: string, owner?: DisplayOwner): boolean {
  const aliases = new Set(lineageAliases(storedId, $sessions.get()))
  const focused = $focusedStoredSessionId.get()

  if (!focused || !aliases.has(focused)) {
    return false
  }

  const tile = $sessionTiles.get().find(t => t.storedSessionId === focused)
  const runtime = $focusedSessionIsTile.get() ? tile?.runtimeId : $activeSessionId.get()

  if (!runtime || ($focusedSessionIsTile.get() && tile?.error)) {
    return false
  }

  const bound = $sessionStates.get()[runtime]

  if (!$focusedSessionIsTile.get() && !aliases.has(bound?.storedSessionId ?? '')) {
    return false
  }

  const shownAs = ownerProfile(bound?.owner)

  return !owner || !shownAs || normalizeProfileKey(shownAs) === normalizeProfileKey(owner.profile)
}

/** Run `then` once `storedId` is on screen (`isSessionDisplayed`); a warm cache or an already-open
 *  chat counts at once. An open that fails, is abandoned for another chat, or times out never runs it,
 *  so a read receipt waits for the transcript instead of the click. One waiter per (purpose, id): the
 *  sidebar's own clear and the Inbox receipt wait side by side; returns its cancel. */
export function whenSessionDisplayed(
  storedId: string,
  then: () => void,
  { owner, purpose = 'open' }: { owner?: DisplayOwner; purpose?: string } = {}
): () => void {
  const key = `${purpose}\u0000${storedId}`
  displayWaiters.get(key)?.()
  let armed = false
  let done = false

  // Judged a microtask later: a resume selects the chat a beat before it drops the previous
  // chat's runtime, and that beat must not read as this chat being on screen.
  const check = () =>
    queueMicrotask(() => {
      if (done) {
        return
      }

      const focused = $focusedStoredSessionId.get()
      const aliases = lineageAliases(storedId, $sessions.get())

      if (isSessionDisplayed(storedId, owner)) {
        cancel()
        then()
      } else if (focused && aliases.includes(focused)) {
        armed = true
      } else if (armed && focused) {
        // Left for another chat before this one loaded.
        cancel()
      }
    })

  const unsubscribers = [
    $focusedStoredSessionId.listen(check),
    $activeSessionId.listen(check),
    $sessionStates.listen(check),
    $sessionTiles.listen(check)
  ]

  const timer = setTimeout(() => cancel(), DISPLAY_WAIT_MS)

  function cancel() {
    done = true
    unsubscribers.forEach(unsubscribe => unsubscribe())
    clearTimeout(timer)

    if (displayWaiters.get(key) === cancel) {
      displayWaiters.delete(key)
    }
  }

  displayWaiters.set(key, cancel)
  check()

  return cancel
}

/** Clear a selected session's persisted unread flag once it is on screen. Call once at boot. */
export function watchOpenedSessionReads(): () => void {
  return onStoredSessionSelected(id => {
    whenSessionDisplayed(id, () => void clearUnreadOnOpen(id))
  })
}
