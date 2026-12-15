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
import { atom } from 'nanostores'

import {
  SESSION_SWITCHING_ATTRIBUTE,
  SESSION_TRANSCRIPT_ATTRIBUTE
} from '@/components/assistant-ui/thread/session-switching'

import { $activeConnectionId } from './connections'
import { $activeGatewayProfile, normalizeProfileKey } from './profile'
import { $activeSessionId, $sessions, lineageAliases, onStoredSessionSelected } from './session'
import { $focusedSessionIsTile, $focusedStoredSessionId } from './session-focus'
import { onUserSessionOpen } from './session-open-intent'
import { isSessionOwnerRoute, type SessionOwnerScope } from './session-request-router'
import { $sessionStates, $sessionTiles, type SessionTile } from './session-states'
import { clearUnreadOnOpen } from './session-unread-remote'

// An open that never shows its transcript (gateway gone, resume refused) stops waiting after this.
const DISPLAY_WAIT_MS = 60_000
const displayWaiters = new Map<string, () => void>()

/** Who a session was opened as: a display only counts when the runtime showing it reports that
 *  connection and profile (a same-id session of another profile, or of the same profile name served by
 *  another connection, is a different result). `connectionId` undefined skips the connection check. */
export interface DisplayOwner {
  connectionId?: null | string
  profile: string
}

/** What covers the chat views now: `overlay` (Settings and the other modal views) hides every pane,
 *  `page` (a full workspace page) hides the main pane but not a tile beside it. Published by
 *  `syncWorkspaceRoute` from the router location; a covered chat is not on screen. */
export const $chatViewCover = atom<'none' | 'overlay' | 'page'>('none')

const connectionKey = (id: null | string | undefined) => (id ?? '').trim() || 'local'

// Stored ids whose read receipt is versioned (the Inbox's `inbox.read` with the read revision the user
// opened): the sidebar's unversioned clear stands down for them, or it would clear a newer mark-unread
// the versioned receipt was refused for.
const versionedReceipts = new Map<string, number>()

function holdVersionedReceipt(storedId: string): () => void {
  versionedReceipts.set(storedId, (versionedReceipts.get(storedId) ?? 0) + 1)
  let held = true

  return () => {
    if (!held) {
      return
    }

    held = false
    const left = (versionedReceipts.get(storedId) ?? 1) - 1

    if (left > 0) {
      versionedReceipts.set(storedId, left)
    } else {
      versionedReceipts.delete(storedId)
    }
  }
}

/** Arms the versioned receipt for a selected chat its owner knows or may know (the Inbox, for a result
 *  it lists or one it must look up first): given the selected id, its compression aliases and whether
 *  the person deliberately opened it, returns true when the owner takes the chat, so the sidebar's
 *  unversioned clear stands down whatever the open path (Inbox row, sidebar, route, ⌘K). An owner that
 *  took a chat it then proves is not its own calls `fallback`, which arms the sidebar's clear instead.
 *  Registered by the owner at boot: importing it here would cycle. */
export type VersionedReceiptSource = (
  storedId: string,
  aliases: string[],
  explicit: boolean,
  fallback: () => void
) => boolean

let versionedReceiptSource: null | VersionedReceiptSource = null

export function registerVersionedReceiptSource(source: VersionedReceiptSource): () => void {
  versionedReceiptSource = source

  return () => {
    if (versionedReceiptSource === source) {
      versionedReceiptSource = null
    }
  }
}

function takenByVersionedSource(storedId: string, explicit: boolean, fallback: () => void): boolean {
  return versionedReceiptSource?.(storedId, lineageAliases(storedId, $sessions.get()), explicit, fallback) ?? false
}

function hasVersionedReceipt(storedId: string): boolean {
  return lineageAliases(storedId, $sessions.get()).some(alias => versionedReceipts.has(alias))
}

// Stored ids with a versioned receipt a later deliberate open of the same chat replaces: one waiting
// for the transcript (once its selection landed) or one that fired and is held while the chat stays
// focused. The owner arms a fresh versioned receipt at the revision current now (a failed or refused
// one is retried), never the sidebar's unversioned clear; replacing a waiter keeps one write per open.
const reopeners = new Map<string, () => void>()

function reopenVersionedReceipt(storedId: string): boolean {
  const alias = lineageAliases(storedId, $sessions.get()).find(id => reopeners.has(id))
  const reopen = alias === undefined ? undefined : reopeners.get(alias)

  reopen?.()

  return reopen !== undefined
}

/** Is anyone looking at this window? Minimised reads `hidden`; behind another app (macOS keeps it
 *  `visible`) it has no focus. A transcript in such a window is loaded, not seen. No DOM = viewed. */
function windowViewed(): boolean {
  if (typeof document === 'undefined') {
    return true
  }

  return document.visibilityState === 'visible' && document.hasFocus()
}

function listenWindowViewed(onChange: () => void): () => void {
  if (typeof document === 'undefined' || typeof window === 'undefined') {
    return () => {}
  }

  document.addEventListener('visibilitychange', onChange)
  window.addEventListener('focus', onChange)

  return () => {
    document.removeEventListener('visibilitychange', onChange)
    window.removeEventListener('focus', onChange)
  }
}

/** The chat surface (`[data-chat-surface]`) painting the focused pane: the main pane's is anchored
 *  `workspace`, a tile's `session-tile:<stored id>`. Null with no DOM or no such surface mounted, where
 *  the runtime binding is the only display signal there is. */
function focusedChatSurface(): HTMLElement | null {
  if (typeof document === 'undefined' || typeof document.querySelectorAll !== 'function') {
    return null
  }

  const anchor = $focusedSessionIsTile.get() ? `session-tile:${$focusedStoredSessionId.get() ?? ''}` : 'workspace'

  for (const surface of document.querySelectorAll<HTMLElement>('[data-chat-surface]')) {
    if (surface.dataset.sessionAnchor === anchor) {
      return surface
    }
  }

  return null
}

/** Does `surface` show one of `aliases`' transcript now? The pane says so itself
 *  (`data-session-transcript`: its rows, not a loader, an error or a warm-cache hold) and the switch
 *  marker (`data-session-switching`, which hides the viewport while a landed transcript settles and
 *  expires on a timer whatever the load is doing) is off. */
function surfaceShowsTranscript(surface: HTMLElement, aliases: readonly string[]): boolean {
  const shown = surface.getAttribute(SESSION_TRANSCRIPT_ATTRIBUTE)

  return !!shown && aliases.includes(shown) && !surface.hasAttribute(SESSION_SWITCHING_ATTRIBUTE)
}

/** Call `done` once `surface` has painted a frame showing the transcript (`showing`), and a frame has
 *  been produced since (the rAF runs before that frame's paint, the task after it). A loader or
 *  re-mask meanwhile waits for the next ready state. Returns its cancel. */
function afterTranscriptPaint(surface: HTMLElement, showing: () => boolean, done: () => void): () => void {
  let frame = 0
  let timer: ReturnType<typeof setTimeout> | undefined
  const masked = () => !showing()

  const arm = () => {
    cancelAnimationFrame(frame)
    clearTimeout(timer)

    if (masked()) {
      return
    }

    frame = requestAnimationFrame(() => {
      timer = setTimeout(() => {
        if (!masked() && surface.isConnected) {
          observer.disconnect()
          done()
        }
      }, 0)
    })
  }

  const observer = new MutationObserver(arm)
  observer.observe(surface, { attributeFilter: [SESSION_SWITCHING_ATTRIBUTE, SESSION_TRANSCRIPT_ATTRIBUTE] })
  arm()

  return () => {
    observer.disconnect()
    cancelAnimationFrame(frame)
    clearTimeout(timer)
  }
}

function ownerProfile(owner: SessionOwnerScope): null | string {
  if (!owner) {
    return null
  }

  return typeof owner === 'string' ? owner : owner.profile
}

/** Is `storedId` (any compression alias) the session on screen? The focused pane must name it and the
 *  runtime it shows must be bound to it: the focused tile's runtime, or the main pane's active one,
 *  and in both cases that runtime's mirror carries this stored id (a resume publishes it with the
 *  loaded transcript). A selection whose runtime is still the previous chat's, has no mirror yet, or
 *  none at all, is not a display. With `owner`, the runtime must show it as that profile: its own
 *  owner, else the tile's recorded owner, else (main pane) the window's active profile. */
export function isSessionDisplayed(storedId: string, owner?: DisplayOwner): boolean {
  const aliases = new Set(lineageAliases(storedId, $sessions.get()))
  const focused = $focusedStoredSessionId.get()

  if (!focused || !aliases.has(focused)) {
    return false
  }

  const onTile = $focusedSessionIsTile.get()
  const cover = $chatViewCover.get()

  if (cover === 'overlay' || (cover === 'page' && !onTile)) {
    return false
  }
  const tile = onTile ? $sessionTiles.get().find(t => t.storedSessionId === focused) : undefined
  const runtime = onTile ? tile?.runtimeId : $activeSessionId.get()

  if (!runtime || tile?.error) {
    return false
  }

  const bound = $sessionStates.get()[runtime]

  if (!bound || !aliases.has(bound.storedSessionId ?? '')) {
    return false
  }

  return !owner || shownAsOwner(bound.owner, onTile ? (tile ?? null) : undefined, owner)
}

/** Does a runtime bound as `boundOwner` (on `tile`, or the main pane when undefined) show the session as
 *  `owner`? The exact route the runtime was bound through wins; a bare profile owner (or none) is shown
 *  through the window's connection. */
function shownAsOwner(boundOwner: SessionOwnerScope, tile: null | SessionTile | undefined, owner: DisplayOwner) {
  const route = isSessionOwnerRoute(boundOwner) ? boundOwner : tile?.ownerRoute
  const fallback = tile !== undefined ? (tile?.ownerProfile ?? null) : $activeGatewayProfile.get()
  const shownAs = route?.profile ?? ownerProfile(boundOwner) ?? fallback
  const shownOn = connectionKey(route ? route.connectionId : $activeConnectionId.get())

  return (
    shownAs !== null &&
    normalizeProfileKey(shownAs) === normalizeProfileKey(owner.profile) &&
    (owner.connectionId === undefined || shownOn === connectionKey(owner.connectionId))
  )
}

/** Run `then` once `storedId` is on screen (`isSessionDisplayed`); a warm cache or an already-open
 *  chat counts at once, but only in a window someone is viewing (a minimised or background window
 *  holds it, untimed, until viewed), and only once the chat surface showing it says it shows this
 *  transcript and has painted a frame with it (`afterTranscriptPaint`). An open that fails, is abandoned for another
 *  chat, or times out before its transcript loads never runs it,
 *  so a read receipt waits for the transcript instead of the click. One waiter per (purpose, id): the
 *  sidebar's own clear and the Inbox receipt wait side by side; returns its cancel. */
export function whenSessionDisplayed(
  storedId: string,
  then: () => void,
  {
    onReopen,
    owner,
    purpose = 'open',
    versioned = false
  }: { onReopen?: () => void; owner?: DisplayOwner; purpose?: string; versioned?: boolean } = {}
): () => void {
  const key = `${purpose}\u0000${storedId}`
  displayWaiters.get(key)?.()
  let armed = false
  let done = false
  // A versioned receipt holds the sidebar's clear off while it waits and, once written, while the chat
  // stays focused (a selection announced after it fired must not clear unversioned either).
  const release = versioned ? holdVersionedReceipt(storedId) : null
  // Only a deliberate open after this one's selection landed: the click that armed it is not a reopen.
  const reopenWaiting = () => {
    if (armed && !done) {
      onReopen?.()
    }
  }

  if (release && onReopen) {
    reopeners.set(storedId, reopenWaiting)
  }

  // The surface showing the bound transcript, once it has painted it unmasked; and the wait for that.
  let painted: HTMLElement | null = null
  let painting: { stop: () => void; surface: HTMLElement } | null = null

  const stopPainting = () => {
    painting?.stop()
    painting = null
    painted = null
  }

  // Bound and viewed is not yet seen: a warm-cache resume binds before `session.activate` and the
  // transcript read prove its rows (the pane shows its loader meanwhile), and a landed transcript
  // settles behind the switch mask. The receipt waits for the pane's own word that it shows this
  // transcript, then the first frame painted with it.
  const firstPaintShown = (): boolean => {
    const surface = focusedChatSurface()
    const showing = () => !!surface && surfaceShowsTranscript(surface, lineageAliases(storedId, $sessions.get()))

    if (!surface || (painted === surface && showing())) {
      return true
    }

    if (painting?.surface !== surface) {
      stopPainting()
      painting = {
        stop: afterTranscriptPaint(surface, showing, () => {
          painting = null
          painted = surface
          check()
        }),
        surface
      }
    }

    return false
  }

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
        if (windowViewed()) {
          if (firstPaintShown()) {
            cancel(true)
            then()
          } else {
            armed = true
          }
        } else {
          // Loaded in a minimised or background window: wait for the user, not the load timeout.
          stopPainting()
          clearTimeout(timer)
          armed = true
        }
      } else if (focused && aliases.includes(focused)) {
        stopPainting()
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
    $sessionTiles.listen(check),
    $chatViewCover.listen(check),
    listenWindowViewed(check)
  ]

  const timer = setTimeout(() => cancel(), DISPLAY_WAIT_MS)

  function cancel(fired = false) {
    done = true
    unsubscribers.forEach(unsubscribe => unsubscribe())
    clearTimeout(timer)
    stopPainting()

    if (displayWaiters.get(key) === cancel) {
      displayWaiters.delete(key)
    }

    if (release && fired) {
      const aliases = lineageAliases(storedId, $sessions.get())
      const reopen = () => onReopen?.()
      reopeners.set(storedId, reopen)

      const stop = $focusedStoredSessionId.listen(id => {
        if (!id || !aliases.includes(id)) {
          stop()
          release()

          if (reopeners.get(storedId) === reopen) {
            reopeners.delete(storedId)
          }
        }
      })
    } else if (release) {
      if (reopeners.get(storedId) === reopenWaiting) {
        reopeners.delete(storedId)
      }

      // A same-tick sidebar check still sees the hold.
      setTimeout(release, 0)
    }
  }

  displayWaiters.set(key, cancel)
  check()

  return cancel
}

/** Clear a selected session's persisted unread flag once it is on screen, as the connection and
 *  profile it was selected in: a switch meanwhile (whose list may hold a same-id row) drops it. A chat
 *  with a versioned receipt (an Inbox result, however it was opened: `registerVersionedReceiptSource`)
 *  is left to that receipt; once that receipt has fired,
 *  only a deliberate open (`onUserSessionOpen`) asks its owner for a fresh one. A selection a
 *  reconnect or recovery announces on its own is not an open: refreshing the receipt's revision then
 *  would clear another client's newer mark-unread the first receipt was refused for. Call once at boot. */
export function watchOpenedSessionReads(): () => void {
  // The sidebar's own clear, as the connection and profile the chat was selected in.
  const sidebarClear = (id: string) => {
    const profile = $activeGatewayProfile.get()
    const connectionId = $activeConnectionId.get() ?? null

    return () => {
      whenSessionDisplayed(
        id,
        () => {
          if (
            !hasVersionedReceipt(id) &&
            normalizeProfileKey($activeGatewayProfile.get()) === normalizeProfileKey(profile) &&
            connectionKey($activeConnectionId.get()) === connectionKey(connectionId)
          ) {
            void clearUnreadOnOpen(id)
          }
        },
        { owner: { connectionId, profile } }
      )
    }
  }

  const stopOpens = onUserSessionOpen(id => {
    if (hasVersionedReceipt(id)) {
      reopenVersionedReceipt(id)
    } else {
      takenByVersionedSource(id, true, sidebarClear(id))
    }
  })

  const stopSelections = onStoredSessionSelected(id => {
    const clear = sidebarClear(id)

    // A selection with no open behind it (a route, a reconnect) arms an owner's receipt only once.
    if (hasVersionedReceipt(id) || takenByVersionedSource(id, false, clear)) {
      return
    }

    clear()
  })

  return () => {
    stopOpens()
    stopSelections()
  }
}
