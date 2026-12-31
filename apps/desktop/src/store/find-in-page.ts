import { atom } from 'nanostores'

import { $activeTreeGroup } from '@/components/pane-shell/tree/store'
import { focusedFindGuest, type GuestFind, startGuestFind } from '@/lib/find-in-guest'
import {
  captureFindScope,
  findInCurrentScope,
  type FindScopeHint,
  type FindScopeListener,
  recaptureFindScope,
  releaseFindScope,
  resolveCurrentFindScope,
  type ScopedFindResult
} from '@/lib/find-in-page-scope'

export interface FindInPageState {
  active: boolean
  query: string
  matchOrdinal: number
  matchCount: number
  /** Bumped when openFindBar() is called while the bar is already visible, so
   *  FindBar can refocus without treating the chord as a fresh open. */
  focusRequest: number
}

const EMPTY: FindInPageState = { active: false, query: '', matchOrdinal: 0, matchCount: 0, focusRequest: 0 }

export const $findInPage = atom<FindInPageState>({ ...EMPTY })

/** Focus signal the scope resolver needs beyond DOM focus: the layout zone the
 *  user last clicked, so a click on a (non-focusable) preview read view still
 *  scopes ⌘F to that preview (#174650). */
const scopeHint = (): FindScopeHint => ({ activeGroupId: $activeTreeGroup.get() })

/** The element that owned focus when the bar opened, so closing it hands focus
 *  back (the preview pane / composer the user was in) instead of to <body>.
 *  Moves together with the search scope whenever that changes pane. */
let returnFocusTo: HTMLElement | null = null

const PREVIEW_SCOPE_SELECTOR = '[data-find-scope="preview"]'

/** Where Escape returns focus for a search scoped to `scope`: the element the
 *  user pressed ⌘F from, or — with nothing focused (they clicked a preview's
 *  read view, which scoped the search via the active zone) — the preview's
 *  own focusable root. */
function returnTargetFor(focused: Element | null, scope: HTMLElement | null): HTMLElement | null {
  if (focused instanceof HTMLElement && focused !== document.body) {
    return focused
  }

  return scope?.matches(PREVIEW_SCOPE_SELECTOR) ? scope : null
}

function publishResult(result: ScopedFindResult): void {
  const prev = $findInPage.get()

  if (!prev.active || (prev.matchCount === result.count && prev.matchOrdinal === result.activeOrdinal)) {
    return
  }

  $findInPage.set({ ...prev, matchCount: result.count, matchOrdinal: result.activeOrdinal })
}

/** Passive updates from the walker while the bar is open: a reload / view
 *  switch / re-render re-counted, or the scope moved to another root (a
 *  preview tab switch) — Escape must follow it, not return to the old tab. */
const scopeListener: FindScopeListener = {
  onResult: publishResult,
  onRetarget: root => {
    returnFocusTo = root.matches(PREVIEW_SCOPE_SELECTOR) ? root : null
  }
}

/** Set while the bar searches a Browser page instead of the app's own DOM. */
let guestFind: GuestFind | null = null

function searchGuest(guest: HTMLElement): void {
  guestFind = startGuestFind(guest, { onGone: closeFindBar, onResult: publishResult })
  returnFocusTo = guest
}

function releaseSearch(): void {
  guestFind?.release()
  guestFind = null
  releaseFindScope()
}

/** Repeat ⌘F with a Browser page involved: focus moved into one, or out of the
 *  one being searched. Returns false when neither did. */
function moveGuestSearch(focused: Element | null, query: string): boolean {
  const guest = focusedFindGuest()

  if (guest ? guest === guestFind?.element : !guestFind || focused?.closest('[data-slot="find-bar"]')) {
    return Boolean(guestFind)
  }

  releaseSearch()

  if (guest) {
    searchGuest(guest)
    guestFind?.find(query)
  } else {
    returnFocusTo = returnTargetFor(focused, captureFindScope(scopeHint(), scopeListener))
    publishResult(findInCurrentScope(query, { findNext: false, forward: true }))
  }

  return true
}

/**
 * Open the find bar and capture the CURRENT VIEW as the search scope.
 *
 * Capturing once at open time (rather than re-resolving on every keystroke)
 * means a mid-search route change can't silently re-home the highlights onto
 * a different session — the FindBar's `useLocation` cleanup closes the bar
 * before the route flips, so the scope the user actually sees in the input
 * is the only one ever searched. See apps/desktop/src/components/find-bar.tsx
 * for the route-change close logic; see lib/find-in-page-scope.ts for the
 * "current view" predicate (#81726).
 */
export function openFindBar(hint: FindScopeHint = scopeHint()): void {
  const prev = $findInPage.get()
  const focused = document.activeElement

  if (prev.active && moveGuestSearch(focused, prev.query)) {
    $findInPage.set({ ...$findInPage.get(), focusRequest: prev.focusRequest + 1 })

    return
  }

  if (prev.active) {
    // Already visible: keep the typed query (a fresh EMPTY write would clear
    // it). The user may have moved to another pane since, so re-resolve the
    // scope — unless focus is in the bar itself, where only a possibly stale
    // $activeTreeGroup would decide and could split the highlights from the
    // Escape target. An unchanged scope keeps its highlights and watchers.
    const moved = focused?.closest('[data-slot="find-bar"]') ? null : recaptureFindScope(scopeHint(), prev.query)
    const next = { ...$findInPage.get(), focusRequest: prev.focusRequest + 1 }

    if (moved) {
      // Scope and Escape target move together.
      returnFocusTo = returnTargetFor(focused, moved.root)
      next.matchCount = moved.result.count
      next.matchOrdinal = moved.result.activeOrdinal
    }

    $findInPage.set(next)

    return
  }

  $findInPage.set({ ...EMPTY, active: true })
  const guest = focusedFindGuest()

  if (guest) {
    searchGuest(guest)

    return
  }

  const scope = captureFindScope(hint, scopeListener)

  returnFocusTo = returnTargetFor(focused, scope)
}

/** Return focus to where it was before the bar opened — but only when focus is
 *  still in the bar (Escape / close button). A close driven by navigation or a
 *  click elsewhere already moved focus on purpose; don't yank it back. */
function restoreFocusAfterClose(): void {
  const target = returnFocusTo
  returnFocusTo = null

  const focused = document.activeElement
  const focusInBar = !focused || focused === document.body || Boolean(focused.closest('[data-slot="find-bar"]'))

  if (!target || !focusInBar || !target.isConnected || target.closest('[data-pane-hidden]')) {
    return
  }

  target.focus({ preventScroll: true })
}

export function closeFindBar(): void {
  // Already closed: don't re-issue clear. Escape is a shared gesture (the
  // switcher and dialogs claim it too), so a stray second close must not
  // re-strip highlights from a bar that has already been torn down.
  if (!$findInPage.get().active) {
    return
  }

  $findInPage.set({ ...EMPTY })
  // Strip highlights and the scope marker from the DOM we previously wrapped.
  releaseSearch()
  restoreFocusAfterClose()
}

export async function setFindQuery(query: string): Promise<void> {
  const prev = $findInPage.get()

  // Never search for a closed bar. The component clears its debounce on
  // close, but a timer that already fired (or any late caller) must not
  // re-wrap matches after the user pressed Escape.
  if (!prev.active) {
    return
  }

  if (guestFind) {
    $findInPage.set({ ...prev, query, ...(query ? {} : { matchCount: 0, matchOrdinal: 0 }) })
    guestFind.find(query)

    return
  }

  // An empty query runs the same path: it strips highlights and zeroes the
  // counter. With nothing to search — no chat surface (settings, command
  // center), or the captured preview mid-reload — the result is 0/0 and the
  // walker keeps the query, searching the zone's preview once it mounts
  // (never the chat) and publishing through the scope listener.
  const result = findInCurrentScope(query, { forward: true, findNext: false })

  $findInPage.set({ ...$findInPage.get(), query, matchOrdinal: result.activeOrdinal, matchCount: result.count })
}

export function findNext(): void {
  step(true)
}

export function findPrevious(): void {
  step(false)
}

function step(forward: boolean): void {
  const { query } = $findInPage.get()

  if (!query) {
    return
  }

  if (guestFind) {
    guestFind.step(forward)

    return
  }

  const result = findInCurrentScope(query, { forward, findNext: true })

  $findInPage.set({ ...$findInPage.get(), matchOrdinal: result.activeOrdinal, matchCount: result.count })
}

// ── Search-hit carry ────────────────────────────────────────────────────────
// A sidebar search hit opens its chat with the searched words highlighted: the
// row's click records the query here, FindBar reports each settled route, and
// once that chat's transcript shows the words the bar opens prefilled with
// them. Any other way of opening a chat never sets a carry, so it never opens
// the bar. Bounded so a hit whose words never render (a match outside the
// loaded history window) can't open the bar later by surprise.
const CARRY_TIMEOUT_MS = 10_000
const TRANSCRIPT_SELECTOR = '[data-slot="thread"]'

interface FindCarry {
  deadline: number
  query: string
  sessionId: string
}

let carry: FindCarry | null = null
let routedSessionId: null | string = null
let stopCarryWatch: (() => void) | null = null

/** Highlight `query` in chat `sessionId` once it is open; called right before a search hit navigates. */
export function carryFindQuery(query: string, sessionId: string): void {
  stopCarryWatch?.()
  const trimmed = query.trim()
  carry = trimmed ? { deadline: Date.now() + CARRY_TIMEOUT_MS, query: trimmed, sessionId } : null

  // Clicking the hit for the chat already on screen changes no route.
  if (carry && sessionId === routedSessionId) {
    watchCarry(carry)
  }
}

/**
 * FindBar calls this after each route change has closed the previous bar, with
 * the routed chat's stored id. Returns the leave-route cleanup: leaving the chat
 * before its carry landed drops the carry instead of applying it elsewhere.
 */
export function settleFindRoute(sessionId: null | string): () => void {
  routedSessionId = sessionId
  const pending = carry

  if (pending && pending.sessionId === sessionId && Date.now() < pending.deadline) {
    watchCarry(pending)
  }

  return () => {
    routedSessionId = null

    // Any carry still aimed at the chat being left dies with it (including one
    // a same-chat click made after this route settled); one aimed at the next
    // chat survives.
    if (carry && carry.sessionId === sessionId) {
      stopCarryWatch?.()
      carry = null
    }
  }
}

const FTS_OPERATORS = new Set(['AND', 'NOT', 'OR'])

/**
 * The strings a carried sidebar query can highlight, best first. The sidebar's
 * search matches a quoted phrase or any of its words (with prefix stars), while
 * the find bar highlights one literal string, so readiness and highlighting both
 * take the first of these the chat actually shows.
 */
export function findCarryTerms(query: string): string[] {
  const phrases = [...query.matchAll(/"([^"]+)"/g)].map(match => match[1])
  const words = query
    .replace(/"[^"]*"/g, ' ')
    .split(/\s+/)
    .filter(word => !FTS_OPERATORS.has(word))
  const terms = [query.replaceAll('"', ''), ...phrases, ...words].map(term => term.replaceAll('*', '').trim())

  return [...new Set(terms.filter(Boolean))]
}

/**
 * Search the open chat and start at a reply if one has the words: a match in the
 * title never scrolls, and the find bar covers the question pinned at the top.
 */
export async function findFromReply(query: string): Promise<void> {
  await setFindQuery(query)
  const marks = [...document.querySelectorAll(`[data-find-root] ${TRANSCRIPT_SELECTOR} mark.find-hit`)]
  const start = marks.find(mark => !mark.closest('[data-role="user"]')) ?? marks[0]

  for (let left = $findInPage.get().matchCount; start && left > 1; left--) {
    if (start.hasAttribute('data-find-active')) {
      break
    }

    findNext()
  }
}

function watchCarry(pending: FindCarry): void {
  stopCarryWatch?.()
  const terms = findCarryTerms(pending.query)
  let frame = 0
  const observer = new MutationObserver(schedule)

  const timer = window.setTimeout(expire, Math.max(0, pending.deadline - Date.now()))

  function expire() {
    stop()

    if (carry === pending) {
      carry = null
    }
  }

  function stop() {
    observer.disconnect()
    window.clearTimeout(timer)
    cancelAnimationFrame(frame)

    if (stopCarryWatch === stop) {
      stopCarryWatch = null
    }
  }

  function schedule() {
    frame ||= requestAnimationFrame(check)
  }

  // The transcript loads after the route settles, so wait for the words to render.
  function check() {
    frame = 0
    // The messages, not the chat's title: it renders first and often repeats the searched word.
    const messages = resolveCurrentFindScope()?.querySelector(TRANSCRIPT_SELECTOR)
    const text = messages?.textContent?.toLowerCase() ?? ''
    const term = terms.find(candidate => text.includes(candidate.toLowerCase()))

    if (!term || routedSessionId !== pending.sessionId) {
      return
    }

    if ($findInPage.get().active) {
      // Same-chat click with the bar already up: close it first so the next
      // open is a fresh one that takes the carried words into its input.
      closeFindBar()
      schedule()

      return
    }

    stop()
    carry = null
    // The opened chat, not a file preview the user clicked before the sidebar.
    openFindBar({})
    void findFromReply(term)
  }

  observer.observe(document.body, { characterData: true, childList: true, subtree: true })
  stopCarryWatch = stop
  schedule()
}

/** Called by the preload bridge when `found-in-page` fires on webContents.
 *  Retained for the multi-window case (a secondary session window still uses
 *  the Electron bridge — see electron/find-in-page.ts); the renderer-side
 *  walker for the primary window never fires this. */
export function updateFindResults(activeMatch: number, count: number): void {
  const prev = $findInPage.get()
  $findInPage.set({ ...prev, matchOrdinal: activeMatch, matchCount: count })
}

// The found-in-page subscription is process-wide, not per-mount: the FindBar
// lives in the global overlay set and the shell remounts it on a connection
// re-home (soft switch) while route changes keep it alive. Refcount the single
// bridge listener so a remount cannot stack duplicate subscriptions — every
// stacked listener would re-dispatch the same result and, worse, outlive its
// component.
let listenerRefs = 0
let detachListener: (() => void) | undefined

/**
 * Subscribe to `found-in-page` results. Returns a release fn; the underlying
 * bridge listener is installed on the first subscriber and removed when the
 * last one releases. Safe to call from an effect with a `[]` dep list.
 *
 * Kept for secondary-window renderers that still drive search via the
 * Electron bridge. The primary window's renderer-side walker calls
 * `updateFindResults` synchronously and never wires this listener.
 */
export function initFindInPageListener(): () => void {
  listenerRefs += 1

  if (listenerRefs === 1) {
    detachListener = window.hermesDesktop?.onFoundInPage?.(result => {
      updateFindResults(result.activeMatchOrdinal, result.count)
    })
  }

  let released = false

  return () => {
    // Guard double-release: React can invoke a cleanup once, but a caller
    // holding the fn shouldn't be able to drive the refcount negative.
    if (released) {
      return
    }

    released = true
    listenerRefs -= 1

    if (listenerRefs === 0) {
      detachListener?.()
      detachListener = undefined
    }
  }
}

/** Test seam: number of live bridge subscriptions (0 or 1 in practice). */
export function findInPageListenerCount(): number {
  return listenerRefs
}

/**
 * Test seam: force-detach the bridge listener and zero the refcount.
 * Production code never calls this — tests use it so one case's leaked
 * subscription can't bleed into the next.
 */
export function resetFindInPageListenerForTest(): void {
  detachListener?.()
  detachListener = undefined
  listenerRefs = 0
}
