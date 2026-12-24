import { atom } from 'nanostores'

import { $activeTreeGroup } from '@/components/pane-shell/tree/store'
import {
  captureFindScope,
  currentFindScope,
  type FindScopeHint,
  performScopedFind,
  releaseFindScope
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
 *  back (the preview pane / composer the user was in) instead of to <body>. */
let returnFocusTo: HTMLElement | null = null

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
export function openFindBar(): void {
  const prev = $findInPage.get()

  if (prev.active) {
    // Already visible: keep the typed query and the captured scope. A fresh
    // EMPTY write would clear the query, and captureFindScope() would tear
    // down the highlight observer.
    $findInPage.set({ ...prev, focusRequest: prev.focusRequest + 1 })

    return
  }

  const focused = document.activeElement
  $findInPage.set({ ...EMPTY, active: true })
  const scope = captureFindScope(scopeHint())

  // Nothing focused (the user clicked a preview's read view, which scoped the
  // search via the active zone): return to the preview's own focusable root.
  returnFocusTo =
    focused instanceof HTMLElement && focused !== document.body
      ? focused
      : scope?.matches('[data-find-scope="preview"]')
        ? scope
        : null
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
  releaseFindScope()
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

  if (!query) {
    $findInPage.set({ ...prev, query: '', matchOrdinal: 0, matchCount: 0 })
    const scope = currentFindScope()

    if (scope) {
      // Re-run the scoped walker with an empty query — same code path,
      // strips highlights + zeroes the counter without special-casing.
      performScopedFind(scope, '', { forward: true, findNext: false })
    }

    return
  }

  const scope = currentFindScope()

  if (!scope) {
    // Nothing to search: no chat surface (settings page, command center), or
    // the captured preview is mid-reload — its scope re-resolves to the same
    // zone's preview on the next query / step, never to the chat. The bar
    // still accepts a query, but matches are zero until then.
    $findInPage.set({ ...prev, query, matchOrdinal: 0, matchCount: 0 })

    return
  }

  const result = performScopedFind(scope, query, { forward: true, findNext: false })

  $findInPage.set({ ...prev, query, matchOrdinal: result.activeOrdinal, matchCount: result.count })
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

  const scope = currentFindScope()

  if (!scope) {
    return
  }

  const result = performScopedFind(scope, query, { forward, findNext: true })

  $findInPage.set({ ...$findInPage.get(), matchOrdinal: result.activeOrdinal, matchCount: result.count })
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
