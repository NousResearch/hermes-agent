import { useEffect, useRef } from 'react'
import { type NavigateFunction, useLocation, useNavigationType } from 'react-router'

import type { WorkspaceMode } from '@/contrib/types'
import { clearStaleBrowserProfileSearch, sessionRouteOwnerForWindow } from '@/lib/browser-session-url'
import { frontPane } from '@/store/fronted-chat'
import {
  $selectedStoredSessionId,
  $sessions,
  lineageAliases,
  ownerLookupSessionRows,
  sessionMatchesStoredId
} from '@/store/session'
import { $focusedSessionIsTile } from '@/store/session-focus'
import type { SessionProfileRoute } from '@/store/session-request-router'
import {
  $sessionTiles,
  focusOpenSession,
  markSelectionRestore,
  sessionOwnerOpenable,
  type SessionTile,
  type SessionTileWorkspaceScope
} from '@/store/session-states'
import { tileWorkspaceMode } from '@/store/session-tile-identity'

import { isWorkspacePageRoute, NEW_CHAT_ROUTE, routeSessionId, sessionRoute } from '../routes'

/**
 * Session visits are history entries too.
 *
 * The window's router history records every page and every chat shown in MAIN. A chat opened or
 * focused in a session tab does not change the route — it must not, or it would replace what the
 * main pane is showing — so before this the mouse Back button walked straight past those visits and
 * landed on whatever chat the route still named (usually the one the window booted into). A visit
 * writes a STATE-ONLY history entry on the current route; Back/Forward replay it by fronting the
 * session's tab again, exactly the way the user opened it.
 *
 * An entry can also name the MAIN chat (no visit): replay fronts the workspace pane over a tab that
 * still holds focus, so Back visibly returns to the chat the entry shows.
 */

export const SESSION_VISIT_STATE_KEY = 'hermesSessionVisit'

export interface SessionHistoryVisit {
  /** The stored id of the chat the user was working in when this entry was current. */
  sessionId: string
  scope: {
    ownerRoute?: SessionProfileRoute
    workspaceMode: WorkspaceMode
    workspaceOwnerKey?: string
    workspaceTabTitle?: string
  }
}

export type SessionHistoryNavigate = (to: string, options?: { replace?: boolean; state?: unknown }) => void

/**
 * The window's live router navigator, registered by `useSessionHistoryReplay`.
 *
 * A visit is a state-only entry on the CURRENT route, so recording one never needs the caller's
 * router handle. Sidebar gestures, row actions and session references can all
 * open chats outside the router. Without this fallback, Back skipped those visits.
 */
let liveNavigate: SessionHistoryNavigate | null = null

/** Session links also need this router to replace main when tab stacking is disabled. */
export function sessionHistoryNavigator(): SessionHistoryNavigate | null {
  return liveNavigate
}

function registerSessionHistoryNavigate(navigate: SessionHistoryNavigate): () => void {
  liveNavigate = navigate

  return () => {
    if (liveNavigate === navigate) {
      liveNavigate = null
    }
  }
}

function isSessionHistoryVisit(value: unknown): value is SessionHistoryVisit {
  if (!value || typeof value !== 'object') {
    return false
  }

  const visit = value as Partial<SessionHistoryVisit>

  return (
    typeof visit.sessionId === 'string' &&
    visit.sessionId.length > 0 &&
    Boolean(visit.scope) &&
    (visit.scope?.workspaceMode === 'sessions' || visit.scope?.workspaceMode === 'bots')
  )
}

/** The visit an entry's router state carries. React Router keeps user state under `usr`. */
export function sessionVisitFromState(state: unknown): SessionHistoryVisit | null {
  if (!state || typeof state !== 'object') {
    return null
  }

  const visit = (state as Record<string, unknown>)[SESSION_VISIT_STATE_KEY]

  return isSessionHistoryVisit(visit) ? visit : null
}

/** The visit this window's CURRENT history entry carries. */
export function currentSessionVisit(): SessionHistoryVisit | null {
  if (typeof window === 'undefined') {
    return null
  }

  return sessionVisitFromState((window.history.state as { usr?: unknown } | null)?.usr)
}

/** The router route on screen (HashRouter keeps it in `location.hash`). */
function liveRoute(): string {
  if (typeof window === 'undefined') {
    return NEW_CHAT_ROUTE
  }

  return window.location.hash.replace(/^#/, '') || NEW_CHAT_ROUTE
}

function visitScope(scope: SessionTileWorkspaceScope): SessionHistoryVisit['scope'] {
  return {
    ...(scope.ownerRoute ? { ownerRoute: scope.ownerRoute } : {}),
    workspaceMode: scope.workspaceMode,
    ...(scope.workspaceOwnerKey ? { workspaceOwnerKey: scope.workspaceOwnerKey } : {}),
    ...(scope.workspaceTabTitle ? { workspaceTabTitle: scope.workspaceTabTitle } : {})
  }
}

/** The visit a session TAB records: its stored id and presentation scope. */
function tileSessionVisit(tile: SessionTile): SessionHistoryVisit {
  return {
    sessionId: tile.storedSessionId,
    // The legacy missing mode reads as Sessions, exactly as the tile itself does.
    scope: visitScope({ ...tile, workspaceMode: tileWorkspaceMode(tile) })
  }
}

function historyState(): Record<string, unknown> {
  const current = typeof window === 'undefined' ? undefined : (window.history.state as { usr?: unknown } | null)?.usr

  return current && typeof current === 'object' ? (current as Record<string, unknown>) : {}
}

/**
 * Record a session focus/open that did not change the route. A route-changing open already leaves
 * its own entry (the URL names the chat), so callers invoke this only for the tab/main focus paths.
 *
 * `focus.focused` is where the click landed: a tab focus records the visit itself, a main focus
 * records a plain entry (no visit key) so Back can return to a tab the click just left. `focus.before`
 * is the chat the window was working in before the click — re-selecting it is not a visit.
 */
export function noteSessionVisit(
  navigate: SessionHistoryNavigate | null,
  sessionId: string,
  scope: SessionTileWorkspaceScope,
  focus: { before: null | string; focused: 'main' | 'tile' | null }
): boolean {
  const target = liveNavigate ?? navigate

  if (!target || !sessionId || sessionId === focus.before) {
    return false
  }

  if (focus.focused === 'tile') {
    if (currentSessionVisit()?.sessionId === sessionId) {
      return false
    }
  } else if (focus.focused !== 'main' || isWorkspacePageRoute(liveRoute())) {
    return false
  }

  const state = historyState()

  if (focus.focused === 'main') {
    // A page hides the route's chat, so the page entry itself is what Back must return to.
    const next = { ...state }

    delete next[SESSION_VISIT_STATE_KEY]
    target(liveRoute(), { state: next })
  } else {
    target(liveRoute(), {
      state: { ...state, [SESSION_VISIT_STATE_KEY]: { sessionId, scope: visitScope(scope) } }
    })
  }

  return true
}

/** Navigate to the tab a Chats return landed on, carrying its visit on the SAME entry: one entry, so
 *  Back and Forward replay the tab instead of falling back to the workspace. A page entry can carry
 *  a visit of its own, which names the page — the return replaces it. */
export function navigateToSessionVisit(
  navigate: SessionHistoryNavigate,
  route: string,
  tile: SessionTile
): void {
  const state = { ...historyState() }

  state[SESSION_VISIT_STATE_KEY] = tileSessionVisit(tile)

  navigate(route, { state })
}

/**
 * Show the chat a Back/Forward entry names, without adding another entry.
 *
 * A tab that is still open is fronted exactly like a sidebar click. One that was closed since is
 * reopened in main when the chat still exists and the current profile may open it; a chat that is
 * gone (deleted, or an id this window cannot see) leaves the view alone instead of opening a dead
 * route.
 *
 * A tile can sit in front of a workspace page: replay runs after `syncWorkspaceRoute` fronts the
 * page, re-fronting a still-open tile without arming a main-chat selection restore on a route that
 * resumes no chat (a closed tile leaves the page alone).
 */
export function replaySessionVisit(
  navigate: SessionHistoryNavigate,
  visit: SessionHistoryVisit,
  route: string = liveRoute()
): boolean {
  const scope: SessionTileWorkspaceScope = {
    ...(visit.scope.ownerRoute ? { ownerRoute: visit.scope.ownerRoute } : {}),
    workspaceMode: visit.scope.workspaceMode,
    ...(visit.scope.workspaceOwnerKey ? { workspaceOwnerKey: visit.scope.workspaceOwnerKey } : {}),
    ...(visit.scope.workspaceTabTitle ? { workspaceTabTitle: visit.scope.workspaceTabTitle } : {})
  }

  if (isWorkspacePageRoute(route)) {
    const aliases = lineageAliases(visit.sessionId, $sessions.get())

    return (
      $sessionTiles.get().some(tile => aliases.includes(tile.storedSessionId)) &&
      focusOpenSession(visit.sessionId, scope) === 'tile'
    )
  }

  const focused = focusOpenSession(visit.sessionId, scope)

  if (focused) {
    if (focused === 'tile') {
      // Re-attaching a DIFFERENT underlying main route must not home focus back to the workspace:
      // tie the one-shot skip to that routed session so a same-route tab switch (or an aborted
      // resume) never leaves a stale flag that hides the next main chat the user opens.
      const routedId = routeSessionId(route)

      if (routedId && routedId !== $selectedStoredSessionId.get()) {
        markSelectionRestore(routedId)
      }
    }

    return true
  }

  const rows = ownerLookupSessionRows()
  const known =
    $sessionTiles.get().some(tile => tile.storedSessionId === visit.sessionId) ||
    rows.some(row => sessionMatchesStoredId(row, visit.sessionId))

  if (!known || !sessionOwnerOpenable(visit.sessionId, visit.scope.ownerRoute)) {
    return false
  }

  navigate(sessionRoute(visit.sessionId, sessionRouteOwnerForWindow(visit.scope.ownerRoute)), { replace: true })
  clearStaleBrowserProfileSearch(visit.scope.ownerRoute)

  return true
}

/** Replay a visit when the window POPS onto its entry. Mount once, inside the router. */
export function useSessionHistoryReplay(navigate: NavigateFunction): void {
  const location = useLocation()
  const action = useNavigationType()
  // The entry the window STARTED on was never replayed. A fresh mount (`⌘R`) can carry a visit in
  // `location.state`, and treating that as a POP replaced the route the user had reloaded on.
  const replayedKey = useRef<null | string>(location.key)

  useEffect(() => registerSessionHistoryNavigate(navigate), [navigate])

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- one-shot per-entry replay latch, not an atom mirror
  useEffect(() => {
    if (replayedKey.current === location.key) {
      return
    }

    // Every entry change updates the latch, not just a replayed POP: otherwise PUSH/REPLACE onto
    // another entry left the old key latched and the next Back to that visit was skipped.
    replayedKey.current = location.key

    if (action !== 'POP') {
      return
    }

    const visit = sessionVisitFromState(location.state)

    if (visit) {
      replaySessionVisit(navigate, visit, location.pathname)

      return
    }

    // A plain entry names the workspace itself — either main's chat or a page behind a tile.
    if ($focusedSessionIsTile.get()) {
      // Same front a primary navigation does: show the chat tab and drop the tracker to the primary.
      frontPane('workspace')
    }
  }, [action, location.key, location.pathname, location.state, navigate])
}
