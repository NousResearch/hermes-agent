import { useEffect, useRef } from 'react'
import { type NavigateFunction, useLocation, useNavigationType } from 'react-router'

import type { WorkspaceMode } from '@/contrib/types'
import { $sessions, sessionMatchesStoredId } from '@/store/session'
import type { SessionProfileRoute } from '@/store/session-request-router'
import { $sessionTiles, focusOpenSession, type SessionTileWorkspaceScope } from '@/store/session-states'

import { $workspaceIsPage, NEW_CHAT_ROUTE, sessionRoute } from '../routes'

/**
 * Session visits are history entries too.
 *
 * The window's router history records every page and every chat shown in MAIN. A chat opened or
 * focused in a session tab does not change the route — it must not, or it would replace what the
 * main pane is showing — so before this the mouse Back button walked straight past those visits and
 * landed on whatever chat the route still named (usually the one the window booted into). A visit
 * writes a STATE-ONLY history entry on the current route; Back/Forward replay it by fronting the
 * session's tab again, exactly the way the user opened it.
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

/**
 * Record a session focus/open that did not change the route. A route-changing open already leaves
 * its own entry (the URL names the chat), so callers invoke this only for the tab/main focus paths.
 *
 * `focus.focused` is where the click landed: only a tab/main focus needs an entry. `focus.before` is
 * the chat the window was working in before the click — re-selecting it is not a visit.
 */
export function noteSessionVisit(
  navigate: SessionHistoryNavigate,
  sessionId: string,
  scope: SessionTileWorkspaceScope,
  focus: { before: null | string; focused: 'main' | 'tile' | null }
): boolean {
  if (
    focus.focused !== 'tile' ||
    !sessionId ||
    sessionId === focus.before ||
    currentSessionVisit()?.sessionId === sessionId
  ) {
    return false
  }

  const current = typeof window === 'undefined' ? undefined : (window.history.state as { usr?: unknown } | null)?.usr
  const state = current && typeof current === 'object' ? (current as Record<string, unknown>) : {}

  navigate(liveRoute(), {
    state: { ...state, [SESSION_VISIT_STATE_KEY]: { sessionId, scope: visitScope(scope) } }
  })

  return true
}

/**
 * Show the chat a Back/Forward entry names, without adding another entry.
 *
 * A tab that is still open is fronted exactly like a sidebar click. One that was closed since is
 * reopened in main when the chat still exists; a chat that is gone (deleted, or an id this window
 * cannot see) leaves the view alone instead of opening a dead route.
 */
export function replaySessionVisit(navigate: SessionHistoryNavigate, visit: SessionHistoryVisit): boolean {
  if ($workspaceIsPage.get()) {
    // Pages cover the chat; the page this entry recorded is what the user should see.
    return false
  }

  const scope: SessionTileWorkspaceScope = {
    ...(visit.scope.ownerRoute ? { ownerRoute: visit.scope.ownerRoute } : {}),
    workspaceMode: visit.scope.workspaceMode,
    ...(visit.scope.workspaceOwnerKey ? { workspaceOwnerKey: visit.scope.workspaceOwnerKey } : {}),
    ...(visit.scope.workspaceTabTitle ? { workspaceTabTitle: visit.scope.workspaceTabTitle } : {})
  }

  if (focusOpenSession(visit.sessionId, scope)) {
    return true
  }

  const known =
    $sessionTiles.get().some(tile => tile.storedSessionId === visit.sessionId) ||
    $sessions.get().some(row => sessionMatchesStoredId(row, visit.sessionId))

  if (!known) {
    return false
  }

  navigate(sessionRoute(visit.sessionId, visit.scope.ownerRoute), { replace: true })

  return true
}

/** Replay a visit when the window POPS onto its entry. Mount once, inside the router. */
export function useSessionHistoryReplay(navigate: NavigateFunction): void {
  const location = useLocation()
  const action = useNavigationType()
  const replayedKey = useRef<null | string>(null)

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- one-shot per-entry replay latch, not an atom mirror
  useEffect(() => {
    if (action !== 'POP' || replayedKey.current === location.key) {
      return
    }

    const visit = sessionVisitFromState(location.state)

    if (!visit) {
      return
    }

    // One replay per entry: the same POP can re-render with no new entry.
    replayedKey.current = location.key
    replaySessionVisit(navigate, visit)
  }, [action, location.key, location.state, navigate])
}
