/**
 * One door for "open this session" — every surface (sidebar, ⌘K, notifications,
 * session switcher, refs, cron/artifacts) goes through here so a chat that's
 * already a tile (or the main tab) is JUMPED TO instead of yanked into main.
 *
 * With session tabs disabled, tab and stack reuse main when the current
 * workspace and router allow it. Explicit window opens stay available.
 *
 * Intents:
 *   - `in-place` — focus existing tile/main if on screen; else load into main.
 *   - `sidebar` — like `in-place`, but target the last focused Portal chat split.
 *   - `stack` (⌘K, notifications — anything that opens a chat from outside the
 *     workspace) — like `tab`, but may spend main or an open blank draft tab
 *     when either is empty.
 *   - `tab` (⌘/⌃-click / ⌘-Enter / session refs) — focus if already on screen,
 *     else open as a stacked session tab (never steals main from under you).
 *   - `window` (⇧⌘-click) — pop into its own window; falls back to `tab` when
 *     the bridge has no session-window support.
 */
import type { WorkspaceMode } from '@/contrib/types'
import { clearStaleBrowserProfileSearch, sessionRouteOwnerForWindow } from '@/lib/browser-session-url'
import { primaryConnectionForProfile } from '@/store/gateway-shared-route'
import type { ClosedPageChat } from '@/store/preview-closed-page'
import { normalizeProfileKey } from '@/store/profile'
import {
  $activeSessionId,
  $selectedStoredSessionId,
  markSessionRead,
  ownerLookupSessionRows,
  requestSessionResume,
  sessionMatchesStoredId,
  sessionOwnerRouteFromRow
} from '@/store/session'
import { $focusedStoredSessionId } from '@/store/session-focus'
import { noteUserSessionOpen } from '@/store/session-open-intent'
import { canOpenSessionOwner } from '@/store/session-owner-open'
import {
  isSessionOwnerRoute,
  type SessionOwnerScope,
  type SessionProfileRoute
} from '@/store/session-request-router'
import { ownsClosed, sessionRowForOwner } from '@/store/session-row-owner'
import {
  $botChatScopes,
  focusedSessionNeedsRoute,
  focusedSessionWorkspaceScope,
  focusOpenSession,
  frontMainIfSelected,
  knownOwnerForSession,
  openSessionTile,
  reuseBlankDraftTile,
  setSessionTileWorkspaceScope
} from '@/store/session-states'
import { focusSidebarSession } from '@/store/session-states/chat-splits'
import { $sessionTabsEnabled } from '@/store/session-tabs'
import { $sessionListSpansProfiles } from '@/store/shell-policy'
import { canOpenSessionWindow, openSessionInNewWindow } from '@/store/windows'
import type { SessionInfo } from '@/types/hermes'

import { $workspaceIsPage, sessionRoute } from './routes'
import { noteSessionVisit, sessionHistoryNavigator } from './shell/session-history'

export type OpenSessionIntent = 'in-place' | 'main' | 'stack' | 'tab' | 'window'

export type OpenSessionNavigate = (to: string, options?: { replace?: boolean; state?: unknown }) => void

export interface OpenSessionWorkspaceScope {
  ownerRoute?: SessionProfileRoute
  workspaceMode: WorkspaceMode
  workspaceOwnerKey?: string
  workspaceTabTitle?: string
}

/**
 * Is the main tab holding a conversation worth preserving?
 *
 * A loaded chat may still be mid-turn, so replacing it with something else
 * throws away work the user can see. A blank draft has nothing to lose, which
 * is what lets the sidebar "+" and a `stack` open take the cheaper main path
 * instead of stacking a tab nobody asked for.
 */
export function mainChatOccupied(activeSessionId: null | string, selectedStoredSessionId: null | string): boolean {
  return Boolean(activeSessionId || selectedStoredSessionId)
}

/** Read modifiers the way session rows do — meta OR ctrl for tab, +shift for
 *  window. `base` is what an unmodified select means for the caller: the
 *  sidebar spends main (`in-place`), a palette-style open doesn't (`stack`). */
export function openSessionIntentFromModifiers(
  event?: null | { ctrlKey?: boolean; metaKey?: boolean; shiftKey?: boolean },
  base: OpenSessionIntent = 'in-place'
): OpenSessionIntent {
  if (!event) {
    return base
  }

  const mod = Boolean(event.metaKey || event.ctrlKey)

  if (mod && event.shiftKey) {
    return 'window'
  }

  if (mod) {
    return 'tab'
  }

  return base
}

/** Positively another agent (or the same name on another machine) than `route`; an unknown owner is not. */
function ownedElsewhere(owner: SessionOwnerScope, route: SessionProfileRoute): boolean {
  if (!owner) {
    return false
  }

  const exact = isSessionOwnerRoute(owner)
  const profile = normalizeProfileKey(exact ? owner.profile : owner)
  const connectionId = exact ? owner.connectionId : primaryConnectionForProfile(profile)

  return (
    ![route.profile, route.targetProfile ?? route.profile].some(name => normalizeProfileKey(name) === profile) ||
    Boolean(connectionId && connectionId !== route.connectionId)
  )
}

/** Every door that opens a saved chat from a picker-like surface (the /resume
 * overlay, ⌘K session search, an artifact's "open chat") preserves the
 * workspace of the tab the user acted from. `intent` is the caller's unmodified
 * meaning (`in-place` for the overlay and artifacts, `stack` for ⌘K, or the
 * ⌘/⇧⌘ modifier result); a Bot-scoped `in-place` becomes `stack` so the chat
 * lands in the Bot tab instead of the Sessions main. A chat of ANOTHER agent
 * never takes the Bot tab's owner: it opens as its own agent's, like a sidebar
 * click. `session` is the picked row, for a list the stores do not hold. */
export function openSessionFromPicker(
  storedSessionId: string,
  navigate: OpenSessionNavigate,
  intent: OpenSessionIntent = 'in-place',
  session?: SessionInfo
): void {
  const workspaceScope = focusedSessionWorkspaceScope()

  if (workspaceScope.workspaceMode === 'bots' && workspaceScope.ownerRoute) {
    const row = session ?? ownerLookupSessionRows().find(entry => sessionMatchesStoredId(entry, storedSessionId))
    const ownerRoute = sessionOwnerRouteFromRow(row)
    const owner = ownerRoute ?? (row?.profile?.trim() || knownOwnerForSession(storedSessionId))

    if (ownedElsewhere(owner, workspaceScope.ownerRoute)) {
      const route = isSessionOwnerRoute(owner) ? owner : undefined

      requestSessionResume(storedSessionId, route)
      openSession(storedSessionId, navigate, intent, { ownerRoute: route, workspaceMode: 'sessions' })

      return
    }
  }

  // A picker click is an EXPLICIT reselect, even when the row is the chat this
  // window already shows (#62045): openSession's in-place path would see the
  // active session on screen, front it (a visual no-op), and never queue a
  // resume — so the transcript/composer never get the re-attach a sidebar click
  // on the same row issues via its own door (wiring.tsx openStoredSession →
  // requestSessionResume). Queue the explicit request here so every picker
  // surface (/resume overlay, ⌘K, artifacts) matches the sidebar, and
  // use-route-resume's `explicitlyRequested` branch bypasses its
  // already-active skip and re-runs resumeSession (which re-fronts the
  // surface and re-focuses the composer through its normal path).
  requestSessionResume(storedSessionId)

  const resolved = workspaceScope.workspaceMode === 'bots' && intent === 'in-place' ? 'stack' : intent

  openSession(storedSessionId, navigate, resolved, workspaceScope)
}

function navigateToMainSession(
  storedSessionId: string,
  navigate: OpenSessionNavigate | null,
  ownerRoute: SessionProfileRoute | undefined,
  needsRoute: boolean,
  syncUrl: boolean
): void {
  if (needsRoute && navigate) {
    navigate(sessionRoute(storedSessionId, sessionRouteOwnerForWindow(ownerRoute)))
  }

  if (syncUrl) {
    clearStaleBrowserProfileSearch(ownerRoute)
  }
}

/** Promote a closed tile into main while carrying its owning route into the URL
 *  and clearing any stale top-level `?profile=` query parameter. */
export function promoteSessionToMain(
  storedSessionId: string,
  navigate: OpenSessionNavigate,
  ownerRoute?: SessionProfileRoute
): void {
  navigateToMainSession(storedSessionId, navigate, ownerRoute, true, true)
}

/** ⌘⇧T on a page of a chat that is not in front: that chat comes first, as from the sidebar. Its
 *  agent's pages show only beside the main chat, so an agent out of view takes main. */
export function openChatOfClosedPage(page: ClosedPageChat, navigate: OpenSessionNavigate): boolean {
  const { chat, inView, machine: connectionId, profile, targetProfile = profile } = page
  const known = knownOwnerForSession(chat)

  // Another agent or machine may have a chat with the same id.
  const ownerRoute =
    isSessionOwnerRoute(known) && ownsClosed(known, page)
      ? known
      : connectionId
        ? { connectionId, profile, targetProfile }
        : sessionOwnerRouteFromRow(sessionRowForOwner(chat, { profile, targetProfile }))

  if (!canOpenSessionOwner(chat, ownerRoute)) {
    return false
  }

  const botScope = $botChatScopes.get()[chat]
  const isOwnScope = botScope && (!botScope.ownerRoute || ownsClosed(botScope.ownerRoute, page))

  requestSessionResume(chat, ownerRoute)
  openSession(
    chat,
    navigate,
    inView ? 'in-place' : 'main',
    isOwnScope ? { ...botScope, ownerRoute: botScope.ownerRoute ?? ownerRoute } : { ownerRoute, workspaceMode: 'sessions' }
  )

  return true
}

function resolveLocalIntent(
  intent: OpenSessionIntent | 'sidebar',
  navigate: OpenSessionNavigate | null,
  botWorkspaceScope: OpenSessionWorkspaceScope | undefined
) {
  // A Bot chat belongs to its own workspace, even when Sessions reuses main.
  // An unsupported window follows the same policy as a tab.
  let resolved = intent === 'window' ? 'tab' : intent

  if (!navigate) {
    resolved = 'tab'
  } else if (!botWorkspaceScope && !$sessionTabsEnabled.get() && (resolved === 'tab' || resolved === 'stack')) {
    resolved = 'in-place'
  }

  return resolved
}

/** Pass null outside the router. If no live navigator is mounted, a session
 *  reference can still open a tile instead of trying to navigate nowhere. */
export function openSession(
  storedSessionId: string,
  callerNavigate: OpenSessionNavigate | null,
  intent: OpenSessionIntent | 'sidebar' = 'in-place',
  workspaceScope: OpenSessionWorkspaceScope = { workspaceMode: 'sessions' }
): void {
  if (!storedSessionId) {
    return
  }

  const popOut = intent === 'window' && canOpenSessionWindow()

  // A separate window has its own caches, so an open same-ID twin here is no
  // conflict. The redesign's cross-profile list must not touch that twin's row
  // or tile either. Classic marks the row read here first, as main does.
  if (popOut) {
    if (!$sessionListSpansProfiles.get()) {
      markSessionRead(storedSessionId)
      setSessionTileWorkspaceScope(storedSessionId, workspaceScope)
    }

    void openSessionInNewWindow(storedSessionId, { ownerRoute: workspaceScope.ownerRoute })

    return
  }

  if (!canOpenSessionOwner(storedSessionId, workspaceScope.ownerRoute)) {
    return
  }

  // Any explicit open/focus means the user has seen the finished-turn marker.
  // Must run BEFORE the focus short-circuits below: clicking a session that is
  // already on screen (open tile, or the main session) would otherwise return
  // at focusOpenSession and never clear its unread dot.
  markSessionRead(storedSessionId)
  setSessionTileWorkspaceScope(storedSessionId, workspaceScope)

  const botWorkspaceScope = workspaceScope.workspaceMode === 'bots' ? workspaceScope : undefined

  const navigate = callerNavigate ?? sessionHistoryNavigator()

  let resolved = resolveLocalIntent(intent, navigate, botWorkspaceScope)

  // A chat opened in this window: the launch restore must not close it.
  noteUserSessionOpen()

  // A tab focus does not change the route, so it leaves no entry of its own.
  // Capture the chat the window was working in: only an open that moves that
  // focus is a visit worth recording (`noteSessionVisit` skips a re-select).
  const focusBefore = $focusedStoredSessionId.get()

  if (resolved === 'main') {
    // Canonical relationship chats explicitly own the main workspace. Route
    // even when the session is already open as a tile; resumeSession removes
    // that redundant tile when the main surface binds.
    navigateToMainSession(storedSessionId, navigate, workspaceScope.ownerRoute, true, true)

    return
  }

  // A `stack` open arrives from outside the workspace, so unlike a sidebar
  // click it can't assume main is spendable: it behaves like `tab`, except main
  // IS fair game while it's only a blank draft, and an already-open blank draft
  // tab is spent before a new one is stacked.
  let spendBlankDraft = false

  if (resolved === 'stack') {
    // A Bot-scoped picker is already inside a session tab, so its blank draft
    // is the surface the user expects `/resume` to replace. Main may be empty
    // or hidden behind the Bots workspace; treating that as an in-place open
    // routes the saved chat elsewhere while leaving the visible blank tab
    // active. Force the tab path so it first focuses an existing target, then
    // spends the scoped blank draft before stacking a new tab.
    spendBlankDraft =
      Boolean(botWorkspaceScope) || mainChatOccupied($activeSessionId.get(), $selectedStoredSessionId.get())
    resolved = spendBlankDraft ? 'tab' : 'in-place'
  }

  if (resolved === 'tab') {
    // Already on screen? Front it. openSessionTile would no-op on main without
    // focusing, or try to relocate an existing tile — neither is right for a
    // soft "open beside" link.
    const focused = focusOpenSession(storedSessionId, workspaceScope)

    if (focused) {
      noteSessionVisit(navigate, storedSessionId, workspaceScope, { before: focusBefore, focused })

      navigateToMainSession(
        storedSessionId,
        navigate,
        workspaceScope.ownerRoute,
        focusedSessionNeedsRoute(focused, $workspaceIsPage.get()),
        focused === 'main'
      )

      return
    }

    // Nothing to jump to, but an open tab may still be an empty "New session" —
    // that's the tab the user would have typed into, so spend it rather than
    // stacking a second blank one beside it.
    if (
      spendBlankDraft &&
      reuseBlankDraftTile(storedSessionId, workspaceScope)
    ) {
      noteSessionVisit(navigate, storedSessionId, workspaceScope, { before: focusBefore, focused: 'tile' })

      return
    }

    openSessionTile(storedSessionId, 'center', undefined, undefined, workspaceScope)

    focusOpenSession(storedSessionId, workspaceScope)
    noteSessionVisit(navigate, storedSessionId, workspaceScope, { before: focusBefore, focused: 'tile' })

    return
  }

  // Jump to an existing chat before spending a split. A main hit still has to
  // route back from a full page: fronting the workspace alone leaves the page showing.
  const focus = intent === 'sidebar' ? focusSidebarSession : focusOpenSession
  const focused = focus(storedSessionId, workspaceScope)

  noteSessionVisit(navigate, storedSessionId, workspaceScope, { before: focusBefore, focused })

  navigateToMainSession(
    storedSessionId,
    navigate,
    workspaceScope.ownerRoute,
    focusedSessionNeedsRoute(focused, $workspaceIsPage.get()),
    !focused || focused === 'main'
  )

  // The target may also be the chat MAIN already holds — a Bot Mode roster
  // click whose owner lost its tile (closing main promoted a neighbour tile
  // into the workspace pane). focusOpenSession declined the 'main' hit for the
  // Bot scope because a Bot tab for the same stored id must stay mintable, and
  // the navigate above changed nothing (the route already points there), so
  // front the pane here — or a zone parked on another bot's tile leaves the
  // click looking dead (#125899).
  if (!focused) {
    frontMainIfSelected(storedSessionId)
  }
}
