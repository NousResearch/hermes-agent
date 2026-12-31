/**
 * Which session this window is presenting, and the live connection a submit for it would use.
 *
 * Read-only by construction: it never dials, resumes, creates or binds anything. It resolves the
 * same pair a submit does: `use-prompt-actions/submit.ts` checks the routed stored session against
 * the bound runtime before it sends, and `submission-destination.ts` captures the owner with
 * `knownOwnerForSession`. An exact route owner is sent on directly; any other owner is handed to
 * the window's session dispatcher, which decides the owner again (`sessionRpcOwner`, where the
 * runtime's own events can name another connection), so that decision is the one used here. It
 * answers "nothing in view" wherever the composer would first have to resume or create one.
 */

import { registryBackendScopeKey } from '@hermes/shared'

import { sessionRpcOwner } from '@/app/contrib/session-rpc-dispatcher'
import { routeSessionId } from '@/app/routes'
import { findGroupOfPane } from '@/components/pane-shell/tree/model'
import {
  $collapsedTreeSides,
  $dismissedPanes,
  $hiddenTreePanes,
  $layoutTree,
  $paneVisible,
  isPaneVisible
} from '@/components/pane-shell/tree/store'

import { $gateway, gatewayRouteState } from './gateway'
import { $primaryGatewayRoute } from './gateway-primary-route'
import { gatewayState } from './gateway-registry-state'
import { isPrimaryRider } from './gateway-shared-route'
import type { PresenceChannel, PresenceChannelSessions, PresenceView } from './presence'
import { $activeSessionId, $selectedStoredSessionId } from './session'
import { TILE_PANE_PREFIX } from './session-focus'
import { isSessionOwnerRoute, type SessionOwnerScope, sessionRpcNeedsProfileRoute } from './session-request-router'
import { $sessionStates, $sessionTiles, knownOwnerForSession } from './session-states'

/** Maximum number of sessions reported per connection (`gateway/session_presence.py::MAX_SESSIONS`). */
export const PRESENCE_MAX_SESSIONS = 16

/** The window's real primary gateway (not `$gateway.get()`, which can be a foregrounded secondary).
 *  Falls back to `$gateway.get()` only before a primary is registered and only when it is not a
 *  registered secondary socket (single-socket tests and pre-registration boot). */
export function primaryPresenceChannel(): PresenceChannel | null {
  const { primaryGateway, secondaries } = gatewayState()

  if (primaryGateway) {
    return primaryGateway
  }

  const active = $gateway.get()

  if (!active) {
    return null
  }

  for (const entry of secondaries.values()) {
    if (entry.gateway === active) {
      return null
    }
  }

  return active
}

interface BoundSession {
  runtimeId: string
  storedId: string
}

/** The runtime bound to the chat on this window's route, or null when a submit would have to resume
 *  or create one first (a draft, another page, a stale or cross-wired binding). */
function boundRuntimeInView(): BoundSession | null {
  // Desktop mounts HashRouter: the route on screen is `location.hash`.
  const storedId = routeSessionId(window.location.hash.replace(/^#/, ''))
  const runtimeId = $activeSessionId.get()

  if (!storedId || !runtimeId || $selectedStoredSessionId.get() !== storedId) {
    return null
  }

  // Ownership proof from the runtime's own state, as submit's cache check requires.
  return $sessionStates.get()[runtimeId]?.storedSessionId === storedId ? { runtimeId, storedId } : null
}

/** The open socket a request for this owner would ride, or `undefined` when the backend could not
 *  tell this session from another one: a profile riding the shared primary socket is told apart only
 *  by a `profile` param, which a report does not carry. */
function ownerChannel(owner: SessionOwnerScope): PresenceChannel | null | undefined {
  // An unknown owner is the composer's ambient dispatcher.
  if (!sessionRpcNeedsProfileRoute(owner)) {
    return $gateway.get()
  }

  const connectionId = isSessionOwnerRoute(owner) ? owner.connectionId : null
  const profile = isSessionOwnerRoute(owner) ? owner.profile : String(owner)
  const route = gatewayRouteState(connectionId, profile)
  const primary = { connectionId: $primaryGatewayRoute.get().connectionId, gateway: route.gateway }

  if (isPrimaryRider(registryBackendScopeKey(connectionId, profile), primary)) {
    return undefined
  }

  return route.gateway
}

function channelForBoundSession(storedId: string, runtimeId: string): PresenceChannel | null | undefined {
  // Captured with the stored id first, exactly as the composer captures its destination; only an
  // exact route skips the dispatcher's own decision.
  const captured = knownOwnerForSession(storedId)
  const owner = isSessionOwnerRoute(captured) ? captured : sessionRpcOwner(storedId, runtimeId)

  return ownerChannel(owner)
}

/** The pane that presents the chat on this window's route. */
const MAIN_CHAT_PANE = 'workspace'

/** Whether the chat on this window's route is the tab in front. Another tab of its zone (a second
 *  conversation, a preview, a tool) can cover it, and its zone can be minimized or collapsed, while
 *  the route and the main session stay the same. With no layout tree, or no zone holding the chat,
 *  nothing covers it, so it counts as in front. */
export function mainChatShowing(): boolean {
  const tree = $layoutTree.get()

  return !tree || !findGroupOfPane(tree, MAIN_CHAT_PANE) || isPaneVisible(MAIN_CHAT_PANE)
}

/** The stores `mainChatShowing` reads, for a listener. */
export const mainChatShowingStores = () => [$layoutTree, $paneVisible(MAIN_CHAT_PANE)] as const

/** Tree stores governing visibility of both `workspace` and `session-tile:*` panes. */
export const visibleChatStores = () => [$layoutTree, $dismissedPanes, $hiddenTreePanes, $collapsedTreeSides] as const

/** Cheap snapshot key of visible chat panes so drag-only layout updates do not trigger refreshes. */
export function visibleChatSignature(): string {
  const main = mainChatShowing() ? '1' : '0'
  const tiles = $sessionTiles.get()

  if (tiles.length === 0) {
    return main
  }

  const parts = tiles.map(
    tile => `${tile.storedSessionId}:${isPaneVisible(`${TILE_PANE_PREFIX}${tile.storedSessionId}`) ? '1' : '0'}`
  )

  return `${main}|${parts.join(',')}`
}

function visibleBoundSessions(bound: BoundSession | null): BoundSession[] {
  const visible: BoundSession[] = []

  if (bound && mainChatShowing()) {
    visible.push(bound)
  }

  const states = $sessionStates.get()

  for (const tile of $sessionTiles.get()) {
    const { runtimeId, storedSessionId } = tile

    if (
      runtimeId &&
      states[runtimeId]?.storedSessionId === storedSessionId &&
      isPaneVisible(`${TILE_PANE_PREFIX}${storedSessionId}`)
    ) {
      visible.push({ runtimeId, storedId: storedSessionId })
    }
  }

  return visible
}

function groupVisibleSessions(
  visible: readonly BoundSession[],
  primary: PresenceChannel | null,
  trackedSessionIds: string[]
): PresenceChannelSessions[] {
  const grouped = new Map<PresenceChannel, string[]>()
  const unroutableChannels = new Set<PresenceChannel>()

  for (const { runtimeId, storedId } of visible) {
    if (!trackedSessionIds.includes(runtimeId)) {
      trackedSessionIds.push(runtimeId)
    }

    const channel = channelForBoundSession(storedId, runtimeId)

    if (channel === undefined) {
      if (primary) {
        unroutableChannels.add(primary)
      }

      continue
    }

    if (!channel) {
      continue
    }

    let list = grouped.get(channel)

    if (!list) {
      list = []
      grouped.set(channel, list)
    }

    if (list.length < PRESENCE_MAX_SESSIONS && !list.includes(runtimeId)) {
      list.push(runtimeId)
    }
  }

  const entries: PresenceChannelSessions[] = []

  for (const [channel, sessions] of grouped) {
    entries.push({ channel, sessions })
  }

  for (const channel of unroutableChannels) {
    if (!grouped.has(channel)) {
      entries.push({ channel, sessions: [] })
    }
  }

  return entries
}

export function presenceView(
  focused = typeof document !== 'undefined' && document.visibilityState === 'visible' && document.hasFocus()
): PresenceView {
  const bound = boundRuntimeInView()
  const primary = primaryPresenceChannel()
  const visible = visibleBoundSessions(bound)

  if (visible.length === 0) {
    if (!bound) {
      return { channel: primary, kind: 'none' }
    }

    const boundChannel = channelForBoundSession(bound.storedId, bound.runtimeId)

    if (boundChannel === undefined) {
      return { channel: primary, kind: 'unroutable', sessionId: bound.runtimeId }
    }

    // Covered by a non-chat tab (Files/Preview/Terminal/Settings/Inbox) or an unbound tile while
    // focused in Desktop: on a connection-level backend report `sessions: [], can_alert: true`
    // instead of `sessions: [covered], can_alert: false`. On a session-only backend (or while
    // unfocused), preserve the existing covered-session behavior.
    if (focused && boundChannel?.clientActivityConnection === true) {
      return {
        channel: primary,
        entries: [{ channel: boundChannel, sessions: [] }],
        kind: 'sessions',
        trackedSessionIds: [bound.runtimeId]
      }
    }

    return { channel: boundChannel, covered: true, kind: 'session', sessionId: bound.runtimeId }
  }

  if (bound && visible.length === 1 && visible[0] === bound) {
    const channel = channelForBoundSession(bound.storedId, bound.runtimeId)

    return channel === undefined
      ? { channel: primary, kind: 'unroutable', sessionId: bound.runtimeId }
      : { channel, kind: 'session', sessionId: bound.runtimeId }
  }

  const trackedSessionIds = bound ? [bound.runtimeId] : []
  const entries = groupVisibleSessions(visible, primary, trackedSessionIds)

  return { channel: primary, entries, kind: 'sessions', trackedSessionIds }
}
