/**
 * THE AGENT A PLUGIN IS USED FOR — the one derivation behind every host door that names "the current
 * agent" (`host.state.profile`, `focusedSessionOwner`, `focusedSessionProfile`) and the scope of a
 * plugin's own backend calls (`ctx.rest`, `ctx.socket`). ENGINEERING.md § Plugin scoping.
 *
 * `$activeGatewayProfile` is not it: that atom answers which backend the window's socket is homed on,
 * and one multiplexed backend serves every agent, so opening another agent's chat does not move it.
 * This follows the chat on screen instead — the focused stored session's owner hint or its
 * connection-qualified list row — and for a draft, the agent its Send goes to (the draft route, or the
 * profile `pinNewChatProfile` pinned while the window's socket is still on the previous agent). A row
 * with no connection belongs to the backend the window talks to. Only when no single owner is known
 * does it fall back to the window's own agent. The fallbacks live in `$pluginAgent` and nowhere else.
 */

import { computed } from 'nanostores'

import { $apiRequestScope } from '@/api/client'
import { setPluginRequestOwner } from '@/api/plugins'

import {
  $activeGatewayProfile,
  $newChatConnectionId,
  $newChatProfile,
  $newChatRoute,
  normalizeProfileKey,
  resolveNewChatOwnerRoute
} from './profile'
import {
  $connection,
  $cronSessions,
  $messagingSessions,
  $sessionOwnerHintsVersion,
  $sessions,
  $unlistedSessionOwnerRows,
  getSessionOwnerHints,
  knownSessionOwner,
  ownerLookupSessionRows,
  sessionMatchesStoredId
} from './session'
import { $focusedStoredSessionId } from './session-focus'

export interface FocusedAgentOwner {
  connectionId: string
  profile: string
}

/** The known rows of the focused chat, whichever list holds it (recents, routines, messaging, hidden). */
const $focusedRows = computed(
  [$focusedStoredSessionId, $sessions, $cronSessions, $messagingSessions, $unlistedSessionOwnerRows],
  focused => (focused ? ownerLookupSessionRows().filter(row => sessionMatchesStoredId(row, focused)) : [])
)

/**
 * Connection-qualified owner of the focused chat. Recomputes when an owner hint lands
 * (`$sessionOwnerHintsVersion`): a chat opened from another agent's card is focused before its
 * session's hint is written, and a value read before that must not stick. Ambiguous or unresolved
 * focused ids fail closed with null.
 */
export const $focusedAgentOwner = computed(
  [
    $focusedStoredSessionId,
    $focusedRows,
    $sessionOwnerHintsVersion,
    $newChatRoute,
    $newChatProfile,
    $newChatConnectionId,
    $activeGatewayProfile,
    $connection
  ],
  (
    focused,
    rows,
    _hintsVersion,
    _route,
    pinned,
    _pinnedConnection,
    activeProfile,
    connection
  ): FocusedAgentOwner | null => {
    if (!focused) {
      return draftOwner(pinned, activeProfile, connection)
    }

    const hints = getSessionOwnerHints(focused)

    if (hints.length === 1) {
      return { connectionId: hints[0].connectionId, profile: normalizeProfileKey(hints[0].profile) }
    }

    if (hints.length > 1) {
      return null
    }

    const owners = new Map<string, FocusedAgentOwner>()

    for (const row of rows) {
      const connectionId = String(row.connection_id || '').trim()
      const profile = normalizeProfileKey(row.profile)

      if (connectionId) {
        owners.set(`${connectionId}::${profile}`, { connectionId, profile })
      }
    }

    return owners.size === 1 ? [...owners.values()][0] : null
  }
)

/** The machine the window talks to; '' for a remote one without a name. */
export const windowConnectionId = (connection: ReturnType<typeof $connection.get>): string =>
  String(connection?.connectionId || (connection?.mode === 'local' ? 'local' : '')).trim()

/** The agent a draft's Send goes to: `resolveNewChatOwnerRoute`, which reads the draft route, the
 *  `pinNewChatProfile` pin and its source (the computed above subscribes to each of them). A pin that
 *  route cannot place on a connection (the legacy profile door) still names its agent. */
function draftOwner(
  pinned: null | string,
  activeProfile: string,
  connection: ReturnType<typeof $connection.get>
): FocusedAgentOwner {
  const activeConnectionId = windowConnectionId(connection)
  const route = resolveNewChatOwnerRoute()

  return route
    ? { connectionId: route.connectionId.trim() || activeConnectionId, profile: normalizeProfileKey(route.profile) }
    : { connectionId: activeConnectionId, profile: normalizeProfileKey(pinned || activeProfile) }
}

/**
 * The (connection, profile) a plugin is used for, never unresolved: what `host.state.profile` names and
 * where `ctx.rest` / `ctx.socket` go. Without a `$focusedAgentOwner` the machine is the one requests go
 * to now, and the agent is the chat's own when its rows name one. A chat several machines or agents
 * claim is never guessed: it reads as the window's agent, on both sides.
 */
export const $pluginAgent = computed(
  [$focusedAgentOwner, $focusedStoredSessionId, $focusedRows, $sessionOwnerHintsVersion, $apiRequestScope, $connection],
  (owner, focused, rows, _hintsVersion, ambient, connection): { connectionId: null | string; profile: string } => {
    if (owner) {
      return { connectionId: owner.connectionId || ambient.connectionId, profile: owner.profile }
    }

    // Requests move to the next machine before the window does; until then these rows are the last one's.
    const shown = windowConnectionId(connection)
    const switching = Boolean(ambient.connectionId && shown && ambient.connectionId !== shown)
    const claims = new Set(rows.map(row => knownSessionOwner([row], focused)))
    const [claim] = claims
    const known = !switching && claims.size === 1 && typeof claim === 'string' && !getSessionOwnerHints(focused ?? '').length

    return { connectionId: ambient.connectionId, profile: normalizeProfileKey(known ? claim : ambient.profile) }
  }
)

/** The focused agent's profile, as plugins and this window's appearance read it. */
export const $focusedAgentProfile = computed($pluginAgent, agent => agent.profile)

// A chat on another gateway must not select a namesake profile for this window's theme or pet.
export const $focusedWindowProfile = computed(
  [$focusedAgentOwner, $focusedAgentProfile, $activeGatewayProfile, $connection],
  (owner, focusedProfile, activeProfile, connection): string => {
    const windowConnection = windowConnectionId(connection)
    const ownerConnection = (owner?.connectionId ?? '').trim()
    const foreign = Boolean(ownerConnection && windowConnection && ownerConnection !== windowConnection)

    return normalizeProfileKey(foreign ? activeProfile : focusedProfile)
  }
)

// A plugin's `ctx.rest` / `ctx.socket` go to the same agent `host.state.profile` names.
setPluginRequestOwner($pluginAgent)
