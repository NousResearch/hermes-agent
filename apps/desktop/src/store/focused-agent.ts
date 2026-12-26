/**
 * THE AGENT A PLUGIN IS USED FOR — the one derivation behind every host door that names "the current
 * agent" (`host.state.profile`, `focusedSessionOwner`, `focusedSessionProfile`) and the scope of a
 * plugin's own backend calls (`ctx.rest`, `ctx.socket`). ENGINEERING.md § Plugin scoping.
 *
 * `$activeGatewayProfile` is not it: that atom answers which backend the window's socket is homed on,
 * and one multiplexed backend serves every agent, so opening another agent's chat does not move it.
 * This follows the chat on screen instead — the focused stored session's owner hint or its
 * connection-qualified list row — and for a draft, the agent its Send goes to (the draft route, or the
 * profile `pinNewChatProfile` pinned while the window's socket is still on the previous agent). Only
 * with neither does it fall back to the window's own agent.
 */

import { computed } from 'nanostores'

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
  $sessionOwnerHintsVersion,
  $sessions,
  getSessionOwnerHints,
  rememberedSessionProfile,
  sessionMatchesStoredId
} from './session'
import { $focusedStoredSessionId } from './session-focus'

export interface FocusedAgentOwner {
  connectionId: string
  profile: string
}

/**
 * Connection-qualified owner of the focused chat. Recomputes when an owner hint lands
 * (`$sessionOwnerHintsVersion`): a chat opened from another agent's card is focused before its
 * session's hint is written, and a value read before that must not stick. Ambiguous or unresolved
 * focused ids fail closed with null.
 */
export const $focusedAgentOwner = computed(
  [
    $focusedStoredSessionId,
    $sessions,
    $sessionOwnerHintsVersion,
    $newChatRoute,
    $newChatProfile,
    $newChatConnectionId,
    $activeGatewayProfile,
    $connection
  ],
  (
    focused,
    sessions,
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

    for (const row of sessions.filter(session => sessionMatchesStoredId(session, focused))) {
      const connectionId = String(row.connection_id || '').trim()
      const profile = normalizeProfileKey(row.profile)

      if (connectionId) {
        owners.set(`${connectionId}::${profile}`, { connectionId, profile })
      }
    }

    return owners.size === 1 ? [...owners.values()][0] : null
  }
)

/** The agent a draft's Send goes to: `resolveNewChatOwnerRoute`, which reads the draft route, the
 *  `pinNewChatProfile` pin and its source (the computed above subscribes to each of them). A pin that
 *  route cannot place on a connection (the legacy profile door) still names its agent. */
function draftOwner(
  pinned: null | string,
  activeProfile: string,
  connection: ReturnType<typeof $connection.get>
): FocusedAgentOwner {
  const activeConnectionId = String(connection?.connectionId || (connection?.mode === 'local' ? 'local' : '')).trim()
  const route = resolveNewChatOwnerRoute()

  return route
    ? { connectionId: route.connectionId.trim() || activeConnectionId, profile: normalizeProfileKey(route.profile) }
    : { connectionId: activeConnectionId, profile: normalizeProfileKey(pinned || activeProfile) }
}

/** The agent an unsaved new chat (a draft) belongs to: its routed owner, else the
 *  `pinNewChatProfile` pin, else the window's agent. Same resolution as a focused draft. */
export const $draftAgentProfile = computed(
  [$newChatRoute, $newChatProfile, $newChatConnectionId, $activeGatewayProfile, $connection],
  (_route, pinned, _pinnedConnection, activeProfile, connection) =>
    draftOwner(pinned, activeProfile, connection).profile
)

/** The focused agent's profile: the owner's, else the focused row's stamp, else the window's agent. */
export const $focusedAgentProfile = computed(
  [$focusedAgentOwner, $focusedStoredSessionId, $sessions, $activeGatewayProfile],
  (owner, focused, sessions, activeProfile) =>
    owner?.profile || rememberedSessionProfile(sessions, focused, activeProfile)
)

// A chat on another gateway must not select a namesake profile for this window's theme or pet.
export const $focusedWindowProfile = computed(
  [$focusedAgentOwner, $focusedAgentProfile, $activeGatewayProfile, $connection],
  (owner, focusedProfile, activeProfile, connection): string => {
    const windowConnection = String(connection?.connectionId || (connection?.mode === 'local' ? 'local' : '')).trim()
    const ownerConnection = (owner?.connectionId ?? '').trim()
    const foreign = Boolean(ownerConnection && windowConnection && ownerConnection !== windowConnection)

    return normalizeProfileKey(foreign ? activeProfile : focusedProfile)
  }
)

// A plugin's `ctx.rest` / `ctx.socket` go to the same agent `host.state.profile` names.
setPluginRequestOwner($focusedAgentOwner)
