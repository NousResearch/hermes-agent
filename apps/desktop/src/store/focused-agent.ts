/**
 * THE AGENT A PLUGIN IS USED FOR — the one derivation behind every host door that names "the current
 * agent" (`host.state.profile`, `focusedSessionOwner`, `focusedSessionProfile`) and the scope of a
 * plugin's own backend calls (`ctx.rest`, `ctx.socket`). ENGINEERING.md § Plugin scoping.
 *
 * `$activeGatewayProfile` is not it: that atom answers which backend the window's socket is homed on,
 * and one multiplexed backend serves every agent, so opening another agent's chat does not move it.
 * This follows the chat on screen instead — the focused stored session's owner hint or its
 * connection-qualified list row — and for a draft, the agent the draft was started for. Only with
 * neither does it fall back to the window's own agent.
 */

import { computed } from 'nanostores'

import { setPluginRequestOwner } from '@/api/plugins'

import { $activeGatewayProfile, $newChatRoute, normalizeProfileKey } from './profile'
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
  [$focusedStoredSessionId, $sessions, $sessionOwnerHintsVersion, $newChatRoute, $activeGatewayProfile, $connection],
  (focused, sessions, _hintsVersion, draft, activeProfile, connection): FocusedAgentOwner | null => {
    const activeConnectionId = String(connection?.connectionId || (connection?.mode === 'local' ? 'local' : '')).trim()

    if (!focused) {
      return draft
        ? { connectionId: draft.connectionId.trim() || activeConnectionId, profile: normalizeProfileKey(draft.profile) }
        : { connectionId: activeConnectionId, profile: normalizeProfileKey(activeProfile) }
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

/** The focused agent's profile: the owner's, else the focused row's stamp, else the window's agent. */
export const $focusedAgentProfile = computed(
  [$focusedAgentOwner, $focusedStoredSessionId, $sessions, $activeGatewayProfile],
  (owner, focused, sessions, activeProfile) =>
    owner?.profile || rememberedSessionProfile(sessions, focused, activeProfile)
)

// A plugin's `ctx.rest` / `ctx.socket` go to the same agent `host.state.profile` names.
setPluginRequestOwner($focusedAgentOwner)
