import { LOCAL_CONNECTION_ID } from '@hermes/shared'

import type { SessionInfo } from '@/types/hermes'

import { $goneDraftKeys, clearSessionDraft, GONE_DRAFT_PREFIX, migrateSessionDraft } from './composer'
import { $connectionsRegistry } from './connection-registry-state'
import { agentBackendProfile } from './fleet-roster'
import { activeGatewayConnectionId } from './gateway'
import {
  $activeGatewayProfile,
  $newChatProfile,
  $profiles,
  normalizeProfileKey,
  resolveNewChatOwnerRoute
} from './profile'
import { type AgentRename, renameOwnerRoute } from './profile-owner-rename'
import { $connection, sessionOwnerRouteFromRow } from './session'
import type { SessionOwnerRoute } from './session-request-router'

// Unsent text of a chat that no longer exists (#111868, #179235) waits under its own agent, and only a
// new chat with that agent offers it. Nothing is put in a message box without a click, so no draft can
// travel to another agent on its own. An agent that cannot be named exactly is never guessed: its text
// stays under the dead chat's key, and nothing is offered.

/** The key keeps the owner as recorded; aliases are resolved when two agents are compared, because the
 *  roster that knows them can load after the text was put aside. */
const goneDraftKey = ({ connectionId, profile, targetProfile }: SessionOwnerRoute, deadKey: string): string =>
  GONE_DRAFT_PREFIX + JSON.stringify([connectionId, profile, targetProfile ?? null, deadKey])

function parseGoneDraftKey(key: string): { deadKey: string; owner: SessionOwnerRoute } | null {
  try {
    const [connectionId, profile, targetProfile, deadKey] = JSON.parse(key.slice(GONE_DRAFT_PREFIX.length))

    return { deadKey, owner: { connectionId, profile, ...(targetProfile ? { targetProfile } : {}) } }
  } catch {
    return null
  }
}

function sameAgent(a: SessionOwnerRoute, b: SessionOwnerRoute): boolean {
  const served = (owner: SessionOwnerRoute) => owner.targetProfile || agentBackendProfile(owner)
  const [left, right] = [served(a), served(b)]

  return (
    a.connectionId === b.connectionId &&
    Boolean(left && right) &&
    normalizeProfileKey(left) === normalizeProfileKey(right)
  )
}

/** `profile` on the machine this window is on; null for a remote one that has no id to tell it from this device. */
function agentHere(profile: string): null | SessionOwnerRoute {
  const connection = $connection.get()

  const connectionId =
    activeGatewayConnectionId() || (connection && connection.mode !== 'remote' ? LOCAL_CONNECTION_ID : null)

  return connectionId ? { connectionId, profile: normalizeProfileKey(profile) } : null
}

/** The agent the new chat's first message goes to; null while that is not settled. */
function newChatAgent(): null | SessionOwnerRoute {
  const route = resolveNewChatOwnerRoute()

  if (route) {
    return route
  }

  const active = $activeGatewayProfile.get()
  const profile = $newChatProfile.get() ?? active

  return normalizeProfileKey(profile) === normalizeProfileKey(active) ? agentHere(profile) : null
}

/** Whose the gone chat was: its recorded owner, its listed row, or the only agent there is. */
export function goneChatOwner(
  ownerRoute: SessionOwnerRoute | undefined,
  row: SessionInfo | undefined
): null | SessionOwnerRoute {
  if (ownerRoute) {
    return ownerRoute
  }

  if (row?.profile) {
    return sessionOwnerRouteFromRow(row) ?? agentHere(row.profile)
  }

  const onlyAgent = $profiles.get().length === 1 && ($connectionsRegistry.get()?.connections.length ?? 0) <= 1

  return onlyAgent ? agentHere($activeGatewayProfile.get()) : null
}

let announced: { deadKey: string; owner: SessionOwnerRoute } | null = null

/** The gone verdict: the next new chat's composer puts the text aside once the old one has saved its last keystrokes. */
export function announceGoneSessionDraft(deadKey: string, owner: null | SessionOwnerRoute): void {
  announced = owner && { deadKey, owner }
}

export function holdAnnouncedGoneDraft(): void {
  if (announced) {
    migrateSessionDraft(announced.deadKey, goneDraftKey(announced.owner, announced.deadKey))
    announced = null
  }
}

/** The waiting draft a new chat with the current agent may offer. */
export function offeredGoneDraft(): null | string {
  const agent = newChatAgent()

  return (
    $goneDraftKeys.get().find(key => {
      const held = agent && parseGoneDraftKey(key)

      return held && sameAgent(held.owner, agent)
    }) ?? null
  )
}

export function renameGoneDrafts(rename: AgentRename): void {
  for (const key of $goneDraftKeys.get()) {
    const held = parseGoneDraftKey(key)
    const owner = held && renameOwnerRoute(held.owner, rename)

    if (held && owner && owner !== held.owner) {
      migrateSessionDraft(key, goneDraftKey(owner, held.deadKey))
    }
  }
}

/** A deleted agent's waiting text goes with it: a later agent of the same name must not be offered it. */
export function dropGoneDrafts(agent: SessionOwnerRoute): void {
  for (const key of $goneDraftKeys.get()) {
    const held = parseGoneDraftKey(key)

    if (held && sameAgent(held.owner, agent)) {
      clearSessionDraft(key)
    }
  }
}
