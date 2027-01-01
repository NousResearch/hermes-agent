import { LOCAL_CONNECTION_ID } from '@hermes/shared'

import type { SessionInfo } from '@/types/hermes'

import { normalizeProfileKey } from './profile'
import { ownerLookupSessionRows, sessionMatchesStoredId } from './session'
import { isSessionOwnerRoute, type SessionOwnerScope } from './session-request-router'

/** The route a chat's owner names: a Desktop profile alias is served as `targetProfile` on its
 *  backend (`work` → `ceo`), and that is the profile the backend's list rows carry. */
export interface SessionRowOwner {
  connectionId?: null | string
  profile?: null | string
  targetProfile?: null | string
}

/**
 * Whether `row` is the chat `owner` names. The loaded row carries the BACKEND profile, so an alias
 * route compares its `targetProfile` first: matching the alias (`work`) would reject the row its
 * own backend lists as `ceo`, and hide a loaded chat from its tab and its pin toggle.
 *
 * An owner that names nothing matches every row, which keeps an unconstrained lookup on whatever
 * the merged list holds first (a stale route, an unlisted stub).
 */
export function sessionRowMatchesOwner(row: SessionInfo, owner?: null | SessionRowOwner): boolean {
  const connectionId = owner?.connectionId?.trim()
  const profile = owner?.targetProfile?.trim() || owner?.profile?.trim()

  if (!connectionId && !profile) {
    return true
  }

  const rowConnection = row.connection_id?.trim() || 'local'
  const rowProfile = row.profile?.trim() || 'default'

  return (!connectionId || rowConnection === connectionId) && (!profile || rowProfile === profile)
}

/**
 * The loaded row a chat id belongs to, preferring the row its owner names.
 *
 * Session ids are only unique inside a profile, and a copied or imported install can list the same
 * id from two connections (#92454). An id-only lookup hands a write whichever copy the merged list
 * happens to hold first, so the clicked row's exact `(connection, profile)` decides; a row with no
 * tag is the primary pool, matching `sessionOwnerRouteFromRow`'s view of it. A named owner that no
 * loaded row carries resolves to nothing: falling back to another owner's same-id copy would send
 * the write — an unpin, say — to that other chat (#148392). Only an unconstrained lookup takes the
 * first match, for a stale route or an unlisted stub.
 */
export function sessionRowForOwner(sessionId: string, owner?: null | SessionRowOwner): SessionInfo | undefined {
  return ownerLookupSessionRows()
    .filter(row => sessionMatchesStoredId(row, sessionId))
    .find(row => sessionRowMatchesOwner(row, owner))
}

/** The agent and machine that something closed belonged to. No machine: not known. */
export interface ClosedOwner {
  machine?: string
  profile: string
  /** The agent's name on its own machine, when it has another one there. */
  targetProfile?: string
}

/** Whether `owner` (a route, or an agent's name alone) is the one it belonged to. A backend names an
 *  agent as it does itself, so a route without a target may hold either name. */
export function ownsClosed(owner: SessionOwnerScope, { machine, profile, targetProfile }: ClosedOwner): boolean {
  const route = isSessionOwnerRoute(owner)
    ? owner
    : { connectionId: undefined, profile: owner || profile, targetProfile: undefined }
  const name = normalizeProfileKey(route.targetProfile || route.profile)

  return (
    (!machine || route.connectionId === undefined || (route.connectionId.trim() || LOCAL_CONNECTION_ID) === machine) &&
    (name === normalizeProfileKey(targetProfile || profile) ||
      (!route.targetProfile && normalizeProfileKey(route.profile) === normalizeProfileKey(profile)))
  )
}
