import { getSessionOwnerHint, knownSessionOwner, ownerLookupSessionRows, sessionMatchesStoredId } from '@/store/session'
import { sessionOwnerRouteFromRow } from '@/store/session-request-router'
import { sessionTileOwnerRoute } from '@/store/session-states'

import type { OpenSessionWorkspaceScope } from './open-session'

/**
 * Where to open an `@session:` link whose target no list names. The link carries
 * no gateway, and the agent that wrote it lives on the backend of the chat it
 * is written in, so that chat's exact owner is the answer. Undefined keeps the
 * normal resolution: the target's owner is already known, or the source's isn't.
 */
export function sessionRefScope(
  sessionId: string,
  sourceStoredId: null | string | undefined,
  profile?: string
): OpenSessionWorkspaceScope | undefined {
  // Recents alone misses cron, messaging and unlisted-draft rows.
  const rows = ownerLookupSessionRows()

  if (!sourceStoredId || sessionTileOwnerRoute(sessionId) || knownSessionOwner(rows, sessionId)) {
    return undefined
  }

  const source =
    sessionTileOwnerRoute(sourceStoredId) ??
    sessionOwnerRouteFromRow(rows.find(row => sessionMatchesStoredId(row, sourceStoredId))) ??
    getSessionOwnerHint(sourceStoredId)

  if (!source) {
    return undefined
  }

  // The link names the backend's own profile, which a per-profile remote
  // override keeps in `targetProfile`: either name is the source's own.
  const sameProfile = !profile || profile === source.profile || profile === source.targetProfile

  return {
    ownerRoute: sameProfile ? source : { connectionId: source.connectionId, profile },
    workspaceMode: 'sessions'
  }
}
