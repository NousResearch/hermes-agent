import { getApiRequestConnection } from '@/api/client'
import { activeArtifactSource, artifactSourceKey } from '@/store/artifacts'
import { isSessionOwnerRoute } from '@/store/session-request-router'
import { knownOwnerForSession } from '@/store/session-states'

/**
 * The artifact source (gateway + profile, {@link artifactSourceKey}) of the chat a surface paints.
 *
 * A split tile can show another agent's chat while the window's active route stays put, so
 * the ambient {@link activeArtifactSource} describes only the focused agent, not the tile. The
 * chat's verified owner wins: tile route, then persisted owner hint, then tagged session row,
 * then the runtime event's owner (`knownOwnerForSession`), stored id first. A bare-profile
 * owner names no connection, so it keeps the ambient connection. With no owner known (a draft,
 * a single-backend install) this is the ambient source, so the local default keeps its bare ids.
 */
export function artifactSourceForChat(
  runtimeId: string | null | undefined,
  storedId: string | null | undefined
): string {
  for (const id of [storedId, runtimeId]) {
    const owner = knownOwnerForSession(id?.trim() || null)

    if (isSessionOwnerRoute(owner) && owner.connectionId.trim()) {
      return artifactSourceKey(owner.connectionId, owner.profile)
    }

    if (typeof owner === 'string' && owner.trim()) {
      return artifactSourceKey(getApiRequestConnection(), owner)
    }
  }

  return activeArtifactSource()
}
