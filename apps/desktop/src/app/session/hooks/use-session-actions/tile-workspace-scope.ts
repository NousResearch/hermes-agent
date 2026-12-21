import type { SessionOwnerRoute } from '@/store/session-request-router'
import type { SessionTileWorkspaceScope } from '@/store/session-states'

/** Build a tile's workspace scope: the caller's own, plus the legacy profile, plus the exact route
 *  that created it. Without an explicit scope route the create's route is kept, so a secondary or
 *  remote agent's tab still pins its owning backend for the tile's lifetime (forkBranch does the
 *  same for branch children). */
export function tileWorkspaceScope(
  scope: SessionTileWorkspaceScope | undefined,
  route: SessionOwnerRoute | null,
  profile?: string
): SessionTileWorkspaceScope {
  const ownerRoute = scope?.ownerRoute ?? route ?? undefined

  return {
    ...(scope ?? { workspaceMode: 'sessions' }),
    ...(profile ? { ownerProfile: profile } : {}),
    ...(ownerRoute ? { ownerRoute } : {})
  }
}
