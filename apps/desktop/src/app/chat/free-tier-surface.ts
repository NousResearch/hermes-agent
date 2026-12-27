import { type ChatNoticeOwner, useFreeTierChatOwner } from './free-tier-composer'
import { routeOwnerForPrimarySession, type SessionRouteOwner } from './route-session-state'
import { useSurfaceLocation } from './use-surface-location'

export interface ChatNoticeSurfaceOwner extends ChatNoticeOwner {
  /** The route's owner, shared with ChatRuntimeBoundary so both pick the same connection. */
  routeOwner: SessionRouteOwner | undefined
}

/**
 * Resolve a chat surface's route owner ONCE, then hand the same owner to the
 * free-tier notice hook and the runtime boundary. A local list row can share an
 * id with a routed remote chat; resolving independently made the notice hook
 * pick the row's connection while the runtime trusted the route, so a local
 * limit card disabled a remote chat's composer. The surface's own route (the
 * primary URL, or a tile's scoped connection) wins over list and ambient
 * fallbacks.
 */
export function useFreeTierChatSurface(
  isPrimary: boolean,
  selectedSessionId: null | string,
  surfaceConnectionId: null | string | undefined
): ChatNoticeSurfaceOwner {
  const location = useSurfaceLocation(isPrimary)
  const routeOwner = routeOwnerForPrimarySession(isPrimary, selectedSessionId, location)
  const owner = useFreeTierChatOwner(selectedSessionId, routeOwner?.connectionId ?? surfaceConnectionId)

  return { ...owner, routeOwner }
}
