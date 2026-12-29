import { agentSidebarKey, type AgentSidebarOwner } from '@/store/agent-sidebar-preferences'

import type { PortalProjectBackendSessions } from './portal-projects'

// Position of each cache key. A chat cached under two projects belongs to the entry cached first,
// so a direct lookup has to visit entries in cache order. The cache is replaced on every write.
const cacheKeyOrder = new WeakMap<object, ReadonlyMap<string, number>>()

function projectCacheKeyOrder(
  cache: Readonly<Record<string, PortalProjectBackendSessions>>
): ReadonlyMap<string, number> {
  let order = cacheKeyOrder.get(cache)

  if (!order) {
    order = new Map(Object.keys(cache).map((key, index) => [key, index]))
    cacheKeyOrder.set(cache, order)
  }

  return order
}

/** Map of sessionId -> projectId from backend `projects.tree` / `projects.project_sessions` for one owner. */
export function backendProjectOwnerMapForAgent(
  cache: Readonly<Record<string, PortalProjectBackendSessions>>,
  owner: AgentSidebarOwner,
  validProjectIds: ReadonlySet<string>
): Map<string, string> {
  const prefix = `${agentSidebarKey(owner)}::`
  const order = projectCacheKeyOrder(cache)
  const out = new Map<string, string>()
  const cached: { index: number; projectId: string }[] = []

  for (const projectId of validProjectIds) {
    const index = order.get(prefix + projectId)

    if (index !== undefined) {
      cached.push({ index, projectId })
    }
  }

  for (const { projectId } of cached.sort((a, b) => a.index - b.index)) {
    for (const sid of cache[prefix + projectId].sessionIds) {
      if (sid && !out.has(sid)) {
        out.set(sid, projectId)
      }
    }
  }

  return out
}
