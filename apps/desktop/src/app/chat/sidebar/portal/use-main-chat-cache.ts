import { useStore } from '@nanostores/react'
import { useMemo } from 'react'

import type { SessionInfo } from '@/hermes'
import { $portalMainChatOwner } from '@/store/agent-sidebar-preferences'
import {
  $portalAgentProjects,
  $portalLocalProjectSessions,
  $portalProjectSessions,
  agentPortalProjectsFor
} from '@/store/portal-projects'
import { portalProjectSessionsEntry } from '@/store/portal-projects-local'
import { $removedSessionIds, sessionRemovalIntersected, tombstoneRowIds } from '@/store/session-removal'
import { $archivedSessions } from '@/store/sidebar-archive'

/** Project-only reads join the normal sidebar pipeline before search, pins and visibility filters. */
export function useMainChatCache(): SessionInfo[] {
  const owner = useStore($portalMainChatOwner)
  const projects = useStore($portalAgentProjects)
  const backend = useStore($portalProjectSessions)
  const local = useStore($portalLocalProjectSessions)
  const archived = useStore($archivedSessions)
  const removed = useStore($removedSessionIds)

  return useMemo(() => {
    if (!owner) {
      return []
    }

    const archivedById = new Map(
      archived
        .filter(
          row =>
            (row.connection_id || 'local') === (owner.connectionId || 'local') &&
            (row.profile || 'default') === owner.profile
        )
        .map(row => [row.id, row])
    )

    return agentPortalProjectsFor(projects, owner).projects.flatMap(project => {
      const entry = portalProjectSessionsEntry(project, owner, backend, local)

      return (entry?.sessions ?? [])
        .filter(row => !removed.has(row.id))
        .filter(
          row =>
            !entry?.tailRemovalSnapshot ||
            !tombstoneRowIds(row).some(id => sessionRemovalIntersected(entry.tailRemovalSnapshot!, id))
        )
        .map(row => ({
          ...(archivedById.get(row.id) ?? row),
          connection_id: owner.connectionId || 'local',
          profile: owner.profile
        }))
    })
  }, [owner, projects, backend, local, archived, removed])
}
