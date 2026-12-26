import { useStore } from '@nanostores/react'
import { Folder } from 'lucide-react'

import { useSessionView } from '@/app/chat/session-view'
import { composerFloatingPill } from '@/components/chat/composer-dock'
import { useI18n } from '@/i18n'
import { useStoresSelector } from '@/lib/use-session-slice'
import { cn } from '@/lib/utils'
import {
  $pendingPortalProjectForNewChat,
  $portalAgentProjects,
  $portalLocalProjectSessions,
  $portalOptimisticSessionProject,
  $portalProjectSessions,
  agentPortalProjectsFor,
  portalOptimisticKey,
  resolvePortalProjectForSession
} from '@/store/portal-projects'
import { portalSessionRowFor } from '@/store/portal-projects-sync'
import { $sessions } from '@/store/session'
import { knownOwnerForSession } from '@/store/session-states'

export function ComposerProjectDestination() {
  const { t } = useI18n()
  const view = useSessionView()
  const runtimeId = useStore(view.$runtimeId)
  const storedId = useStore(view.$storedId)
  const name = useStoresSelector(
    [
      $pendingPortalProjectForNewChat,
      $portalAgentProjects,
      $portalLocalProjectSessions,
      $portalOptimisticSessionProject,
      $portalProjectSessions,
      $sessions
    ],
    () => {
      const projects = $portalAgentProjects.get()
      if (!storedId) {
        const pending = $pendingPortalProjectForNewChat.get()
        if (view.kind !== 'primary' || runtimeId || !pending) {
          return null
        }

        return agentPortalProjectsFor(projects, pending.owner).projects.find(
          project => project.id === pending.projectId && !project.archived
        )?.name
      }

      const rows = $sessions.get()
      const routed = knownOwnerForSession(runtimeId, rows) ?? knownOwnerForSession(storedId, rows)
      if (!routed) {
        return null
      }

      const owner =
        typeof routed === 'string'
          ? { connectionId: null, profile: routed }
          : { connectionId: routed.connectionId, profile: routed.targetProfile || routed.profile }
      const entry = agentPortalProjectsFor(projects, owner)
      const row = portalSessionRowFor(rows, $portalProjectSessions.get(), owner, storedId, {
        unrouted: typeof routed === 'string'
      })
      const projectId = resolvePortalProjectForSession(entry, row ?? { id: storedId }, undefined, {
        optimistic: $portalOptimisticSessionProject.get()[portalOptimisticKey(owner, storedId)]
      })

      return entry.projects.find(project => project.id === projectId && !project.archived)?.name
    }
  )

  if (!name) {
    return null
  }

  return (
    <span
      className={cn(composerFloatingPill, 'min-w-0 max-w-full cursor-default')}
      data-slot="composer-project-destination"
      title={name}
    >
      <Folder aria-hidden="true" className="size-3.5 shrink-0" />
      <span className="sr-only">{t.sidebar.filter.project}: </span>
      <span className="truncate">{name}</span>
    </span>
  )
}
