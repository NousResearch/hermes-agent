import { computed } from 'nanostores'

import type { SessionInfo } from '@/hermes'

import { agentSidebarKey } from './agent-sidebar-preferences'
import { $portalNonExplicitShelfSessions, $portalProjectSessions } from './portal-projects'
import { $portalNoProjectPreviewSessions } from './portal-projects-carried'

/** One chat of one owner: two gateways or profiles can hold different chats with the same id. `ambient` is the
 *  machine an untagged row belongs to; the Portal caches leave only local rows untagged. */
export const portalRunningKey = (row: SessionInfo, ambient?: string) =>
  `${agentSidebarKey({ connectionId: row.connection_id?.trim() || ambient || null, profile: row.profile ?? '' })}::${row.id}`

/** Chats (`portalRunningKey`) the backends' newest answers call running. A listed row keeps `is_running` after the turn ended when no
 *  later answer lists it again, so ask here, not the row, whether a chat this window does not hold still runs. */
export const $portalRunningChats = computed(
  [$portalProjectSessions, $portalNonExplicitShelfSessions, $portalNoProjectPreviewSessions],
  (projects, shelves, previews): ReadonlySet<string> => {
    const running = new Set<string>()

    for (const { runningIds, sessions, shelfSessions } of Object.values(projects)) {
      if (runningIds?.length) {
        // A live update can end a turn between two answers: it is written to the row.
        for (const row of [...(sessions ?? []), ...(shelfSessions ?? [])]) {
          if (row.is_running && runningIds.includes(row.id)) {
            running.add(portalRunningKey(row))
          }
        }
      }
    }

    for (const row of [...Object.values(shelves), ...Object.values(previews)].flat()) {
      if (row.is_running) {
        running.add(portalRunningKey(row))
      }
    }

    return running
  }
)
