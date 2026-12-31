import { computed } from 'nanostores'

import { $portalNonExplicitShelfSessions, $portalProjectSessions } from './portal-projects'
import { $portalNoProjectPreviewSessions } from './portal-projects-carried'

/** Chats the backends' newest answers call running. A listed row keeps `is_running` after the turn ended when no
 *  later answer lists it again, so ask here, not the row, whether a chat this window does not hold still runs. */
export const $portalRunningChatIds = computed(
  [$portalProjectSessions, $portalNonExplicitShelfSessions, $portalNoProjectPreviewSessions],
  (projects, shelves, previews): ReadonlySet<string> => {
    const running = new Set<string>()

    for (const { runningIds, sessions, shelfSessions } of Object.values(projects)) {
      if (runningIds?.length) {
        const listed = [...(sessions ?? []), ...(shelfSessions ?? [])]
        // A live update can end a turn between two answers: it is written to the row.
        runningIds
          .filter(id => listed.some(row => row.id === id && row.is_running))
          .forEach(id => running.add(id))
      }
    }

    for (const row of [...Object.values(shelves), ...Object.values(previews)].flat()) {
      if (row.is_running) {
        running.add(row.id)
      }
    }

    return running
  }
)
