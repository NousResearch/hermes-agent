import { computed } from 'nanostores'

import { $portalNonExplicitShelfSessions, $portalProjectSessions } from './portal-projects'
import { $portalNoProjectPreviewSessions } from './portal-projects-carried'
import { $sessions, lineageAliases } from './session'
import { $runtimeStatus } from './session-states'

/** Chats the backends' newest answers call running, as `<agentSidebarKey>::<id>`: the owner is the agent whose answer
 *  it was, never a row's own tag. A listed row keeps `is_running` after the turn ended when no later answer lists it
 *  again, so ask here, not the row. A chat this window holds is left out: its live state knows better. */
export const $portalRunningChats = computed(
  [$portalProjectSessions, $portalNonExplicitShelfSessions, $portalNoProjectPreviewSessions, $runtimeStatus, $sessions],
  (projects, shelves, previews, runtimes, listed): ReadonlySet<string> => {
    const running = new Set<string>()
    const held = new Set(
      Object.values(runtimes).flatMap(({ storedSessionId: id }) => (id ? lineageAliases(id, listed) : []))
    )

    for (const [key, { runningIds, sessions, shelfSessions }] of Object.entries(projects)) {
      // A live update can end a turn between two answers: it is written to the row.
      for (const row of runningIds?.length ? [...(sessions ?? []), ...(shelfSessions ?? [])] : []) {
        if (row.is_running && runningIds?.includes(row.id) && !held.has(row.id)) {
          running.add(`${key.slice(0, key.indexOf(']::') + 1)}::${row.id}`)
        }
      }
    }

    for (const [key, rows] of [...Object.entries(shelves), ...Object.entries(previews)]) {
      for (const row of rows) {
        if (row.is_running && !held.has(row.id)) {
          running.add(`${key}::${row.id}`)
        }
      }
    }

    return running
  }
)
