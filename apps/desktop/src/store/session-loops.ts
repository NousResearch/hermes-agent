import { computed } from 'nanostores'

import { stableArray } from '@/lib/stable-array'

import {
  $liveWorkRoster,
  $liveWorkRosterRoutes,
  hasAmbiguousRosterRoute,
  noteEventFed,
  rosterLiveIds,
  rosterSaysIdle,
  sessionsWithHydratedProjects
} from './live-work-roster'
import { $loopNews } from './loop-news'
import { $portalProjectSessions } from './portal-projects'
import { $sessions, lineageAliases } from './session'
import { $storedIdByRuntime } from './stored-id-by-runtime'

let loopingIds: readonly string[] = []

/** Stored ids (every lineage alias) of the chats with an active /loop. An open chat's own control events
 *  answer at once; the live-work roster answers for every other row, and whichever heard last wins. Not a
 *  `SessionDotState`: a waiting loop is a schedule, so filters, counts and unread keep reading the chat's
 *  own state. */
export const $loopingSessionIds = computed(
  [
    $loopNews,
    $storedIdByRuntime,
    $sessions,
    $portalProjectSessions,
    $liveWorkRoster,
    $liveWorkRosterRoutes
  ],
  (news, bindings, sessions, projectSessions, roster, routes) => {
    const ids = new Set<string>()
    const eventFedAt = new Map<string, number>()
    const lineageRows = sessionsWithHydratedProjects(sessions, projectSessions)

    const heard = Object.entries(news)
      .map(([id, item]) => ({ ...item, aliases: lineageAliases(bindings[id] ?? id, lineageRows) }))
      .filter(({ aliases }) => !hasAmbiguousRosterRoute(aliases, routes))

    heard.forEach(({ aliases, at }) => noteEventFed(eventFedAt, aliases, at))

    for (const { active, aliases, at } of heard) {
      const newest = aliases.every(alias => (eventFedAt.get(alias) ?? at) <= at)

      if (active && newest && !rosterSaysIdle(roster, 'loop', aliases, at, routes)) {
        aliases.forEach(alias => ids.add(alias))
      }
    }

    rosterLiveIds(roster, 'loop', eventFedAt, lineageRows, routes).forEach(id => ids.add(id))

    return (loopingIds = stableArray(loopingIds, [...ids]))
  }
)
