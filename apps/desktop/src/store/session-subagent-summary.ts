import { computed } from 'nanostores'

import {
  $liveWorkRoster,
  $liveWorkRosterRoutes,
  hasAmbiguousRosterRoute,
  noteEventFed,
  rosterLiveEntries,
  rosterSaysIdle,
  sessionsWithHydratedProjects
} from './live-work-roster'
import { $portalProjectSessions } from './portal-projects'
import { $sessions, lineageAliases } from './session'
import { $storedIdByRuntime } from './stored-id-by-runtime'
import {
  $subagentsBySession,
  activeSubagentCount,
  subagentListHeardAt,
  type SubagentProgress,
  type SubagentStatus
} from './subagents'

export interface SubagentPopoverTask {
  goal: string
  id: string
  startedAt: number
  status: SubagentStatus
}

export interface SessionSubagentSummary {
  activeCount: number
  tasks: readonly SubagentPopoverTask[]
}

export const EMPTY_SUBAGENT_SUMMARY: SessionSubagentSummary = Object.freeze({
  activeCount: 0,
  tasks: []
})

// One popover order for both sources: work that has started comes before work still waiting.
// A queued child's startedAt is when it was queued, so start time alone lists it ahead of
// siblings that began running after it.
function queuedLast(a: { status: SubagentStatus }, b: { status: SubagentStatus }): number {
  return Number(a.status === 'queued') - Number(b.status === 'queued')
}

function selectPopoverTasks(items: readonly SubagentProgress[]): SubagentProgress[] {
  const activeDelegations = new Set<string>()

  for (const item of items) {
    if ((item.status === 'running' || item.status === 'queued') && item.delegationId) {
      activeDelegations.add(item.delegationId)
    }
  }

  const scoped =
    activeDelegations.size > 0
      ? items.filter(item => !item.delegationId || activeDelegations.has(item.delegationId))
      : [...items]

  return scoped.sort(
    (a, b) => queuedLast(a, b) || a.startedAt - b.startedAt || a.taskIndex - b.taskIndex || a.id.localeCompare(b.id)
  )
}

function sameTasks(a: readonly SubagentPopoverTask[], b: readonly SubagentPopoverTask[]): boolean {
  if (a.length !== b.length) {
    return false
  }

  return a.every((left, i) => {
    const right = b[i]!

    return (
      left.id === right.id &&
      left.status === right.status &&
      left.goal === right.goal &&
      left.startedAt === right.startedAt
    )
  })
}

function sameSummary(prev: SessionSubagentSummary | undefined, cur: SessionSubagentSummary): boolean {
  return prev !== undefined && prev.activeCount === cur.activeCount && sameTasks(prev.tasks, cur.tasks)
}

function claimAliases(
  target: Record<string, SessionSubagentSummary>,
  aliases: readonly string[],
  summary: SessionSubagentSummary
) {
  for (const alias of aliases) {
    const existing = target[alias]

    if (!existing || summary.activeCount > existing.activeCount) {
      target[alias] = summary
    }
  }
}

function sortPopoverTasks(tasks: readonly SubagentPopoverTask[]): readonly SubagentPopoverTask[] {
  return tasks.length > 1
    ? [...tasks].sort((a, b) => queuedLast(a, b) || a.startedAt - b.startedAt || a.id.localeCompare(b.id))
    : tasks
}

function stabilizeSummaries(
  prevMap: Readonly<Record<string, SessionSubagentSummary>>,
  nextMap: Record<string, SessionSubagentSummary>
): Readonly<Record<string, SessionSubagentSummary>> {
  const keys = Object.keys(nextMap)

  if (keys.length === Object.keys(prevMap).length && keys.every(key => sameSummary(prevMap[key], nextMap[key]!))) {
    return prevMap
  }

  const stabilized: Record<string, SessionSubagentSummary> = {}

  for (const key of keys) {
    const prev = prevMap[key]
    const cur = nextMap[key]!
    stabilized[key] = sameSummary(prev, cur) ? prev! : cur
  }

  return stabilized
}

function mergeRosterSummary(
  target: Record<string, SessionSubagentSummary>,
  aliases: readonly string[],
  count: number,
  tasks: readonly SubagentPopoverTask[],
  eventFedAliases: Set<string>
) {
  const sorted = sortPopoverTasks(tasks)

  if (sorted.length === 0) {
    claimAliases(target, aliases, { activeCount: count, tasks: sorted })

    return
  }

  // Newer owned task-bearing roster (rosterLiveEntries already verified at > heardAt):
  // replace any older event-fed summary with the roster's live tasks so finished
  // siblings, stale goals, and obsolete timestamps never linger after a stream stops.
  for (const alias of aliases) {
    const existing = target[alias]

    if (existing && eventFedAliases.has(alias)) {
      target[alias] = { activeCount: count, tasks: sorted }
      eventFedAliases.delete(alias)
    } else if (!existing || count > existing.activeCount) {
      target[alias] = { activeCount: count, tasks: sorted }
    }
  }
}

let cachedSummaries: Readonly<Record<string, SessionSubagentSummary>> = {}

export const $sessionSubagentSummaryById = computed(
  [$subagentsBySession, $storedIdByRuntime, $sessions, $portalProjectSessions, $liveWorkRoster, $liveWorkRosterRoutes],
  (bySession, bindings, sessions, projectSessions, roster, routes) => {
    const next: Record<string, SessionSubagentSummary> = {}
    const eventFedAt = new Map<string, number>()
    const eventFedAliases = new Set<string>()
    const lineageRows = sessionsWithHydratedProjects(sessions, projectSessions)

    for (const [runtimeId, items] of Object.entries(bySession)) {
      const heardAt = subagentListHeardAt(items)

      if (items.length === 0 && heardAt <= 0) {
        continue
      }

      const aliases = lineageAliases(bindings[runtimeId] ?? runtimeId, lineageRows)

      // Withhold ID-only summaries whenever current routes claim the same ID for
      // multiple owners, so an idle twin never displays the other row's tasks.
      if (hasAmbiguousRosterRoute(aliases, routes)) {
        continue
      }

      noteEventFed(eventFedAt, aliases, heardAt)

      const count = activeSubagentCount(items)

      if (count > 0 && !rosterSaysIdle(roster, 'subagents', aliases, heardAt, routes)) {
        claimAliases(next, aliases, { activeCount: count, tasks: selectPopoverTasks(items) })

        for (const alias of aliases) {
          eventFedAliases.add(alias)
        }
      }
    }

    // Rows no current event feed speaks for (off screen, every row after a reload),
    // and rows whose cached event summary is older than a newer owned task-bearing roster.
    for (const { aliases, count, tasks } of rosterLiveEntries(roster, 'subagents', eventFedAt, lineageRows, routes)) {
      mergeRosterSummary(next, aliases, count, tasks, eventFedAliases)
    }

    return (cachedSummaries = stabilizeSummaries(cachedSummaries, next))
  }
)
