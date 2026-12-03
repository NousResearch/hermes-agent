import { computed } from 'nanostores'

import { $liveWorkRoster, type LiveWorkRoster, noteEventFed, rosterSaysIdle } from './live-work-roster'
import { $sessions, lineageAliases } from './session'
import { $sessionStates } from './session-states'
import { $subagentsBySession, activeSubagentCount, type SubagentProgress } from './subagents'

export interface SessionSubagentSummary {
  activeCount: number
  tasks: readonly SubagentProgress[]
}

export const EMPTY_SUBAGENT_SUMMARY: SessionSubagentSummary = Object.freeze({
  activeCount: 0,
  tasks: []
})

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

  return scoped.sort((a, b) => a.startedAt - b.startedAt || a.taskIndex - b.taskIndex || a.id.localeCompare(b.id))
}

function sameTasks(a: readonly SubagentProgress[], b: readonly SubagentProgress[]): boolean {
  if (a.length !== b.length) {
    return false
  }

  return a.every((left, i) => {
    const right = b[i]!

    return left.id === right.id && left.status === right.status && left.goal === right.goal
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

function mergeRosterSummaries(
  target: Record<string, SessionSubagentSummary>,
  roster: LiveWorkRoster,
  eventFedAt: ReadonlyMap<string, number>,
  sessions: Parameters<typeof lineageAliases>[1]
) {
  for (const { at, sessions: bucket } of Object.values(roster)) {
    for (const [storedId, counts] of Object.entries(bucket)) {
      if (counts.subagents <= 0) {
        continue
      }

      const aliases = lineageAliases(storedId, sessions)

      if (aliases.some(alias => (eventFedAt.get(alias) ?? -Infinity) >= at)) {
        continue
      }

      claimAliases(target, aliases, { activeCount: counts.subagents, tasks: [] })
    }
  }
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

let cachedSummaries: Readonly<Record<string, SessionSubagentSummary>> = {}

export const $sessionSubagentSummaryById = computed(
  [$subagentsBySession, $sessionStates, $sessions, $liveWorkRoster],
  (bySession, states, sessions, roster) => {
    const next: Record<string, SessionSubagentSummary> = {}
    const eventFedAt = new Map<string, number>()

    for (const [runtimeId, items] of Object.entries(bySession)) {
      if (items.length === 0) {
        continue
      }

      const aliases = lineageAliases(states[runtimeId]?.storedSessionId ?? runtimeId, sessions)
      const heardAt = Math.max(...items.map(item => item.updatedAt || 0))
      noteEventFed(eventFedAt, aliases, heardAt)

      const count = activeSubagentCount(items)

      if (count > 0 && !rosterSaysIdle(roster, 'subagents', aliases, heardAt)) {
        claimAliases(next, aliases, { activeCount: count, tasks: selectPopoverTasks(items) })
      }
    }

    mergeRosterSummaries(next, roster, eventFedAt, sessions)

    return (cachedSummaries = stabilizeSummaries(cachedSummaries, next))
  }
)
