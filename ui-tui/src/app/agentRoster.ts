import type { SubagentListResult, SubagentStatus } from '@hermes/shared/gateway-events'
import { useStore } from '@nanostores/react'
import { atom } from 'nanostores'
import { useMemo } from 'react'

import { agentTrail } from '../lib/agentRows.js'
import { isRunning } from '../lib/subagentTree.js'
import type { Msg, SubagentProgress } from '../types.js'

import { $spawnHistory, pushSnapshot } from './spawnHistoryStore.js'
import { getTurnState, useTurnSelector } from './turnStore.js'
import { $uiState } from './uiStore.js'

// Session-local presentation only; never persisted to config.
export const $agentDockCollapsed = atom(false)

const EMPTY: SubagentListResult = { subagents: [], delegations: [] }
export const $agentSnapshot = atom<{ sid: string | null; data: SubagentListResult }>({ sid: null, data: EMPTY })

export function applyAgentSnapshot(sid: string | null, data: SubagentListResult = EMPTY) {
  const previous = $agentSnapshot.get()

  // An in-flight poll can land on either side of the turn being archived.
  if (data.subagents?.length) {
    const current = sid === $uiState.get().sid ? getTurnState().subagents : []
    const archived = $spawnHistory.get().filter(s => !s.fromDisk && s.sessionId === sid).flatMap(s => s.subagents)
    const done = new Set([...current, ...archived].filter(a => !isRunning(a)).map(a => a.id))
    data = { ...data, subagents: data.subagents.filter(s => !done.has(s.subagent_id)) }
  }

  if (previous.sid !== sid || JSON.stringify(previous.data) !== JSON.stringify(data)) {
    $agentSnapshot.set({ sid, data })
  }
}

// An older snapshot can advance a queued child, never roll back a progress event.
function rosterStatus(previous?: SubagentProgress, live?: SubagentStatus | null) {
  return previous && previous.status !== 'queued' ? previous.status : live ?? 'running'
}

export function mergeAgentRoster(events: SubagentProgress[], data: SubagentListResult): SubagentProgress[] {
  const merged = new Map(events.map(s => [s.id, s]))

  for (const [index, s] of (data.subagents ?? []).entries()) {
    const previous = merged.get(s.subagent_id)
    merged.set(s.subagent_id, {
      depth: s.depth ?? 0,
      index,
      parentId: s.parent_id ?? null,
      notes: [],
      thinking: [],
      taskCount: 1,
      ...previous,
      id: s.subagent_id,
      goal: s.goal || previous?.goal || 'Starting agent',
      delegationId: s.delegation_id ?? previous?.delegationId,
      machine: previous?.machine ?? s.machine ?? undefined,
      model: s.model ?? previous?.model,
      remote: previous?.remote ?? s.remote ?? undefined,
      startedAt: s.started_at != null ? s.started_at * 1000 : previous?.startedAt,
      status: rosterStatus(previous, s.status),
      toolCount: Math.max(s.tool_count ?? 0, previous?.toolCount ?? 0),
      tools: previous?.tools.length ? previous.tools : s.last_tool ? [s.last_tool] : []
    })
  }

  // Async records are completion units, not agents. Independent completions can
  // give them different IDs from the actual children; never invent extra rows.

  return [...merged.values()]
}

export function useAgentRoster() {
  const events = useTurnSelector(s => s.subagents)
  const snapshot = useStore($agentSnapshot)
  const { sid } = useStore($uiState)

  return useMemo(() => mergeAgentRoster(events, snapshot.sid === sid ? snapshot.data : EMPTY), [events, snapshot, sid])
}

function archivedAgent(sid: null | string, id: string) {
  return $spawnHistory.get().find(s => !s.fromDisk && s.sessionId === sid && s.subagents.some(a => a.id === id))
}

export function finishAgentSnapshot(id: string, existing?: SubagentProgress) {
  const { sid, data } = $agentSnapshot.get()
  const owner = $uiState.get().sid
  const prior = existing ?? archivedAgent(owner, id)?.subagents.find(a => a.id === id)
  const child = sid === owner && data.subagents?.find(s => s.subagent_id === id)

  if (!child) {
    return prior
  }

  applyAgentSnapshot(sid, { ...data, subagents: data.subagents?.filter(s => s !== child) })
  return mergeAgentRoster(prior ? [prior] : [], { subagents: [child] })[0]
}

// Background children can settle after the spawning turn was archived, or after a reattach.
export function finishBackgroundAgent(child: SubagentProgress, append: (msg: Msg) => void) {
  const sessionId = $uiState.get().sid
  const history = $spawnHistory.get()
  const prior = archivedAgent(sessionId, child.id)
  const previous = prior?.subagents.find(a => a.id === child.id)

  if (previous && !isRunning(previous)) {
    return
  }

  const [row] = agentTrail([child])

  if (!row) {
    return
  }

  append(row)
  if (prior) {
    const subagents = prior.subagents.map(a => (a.id === child.id ? child : a))
    $spawnHistory.set(history.map(s => (s === prior ? { ...s, subagents } : s)))
  } else {
    pushSnapshot([child], { sessionId })
  }
}
