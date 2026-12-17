import { atom } from 'nanostores'

import type { SubagentProgress } from './subagents'

/** One named phase of one fan-out call (``delegate_task`` tasks sharing a ``phase``,
 *  possibly across several delivery groups). ``expected`` comes from the backend
 *  (``phase_count``); ``settled`` holds task indexes, so a replayed completion can
 *  never count twice, and it outlives the turn-end prune of finished rows. */
export interface SubagentPhaseLedger {
  delegationId: string
  expected: number
  key: string
  label: string
  settled: readonly number[]
}

export interface SubagentPhaseProgress {
  expected: number
  key: string
  label: string
  running: number
  settled: number
  waiting: number
}

const TERMINAL = new Set(['completed', 'failed', 'interrupted'])
const MAX_PHASES_PER_SESSION = 24

export const $subagentPhasesBySession = atom<Record<string, SubagentPhaseLedger[]>>({})

/** A wire payload's `phase` / `phase_count`, falling back to what the row already knew. */
export function phaseFields(
  payload: Record<string, unknown>,
  prev: Pick<SubagentProgress, 'phase' | 'phaseCount'> | undefined
): Pick<SubagentProgress, 'phase' | 'phaseCount'> {
  const phase = typeof payload.phase === 'string' && payload.phase ? payload.phase : prev?.phase
  const count = payload.phase_count

  return { phase, phaseCount: typeof count === 'number' && Number.isFinite(count) ? count : prev?.phaseCount }
}

export const phaseKeyOf = (item: Pick<SubagentProgress, 'delegationId' | 'phase'>) =>
  `${item.delegationId ?? ''}\u0000${item.phase ?? ''}`

/** Fold one projected row into its session's phase ledger (no-op for unphased rows). */
export function recordSubagentPhase(sid: string, item: SubagentProgress) {
  if (!item.phase || !item.phaseCount) {
    return
  }

  const map = $subagentPhasesBySession.get()
  const list = map[sid] ?? []
  const key = phaseKeyOf(item)
  const prev = list.find(entry => entry.key === key)
  const settles = TERMINAL.has(item.status) && !prev?.settled.includes(item.taskIndex)

  if (prev && prev.expected === item.phaseCount && !settles) {
    return
  }

  const next: SubagentPhaseLedger = {
    delegationId: item.delegationId ?? '',
    expected: item.phaseCount,
    key,
    label: item.phase,
    settled: settles ? [...(prev?.settled ?? []), item.taskIndex] : (prev?.settled ?? [])
  }

  // Phases keep their first-seen order; an update replaces its entry in place.
  const nextList = prev ? list.map(entry => (entry.key === key ? next : entry)) : [...list, next]
  $subagentPhasesBySession.set({ ...map, [sid]: nextList.slice(-MAX_PHASES_PER_SESSION) })
}

export function clearSubagentPhases(sid: string) {
  const map = $subagentPhasesBySession.get()

  if (Object.hasOwn(map, sid)) {
    const { [sid]: _drop, ...rest } = map
    $subagentPhasesBySession.set(rest)
  }
}

/** Running, settled and waiting counts per phase that still has live rows, in ledger order.
 *  Waiting covers queued rows and tasks the client has not seen start yet. */
export function phaseProgress(
  ledger: readonly SubagentPhaseLedger[],
  live: readonly SubagentProgress[]
): SubagentPhaseProgress[] {
  return ledger.flatMap(entry => {
    const rows = live.filter(item => item.phase && phaseKeyOf(item) === entry.key)

    if (!rows.length) {
      return []
    }

    const running = new Set(
      rows.filter(item => item.status === 'running' && !entry.settled.includes(item.taskIndex)).map(item => item.id)
    ).size

    const settled = Math.min(entry.settled.length, entry.expected)

    return [
      {
        expected: entry.expected,
        key: entry.key,
        label: entry.label,
        running,
        settled,
        waiting: Math.max(0, entry.expected - settled - running)
      }
    ]
  })
}
