import { describe, expect, it, vi } from 'vitest'

import { firstStringField, normalize } from '@/lib/text'
import type { DelegationTaskOutcome, SettledSubagentOutcome } from '@/store/subagents'

import {
  applyDelegationOutcomes,
  delegateGoals,
  type DelegateRow,
  delegateRowsFromCall,
  type DelegateRowStatus,
  mergeDelegateRows
} from './delegate-model'
import { numberValue, parseMaybeObject } from './fallback-model'

// The joins look children up by key and reuse rows. These are the original
// scans; both must give every row the same child, whatever the mix of ids,
// repeated goals and foreign calls.

const field = (record: Record<string, unknown>, key: string): string => firstStringField(record, [key])

function resultRows(result: unknown): Record<string, unknown>[] {
  const record = parseMaybeObject(result)
  const results = Array.isArray(record.results) ? record.results : []

  return results.map(parseMaybeObject)
}

function settledRowStatus(status: string): DelegateRowStatus {
  if (status === 'cancelled' || status === 'interrupted') {
    return 'interrupted'
  }

  return status === '' || status === 'ok' || status === 'completed' ? 'completed' : 'failed'
}

function dispatchedGoals(result: unknown): string[] {
  const record = parseMaybeObject(result)

  if (field(record, 'status') !== 'dispatched') {
    return []
  }

  return Array.isArray(record.goals) ? record.goals.filter((goal): goal is string => typeof goal === 'string') : []
}

function handleEntries(result: unknown): Map<number, { entry: Record<string, unknown>; refused: boolean }> {
  const record = parseMaybeObject(result)
  const entries = new Map<number, { entry: Record<string, unknown>; refused: boolean }>()

  if (field(record, 'status') !== 'dispatched') {
    return entries
  }

  for (const key of ['inline_results', 'refused'] as const) {
    for (const entry of (Array.isArray(record[key]) ? record[key] : []).map(parseMaybeObject)) {
      const index = numberValue(entry.task_index)

      if (index !== null && index >= 0) {
        entries.set(index, { entry, refused: key === 'refused' })
      }
    }
  }

  return entries
}

const refusedCallError = (result: unknown): string => {
  const record = parseMaybeObject(result)

  return field(record, 'status') === 'dispatched' || Array.isArray(record.results) ? '' : field(record, 'error')
}

function originalRows(args: unknown, result: unknown, toolCallId = ''): DelegateRow[] {
  const goals = delegateGoals(args)
  const finished = resultRows(result)
  const dispatched = dispatchedGoals(result)
  const titles = goals.length > 0 ? goals : dispatched.length > 0 ? dispatched : finished.map(() => 'Delegated task')
  const idle: DelegateRowStatus = result === undefined ? 'running' : 'dispatched'
  const delegationId = field(parseMaybeObject(result), 'delegation_id') || undefined
  const handled = handleEntries(result)
  const callError = result === undefined ? '' : refusedCallError(result)

  return titles.map((goal, index) => {
    const id = `${toolCallId}:${index}`

    if (callError) {
      return { activity: [callError], goal, id, refused: true, status: 'interrupted' }
    }

    const fromHandle = handled.get(index)
    const entry = finished[index] ?? fromHandle?.entry
    const summary = entry ? field(entry, 'summary') || field(entry, 'error') : ''

    return {
      activity: summary ? [summary] : [],
      delegationId,
      durationSeconds: entry ? (numberValue(entry.duration_seconds) ?? undefined) : undefined,
      goal,
      id,
      model: entry ? field(entry, 'model') || undefined : undefined,
      ...(fromHandle?.refused ? { refused: true } : {}),
      status: entry ? settledRowStatus(field(entry, 'status')) : idle
    }
  })
}

function fromSubagent(live: SettledSubagentOutcome, fallbackId: string, fallbackGoal: string): DelegateRow {
  return {
    activity: live.stream.map(entry => entry.text).filter(Boolean),
    durationSeconds: live.durationSeconds,
    goal: live.goal || fallbackGoal,
    id: live.id || fallbackId,
    model: live.model,
    ...(live.status === 'completed' && live.summary ? { result: live.summary } : {}),
    sessionId: live.sessionId,
    status: live.status,
    ...(live.status === 'running' && !live.id.startsWith('delegate-tool:') ? { steerable: true } : {}),
    step: live.stream.findLast(entry => entry.kind === 'tool')?.text
  }
}

const sameDelegation = (childDelegationId: string | undefined, callDelegationId: string): boolean =>
  childDelegationId === callDelegationId || (childDelegationId?.startsWith(`${callDelegationId}-`) ?? false)

function originalMerge(
  rows: readonly DelegateRow[],
  live: readonly SettledSubagentOutcome[],
  toolCallId = ''
): DelegateRow[] {
  if (live.length === 0) {
    return [...rows]
  }

  const unclaimed = [...live]

  const claim = (predicate: (candidate: SettledSubagentOutcome) => boolean): SettledSubagentOutcome | undefined => {
    const index = unclaimed.findIndex(predicate)

    return index >= 0 ? unclaimed.splice(index, 1)[0] : undefined
  }

  const prefix = toolCallId ? `delegate-tool:${toolCallId}:` : ''
  const byId = rows.map((row, index) => (prefix && !row.refused ? claim(c => c.id === `${prefix}${index}`) : undefined))

  const byDelegation = rows.map((row, index) =>
    row.delegationId && !row.refused && byId[index] === undefined
      ? claim(c => sameDelegation(c.delegationId, row.delegationId!) && c.taskIndex === index)
      : undefined
  )

  const ours = (row: DelegateRow, c: SettledSubagentOutcome): boolean =>
    !row.refused && (!row.delegationId || !c.delegationId || sameDelegation(c.delegationId, row.delegationId))

  const byGoal = rows.map(
    (row, index) =>
      byId[index] ?? byDelegation[index] ?? claim(c => ours(row, c) && normalize(c.goal) === normalize(row.goal))
  )

  const sameShape = rows.length === live.length

  return rows.map((row, index) => {
    const matched = byGoal[index] ?? (sameShape ? claim(c => ours(row, c) && c.taskIndex === index) : undefined)

    return matched ? { ...fromSubagent(matched, row.id, row.goal), delegationId: row.delegationId } : row
  })
}

function originalOutcomes(
  rows: readonly DelegateRow[],
  outcomes: readonly DelegationTaskOutcome[]
): DelegateRow[] {
  if (outcomes.length === 0) {
    return [...rows]
  }

  return rows.map((row, index) => {
    if ((row.status !== 'dispatched' && row.status !== 'queued') || !row.delegationId) {
      return row
    }

    const outcome = outcomes.find(
      item => item.taskIndex === index && sameDelegation(item.delegationId, row.delegationId!)
    )

    return outcome ? { ...row, status: outcome.status } : row
  })
}


// Deterministic PRNG so failures reproduce.
function mulberry32(seed: number) {
  let a = seed

  return () => {
    a = (a + 0x6d2b79f5) | 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t

    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

const GOALS = ['Read the docs', 'read the docs ', 'Fix the bug', 'Write tests', '', 'Fix the bug']
const STATUSES = ['completed', 'failed', 'interrupted', 'queued', 'running'] as const

function scenario(seed: number) {
  const rand = mulberry32(seed)
  const pick = <T>(items: readonly T[]): T => items[Math.floor(rand() * items.length)]
  const count = 1 + Math.floor(rand() * 7)
  const goals = Array.from({ length: count }, () => pick(GOALS))
  const entry = () => ({ duration_seconds: pick([1, '2', null]), error: 'why', model: pick(['m', '']), status: pick(['ok', 'error', 'cancelled', '']), summary: pick(['done', '']), task_index: Math.floor(rand() * (count + 1)) })
  const delegation_id = pick(['del-1', 'del-1', ''])

  const result = pick<unknown>([
    undefined,
    { delegation_id, results: goals.map(entry) },
    { delegation_id, goals, inline_results: [entry()], refused: [entry()], status: 'dispatched' },
    { delegation_id, goals, status: 'dispatched' },
    { error: 'refused' },
    'not json',
    { results: [JSON.stringify(entry()), 7, null] }
  ])

  const children = (n: number) =>
    Array.from({ length: n }, (_, index): SettledSubagentOutcome => ({
      delegationId: pick([undefined, 'del-1', 'del-1-2', 'del-10', 'del-2']),
      durationSeconds: pick([undefined, 3]),
      goal: pick(GOALS),
      id: pick([`sub-${index}`, `delegate-tool:call:${Math.floor(rand() * count)}`, '']),
      model: undefined,
      parentId: null,
      sessionId: pick([undefined, `s${index}`]),
      startedAt: 0,
      status: pick(STATUSES),
      stream: [{ at: 0, kind: 'tool', text: pick(['step', '']) }],
      taskIndex: Math.floor(rand() * (count + 1)) - 1,
      updatedAt: 0
    }))

  const outcomes = Array.from({ length: Math.floor(rand() * 4) }, (): DelegationTaskOutcome => ({
    delegationId: pick(['del-1', 'del-1-2', 'del-2']),
    status: pick(['completed', 'failed'] as const),
    taskIndex: Math.floor(rand() * count)
  }))

  return {
    args: pick<unknown>([{ tasks: goals.map(goal => ({ goal })) }, JSON.stringify({ tasks: goals.map(goal => JSON.stringify({ goal })) }), { goal: goals[0] }, {}]),
    callId: pick(['call', 'call', '']),
    live: children(pick([0, count, Math.floor(rand() * 9)])),
    outcomes,
    result: typeof result === 'object' && rand() < 0.5 ? JSON.stringify(result) : result
  }
}

describe('delegate rows agree with the original joins', () => {
  it('for 5,000 generated calls, each joined again after one child reports', () => {
    let joined = 0

    for (let seed = 1; seed <= 5_000; seed += 1) {
      const { args, callId, live, outcomes, result } = scenario(seed)
      const called = delegateRowsFromCall(args, result, callId)
      expect({ rows: called, seed }).toEqual({ rows: originalRows(args, result, callId), seed })

      for (const children of [live, live.map((child, index) => (index === seed % live.length ? { ...child, status: 'failed' as const } : child))]) {
        const merged = mergeDelegateRows(called, children, callId)
        const expected = originalMerge(called, children, callId)
        joined += merged.filter((row, index) => row !== called[index]).length

        expect({ rows: merged, seed }).toEqual({ rows: expected, seed })
        expect({ rows: applyDelegationOutcomes(merged, outcomes), seed }).toEqual({
          rows: originalOutcomes(expected, outcomes),
          seed
        })
      }
    }

    // The generator really exercises the joins.
    expect(joined).toBeGreaterThan(5_000)
  })

  it('parses a string result once', () => {
    const result = JSON.stringify({ delegation_id: 'del-1', goals: ['a', 'b'], status: 'dispatched' })
    const parse = vi.spyOn(JSON, 'parse')

    try {
      delegateRowsFromCall({ tasks: [{ goal: 'a' }, { goal: 'b' }] }, result, 'call')
      expect(parse.mock.calls.filter(([text]) => text === result)).toHaveLength(1)
    } finally {
      parse.mockRestore()
    }
  })

  it('keeps the row of every child that did not report', () => {
    const goals = Array.from({ length: 40 }, (_, index) => `Task ${index}`)
    const called = delegateRowsFromCall({}, { delegation_id: 'del-1', goals, status: 'dispatched' }, 'call')

    const live = goals.map((goal, taskIndex): SettledSubagentOutcome => ({
      delegationId: 'del-1',
      goal,
      id: `sub-${taskIndex}`,
      parentId: null,
      startedAt: 0,
      status: 'running',
      stream: [],
      taskIndex,
      updatedAt: 0
    }))

    const before = mergeDelegateRows(called, live, 'call')
    const after = mergeDelegateRows(called, live.with(3, { ...live[3], status: 'completed' }), 'call')

    expect(after[3].status).toBe('completed')
    expect(after.flatMap((row, index) => (row === before[index] ? [] : [index]))).toEqual([3])
  })
})
