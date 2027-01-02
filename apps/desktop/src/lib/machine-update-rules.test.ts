import { describe, expect, it } from 'vitest'

import type { UpdateReceiptDetail } from '@/api/system'
import type { ActionStatusResponse, UpdateReceiptSummary } from '@/types/hermes'

import { decideMachineUpdate, type MachineUpdateRun, type MachineUpdateSeen, pollDelayMs } from './machine-update-rules'

const run = (overrides: Partial<MachineUpdateRun> = {}): MachineUpdateRun => ({
  accepted: true,
  actionId: 'a1',
  borrowedReceipt: null,
  connectionId: 'homelab',
  observedMs: 0,
  orphanMs: 0,
  owed: false,
  phase: 'starting',
  reason: null,
  runId: 'r1',
  silentMs: 0,
  startedAt: 1_000,
  step: null,
  targetHash: 't1',
  waitingCount: 0,
  ...overrides
})

const status = (overrides: Partial<ActionStatusResponse> = {}): ActionStatusResponse => ({
  exit_code: null,
  lines: [],
  name: 'hermes-update',
  pid: 1,
  running: true,
  ...overrides
})

const receipt = (overrides: Partial<UpdateReceiptSummary> = {}): UpdateReceiptSummary => ({
  action_id: 'a1',
  finished_at: '2026-12-27T10:05:00Z',
  fleet_states: [],
  outcome: 'success',
  post_sha: null,
  post_version: null,
  pre_sha: null,
  started_at: '2026-12-27T10:00:00Z',
  ...overrides
})

const stages = (...names: string[]): UpdateReceiptDetail => ({
  action_id: 'a1',
  stages: names.map(name => ({ name, outcome: 'success' }))
})

const answered = (
  overrides: Partial<ActionStatusResponse> = {},
  detail: UpdateReceiptDetail | null = null,
  current: boolean | null = null
): MachineUpdateSeen => ({ current, kind: 'status', receipt: detail, status: status(overrides) })

const stopped = { running: false }
const running = receipt({ finished_at: null, outcome: 'running' })
const otherRunning = receipt({ action_id: null, finished_at: null, outcome: 'running', started_at: 'T1' })
const START = '=== hermes-update started 2026-12-27 10:00:00 a1 ==='
const LOCKED = '✗ Another Hermes update is already running (started 1m ago).'
const followup = [{ reason: 'restart the gateway', step: 'gateway' }]
const SILENT: MachineUpdateSeen = { kind: 'unreachable' }

interface Case {
  expected: Partial<MachineUpdateRun>
  from?: Partial<MachineUpdateRun>
  name: string
  seen: MachineUpdateSeen
  watchedMs?: number
}

const CASES: Case[] = [
  // Steps: a receipt stage is recorded when it ends, so the step shown is the one after it.
  { expected: { phase: 'updating', step: null }, name: 'running, no stages', seen: answered() },
  { expected: { step: 1 }, name: 'nothing ended yet', seen: answered({}, stages()) },
  {
    expected: { step: 1 },
    name: 'the machine keeps receipts, and ours is not written yet',
    seen: answered({}, { ...stages('apply', 'deps', 'build'), action_id: 'b2' })
  },
  {
    expected: { step: null },
    name: 'receipts of an older Hermes name no action',
    seen: answered({}, { stages: [] })
  },
  { expected: { step: 2 }, name: 'the snapshot ended', seen: answered({}, stages('plan', 'snapshot')) },
  {
    expected: { step: 3 },
    name: 'a skipped stage counts as ended',
    seen: answered(
      {},
      {
        action_id: 'a1',
        stages: [
          { name: 'plan', outcome: 'success' },
          { name: 'snapshot', outcome: 'skipped' },
          { name: 'apply', outcome: 'success' }
        ]
      }
    )
  },
  { expected: { step: 4 }, name: 'the dependencies ended', seen: answered({}, stages('plan', 'apply', 'deps')) },
  { expected: { step: 5 }, name: 'the build ended', seen: answered({}, stages('apply', 'deps', 'build')) },
  { expected: { step: 4 }, from: { step: 4 }, name: 'a step never goes back', seen: answered({}, stages('plan')) },
  { expected: { step: 4 }, from: { step: 4 }, name: 'an unread receipt keeps the step', seen: answered() },
  {
    expected: { step: 2 },
    from: { step: 2 },
    name: 'another run’s receipt moves nothing',
    seen: answered({}, { ...stages('apply', 'deps', 'build'), action_id: 'b2' })
  },
  // Waiting and cancelling.
  {
    expected: { phase: 'waiting', waitingCount: 3 },
    name: 'waiting for running work',
    seen: answered({ active_work: [{ kind: 'chat' }, { kind: 'cron' }, { kind: 'chat' }], waiting_for_idle: true })
  },
  {
    expected: { phase: 'cancelled' },
    name: 'cancelled',
    seen: answered({ ...stopped, cancelled: true, exit_code: 1 })
  },
  // Our own finished receipt is the proof.
  { expected: { owed: false, phase: 'done' }, name: 'success', seen: answered({ ...stopped, receipt: receipt() }) },
  {
    expected: { phase: 'done' },
    name: 'nothing to update',
    seen: answered({ ...stopped, exit_code: 0, receipt: receipt({ outcome: 'noop' }) })
  },
  {
    expected: { owed: true, phase: 'done' },
    name: 'success with a step left',
    seen: answered({ ...stopped, receipt: receipt({ followups: followup }) })
  },
  {
    expected: { owed: true, phase: 'done' },
    name: 'partial',
    seen: answered({ ...stopped, exit_code: 1, receipt: receipt({ followups: followup, outcome: 'partial' }) })
  },
  ...['failed', 'refused'].map(outcome => ({
    expected: { phase: 'failed', reason: 'exit' } as const,
    name: outcome,
    seen: answered({ ...stopped, receipt: receipt({ outcome }) })
  })),
  {
    expected: { phase: 'failed', reason: 'exit' },
    name: 'interrupted, which has no finish time',
    seen: answered({ ...stopped, receipt: receipt({ finished_at: null, outcome: 'interrupted' }) })
  },
  {
    expected: { phase: 'failed', reason: 'exit' },
    name: 'a failed run answers without an action id',
    seen: answered({ ...stopped, exit_code: 1 })
  },
  {
    expected: { phase: 'unknown', reason: 'superseded' },
    name: 'a different run took over',
    seen: answered({ action_id: 'b2' })
  },
  {
    expected: { phase: 'updating', step: 5 },
    from: { phase: 'updating', step: 5 },
    name: 'exit 0 is not the end while our receipt is open',
    seen: answered({ ...stopped, exit_code: 0, receipt: running })
  },
  {
    expected: { phase: 'updating', step: 3 },
    from: { phase: 'updating', step: 3 },
    name: 'a restarted dashboard that remembers nothing proves nothing',
    seen: answered(stopped)
  },
  {
    expected: { phase: 'unknown', reason: 'timeout' },
    from: { orphanMs: 599_000, phase: 'updating' },
    name: 'our receipt stayed open for 10 minutes with no process',
    seen: answered({ ...stopped, receipt: running }),
    watchedMs: 2_000
  },
  {
    expected: { phase: 'updating', reason: null },
    from: { reason: 'recheck' },
    name: 'looked at again, and it is under way',
    seen: answered()
  },
  // Another update already holds that machine.
  {
    expected: { borrowedReceipt: 'T1', phase: 'updating', step: null },
    name: 'another update holds the machine',
    seen: answered({ ...stopped, exit_code: 2, lines: [START, LOCKED], receipt: otherRunning })
  },
  {
    expected: { borrowedReceipt: null, phase: 'updating' },
    name: 'another update holds the machine, and the receipt is still of the one before it',
    seen: answered({ ...stopped, exit_code: 2, lines: [START, LOCKED], receipt: receipt({ action_id: 'old' }) })
  },
  {
    expected: { phase: 'unknown' },
    from: { orphanMs: 599_000 },
    name: 'the update that held the machine never leaves a receipt',
    seen: answered({ ...stopped, exit_code: 2, lines: [START, LOCKED], receipt: receipt({ action_id: 'old' }) }),
    watchedMs: 2_000
  },
  {
    expected: { phase: 'failed' },
    name: 'that message from an older run',
    seen: answered({ ...stopped, exit_code: 1, lines: [LOCKED, START, 'boom'], receipt: otherRunning })
  },
  {
    expected: { borrowedReceipt: 'T1', phase: 'updating' },
    from: { borrowedReceipt: 'T1', phase: 'updating' },
    name: 'the other update is still going',
    seen: answered({ ...stopped, exit_code: 2, lines: [START, LOCKED], receipt: otherRunning })
  },
  {
    expected: { phase: 'done' },
    from: { borrowedReceipt: 'T1', phase: 'updating' },
    name: 'the other update finished',
    seen: answered({ ...stopped, exit_code: 2, receipt: receipt({ action_id: null, started_at: 'T1' }) })
  },
  // An older Hermes that names no actions.
  {
    expected: { phase: 'done' },
    from: { actionId: null },
    name: 'older Hermes, exit 0',
    seen: answered({ ...stopped, exit_code: 0 })
  },
  {
    expected: { phase: 'done' },
    from: { actionId: null, phase: 'updating' },
    name: 'older Hermes, restarted and up to date',
    seen: answered(stopped, null, true)
  },
  {
    expected: { phase: 'updating' },
    from: { actionId: null, phase: 'updating' },
    name: 'older Hermes, restarted and still behind',
    seen: answered(stopped, null, false)
  },
  // Contact and limits.
  {
    expected: { phase: 'updating', silentMs: 2_000, step: 4 },
    from: { phase: 'updating', step: 4 },
    name: 'out of contact',
    seen: SILENT,
    watchedMs: 2_000
  },
  {
    expected: { silentMs: 0 },
    from: { silentMs: 90_000 },
    name: 'back in contact',
    seen: answered(),
    watchedMs: 2_000
  },
  {
    expected: { phase: 'unknown', reason: 'timeout' },
    from: { phase: 'updating', silentMs: 899_000 },
    name: '15 minutes without contact',
    seen: SILENT,
    watchedMs: 2_000
  },
  {
    expected: { phase: 'unknown', reason: 'timeout' },
    from: { observedMs: 3_599_000, phase: 'updating' },
    name: '60 minutes watched',
    seen: answered(),
    watchedMs: 2_000
  },
  {
    expected: { observedMs: 3_599_000, phase: 'waiting' },
    from: { observedMs: 3_599_000, phase: 'waiting' },
    name: 'waiting never counts towards the limit',
    seen: answered({ waiting_for_idle: true }),
    watchedMs: 60_000
  },
  {
    expected: { phase: 'done' },
    from: { observedMs: 3_599_000, phase: 'updating' },
    name: 'proof beats the limit',
    seen: answered({ ...stopped, receipt: receipt() }),
    watchedMs: 2_000
  },
  { expected: { phase: 'sign-in' }, name: 'the session was rejected', seen: { kind: 'sign-in' } }
]

describe('decideMachineUpdate', () => {
  it.each(CASES)('$name', ({ expected, from, seen, watchedMs = 0 }) => {
    expect(decideMachineUpdate(run(from), seen, watchedMs)).toMatchObject(expected)
  })

  it('leaves a settled run alone', () => {
    const settled = run({ phase: 'done' })

    expect(decideMachineUpdate(settled, SILENT, 9_999_999)).toBe(settled)
  })
})

it('backs off 2, 2, 4, 8, 15, 15 seconds', () => {
  expect([0, 1, 2, 3, 4, 5].map(pollDelayMs)).toEqual([2_000, 2_000, 4_000, 8_000, 15_000, 15_000])
})
