import type * as Fs from 'node:fs'
import { fsyncSync, mkdtempSync, renameSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { applyQueuePlan, planQueueSlash } from '../app/queueSlash.js'
import type { SubmissionDestination } from '../app/submissionDestination.js'
import type { QueueItem } from '../hooks/useQueue.js'
import {
  isPendingInputUnsaved,
  loadPendingInputs,
  markPendingInputUnsaved,
  removePendingInput,
  savePendingInput
} from '../lib/pendingInputs.js'

// Lets a test fail the Nth save before (renameSync) or after (fsyncSync) its rename publishes the record.
vi.mock('node:fs', async importOriginal => {
  const fs = await importOriginal<typeof Fs>()

  return { ...fs, fsyncSync: vi.fn(fs.fsyncSync), renameSync: vi.fn(fs.renameSync) }
})

const real = await vi.importActual<typeof Fs>('node:fs')
let destination: SubmissionDestination

beforeEach(() => {
  const home = mkdtempSync(join(tmpdir(), 'ink-queue-move-'))
  destination = Object.freeze({ profile: 'default', profileHome: home, sid: 'live', storedSid: null })
})

afterEach(() => {
  vi.mocked(renameSync).mockReset().mockImplementation(real.renameSync)
  vi.mocked(fsyncSync).mockReset().mockImplementation(real.fsyncSync)
  rmSync(destination.profileHome, { force: true, recursive: true })
})

const saved = (...texts: string[]) =>
  texts.map((text, index) => {
    const item: QueueItem = { createdAt: 1000 + index, destination, display: text, submissionId: crypto.randomUUID(), text }
    savePendingInput(item)

    return item
  })

// `beforeFailing` runs just before a failing call throws, e.g. another client's write.
const failNth = (step: 'rename' | 'sync', failures: number[], beforeFailing: () => unknown = () => undefined) => {
  let calls = 0
  const fn = step === 'rename' ? renameSync : fsyncSync
  const original = step === 'rename' ? real.renameSync : real.fsyncSync

  vi.mocked(fn).mockClear().mockImplementation(((...args: unknown[]) => {
    calls += 1

    if (failures.includes(calls)) {
      beforeFailing()
      throw new Error(`disk full on call ${calls}`)
    }

    return (original as (...a: unknown[]) => unknown)(...args)
  }) as never)
}

const move = (items: QueueItem[], command: string) => {
  const plan = planQueueSlash(command, command)

  if (plan.kind === 'enqueue') {
    throw new Error(`not a queue management command: ${command}`)
  }

  return applyQueuePlan(plan, { items, refresh: () => undefined, removeAt: () => undefined, rows: items.map(item => item.display) })
}

const onDisk = () => loadPendingInputs(destination).map(item => item.text)

// Another native client's /queue rm (or a send) of the row with this text.
const removeElsewhere = (text: string) =>
  removePendingInput(loadPendingInputs(destination).find(item => item.text === text)!)

it.each([
  ['/queue move 1 3', 'rename', 2], // B saved, C fails: the disk read A, C, B
  ['/queue move 3 1', 'rename', 3], // C and A saved, B fails: the disk read B, C, A
  // A's rename published, then its directory sync failed (Windows skips that sync)
  ...(process.platform === 'win32' ? [] : [['/queue move 3 1', 'sync', 2] as const])
] as const)('a failed %s (%s on save %i) leaves disk and memory in the old order', (command, step, nth) => {
  const items = saved('A', 'B', 'C')
  const stamps = items.map(item => item.createdAt)
  failNth(step, [nth])

  expect(move(items, command)).toBe(`input not saved: disk full on call ${nth} — queue kept`)

  expect(items.map(item => item.text)).toEqual(['A', 'B', 'C'])
  expect(items.map(item => item.createdAt)).toEqual(stamps)
  expect(onDisk()).toEqual(['A', 'B', 'C'])
})

it('says the saved order was not restored when the rollback cannot save either', () => {
  const items = saved('A', 'B', 'C')
  failNth('rename', [3, 4]) // B fails, then rolling A back fails too

  expect(move(items, '/queue move 3 1')).toBe(
    'input not saved: disk full on call 3 — queue kept here, but its saved order could not be restored'
  )
  expect(items.map(item => item.text)).toEqual(['A', 'B', 'C'])
})

it.skipIf(process.platform === 'win32')('still rolls back the other records when one rollback save fails', () => {
  const items = saved('A', 'B', 'C')
  failNth('sync', [3]) // B's restamp published, then its directory sync failed
  failNth('rename', [5]) // rolling A back fails; C and B roll back after it

  expect(move(items, '/queue move 3 1')).toMatch(/could not be restored$/)

  const stamps = Object.fromEntries(loadPendingInputs(destination).map(item => [item.text, item.createdAt]))
  expect(stamps.B).toBe(1001)
  expect(stamps.C).toBe(1002)
})

it('rolls back without publishing a row whose own save never landed', () => {
  const [a, b] = saved('A', 'B')
  const typed: QueueItem = { createdAt: 1002, destination, display: 'C', submissionId: crypto.randomUUID(), text: 'C' }
  markPendingInputUnsaved(typed.submissionId)
  const items = [a!, b!, typed]
  failNth('rename', [1]) // the first restamp save (C's) fails before its rename

  expect(move(items, '/queue move 3 1')).toMatch(/— queue kept$/)

  expect(isPendingInputUnsaved(typed.submissionId)).toBe(true)
  expect(onDisk()).toEqual(['A', 'B'])
  expect(vi.mocked(renameSync)).toHaveBeenCalledTimes(1)
})

it('keeps the saved order from a second client when a stale client fails to move', () => {
  const items = saved('A', 'B', 'C')
  const other = loadPendingInputs(destination)
  expect(move(other, '/queue move 3 1')).toBe('Moved queue item 3 to 1.')
  expect(onDisk()).toEqual(['C', 'A', 'B'])
  failNth('rename', [2])

  expect(move(items, '/queue move 2 1')).toMatch(/queue kept$/)
  expect(items.map(item => item.text)).toEqual(['A', 'B', 'C'])
  expect(onDisk()).toEqual(['C', 'A', 'B'])
})

it('leaves a record another client removed after this move saved it', () => {
  const items = saved('A', 'B', 'C')
  failNth('rename', [3], () => removeElsewhere('C')) // C and A saved, C removed elsewhere, B fails

  expect(move(items, '/queue move 3 1')).toMatch(/— queue kept$/)
  expect(onDisk()).toEqual(['A', 'B'])
})

// Another client's save of the row with this text, after loading what this move saved.
const saveElsewhere = (text: string, change: Partial<QueueItem>) => {
  const item = loadPendingInputs(destination).find(row => row.text === text)!
  savePendingInput({ ...item, ...change })
}

it('leaves a record another client restamped after this move saved it', () => {
  const items = saved('A', 'B', 'C')
  failNth('rename', [3], () => saveElsewhere('C', { createdAt: 5000, display: 'C2', text: 'C2' }))

  expect(move(items, '/queue move 3 1')).toMatch(/— queue kept$/)
  expect(onDisk()).toEqual(['A', 'B', 'C2'])
})

it('leaves a record another client edited, keeping this move\'s stamp, after this move saved it', () => {
  const items = saved('A', 'B', 'C')
  failNth('rename', [3], () => saveElsewhere('C', { display: 'C2', text: 'C2' })) // /queue edit keeps createdAt

  expect(move(items, '/queue move 3 1')).toMatch(/— queue kept$/)
  expect(onDisk()).toEqual(['A', 'B', 'C2'])
})

it('leaves a record another client started sending after this move saved it', () => {
  const items = saved('A', 'B', 'C')
  let stamp: number | undefined
  failNth('rename', [3], () => {
    stamp = loadPendingInputs(destination).find(row => row.text === 'C')!.createdAt
    saveElsewhere('C', { inFlight: true }) // a send keeps createdAt and saves attempted
  })

  expect(move(items, '/queue move 3 1')).toMatch(/— queue kept$/)
  const c = loadPendingInputs(destination).find(row => row.text === 'C')!
  expect(c.failed).toBe(true)
  expect(c.createdAt).toBe(stamp)
})

it('says the saved order was not restored when a saved record has no live session to write it back to', () => {
  const items = saved('A', 'B', 'C')
  const path = join(destination.profileHome, 'tui-pending-inputs', `${items[2]!.submissionId}.json`)
  const detached = { ...destination, sid: null }
  real.writeFileSync(path, JSON.stringify({ ...JSON.parse(real.readFileSync(path, 'utf8')), destination: detached, ownerDestination: detached }))
  failNth('rename', [3]) // C and A saved, B fails; C's old record cannot be saved back

  expect(move(items, '/queue move 3 1')).toMatch(/could not be restored$/)
})

it('removes again a row another client had removed before this move saved it', () => {
  const items = saved('A', 'B', 'C')
  removeElsewhere('B')
  failNth('rename', [3]) // B and C saved, A fails

  expect(move(items, '/queue move 1 3')).toMatch(/— queue kept$/)
  expect(onDisk()).toEqual(['A', 'C'])
})

it.skipIf(process.platform === 'win32')('rolls an unsaved row back to memory-only', () => {
  const [a, b] = saved('A', 'B')
  const typed: QueueItem = { createdAt: 1002, destination, display: 'C', submissionId: crypto.randomUUID(), text: 'C' }
  markPendingInputUnsaved(typed.submissionId)
  failNth('sync', [1]) // C's restamp published, then its directory sync failed

  expect(move([a!, b!, typed], '/queue move 3 1')).toMatch(/— queue kept$/)
  expect(isPendingInputUnsaved(typed.submissionId)).toBe(true)
  expect(onDisk()).toEqual(['A', 'B'])
})

it('keeps a successful move', () => {
  const items = saved('A', 'B', 'C')

  expect(move(items, '/queue move 3 1')).toBe('Moved queue item 3 to 1.')
  expect(items.map(item => item.text)).toEqual(['C', 'A', 'B'])
  expect(onDisk()).toEqual(['C', 'A', 'B'])
})
