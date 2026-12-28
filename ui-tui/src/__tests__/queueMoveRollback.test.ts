import type * as Fs from 'node:fs'
import { fsyncSync, linkSync, readFileSync, renameSync } from 'node:fs'
import { join } from 'node:path'

import { expect, it, vi } from 'vitest'

import type { QueueItem } from '../hooks/useQueue.js'
import {
  directory,
  isPendingInputUnsaved,
  journalLockTiming,
  loadPendingInputs,
  markPendingInputUnsaved,
  migratePendingInputs,
  removePendingInput,
  savePendingInput,
  withPendingInputLocks
} from '../lib/pendingInputs.js'

import {
  destination,
  holdLock,
  journal,
  lockFile,
  move,
  onDisk,
  otherClient,
  otherMover,
  real,
  saved,
  setUpPendingInputHome
} from './helpers/pendingInputFixtures.js'

// Every test's fixtures reset these five spies (helpers/pendingInputFixtures.ts). Here a test fails the Nth save
// before (renameSync) or after (fsyncSync) its rename publishes the record, or acts on a record read
// (readFileSync).
vi.mock('node:fs', async importOriginal => {
  const fs = await importOriginal<typeof Fs>()

  return {
    ...fs,
    fsyncSync: vi.fn(fs.fsyncSync),
    linkSync: vi.fn(fs.linkSync),
    readFileSync: vi.fn(fs.readFileSync),
    renameSync: vi.fn(fs.renameSync),
    unlinkSync: vi.fn(fs.unlinkSync)
  }
})

setUpPendingInputHome()

// `beforeFailing` runs just before a failing call throws, e.g. another client's write.
const failNth = (step: 'rename' | 'sync', failures: number[], beforeFailing: () => unknown = () => undefined) => {
  let calls = 0
  const fn = step === 'rename' ? renameSync : fsyncSync
  const original = step === 'rename' ? real.renameSync : real.fsyncSync

  vi.mocked(fn)
    .mockClear()
    .mockImplementation(((...args: unknown[]) => {
      calls += 1

      if (failures.includes(calls)) {
        beforeFailing()
        throw new Error(`disk full on call ${calls}`)
      }

      return (original as (...a: unknown[]) => unknown)(...args)
    }) as never)
}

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

it("leaves a record another client edited, keeping this move's stamp, after this move saved it", () => {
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
  real.writeFileSync(
    path,
    JSON.stringify({
      ...JSON.parse(real.readFileSync(path, 'utf8')),
      destination: detached,
      ownerDestination: detached
    })
  )
  failNth('rename', [3]) // C and A saved, B fails; C's old record cannot be saved back

  expect(move(items, '/queue move 3 1')).toMatch(/could not be restored$/)
})

it('a failed move leaves removed a row another client had removed before it', () => {
  const items = saved('A', 'B', 'C')
  removeElsewhere('B')
  failNth('rename', [2]) // B not saved back, C saved, A fails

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

// ── /queue move and resume migrations, against another TUI client in a separate process ─────────

const recordPath = (item: QueueItem) => join(journal(), `${item.submissionId}.json`)

// Runs `act` once, just after this client's `nth` read of `item`'s record.
const afterRead = (item: QueueItem, nth: number, act: () => void) => {
  let reads = 0

  vi.mocked(readFileSync).mockImplementation(((...args: Parameters<typeof real.readFileSync>) => {
    const result = real.readFileSync(...args)

    if (args[0] === recordPath(item) && ++reads === nth) {
      act()
    }

    return result
  }) as never)
}

// Mark S.'s regression (r4872916893): another client removes C after the rollback's exact-match
// check, before its restore is published. The restore runs first and the removal after it.
it.each([
  ['just after the rollback reads C', 'read'],
  ['while the rollback publishes C', 'rename']
] as const)(
  'a rollback does not resurrect C another client removes %s',
  async (_, when) => {
    const items = saved('A', 'B', 'C')
    let other: ReturnType<typeof otherClient> | undefined

    if (when === 'read') {
      afterRead(items[2]!, 2, () => (other = otherClient('remove', 'C'))) // read 1 is restamp's, 2 the rollback's check
    }

    // C and A saved, B fails
    vi.mocked(renameSync)
      .mockClear()
      .mockImplementation(((source: string, target: string) => {
        const calls = vi.mocked(renameSync).mock.calls.length

        if (calls === 3) {
          throw new Error('disk full')
        }

        if (calls === 4 && when === 'rename') {
          other = otherClient('remove', 'C') // rolling C back
        }

        real.renameSync(source, target)
      }) as never)

    expect(move(items, '/queue move 3 1')).toMatch(/queue kept$/)
    expect(await other?.exited).toBe('ok')
    expect(onDisk()).toEqual(['A', 'B'])
    expect(other?.finishedMeanwhile).toBe(false) // it waited for this client's lock
  },
  60_000
)

// A migration locks one row at a time: read 1 of C is the unlocked load, read 2 its locked re-read.
it.each([
  ['after the load, not waiting', 1, true],
  ['while C migrates, waiting for its lock', 2, false]
] as const)(
  'a resume migration does not save back a record another client removes %s',
  async (_, nth, finishedMeanwhile) => {
    const items = saved('A', 'B', 'C')
    let other: ReturnType<typeof otherClient> | undefined
    afterRead(items[2]!, nth, () => (other = otherClient('remove', 'C')))

    migratePendingInputs(destination, 'next')

    expect(await other?.exited).toBe('ok')
    expect(loadPendingInputs({ ...destination, sid: 'next' }).map(item => item.text)).toEqual(['A', 'B'])
    expect(other?.finishedMeanwhile).toBe(finishedMeanwhile)
  },
  60_000
)

it('a resume migration carries over an edit another client saves after its load', async () => {
  const items = saved('A', 'B', 'C')
  let other: ReturnType<typeof otherClient> | undefined
  afterRead(items[2]!, 1, () => (other = otherClient('edit', 'C'))) // the migration's load

  migratePendingInputs(destination, 'next')

  expect(await other?.exited).toBe('ok')
  expect(loadPendingInputs({ ...destination, sid: 'next' }).map(item => item.text)).toEqual(['A', 'B', 'C2'])
  expect(onDisk()).toEqual([])
}, 60_000)

it('a resume migration leaves a row another client migrated after its load with that client', () => {
  const items = saved('A', 'B', 'C')

  afterRead(items[2]!, 1, () => {
    // Another client resumed the same session first and moved C to its own successor.
    const record = JSON.parse(real.readFileSync(recordPath(items[2]!), 'utf8'))
    const theirs = { ...destination, sid: 'theirs' }
    real.writeFileSync(
      recordPath(items[2]!),
      JSON.stringify({ ...record, destination: theirs, ownerDestination: theirs })
    )
  })

  migratePendingInputs(destination, 'next')

  expect(loadPendingInputs({ ...destination, sid: 'next' }).map(item => item.text)).toEqual(['A', 'B'])
  expect(loadPendingInputs({ ...destination, sid: 'theirs' }).map(item => item.text)).toEqual(['C'])
})

it('a move does not overwrite an edit another client saves after the move read the record', async () => {
  const items = saved('A', 'B', 'C')
  let other: ReturnType<typeof otherClient> | undefined
  afterRead(items[2]!, 1, () => (other = otherClient('edit', 'C'))) // restamp's read of C
  failNth('rename', [3]) // C and A saved, B fails

  expect(move(items, '/queue move 3 1')).toMatch(/queue kept$/)
  expect(await other?.exited).toBe('ok')
  expect(onDisk()).toEqual(['A', 'B', 'C2'])
  expect(other?.finishedMeanwhile).toBe(false) // it waited for this client's lock
}, 60_000)

// Covers the restamp's skip: a row another client removed (/queue rm or a send) before this move
// stays removed after the move succeeds. Bear H.'s finding 4 (review 6286623517).
it('a successful move does not bring back a row another client removed before it', async () => {
  const items = saved('A', 'B', 'C')
  expect(await otherClient('remove', 'B').exited).toBe('ok')

  expect(move(items, '/queue move 3 1')).toBe('Moved queue item 3 to 1.')
  expect(onDisk()).toEqual(['C', 'A'])
}, 60_000)

// Covers the move-wide hold failing to start: nothing was saved, so the move says the queue was kept.
it('keeps the queue when another client holds the journal lock for the whole wait', () => {
  const items = saved('A', 'B', 'C')
  journalLockTiming.wait = 50
  holdLock({})

  expect(move(items, '/queue move 3 1')).toMatch(/another TUI client is still writing .* — queue kept$/)
  expect(items.map(item => item.text)).toEqual(['A', 'B', 'C'])
  real.rmSync(lockFile())
  expect(onDisk()).toEqual(['A', 'B', 'C'])
})

// Covers the skip's exception: a row kept in memory only has no record yet and is still saved.
it('a successful move still saves a row kept in memory only', () => {
  const [a, b] = saved('A', 'B')
  const typed: QueueItem = { createdAt: 1002, destination, display: 'C', submissionId: crypto.randomUUID(), text: 'C' }
  markPendingInputUnsaved(typed.submissionId)

  expect(move([a!, b!, typed], '/queue move 3 1')).toBe('Moved queue item 3 to 1.')
  expect(isPendingInputUnsaved(typed.submissionId)).toBe(false)
  expect(onDisk()).toEqual(['C', 'A', 'B'])
})

// Covers the move-wide hold: two clients run the same move at once and both fail on D, and the
// saved order stays as it was. Bear H.'s finding 3 (review 6286623517). The other client starts
// once this one has saved C, A and B and holds no lock, or, when this one holds a lock across its
// whole move, while it fails on D; it stops before its own D save and goes on after this one has
// rolled back.
it('two overlapping moves that both fail leave the saved order as it was', async () => {
  const items = saved('A', 'B', 'C', 'D')
  const other = otherMover('/queue move 3 1', 4, 3) // C, A, B saved, D fails; it waits before its 4th lock
  let state: string | undefined

  const startOther = (ms: number) => {
    if (state === undefined) {
      other.start()
      state = other.waitFor(ms)
    }
  }

  let locks = 0
  vi.mocked(linkSync).mockImplementation(((from: string, to: string) => {
    if (to === lockFile() && locks === 3) {
      startOther(30_000) // between C, A and B's locks and D's
    }

    real.linkSync(from, to)

    if (to === lockFile()) {
      locks += 1
    }
  }) as never)
  failNth('rename', [4], () => startOther(500))

  expect(move(items, '/queue move 3 1')).toMatch(/— queue kept$/)
  other.go()
  expect(await other.exited).toMatch(/— queue kept$/)
  expect(onDisk()).toEqual(['A', 'B', 'C', 'D'])
}, 60_000)

// Covers withPendingInputLocks, the move-wide hold: one lock per journal directory, taken in
// directory order, all held while it runs.
it('a move-wide hold takes one journal lock per journal directory, in directory order', () => {
  const home = destination.profileHome
  const other = join(home, 'z') // its journal directory sorts after this home's
  const lock = (profileHome: string) => join(directory(profileHome), '.lock')
  const taken: string[] = []

  vi.mocked(linkSync).mockImplementation(((from: string, to: string) => {
    if (to.endsWith('.lock')) {
      taken.push(to)
    }

    real.linkSync(from, to)
  }) as never)
  vi.stubEnv('HERMES_HOME', home)

  try {
    // `other` comes first and sorts before undefined as a raw home, but its directory sorts after
    // the default home's. Only undefined supplies the default home; `other` is spelled twice, and
    // its two spellings are one lock.
    const held = withPendingInputLocks([other, undefined, `${other}/`], () =>
      [lock(home), lock(other)].map(path => real.existsSync(path))
    )

    expect(held).toEqual([true, true])
  } finally {
    vi.unstubAllEnvs()
  }

  expect(taken).toEqual([lock(home), lock(other)])
  expect([lock(home), lock(other)].map(path => real.existsSync(path))).toEqual([false, false])
})
