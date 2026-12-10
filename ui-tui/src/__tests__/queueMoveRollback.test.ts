import { spawn, spawnSync } from 'node:child_process'
import type * as Fs from 'node:fs'
import { existsSync, fsyncSync, linkSync, mkdtempSync, readFileSync, renameSync, rmSync, unlinkSync } from 'node:fs'
import { hostname, tmpdir } from 'node:os'
import { join } from 'node:path'

import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { applyQueuePlan, planQueueSlash } from '../app/queueSlash.js'
import type { SubmissionDestination } from '../app/submissionDestination.js'
import type { QueueItem } from '../hooks/useQueue.js'
import {
  isPendingInputUnsaved,
  journalLockTiming,
  loadPendingInputs,
  markPendingInputUnsaved,
  migratePendingInputs,
  removePendingInput,
  savePendingInput,
  withPendingInputLock
} from '../lib/pendingInputs.js'

// Lets a test fail the Nth save before (renameSync) or after (fsyncSync) its rename publishes the
// record, act on a record or lock read (readFileSync), or fail publishing the lock (linkSync) or
// removing its temporary file (unlinkSync).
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

const real = await vi.importActual<typeof Fs>('node:fs')
let destination: SubmissionDestination

beforeEach(() => {
  const home = mkdtempSync(join(tmpdir(), 'ink-queue-move-'))
  destination = Object.freeze({ profile: 'default', profileHome: home, sid: 'live', storedSid: null })
})

const timing = { ...journalLockTiming }

afterEach(() => {
  vi.mocked(renameSync).mockReset().mockImplementation(real.renameSync)
  vi.mocked(fsyncSync).mockReset().mockImplementation(real.fsyncSync)
  vi.mocked(linkSync).mockReset().mockImplementation(real.linkSync)
  vi.mocked(readFileSync).mockReset().mockImplementation(real.readFileSync)
  vi.mocked(unlinkSync).mockReset().mockImplementation(real.unlinkSync)
  Object.assign(journalLockTiming, timing)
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

// ── the journal lock, against another TUI client in a separate process ──────────────────────────

const journal = () => join(destination.profileHome, 'tui-pending-inputs')
const lockFile = () => join(journal(), '.lock')
const recordPath = (item: QueueItem) => join(journal(), `${item.submissionId}.json`)
const sleep = (ms: number) => Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, ms)

// Another TUI process removes the record with this text (its /queue rm or send), or edits it to
// `<text>2` (/queue edit). Called from inside this client's write, it returns once that write
// finished or, while this client's lock keeps it waiting, after `patience` ms; `exited` settles
// when the other process exits.
const otherClient = (action: 'edit' | 'remove', text: string, patience = 500) => {
  const scratch = mkdtempSync(join(tmpdir(), 'ink-queue-client-'))
  const [ready, done] = [join(scratch, 'ready'), join(scratch, 'done')]

  const child = spawn(
    process.execPath,
    [
      '--import',
      'tsx',
      '--input-type=module',
      '-e',
      `
    import { writeFileSync } from 'node:fs';
    import { loadPendingInputs, removePendingInput, savePendingInput } from './src/lib/pendingInputs.ts';
    const item = loadPendingInputs(JSON.parse(process.env.DESTINATION)).find(row => row.text === process.env.TEXT);
    writeFileSync(process.env.READY, '');
    if (process.env.ACTION === 'remove') removePendingInput(item);
    else savePendingInput({ ...item, display: item.text + '2', text: item.text + '2' });
    writeFileSync(process.env.DONE, '');
  `
    ],
    {
      cwd: process.cwd(),
      env: { ...process.env, ACTION: action, DESTINATION: JSON.stringify(destination), DONE: done, READY: ready, TEXT: text },
      stdio: ['ignore', 'ignore', 'pipe']
    }
  )

  let stderr = ''
  child.stderr.on('data', chunk => (stderr += chunk))
  const exited = new Promise<string>(resolve =>
    child.on('exit', code => resolve(code === 0 ? 'ok' : `exit ${code}: ${stderr}`))
  )

  for (const deadline = Date.now() + 30_000; !existsSync(ready) && child.exitCode === null;) {
    if (Date.now() > deadline) {
      throw new Error('the other client never started')
    }

    sleep(5)
  }

  for (const deadline = Date.now() + patience; !existsSync(done) && Date.now() < deadline;) {
    sleep(5)
  }

  return { exited, finishedMeanwhile: existsSync(done) }
}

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

it('a resume migration does not save back a record another client removes meanwhile', async () => {
  const items = saved('A', 'B', 'C')
  let other: ReturnType<typeof otherClient> | undefined
  afterRead(items[2]!, 1, () => (other = otherClient('remove', 'C'))) // the migration's load

  migratePendingInputs(destination, 'next')

  expect(await other?.exited).toBe('ok')
  expect(loadPendingInputs({ ...destination, sid: 'next' }).map(item => item.text)).toEqual(['A', 'B'])
  expect(other?.finishedMeanwhile).toBe(false) // it waited for this client's lock
}, 60_000)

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

const holdLock = (owner: { at?: number; host?: string; pid?: number; token?: string }) => {
  real.mkdirSync(journal(), { recursive: true })
  real.writeFileSync(
    lockFile(),
    JSON.stringify({ at: Date.now(), host: hostname(), pid: process.pid, token: 'other', ...owner })
  )
}

it('releases the lock after every write and leaves it out of a load', () => {
  const [a] = saved('A', 'B')
  expect(existsSync(lockFile())).toBe(false)

  removePendingInput(a!)
  expect(existsSync(lockFile())).toBe(false)

  holdLock({})
  real.writeFileSync(`${lockFile()}.break`, '')
  real.writeFileSync(`${lockFile()}.${crypto.randomUUID()}.tmp`, '{}')
  expect(onDisk()).toEqual(['B'])
})

it('is reentrant within a process', () => {
  const [a, b] = saved('A', 'B')

  withPendingInputLock(destination.profileHome, () => {
    expect(existsSync(lockFile())).toBe(true)
    savePendingInput({ ...a!, text: 'A2', display: 'A2' })
    removePendingInput(b!)
  })

  expect(existsSync(lockFile())).toBe(false)
  expect(onDisk()).toEqual(['A2'])
})

it('throws on a lock another live client keeps, leaving the record and the lock alone', () => {
  const [a, b] = saved('A', 'B')
  journalLockTiming.wait = 50
  holdLock({})
  const lock = real.readFileSync(lockFile(), 'utf8')

  expect(() => savePendingInput({ ...a!, text: 'A2', display: 'A2' })).toThrow(/another TUI client is still writing/)
  expect(() => removePendingInput(b!)).toThrow(/another TUI client is still writing/)
  expect(move([a!, b!], '/queue move 2 1')).toMatch(
    /^input not saved: another TUI client is still writing .* — queue kept$/
  )
  expect(onDisk()).toEqual(['A', 'B'])
  expect(real.readFileSync(lockFile(), 'utf8')).toBe(lock)
})

it('takes over a lock whose owner process is gone', () => {
  const [a] = saved('A')
  const { pid } = spawnSync(process.execPath, ['-e', ''])
  holdLock({ pid })

  savePendingInput({ ...a!, text: 'A2', display: 'A2' })

  expect(onDisk()).toEqual(['A2'])
  expect(existsSync(lockFile())).toBe(false)
})

it('takes over a lock older than the stale bound even when its pid is alive', () => {
  const [a] = saved('A')
  holdLock({ at: Date.now() - journalLockTiming.stale - 1 })

  savePendingInput({ ...a!, text: 'A2', display: 'A2' })

  expect(onDisk()).toEqual(['A2'])
  expect(existsSync(lockFile())).toBe(false)
})

const lockText = () => real.readFileSync(lockFile(), 'utf8')
const deadPid = () => spawnSync(process.execPath, ['-e', '']).pid
// The journal directory holds these records and nothing else: no lock, guard or temporary file.
const onlyRecords = (...items: QueueItem[]) =>
  expect(real.readdirSync(journal()).sort()).toEqual(items.map(item => `${item.submissionId}.json`).sort())

// Runs `act` once, just before this client's `nth` read of the lock file.
const beforeLockRead = (nth: number, act: () => void) => {
  let reads = 0

  vi.mocked(readFileSync).mockImplementation(((...args: Parameters<typeof real.readFileSync>) => {
    if (args[0] === lockFile() && ++reads === nth) {
      act()
    }

    return real.readFileSync(...args)
  }) as never)
}

it('leaves the lock another client took over from it in place on release', () => {
  let theirs = ''

  withPendingInputLock(destination.profileHome, () => {
    // This client ran past the stale bound and another took the lock over.
    real.rmSync(lockFile())
    holdLock({ token: 'theirs' })
    theirs = lockText()
  })

  expect(lockText()).toBe(theirs)
})

it('leaves a lock that replaced the stale one it judged before it could break it', () => {
  const [a] = saved('A')
  journalLockTiming.wait = 50
  holdLock({ pid: deadPid() })
  let theirs = ''

  // Read 1 is the staleness check, 2 the breaker's: meanwhile another waiter broke it and took it.
  beforeLockRead(2, () => {
    real.rmSync(lockFile())
    holdLock({ token: 'theirs' })
    theirs = lockText()
  })

  expect(() => savePendingInput({ ...a!, text: 'A2', display: 'A2' })).toThrow(/another TUI client is still writing/)
  expect(onDisk()).toEqual(['A'])
  expect(lockText()).toBe(theirs)
})

it('keeps off a stale lock while another waiter is breaking it', () => {
  const [a] = saved('A')
  journalLockTiming.wait = 50
  holdLock({ pid: deadPid() })
  const stale = lockText()
  real.writeFileSync(`${lockFile()}.break`, '')

  expect(() => savePendingInput({ ...a!, text: 'A2', display: 'A2' })).toThrow(/another TUI client is still writing/)
  expect(onDisk()).toEqual(['A'])
  expect(lockText()).toBe(stale)
  expect(existsSync(`${lockFile()}.break`)).toBe(true)
})

it('leaves a fresh empty lock that replaced the stale empty one it judged', () => {
  const [a] = saved('A')
  journalLockTiming.wait = 50
  // Left by a client that crashed between creating and writing it (the no-hard-link fallback).
  real.writeFileSync(lockFile(), '')
  const old = Date.now() / 1000 - 60
  real.utimesSync(lockFile(), old, old)

  // Before the breaker's read, another waiter broke it and a new owner created it, not yet written.
  beforeLockRead(2, () => {
    real.rmSync(lockFile())
    real.writeFileSync(lockFile(), '')
  })

  expect(() => savePendingInput({ ...a!, text: 'A2', display: 'A2' })).toThrow(/another TUI client is still writing/)
  expect(onDisk()).toEqual(['A'])
  expect(lockText()).toBe('')
})

it('publishes the lock whole: linked in from a file already holding its owner', () => {
  const [a] = saved('A')
  const published: string[] = []

  vi.mocked(linkSync).mockImplementation(((source: string, target: string) => {
    published.push(real.readFileSync(source, 'utf8'))
    real.linkSync(source, target)
  }) as never)

  savePendingInput({ ...a!, text: 'A2', display: 'A2' })

  expect(published).toHaveLength(1)
  expect(JSON.parse(published[0]!)).toMatchObject({ host: hostname(), pid: process.pid, token: expect.any(String) })
  expect(onDisk()).toEqual(['A2'])
  onlyRecords(a!)
})

it('falls back to an exclusive create on a filesystem without hard links', () => {
  const [a] = saved('A')

  vi.mocked(linkSync).mockImplementation(() => {
    throw Object.assign(new Error('operation not permitted'), { code: 'EPERM' })
  })

  savePendingInput({ ...a!, text: 'A2', display: 'A2' })

  expect(onDisk()).toEqual(['A2'])
  onlyRecords(a!)
})

it('throws, leaving no lock or temporary file, when it cannot publish the lock', () => {
  const [a] = saved('A')

  vi.mocked(linkSync).mockImplementation(() => {
    throw Object.assign(new Error('i/o error'), { code: 'EIO' })
  })

  expect(() => savePendingInput({ ...a!, text: 'A2', display: 'A2' })).toThrow(/i\/o error/)
  expect(onDisk()).toEqual(['A'])
  onlyRecords(a!)
})

it('holds and releases the lock when it cannot remove the temporary file it linked from', () => {
  const [a] = saved('A')

  vi.mocked(unlinkSync).mockImplementationOnce(() => {
    throw Object.assign(new Error('permission denied'), { code: 'EACCES' })
  })

  savePendingInput({ ...a!, text: 'A2', display: 'A2' })

  expect(onDisk()).toEqual(['A2'])
  expect(existsSync(lockFile())).toBe(false)
})

it('reports the write\'s own error, not a failed release after it', () => {
  expect(() =>
    withPendingInputLock(destination.profileHome, () => {
      vi.mocked(readFileSync).mockImplementation(() => {
        throw Object.assign(new Error('release read failed'), { code: 'EIO' })
      })

      throw new Error('write failed')
    })
  ).toThrow('write failed')
})
