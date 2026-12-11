import type * as ChildProcess from 'node:child_process'
import { spawn, spawnSync } from 'node:child_process'
import type * as Fs from 'node:fs'
import { existsSync, fsyncSync, linkSync, mkdtempSync, readFileSync, renameSync, rmSync, unlinkSync } from 'node:fs'
import { hostname, tmpdir } from 'node:os'
import { join } from 'node:path'
import { threadId } from 'node:worker_threads'

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { applyQueuePlan, planQueueSlash } from '../app/queueSlash.js'
import type { SubmissionDestination } from '../app/submissionDestination.js'
import type { QueueItem } from '../hooks/useQueue.js'
import {
  isPendingInputUnsaved,
  journalLockTiming,
  loadPendingInputs,
  markPendingInputUnsaved,
  migratePendingInputs,
  processStartedAt,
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

// Lets a test answer the start-time query of macOS (ps) and Windows (PowerShell).
vi.mock('node:child_process', async importOriginal => {
  const childProcess = await importOriginal<typeof ChildProcess>()

  return { ...childProcess, spawnSync: vi.fn(childProcess.spawnSync) }
})

const real = await vi.importActual<typeof Fs>('node:fs')
const realChild = await vi.importActual<typeof ChildProcess>('node:child_process')
const platform = Object.getOwnPropertyDescriptor(process, 'platform')!
let destination: SubmissionDestination

beforeEach(() => {
  const home = mkdtempSync(join(tmpdir(), 'ink-queue-move-'))
  destination = Object.freeze({ profile: 'default', profileHome: home, sid: 'live', storedSid: null })
})

const timing = { ...journalLockTiming }
// Start-time queries answered by answerStartTime since the last answer or test.
let answered = 0

afterEach(() => {
  vi.mocked(renameSync).mockReset().mockImplementation(real.renameSync)
  vi.mocked(fsyncSync).mockReset().mockImplementation(real.fsyncSync)
  vi.mocked(linkSync).mockReset().mockImplementation(real.linkSync)
  vi.mocked(readFileSync).mockReset().mockImplementation(real.readFileSync)
  vi.mocked(unlinkSync).mockReset().mockImplementation(real.unlinkSync)
  vi.mocked(spawnSync).mockReset().mockImplementation(realChild.spawnSync)
  answered = 0
  vi.restoreAllMocks() // process.kill
  Object.defineProperty(process, 'platform', platform)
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
// when the other process exits. `timing` overrides its journalLockTiming.
const otherClient = (
  action: 'edit' | 'remove',
  text: string,
  patience = 500,
  timing: Partial<typeof journalLockTiming> = {}
) => {
  const scratch = mkdtempSync(join(destination.profileHome, 'client-'))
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
    import { journalLockTiming, loadPendingInputs, removePendingInput, savePendingInput } from './src/lib/pendingInputs.ts';
    Object.assign(journalLockTiming, JSON.parse(process.env.TIMING));
    const item = loadPendingInputs(JSON.parse(process.env.DESTINATION)).find(row => row.text === process.env.TEXT);
    writeFileSync(process.env.READY, '');
    if (process.env.ACTION === 'remove') removePendingInput(item);
    else savePendingInput({ ...item, display: item.text + '2', text: item.text + '2' });
    writeFileSync(process.env.DONE, '');
  `
    ],
    {
      cwd: process.cwd(),
      env: {
        ...process.env,
        ACTION: action,
        DESTINATION: JSON.stringify(destination),
        DONE: done,
        READY: ready,
        TEXT: text,
        TIMING: JSON.stringify(timing)
      },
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

// Another live client's lock by default: this process's pid, live on every platform, under a
// thread id that is not this one, so it is not this process's own leftover either.
const holdLock = (owner: { at?: number; host?: string; pid?: number; thread?: number; token?: string }) => {
  real.mkdirSync(journal(), { recursive: true })
  real.writeFileSync(
    lockFile(),
    JSON.stringify({ at: Date.now(), host: hostname(), pid: process.pid, thread: threadId + 1000, token: 'other', ...owner })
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

it.skipIf(process.platform !== 'linux')('never takes over a lock from a live owner on this host, however old', () => {
  const [a] = saved('A')
  journalLockTiming.wait = 50
  // Past the stale bound (zero here: this process may be younger than the real one), taken once
  // the holder (this process) had started, so its start time shows the pid was not reused.
  journalLockTiming.stale = 0
  holdLock({ at: performance.timeOrigin })
  const lock = lockText()

  expect(() => savePendingInput({ ...a!, text: 'A2', display: 'A2' })).toThrow(/another TUI client is still writing/)
  expect(onDisk()).toEqual(['A'])
  expect(lockText()).toBe(lock)
})

it('keeps its lock past the stale bound while another client waits, and its write lands', async () => {
  const [a] = saved('A', 'B')
  let other: ReturnType<typeof otherClient> | undefined

  withPendingInputLock(destination.profileHome, () => {
    // The other client treats any lock as past the stale bound, and gives up soon.
    other = otherClient('remove', 'B', 1_500, { stale: 0, wait: 300 })
    savePendingInput({ ...a!, text: 'A2', display: 'A2' })
  })

  expect(await other?.exited).toMatch(/another TUI client is still writing/)
  expect(onDisk()).toEqual(['A2', 'B'])
}, 60_000)

it.skipIf(process.platform !== 'linux')('takes over a lock whose pid now runs a process started after it', () => {
  const [a] = saved('A')
  const reused = spawn(process.execPath, ['-e', 'setTimeout(() => {}, 60_000)'])

  try {
    holdLock({ at: Date.now() - 60_000, pid: reused.pid })

    savePendingInput({ ...a!, text: 'A2', display: 'A2' })

    expect(onDisk()).toEqual(['A2'])
    expect(existsSync(lockFile())).toBe(false)
  } finally {
    reused.kill()
  }
})

// The command name sits in parentheses and may itself hold ') ': the fields start after the last ')'.
it.skipIf(process.platform !== 'linux')('reads the start time past a command name holding ") "', () => {
  const [a] = saved('A')
  const boot = Number(/^btime (\d+)$/m.exec(real.readFileSync('/proc/stat', 'utf8'))?.[1])
  // Started now, after the lock below: the holder's pid has been reused.
  const ticks = Math.round((Date.now() / 1000 - boot) * 100)
  const stat = `${process.pid} (x) 1 2 3) S ${Array(18).fill(0).join(' ')} ${ticks} 0 0\n`

  vi.mocked(readFileSync).mockImplementation(((...args: Parameters<typeof real.readFileSync>) =>
    args[0] === `/proc/${process.pid}/stat` ? stat : real.readFileSync(...args)) as never)
  journalLockTiming.wait = 50
  holdLock({ at: Date.now() - 60_000 })

  savePendingInput({ ...a!, text: 'A2', display: 'A2' })

  expect(onDisk()).toEqual(['A2'])
  expect(existsSync(lockFile())).toBe(false)
})

const asPlatform = (name: NodeJS.Platform) => Object.defineProperty(process, 'platform', { ...platform, value: name })
const days = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat']
const months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

// What `ps -o lstart=` (LC_ALL=C, TZ=UTC) or PowerShell's CreationDate.ToString('o') prints for `ms`.
const startOutput = (name: 'darwin' | 'win32', ms: number) => {
  const d = new Date(ms)

  return name === 'win32'
    ? `${d.toISOString().slice(0, -1)}0000Z\r\n`
    : `${days[d.getUTCDay()]} ${months[d.getUTCMonth()]} ${String(d.getUTCDate()).padStart(2)} ${d.toISOString().slice(11, 19)} ${d.getUTCFullYear()}\n`
}

const startCommand = { darwin: 'ps', win32: 'powershell.exe' } as const

// Answers the start-time command with `stdout` (or fails it); every other spawnSync runs for real.
// `answered` counts the answers (see afterEach), so a test can check no start-time query ran for real.
const answerStartTime = (name: 'darwin' | 'win32', stdout: string | Error) => {
  answered = 0
  vi.mocked(spawnSync).mockImplementation(((command: string, ...rest: unknown[]) => {
    if (command !== startCommand[name]) {
      return (realChild.spawnSync as (...a: unknown[]) => unknown)(command, ...rest)
    }

    answered += 1

    return stdout instanceof Error
      ? { error: stdout, output: [], pid: 0, signal: null, status: null, stderr: '', stdout: '' }
      : { output: [], pid: 4242, signal: null, status: 0, stderr: '', stdout }
  }) as never)
}

const startQueries = (name: 'darwin' | 'win32') =>
  vi.mocked(spawnSync).mock.calls.filter(([command]) => command === startCommand[name])

it('parses the start time ps (macOS) and PowerShell (Windows) print', () => {
  asPlatform('darwin')
  answerStartTime('darwin', 'Thu Dec 10 23:37:14 2026\n')
  expect(processStartedAt(4242)).toBe(Date.UTC(2026, 11, 10, 23, 37, 14))
  expect(startQueries('darwin')[0]).toEqual([
    'ps',
    ['-o', 'lstart=', '-p', '4242'],
    expect.objectContaining({ env: expect.objectContaining({ LC_ALL: 'C', TZ: 'UTC' }) })
  ])
  answerStartTime('darwin', 'Thu Dec  3 01:02:03 2026\n')
  expect(processStartedAt(4242)).toBe(Date.UTC(2026, 11, 3, 1, 2, 3))
  answerStartTime('darwin', '')
  expect(processStartedAt(4242)).toBeUndefined()

  asPlatform('win32')
  answerStartTime('win32', '2026-12-10T23:37:14.1234567Z\r\n')
  expect(processStartedAt(4242)).toBe(Date.UTC(2026, 11, 10, 23, 37, 14, 123))
  expect(startQueries('win32')[0]?.[1]).toEqual([
    '-NoProfile',
    '-NonInteractive',
    '-Command',
    "(Get-CimInstance Win32_Process -Filter 'ProcessId=4242').CreationDate.ToUniversalTime().ToString('o')"
  ])
  expect(startQueries('win32')[0]?.[2]).toEqual(expect.objectContaining({ timeout: 5_000 }))
  // No process with that pid: PowerShell prints nothing.
  answerStartTime('win32', '')
  expect(processStartedAt(4242)).toBeUndefined()
  answerStartTime('win32', new Error('spawnSync powershell.exe ENOENT'))
  expect(processStartedAt(4242)).toBeUndefined()

  asPlatform('freebsd')
  expect(processStartedAt(4242)).toBeUndefined()
})

describe.each(['darwin', 'win32'] as const)('on %s, a live owner pid', name => {
  beforeEach(() => {
    asPlatform(name)
    journalLockTiming.wait = 200
  })

  it('that now runs a process started after the lock is taken over', () => {
    const [a] = saved('A')
    holdLock({ at: Date.now() - 60_000 })
    answerStartTime(name, startOutput(name, Date.now()))

    savePendingInput({ ...a!, text: 'A2', display: 'A2' })

    expect(onDisk()).toEqual(['A2'])
    expect(existsSync(lockFile())).toBe(false)
  })

  it.each([
    ['still runs the owner', () => startOutput(name, Date.now() - 120_000)],
    ['cannot be checked', () => new Error(`spawnSync ${startCommand[name]} ENOENT`)]
  ])('keeps its lock while it %s, and is asked its start time once', (_, answer) => {
    const [a] = saved('A')
    holdLock({ at: Date.now() - 60_000 })
    const lock = lockText()
    answerStartTime(name, answer())

    expect(() => savePendingInput({ ...a!, text: 'A2', display: 'A2' })).toThrow(/another TUI client is still writing/)
    expect(() => savePendingInput({ ...a!, text: 'A3', display: 'A3' })).toThrow(/another TUI client is still writing/)
    expect(onDisk()).toEqual(['A'])
    expect(lockText()).toBe(lock)
    // Two writes of 200 ms each, polling every 5 ms: one query for this lock.
    expect(startQueries(name)).toHaveLength(1)
  })

  // Off Linux, with the start time answered: no real ps or PowerShell runs on macOS or Windows CI.
  it('never loses its lock however old, while it started before the lock', () => {
    const [a] = saved('A')
    journalLockTiming.wait = 100
    const at = Date.now() - 86_400_000
    holdLock({ at })
    const lock = lockText()
    answerStartTime(name, startOutput(name, at - 1_000))

    expect(() => savePendingInput({ ...a!, text: 'A2', display: 'A2' })).toThrow(/another TUI client is still writing/)
    expect(onDisk()).toEqual(['A'])
    expect(lockText()).toBe(lock)
    expect(answered).toBe(1)
    expect(startQueries(name)).toHaveLength(answered)
  })

  it.each([
    ['a failed read is tried again after 1 s', () => new Error(`spawnSync ${startCommand[name]} ETIMEDOUT`), [1, 2, 2, 3]],
    ['a read start time is kept for 10 s', () => startOutput(name, Date.now() - 120_000), [1, 1, 1, 2]]
  ])('%s', (_, answer, counts) => {
    const [a] = saved('A')
    journalLockTiming.wait = 100
    holdLock({ at: Date.now() - 60_000 })
    answerStartTime(name, answer())
    const now = Date.now.bind(Date)
    let shift = 0
    vi.spyOn(Date, 'now').mockImplementation(() => now() + shift)
    const seen: number[] = []

    // Writes at 0 s, 1.1 s, 1.2 s and 11.2 s, each polling for 100 ms.
    for (const step of [0, 1_100, 100, 10_000]) {
      shift += step
      expect(() => savePendingInput({ ...a!, text: 'A2', display: 'A2' })).toThrow(/another TUI client is still writing/)
      seen.push(startQueries(name).length)
    }

    expect(seen).toEqual(counts)
    expect(onDisk()).toEqual(['A'])
  })

  // A start-time query that runs into its timeout (WMI or ps slow to answer), on a clock that also
  // moves by each query's timeout; returns the timeouts asked for, and a way to move the clock on.
  const slowStartTime = () => {
    let shift = 0
    const now = Date.now.bind(Date)
    const perfNow = performance.now.bind(performance)
    vi.spyOn(Date, 'now').mockImplementation(() => now() + shift)
    vi.spyOn(performance, 'now').mockImplementation(() => perfNow() + shift)
    const timeouts: number[] = []
    vi.mocked(spawnSync).mockImplementation(((command: string, ...rest: unknown[]) => {
      if (command !== startCommand[name]) {
        return (realChild.spawnSync as (...a: unknown[]) => unknown)(command, ...rest)
      }

      const timeout = (rest[1] as { timeout: number }).timeout
      timeouts.push(timeout)
      shift += timeout
      const error = Object.assign(new Error(`spawnSync ${command} ETIMEDOUT`), { code: 'ETIMEDOUT' })

      return { error, output: [], pid: 4242, signal: 'SIGTERM', status: null, stderr: '', stdout: '' }
    }) as never)

    return { advance: (ms: number) => void (shift += ms), timeouts }
  }

  it('is asked its start time within what is left of the wait, so a slow answer never stretches it', () => {
    const [a] = saved('A')
    holdLock({ at: Date.now() - 60_000 })
    const slow = slowStartTime()
    const started = performance.now()

    expect(() => savePendingInput({ ...a!, text: 'A2', display: 'A2' })).toThrow(/another TUI client is still writing/)

    expect(performance.now() - started).toBeLessThan(journalLockTiming.wait + 50)
    expect(slow.timeouts).toHaveLength(1)
    expect(slow.timeouts[0]).toBeLessThanOrEqual(journalLockTiming.wait)
    expect(onDisk()).toEqual(['A'])
  })

  it('is not asked again within 1 s of a query that timed out returning', () => {
    const [a] = saved('A')
    holdLock({ at: Date.now() - 60_000 })
    const slow = slowStartTime()
    const seen: number[] = []

    // A write whose query takes its whole 1 s wait, then writes 0.5 s and 1.1 s after it returned.
    for (const [step, wait] of [[0, 1_000], [500, 200], [600, 200]] as const) {
      slow.advance(step)
      journalLockTiming.wait = wait
      expect(() => savePendingInput({ ...a!, text: 'A2', display: 'A2' })).toThrow(/another TUI client is still writing/)
      seen.push(slow.timeouts.length)
    }

    expect(seen).toEqual([1, 1, 2])
    expect(onDisk()).toEqual(['A'])
  })

  it('is not asked its start time with under 50 ms of the wait left', () => {
    const [a] = saved('A')
    journalLockTiming.wait = 40
    holdLock({ at: Date.now() - 60_000 })
    // Asked, it would answer a process started after the lock, and the lock would be taken over.
    answerStartTime(name, startOutput(name, Date.now()))

    expect(() => savePendingInput({ ...a!, text: 'A2', display: 'A2' })).toThrow(/another TUI client is still writing/)
    expect(startQueries(name)).toHaveLength(0)
  })

  it('is not asked its start time while the lock is younger than the stale bound', () => {
    const [a] = saved('A')
    holdLock({})
    answerStartTime(name, startOutput(name, Date.now() + 60_000))

    expect(() => savePendingInput({ ...a!, text: 'A2', display: 'A2' })).toThrow(/another TUI client is still writing/)
    expect(startQueries(name)).toHaveLength(0)
  })

  // Windows has no process with pid 1, as here: the default holder must still be a live client.
  it('of the default test holder keeps its lock where pid 1 does not run', () => {
    const kill = process.kill.bind(process)
    vi.spyOn(process, 'kill').mockImplementation(((pid: number, signal?: number | string) => {
      if (pid === 1) {
        throw Object.assign(new Error('kill ESRCH'), { code: 'ESRCH' })
      }

      return kill(pid, signal)
    }) as never)
    const [a] = saved('A')
    journalLockTiming.wait = 50
    holdLock({})

    expect(() => savePendingInput({ ...a!, text: 'A2', display: 'A2' })).toThrow(/another TUI client is still writing/)
    expect(onDisk()).toEqual(['A'])
  })
})

it.each([
  ['takes over', journalLockTiming.stale + 1, ['A2']],
  ['keeps off', 0, ['A']]
] as const)('%s a lock from another host by its age (%i ms)', (_, age, texts) => {
  const [a] = saved('A')
  journalLockTiming.wait = 50
  holdLock({ at: Date.now() - age, host: `not-${hostname()}` })

  try {
    savePendingInput({ ...a!, text: 'A2', display: 'A2' })
  } catch {
    // Kept off: the check below.
  }

  expect(onDisk()).toEqual(texts)
})

it('writes nothing more once another client has taken its lock over', () => {
  const [a, b] = saved('A', 'B')
  let theirs = ''

  withPendingInputLock(destination.profileHome, () => {
    // A client on another host judged this lock stale by its age and took it over.
    real.rmSync(lockFile())
    holdLock({ host: `not-${hostname()}`, token: 'theirs' })
    theirs = lockText()

    expect(() => savePendingInput({ ...a!, text: 'A2', display: 'A2' })).toThrow(/took over the pending-input lock/)
    expect(() => removePendingInput(b!)).toThrow(/took over the pending-input lock/)
  })

  expect(onDisk()).toEqual(['A', 'B'])
  expect(lockText()).toBe(theirs)
  expect(real.readdirSync(journal()).filter(name => name.endsWith('.tmp'))).toEqual([])
})

it('takes back at once a lock this process left behind', () => {
  const [a] = saved('A')
  holdLock({ pid: process.pid, thread: threadId, token: 'left behind' })
  const started = performance.now()

  savePendingInput({ ...a!, text: 'A2', display: 'A2' })

  expect(performance.now() - started).toBeLessThan(journalLockTiming.wait / 5)
  expect(onDisk()).toEqual(['A2'])
  expect(existsSync(lockFile())).toBe(false)
})

it('keeps off a lock another thread of this process holds', () => {
  const [a] = saved('A')
  journalLockTiming.wait = 50
  holdLock({ pid: process.pid, thread: threadId + 1 })

  expect(() => savePendingInput({ ...a!, text: 'A2', display: 'A2' })).toThrow(/another TUI client is still writing/)
  expect(onDisk()).toEqual(['A'])
})

it('reports a write that landed as landed when the release after it fails, and takes the lock back', () => {
  const [a] = saved('A')

  const result = withPendingInputLock(destination.profileHome, () => {
    const done = savePendingInput({ ...a!, text: 'A2', display: 'A2' })

    vi.mocked(readFileSync).mockImplementation(((...args: Parameters<typeof real.readFileSync>) => {
      if (args[0] === lockFile()) {
        throw Object.assign(new Error('permission denied'), { code: 'EACCES' })
      }

      return real.readFileSync(...args)
    }) as never)

    return done
  })

  expect(result).toBe(true)
  expect(existsSync(lockFile())).toBe(true) // left behind
  vi.mocked(readFileSync).mockImplementation(real.readFileSync)

  savePendingInput({ ...a!, text: 'A3', display: 'A3' })

  expect(onDisk()).toEqual(['A3'])
  expect(existsSync(lockFile())).toBe(false)
})

// A save whose release cannot read its lock back (EACCES): the record lands and the lock is left.
const saveFailingRelease = (item: QueueItem) => {
  withPendingInputLock(destination.profileHome, () => {
    savePendingInput(item)

    vi.mocked(readFileSync).mockImplementation(((...args: Parameters<typeof real.readFileSync>) => {
      if (args[0] === lockFile()) {
        throw Object.assign(new Error('permission denied'), { code: 'EACCES' })
      }

      return real.readFileSync(...args)
    }) as never)
  })

  vi.mocked(readFileSync).mockImplementation(real.readFileSync)
}

it('lets another client in after its release fails, while it writes nothing more', async () => {
  const [a] = saved('A', 'B')
  saveFailingRelease({ ...a!, text: 'A2', display: 'A2' })
  expect(existsSync(lockFile())).toBe(true) // left behind

  expect(await otherClient('remove', 'B', 0).exited).toBe('ok')
  expect(onDisk()).toEqual(['A2'])
  expect(existsSync(lockFile())).toBe(false)
}, 60_000)

it('retries a failed release on a timer that does not keep the process alive', () => {
  const [a] = saved('A')
  const timers = vi.spyOn(globalThis, 'setTimeout')
  saveFailingRelease({ ...a!, text: 'A2', display: 'A2' })

  expect(timers).toHaveBeenCalledTimes(1)
  expect(timers.mock.calls[0]?.[1]).toBe(100)
  expect((timers.mock.results[0]!.value as NodeJS.Timeout).hasRef()).toBe(false)
})

it('leaves a lock another client took over in place when it retries a failed release', async () => {
  const [a] = saved('A')
  saveFailingRelease({ ...a!, text: 'A2', display: 'A2' })
  // A client on another host judged the lock left behind stale by its age and took it over.
  real.rmSync(lockFile())
  holdLock({ host: `not-${hostname()}`, token: 'theirs' })
  const theirs = lockText()

  await new Promise(resolve => setTimeout(resolve, 500))

  expect(lockText()).toBe(theirs)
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
