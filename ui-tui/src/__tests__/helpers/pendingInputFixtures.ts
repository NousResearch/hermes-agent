// Fixtures shared by queueMoveRollback.test.ts and pendingInputLock.test.ts: a fresh profile home per
// test, saved records, another TUI client in a separate process, and another client's lock.
//
// Each of those files mocks node:fs itself, since vi.mock is hoisted only within the file that calls
// it; the mock then reaches this module too. Both replace fsyncSync, linkSync, readFileSync, renameSync
// and unlinkSync with spies over the real functions, and setUpPendingInputHome resets those spies.
import { spawn } from 'node:child_process'
import type * as Fs from 'node:fs'
import { existsSync, fsyncSync, linkSync, mkdtempSync, readFileSync, renameSync, rmSync, unlinkSync } from 'node:fs'
import { hostname, tmpdir } from 'node:os'
import { join } from 'node:path'
import { threadId } from 'node:worker_threads'

import { afterEach, beforeEach, vi } from 'vitest'

import { applyQueuePlan, planQueueSlash } from '../../app/queueSlash.js'
import type { SubmissionDestination } from '../../app/submissionDestination.js'
import type { QueueItem } from '../../hooks/useQueue.js'
import { journalLockTiming, loadPendingInputs, savePendingInput } from '../../lib/pendingInputs.js'

export const real = await vi.importActual<typeof Fs>('node:fs')
// The current test's destination, in a profile home of its own (see setUpPendingInputHome).
export let destination: SubmissionDestination

const timing = { ...journalLockTiming }

// Gives each test a fresh profile home, and afterwards puts back the fs spies, every vi.spyOn
// (process.kill, Date.now, ...) and journalLockTiming, then removes the home.
export const setUpPendingInputHome = () => {
  beforeEach(() => {
    const home = mkdtempSync(join(tmpdir(), 'ink-queue-move-'))
    destination = Object.freeze({ profile: 'default', profileHome: home, sid: 'live', storedSid: null })
  })

  afterEach(() => {
    vi.mocked(renameSync).mockReset().mockImplementation(real.renameSync)
    vi.mocked(fsyncSync).mockReset().mockImplementation(real.fsyncSync)
    vi.mocked(linkSync).mockReset().mockImplementation(real.linkSync)
    vi.mocked(readFileSync).mockReset().mockImplementation(real.readFileSync)
    vi.mocked(unlinkSync).mockReset().mockImplementation(real.unlinkSync)
    vi.restoreAllMocks()
    Object.assign(journalLockTiming, timing)
    rmSync(destination.profileHome, { force: true, recursive: true })
  })
}

export const saved = (...texts: string[]) =>
  texts.map((text, index) => {
    const item: QueueItem = {
      createdAt: 1000 + index,
      destination,
      display: text,
      submissionId: crypto.randomUUID(),
      text
    }
    savePendingInput(item)

    return item
  })

export const move = (items: QueueItem[], command: string) => {
  const plan = planQueueSlash(command, command)

  if (plan.kind === 'enqueue') {
    throw new Error(`not a queue management command: ${command}`)
  }

  return applyQueuePlan(plan, {
    items,
    refresh: () => undefined,
    removeAt: () => undefined,
    rows: items.map(item => item.display)
  })
}

export const onDisk = () => loadPendingInputs(destination).map(item => item.text)

export const journal = () => join(destination.profileHome, 'tui-pending-inputs')
export const lockFile = () => join(journal(), '.lock')
export const lockText = () => real.readFileSync(lockFile(), 'utf8')
const sleep = (ms: number) => Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, ms)

// Another TUI process removes the record with this text (its /queue rm or send), or edits it to
// `<text>2` (/queue edit). Called from inside this client's write, it returns once that write
// finished or, while this client's lock keeps it waiting, after `patience` ms; `exited` settles
// when the other process exits. `timing` overrides its journalLockTiming.
export const otherClient = (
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

// Another live client's lock by default: this process's pid, live on every platform, under a
// thread id that is not this one, so it is not this process's own leftover either.
export const holdLock = (owner: { at?: number; host?: string; pid?: number; thread?: number; token?: string }) => {
  real.mkdirSync(journal(), { recursive: true })
  real.writeFileSync(
    lockFile(),
    JSON.stringify({
      at: Date.now(),
      host: hostname(),
      pid: process.pid,
      thread: threadId + 1000,
      token: 'other',
      ...owner
    })
  )
}
