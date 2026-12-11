// Fixtures shared by queueMoveRollback.test.ts and pendingInputLock.test.ts: a fresh profile home per
// test, saved records, another TUI client in a separate process, and another client's lock.
//
// Each of those files mocks node:fs itself, since vi.mock is hoisted only within the file that calls
// it; the mock then reaches this module too. Both replace fsyncSync, linkSync, readFileSync, renameSync
// and unlinkSync with spies over the real functions, and setUpPendingInputHome resets those spies.
import type { ChildProcess } from 'node:child_process'
import { spawn } from 'node:child_process'
import { once } from 'node:events'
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

// Gives each test a fresh profile home, and afterwards kills the other clients it left running,
// puts back the fs spies, every vi.spyOn (process.kill, Date.now, ...) and journalLockTiming, then
// removes the home.
export const setUpPendingInputHome = () => {
  beforeEach(() => {
    const home = mkdtempSync(join(tmpdir(), 'ink-queue-move-'))
    destination = Object.freeze({ profile: 'default', profileHome: home, sid: 'live', storedSid: null })
  })

  afterEach(async () => {
    await Promise.all(
      [...clients].map(child => {
        const gone = once(child, 'exit')
        child.kill('SIGKILL')

        return gone
      })
    )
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

// The other TUI processes the current test started. afterEach kills any still running before it
// removes the home they work in, so a test that fails early cannot leave one behind.
const clients = new Set<ChildProcess>()

// Code every other client's script starts with: `file(name)` names a file in its scratch directory,
// and `until(name)` waits for that file, or after 10 s gives up and exits with code 3.
const clientPrelude = `
    import { existsSync, writeFileSync, writeSync } from 'node:fs';
    const env = process.env;
    const file = name => env.SCRATCH + '/' + name;
    const until = name => {
      for (const end = Date.now() + 10000; !existsSync(file(name)); Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 5)) {
        if (Date.now() > end) { writeSync(2, 'gave up waiting for ' + name + '\\n'); process.exit(3); }
      }
    };
`

// Starts another TUI process running `script` (an ES module in ui-tui, after clientPrelude) with
// `env`, and returns once the script wrote file('ready') or the process exited. `exited` settles
// with its exit code and stderr.
const startClient = (prefix: string, script: string, env: Record<string, string>) => {
  const scratch = mkdtempSync(join(destination.profileHome, prefix))
  const file = (name: string) => join(scratch, name)

  const child = spawn(process.execPath, ['--import', 'tsx', '--input-type=module', '-e', clientPrelude + script], {
    cwd: process.cwd(),
    env: { ...process.env, ...env, SCRATCH: scratch },
    stdio: ['ignore', 'ignore', 'pipe']
  })

  clients.add(child)
  let stderr = ''
  child.stderr.on('data', chunk => (stderr += chunk))

  const exited = new Promise<{ code: null | number; stderr: string }>(resolve =>
    child.on('exit', code => {
      clients.delete(child)
      resolve({ code, stderr })
    })
  )

  for (const deadline = Date.now() + 30_000; !existsSync(file('ready')) && child.exitCode === null; sleep(5)) {
    if (Date.now() > deadline) {
      throw new Error(`the other client never started: ${stderr}`)
    }
  }

  return { child, exited, file }
}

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
  const { exited, file } = startClient(
    'client-',
    `
    import { journalLockTiming, loadPendingInputs, removePendingInput, savePendingInput } from './src/lib/pendingInputs.ts';
    Object.assign(journalLockTiming, JSON.parse(env.TIMING));
    const item = loadPendingInputs(JSON.parse(env.DESTINATION)).find(row => row.text === env.TEXT);
    writeFileSync(file('ready'), '');
    if (env.ACTION === 'remove') removePendingInput(item);
    else savePendingInput({ ...item, display: item.text + '2', text: item.text + '2' });
    writeFileSync(file('done'), '');
  `,
    { ACTION: action, DESTINATION: JSON.stringify(destination), TEXT: text, TIMING: JSON.stringify(timing) }
  )

  for (const deadline = Date.now() + patience; !existsSync(file('done')) && Date.now() < deadline;) {
    sleep(5)
  }

  return {
    exited: exited.then(({ code, stderr }) => (code === 0 ? 'ok' : `exit ${code}: ${stderr}`)),
    finishedMeanwhile: existsSync(file('done'))
  }
}

// Another TUI process that loads its queue now and, once `start`ed, runs `command` (a /queue
// move) on it. Its save number `failRename` fails before its rename, as a full disk would, and
// before taking the journal lock a `pauseAtLock + 1`th time it waits until `go`. `waitFor` waits
// up to `ms` for it to pause or finish and says which; `exited` settles with the move's notice.
export const otherMover = (command: string, failRename: number, pauseAtLock: number) => {
  const { child, exited, file } = startClient(
    'mover-',
    `
    import fs from 'node:fs';
    import { syncBuiltinESMExports } from 'node:module';
    import { applyQueuePlan, planQueueSlash } from './src/app/queueSlash.ts';
    import { journalLockTiming, loadPendingInputs } from './src/lib/pendingInputs.ts';
    journalLockTiming.wait = 30000;
    const items = loadPendingInputs(JSON.parse(env.DESTINATION));
    const { linkSync, renameSync } = fs;
    let locks = 0, renames = 0, paused = false;
    fs.linkSync = (from, to) => {
      if (String(to).endsWith('.lock') && locks === Number(env.PAUSE) && !paused) {
        paused = true;
        writeFileSync(file('paused'), '');
        until('go');
      }
      linkSync(from, to);
      if (String(to).endsWith('.lock')) locks++;
    };
    fs.renameSync = (from, to) => {
      if (++renames === Number(env.FAIL)) throw new Error('disk full');
      renameSync(from, to);
    };
    syncBuiltinESMExports();
    writeFileSync(file('ready'), '');
    until('start');
    const plan = planQueueSlash(env.COMMAND, env.COMMAND);
    const notice = applyQueuePlan(plan, { items, refresh() {}, removeAt() {}, rows: items.map(item => item.display) });
    writeFileSync(file('done'), notice);
  `,
    {
      COMMAND: command,
      DESTINATION: JSON.stringify(destination),
      FAIL: String(failRename),
      PAUSE: String(pauseAtLock)
    }
  )

  if (!existsSync(file('ready'))) {
    throw new Error('the other client exited before it started')
  }

  const waitFor = (ms: number) => {
    for (const deadline = Date.now() + ms; Date.now() < deadline && child.exitCode === null; sleep(5)) {
      for (const state of ['done', 'paused'] as const) {
        if (existsSync(file(state))) {
          return state
        }
      }
    }

    return existsSync(file('done')) ? 'done' : 'waiting'
  }

  return {
    exited: exited.then(({ code, stderr }) =>
      code === 0 ? real.readFileSync(file('done'), 'utf8') : `exit ${code}: ${stderr}`
    ),
    go: () => real.writeFileSync(file('go'), ''),
    start: () => real.writeFileSync(file('start'), ''),
    waitFor
  }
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
