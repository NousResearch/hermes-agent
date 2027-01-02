// scripts/vitest-worker-slots.mjs + scripts/worker_slots.py: the machine-wide cap on vitest workers.
// Each run here is its own node process, as a vitest run is, against a private pool directory.
import { spawn } from 'node:child_process'
import { chmodSync, mkdirSync, mkdtempSync, rmSync, symlinkSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { afterEach, beforeEach, expect, test, vi } from 'vitest'

import { workerSlotLimit } from '../scripts/vitest-worker-slots.mjs'

const MODULE = fileURLToPath(new URL('../scripts/vitest-worker-slots.mjs', import.meta.url))
const HELPER = fileURLToPath(new URL('../scripts/worker_slots.py', import.meta.url))
// Each test starts several node + python processes; a loaded machine needs more than vitest's 5s.
const SLOW = { timeout: 30_000 }
let pool
const processes = []

beforeEach(() => {
  pool = join(mkdtempSync(join(tmpdir(), 'worker-slots-')), 'pool')
})

afterEach(() => {
  for (const child of processes.splice(0)) child.kill('SIGKILL')
  rmSync(join(pool, '..'), { recursive: true, force: true })
})

async function until(predicate, what) {
  const deadline = Date.now() + 20_000
  while (!predicate()) {
    if (Date.now() > deadline) throw new Error(`timed out waiting for ${what}`)
    await new Promise(resolve => setTimeout(resolve, 25))
  }
}

// A run: takes its slots, reports how many, and keeps them until it is killed.
function startRun(size, max = size) {
  const options = { env: {}, argv: ['run'], interactive: false, args: ['--pool-dir', pool, '--size', `${size}`, '--max', `${max}`] }
  const script = `
    import { workerSlotLimit } from ${JSON.stringify(MODULE)}
    console.log(await workerSlotLimit(${JSON.stringify(options)}))
    setInterval(() => {}, 1000)
  `
  const child = spawn(process.execPath, ['--input-type=module', '-e', script], { stdio: ['ignore', 'pipe', 'pipe'] })
  processes.push(child)
  const run = { child, held: undefined, stderr: '' }
  child.stdout.on('data', chunk => (run.held = Number(String(chunk).trim())))
  child.stderr.on('data', chunk => (run.stderr += chunk))
  return run
}

function killRun(run) {
  return new Promise(resolve => {
    run.child.on('exit', resolve)
    run.child.kill('SIGKILL')
  })
}

const waiting = run => run.held === undefined && run.stderr.includes('held by other test runs; waiting')

// The pool is flock(2), so it exists only on POSIX hosts; Windows keeps vitest's own sizing.
const posixTest = test.skipIf(process.platform === 'win32')

posixTest('runs started together never hold more slots than the pool has; the rest wait', SLOW, async () => {
  const runs = Array.from({ length: 6 }, () => startRun(4, 2))
  await until(() => runs.every(run => run.held !== undefined || waiting(run)), 'every run to hold slots or wait')
  const holding = runs.filter(run => run.held !== undefined)
  expect(holding.length).toBeGreaterThanOrEqual(1)
  expect(holding.length).toBeLessThan(runs.length)
  expect(holding.every(run => run.held >= 1)).toBe(true)
  expect(holding.reduce((sum, run) => sum + run.held, 0)).toBeLessThanOrEqual(4)
})

posixTest('a run alone takes its full size; a run beside it takes at most half the pool', SLOW, async () => {
  const first = startRun(8)
  await until(() => first.held !== undefined, 'the first run')
  expect(first.held).toBe(8)
  await killRun(first)

  const holder = startRun(2)
  await until(() => holder.held !== undefined, 'the holder')
  const second = startRun(8)
  await until(() => second.held !== undefined, 'the second run')
  expect(second.held).toBe(4)
})

posixTest("a killed run's slots go to the run waiting for them", SLOW, async () => {
  const first = startRun(2)
  await until(() => first.held !== undefined, 'the first run')
  const next = startRun(2)
  await until(() => waiting(next), 'the second run to wait')

  await killRun(first)
  await until(() => next.held !== undefined, 'the second run to take the freed slots')
  expect(next.held).toBe(2)
})

posixTest('a helper whose caller exits while waiting exits too, and Ctrl-C does not free held slots', SLOW, async () => {
  const hold = () => {
    const child = spawn('python3', ['-I', HELPER, 'hold', '--pool-dir', pool, '--size', '1'], { stdio: ['pipe', 'pipe', 'pipe'] })
    processes.push(child)
    const state = { child, out: '', err: '', exited: false }
    child.stdout.on('data', chunk => (state.out += chunk))
    child.stderr.on('data', chunk => (state.err += chunk))
    child.on('exit', () => (state.exited = true))
    return state
  }
  const owner = hold()
  await until(() => owner.out === '1\n', 'the owner to take the only slot')
  owner.child.kill('SIGINT')

  const waiter = hold()
  await until(() => waiter.err.includes('waiting'), 'the waiter to wait')
  expect(owner.exited).toBe(false)
  expect(waiter.out).toBe('')

  waiter.child.stdin.end()
  await until(() => waiter.exited, 'the waiter to exit with its caller')
  expect(waiter.child.exitCode).toBe(0)
})

posixTest('a symlinked or group-writable pool directory is refused and falls back', SLOW, async () => {
  const warn = vi.spyOn(console, 'warn').mockImplementation(() => {})
  const base = { env: {}, argv: ['run'], interactive: false }
  const target = join(pool, '..', 'target')
  mkdirSync(target, { mode: 0o700 })
  symlinkSync(target, pool)
  expect(await workerSlotLimit({ ...base, args: ['--pool-dir', pool, '--size', '1'] })).toBeUndefined()
  const shared = join(pool, '..', 'shared')
  mkdirSync(shared)
  chmodSync(shared, 0o770)
  expect(await workerSlotLimit({ ...base, args: ['--pool-dir', shared, '--size', '1'] })).toBeUndefined()
  expect(warn).toHaveBeenCalledTimes(2)
  warn.mockRestore()
})

test('CI, an explicit worker count, watch mode and Windows keep vitest sizing without the helper', async () => {
  const warn = vi.spyOn(console, 'warn').mockImplementation(() => {})
  // `platform` is data here: the skip rules are host-independent, so they run on every host. Only
  // the win32 row asks for the Windows rule; the rest describe a POSIX host.
  const missing = { python: '/nonexistent/python3', args: [], argv: ['run'], interactive: false, platform: 'linux' }
  const skipped = [
    { env: { CI: 'true' } },
    { env: { CI: '1' } },
    { env: { VITEST_MAX_WORKERS: '3' } },
    { env: {}, argv: ['run', '--maxWorkers=4'] },
    { env: {}, argv: ['run', '--max-workers', '4'] },
    { env: {}, argv: [], interactive: true },
    { env: {}, argv: ['--watch'] },
    // The `watch` and `dev` subcommands watch even when stdin is not a terminal; a `run` that is
    // not the first argument is a file filter, so an interactive `vitest src run` watches too.
    { env: {}, argv: ['watch'] },
    { env: {}, argv: ['dev', 'src/ansi.test.ts'] },
    { env: {}, argv: ['src', 'run'], interactive: true },
    { env: {}, platform: 'win32' }
  ]
  for (const options of skipped) expect(await workerSlotLimit({ ...missing, ...options })).toBeUndefined()
  expect(warn).not.toHaveBeenCalled()

  // CI=0, a non-interactive `vitest` without `run` (an agent's shell) and `vitest run watch` (a
  // filter named watch) do use the pool.
  expect(await workerSlotLimit({ ...missing, env: { CI: '0' } })).toBeUndefined()
  expect(await workerSlotLimit({ ...missing, env: {}, argv: [] })).toBeUndefined()
  expect(await workerSlotLimit({ ...missing, env: {}, argv: ['run', 'watch'], interactive: true })).toBeUndefined()
  expect(warn).toHaveBeenCalledTimes(3)
  warn.mockRestore()
})
