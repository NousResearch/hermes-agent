import { execFileSync } from 'node:child_process'
import { existsSync, mkdirSync, mkdtempSync, readdirSync, rmSync, writeFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { afterEach, beforeEach, expect, test, vi } from 'vitest'

// A node_modules that is a mount point (a container volume) cannot be renamed, nor moved to a
// .cache on another filesystem. Fault exactly the renames of the trees a test names.
const faults = vi.hoisted(() => new Map())

vi.mock('node:fs', async importOriginal => {
  const actual = await importOriginal()
  return {
    ...actual,
    renameSync(from, to) {
      const entry = faults.get(from)
      if (entry) {
        if (typeof entry === 'string') {
          throw Object.assign(new Error(`${entry}: rename '${from}' -> '${to}'`), { code: entry })
        }
        entry.calls++
        if (entry.calls <= entry.failures) {
          throw Object.assign(new Error(`${entry.code}: rename '${from}' -> '${to}'`), { code: entry.code })
        }
      }
      return actual.renameSync(from, to)
    },
  }
})

const { moveTree, pnpmCommand, prepareNodeDependencies } = await import('../scripts/build/node-deps.mjs')

const roots = []
let waitSpy

beforeEach(() => {
  waitSpy = vi.spyOn(Atomics, 'wait').mockReturnValue('timed-out')
})

afterEach(() => {
  faults.clear()
  vi.restoreAllMocks()
  for (const root of roots.splice(0)) rmSync(root, { recursive: true, force: true })
})

function json(path, value) {
  mkdirSync(dirname(path), { recursive: true })
  writeFileSync(path, JSON.stringify(value))
}

function fixture() {
  const base = mkdtempSync(join(tmpdir(), 'node-deps cross device-'))
  roots.push(base)
  const source = join(base, 'source')
  const env = { ...process.env, pnpm_config_offline: 'true', pnpm_config_store_dir: join(base, 'store'),
    pnpm_config_cache_dir: join(base, 'cache'), pnpm_config_state_dir: join(base, 'state') }
  json(join(source, 'vendor/web-only/package.json'), { name: 'web-only', version: '1.0.0', main: 'index.cjs' })
  writeFileSync(join(source, 'vendor/web-only/index.cjs'), "module.exports = 'web-only'")
  json(join(source, 'package.json'), { name: 'fixture', private: true })
  writeFileSync(join(source, 'pnpm-workspace.yaml'), 'packages:\n  - web\n')
  json(join(source, 'web/package.json'), { name: 'web', version: '1.0.0', dependencies: { 'web-only': 'file:../vendor/web-only' } })
  execFileSync(pnpmCommand(), ['install', '--lockfile-only'], { cwd: source, env, stdio: 'pipe' })
  // PM's pnpm pin, the one node-deps requires.
  const version = execFileSync(pnpmCommand(), ['--version'], { cwd: source, env, encoding: 'utf8' }).trim()
  json(join(source, 'pm/lock.json'), { schema: 1, packages: { pnpm: { version, artifacts: {} } } })
  return { source, env }
}

// Windows reports an open file as EBUSY: deleting around it would gut the tree, so it stays a failure there.
test.each(process.platform === 'win32' ? ['EXDEV'] : ['EXDEV', 'EBUSY'])('a tree that cannot be moved aside (%s) is emptied in place and reinstalled', code => {
  const { source, env } = fixture()
  const options = { source, workspaces: ['web'], reuse: true, env }
  prepareNodeDependencies(options)
  rmSync(join(source, 'node_modules/.hermes-node-deps'))
  writeFileSync(join(source, 'web/node_modules/left-behind'), '')
  faults.set(join(source, 'web/node_modules'), code)
  prepareNodeDependencies(options)
  expect(existsSync(join(source, 'web/node_modules/left-behind'))).toBe(false)
  expect(createRequire(join(source, 'web/package.json'))('web-only')).toBe('web-only')
  prepareNodeDependencies({ ...options, install: false })
  expect(readdirSync(join(source, '.cache'))).toEqual([])
}, 30000)

// After a successful install the previous set is only garbage: a delete Windows refuses (an
// antivirus or indexer handle) must not fail the run; the next run's recovery removes it.
test('a previous set that cannot be deleted after a successful install is left for the next run', () => {
  const { source, env } = fixture()
  const options = { source, workspaces: ['web'], reuse: true, env }
  prepareNodeDependencies(options)
  rmSync(join(source, 'node_modules/.hermes-node-deps'))
  faults.set(join(source, '.cache/node-deps-previous'), 'EPERM')
  prepareNodeDependencies(options)
  expect(createRequire(join(source, 'web/package.json'))('web-only')).toBe('web-only')
  faults.clear()
  prepareNodeDependencies({ ...options, install: false })
  expect(readdirSync(join(source, '.cache'))).toEqual([])
}, 30000)

test.each(['EPERM', 'EACCES', 'EBUSY'])('moveTree recovers from transient %s on win32 via retryHeld', code => {
  vi.spyOn(process, 'platform', 'get').mockReturnValue('win32')
  const base = mkdtempSync(join(tmpdir(), 'node-deps-win32-retry-'))
  roots.push(base)
  const from = join(base, 'web/node_modules')
  const to = join(base, '.cache/node-deps-previous/web/node_modules')
  mkdirSync(from, { recursive: true })
  mkdirSync(dirname(to), { recursive: true })
  writeFileSync(join(from, 'marker.txt'), 'ok')
  const fault = { code, failures: 2, calls: 0 }
  faults.set(from, fault)

  moveTree(from, to)

  expect(fault.calls).toBe(3)
  expect(waitSpy).toHaveBeenCalledTimes(2)
  expect(existsSync(from)).toBe(false)
  expect(existsSync(join(to, 'marker.txt'))).toBe(true)
})

test.each(['EPERM', 'EACCES', 'EBUSY'])('moveTree enriches persistent %s failure with from -> to and preserves error.code on win32', code => {
  vi.spyOn(process, 'platform', 'get').mockReturnValue('win32')
  const base = mkdtempSync(join(tmpdir(), 'node-deps-win32-fail-'))
  roots.push(base)
  const from = join(base, 'web/node_modules')
  const to = join(base, '.cache/node-deps-previous/web/node_modules')
  mkdirSync(from, { recursive: true })
  mkdirSync(dirname(to), { recursive: true })
  const fault = { code, failures: Infinity, calls: 0 }
  faults.set(from, fault)

  let caught
  try {
    moveTree(from, to)
  } catch (error) {
    caught = error
  }

  expect(caught).toBeDefined()
  expect(caught.code).toBe(code)
  expect(caught.message).toContain(`${from} -> ${to}`)
  expect(caught.message).toMatch(/Windows Defender|open handle/i)
  expect(fault.calls).toBe(6)
  expect(waitSpy).toHaveBeenCalledTimes(5)
})

test('moveTree does not retry POSIX EBUSY mount-point fallback', () => {
  vi.spyOn(process, 'platform', 'get').mockReturnValue('linux')
  vi.spyOn(console, 'warn').mockImplementation(() => {})
  const base = mkdtempSync(join(tmpdir(), 'node-deps-posix-ebusy-'))
  roots.push(base)
  const from = join(base, 'web/node_modules')
  const to = join(base, '.cache/node-deps-previous/web/node_modules')
  mkdirSync(from, { recursive: true })
  mkdirSync(dirname(to), { recursive: true })
  writeFileSync(join(from, 'marker.txt'), 'ok')
  const fault = { code: 'EBUSY', failures: Infinity, calls: 0 }
  faults.set(from, fault)

  moveTree(from, to)

  expect(fault.calls).toBe(1)
  expect(waitSpy).not.toHaveBeenCalled()
  expect(readdirSync(from)).toEqual([])
})

test('transient EPERM on node-deps-previous rename in discard recovers via retryHeld', () => {
  const { source, env } = fixture()
  const options = { source, workspaces: ['web'], reuse: true, env }
  prepareNodeDependencies(options)
  rmSync(join(source, 'node_modules/.hermes-node-deps'))
  const fault = { code: 'EPERM', failures: 2, calls: 0 }
  faults.set(join(source, '.cache/node-deps-previous'), fault)

  prepareNodeDependencies(options)

  expect(fault.calls).toBe(3)
  expect(waitSpy).toHaveBeenCalledTimes(2)
  expect(createRequire(join(source, 'web/package.json'))('web-only')).toBe('web-only')
  expect(readdirSync(join(source, '.cache'))).toEqual([])
}, 30000)

test('transient EPERM on trees.json.tmp rename in moveAside recovers via retryHeld', () => {
  const { source, env } = fixture()
  const options = { source, workspaces: ['web'], reuse: true, env }
  prepareNodeDependencies(options)
  rmSync(join(source, 'node_modules/.hermes-node-deps'))
  const fault = { code: 'EPERM', failures: 2, calls: 0 }
  faults.set(join(source, '.cache/node-deps-previous/trees.json.tmp'), fault)

  prepareNodeDependencies(options)

  expect(fault.calls).toBe(3)
  expect(waitSpy).toHaveBeenCalledTimes(2)
  expect(createRequire(join(source, 'web/package.json'))('web-only')).toBe('web-only')
}, 30000)

test.runIf(process.platform === 'win32').each(['EPERM', 'EBUSY'])('prepareNodeDependencies recovers from transient %s when moving node_modules aside on win32', code => {
  const { source, env } = fixture()
  const options = { source, workspaces: ['web'], reuse: true, env }
  prepareNodeDependencies(options)
  rmSync(join(source, 'node_modules/.hermes-node-deps'))
  const fault = { code, failures: 2, calls: 0 }
  faults.set(join(source, 'web/node_modules'), fault)

  prepareNodeDependencies(options)

  expect(fault.calls).toBe(3)
  expect(createRequire(join(source, 'web/package.json'))('web-only')).toBe('web-only')
  prepareNodeDependencies({ ...options, install: false })
  expect(readdirSync(join(source, '.cache'))).toEqual([])
}, 30000)

test.runIf(process.platform === 'win32')('prepareNodeDependencies restores previous tree and names from -> to on persistent EBUSY on win32', () => {
  const { source, env } = fixture()
  const options = { source, workspaces: ['web'], reuse: true, env }
  prepareNodeDependencies(options)
  rmSync(join(source, 'node_modules/.hermes-node-deps'))
  const from = join(source, 'web/node_modules')
  const to = join(source, '.cache/node-deps-previous/web/node_modules')
  faults.set(from, 'EBUSY')

  let caught
  try {
    prepareNodeDependencies(options)
  } catch (error) {
    caught = error
  }

  expect(caught).toBeDefined()
  expect(caught.code).toBe('EBUSY')
  expect(caught.message).toContain(`${from} -> ${to}`)
  expect(createRequire(join(source, 'web/package.json'))('web-only')).toBe('web-only')
}, 30000)
