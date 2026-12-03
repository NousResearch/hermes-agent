import { execFileSync, spawn, spawnSync } from 'node:child_process'
import { chmodSync, existsSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { tmpdir } from 'node:os'
import { delimiter, dirname, join } from 'node:path'
import { pathToFileURL } from 'node:url'

import { afterAll, afterEach, expect, test } from 'vitest'

import { lockTiming } from '../scripts/build/node-deps-lock.mjs'
import { pnpmCommand, prepareNodeDependencies } from '../scripts/build/node-deps.mjs'
import { addExtraOnly, cli, createFixture, disposeTemplate, installs, json, pnpmVersion } from './node-deps-fixture.mjs'

const roots = []
const fixture = () => createFixture(roots)

afterEach(() => {
  for (const root of roots.splice(0)) {
    rmSync(root, { force: true, recursive: true })
  }
})

afterAll(() => {
  disposeTemplate()
})

function withLockTiming(overrides, fn) {
  const saved = { ...lockTiming }
  Object.assign(lockTiming, overrides)

  try {
    return fn()
  } finally {
    Object.assign(lockTiming, saved)
  }
}

const FAST_DEAD_LOCK = { grace: 150, poll: 40, stale: 300 }

function slowPnpm(delay) {
  const dir = mkdtempSync(join(tmpdir(), 'slow pnpm-'))
  roots.push(dir)
  const started = join(dir, 'started')
  writeFileSync(
    join(dir, 'pnpm'),
    [
      '#!/bin/sh',
      `if [ "$1" = install ]; then trap 'kill $! 2>/dev/null; exit 130' INT; sleep ${delay} & echo "$$" >> '${started}'; wait $!; trap - INT; fi`,
      `exec '${pnpmCommand()}' "$@"`,
      ''
    ].join('\n')
  )
  chmodSync(join(dir, 'pnpm'), 0o755)
  json(join(dir, 'package.json'), { name: 'pnpm', version: pnpmVersion() })

  return { env: env => ({ ...env, PATH: `${dir}${delimiter}${env.PATH}` }), started }
}

async function until(check) {
  for (let tries = 0; !check(); tries++) {
    if (tries > 300) {
      throw new Error('timed out')
    }

    await new Promise(done => setTimeout(done, 40))
  }
}

function background(source, env, ...args) {
  const child = spawn(process.execPath, cli(source, ...args), { detached: true, env, stdio: 'pipe' })
  let output = ''
  child.stdout.on('data', data => { output += data })
  child.stderr.on('data', data => { output += data })
  const exit = new Promise(done => child.on('exit', (code, signal) => done({ code, output, signal })))

  return {
    alive: () => {
      try {
        process.kill(-child.pid, 0)

        return true
      } catch {
        return false
      }
    },
    exit,
    kill: () => process.kill(-child.pid, 'SIGKILL'),
    signal: (name, group) => process.kill(group ? -child.pid : child.pid, name)
  }
}

test.skipIf(process.platform === 'win32')('a run killed mid-install gets the previous trees back on the next run', async () => {
  const { env, source } = fixture()
  const options = { env, reuse: true, source, workspaces: ['web'] }
  prepareNodeDependencies(options)
  const old = { lock: readFileSync(join(source, 'pnpm-lock.yaml')), manifest: readFileSync(join(source, 'web/package.json')) }
  addExtraOnly(source, env)
  const pnpm = slowPnpm(30)
  const run = background(source, pnpm.env(env), '--workspace', 'web', '--reuse')
  await until(() => existsSync(pnpm.started))
  run.kill()
  expect((await run.exit).signal).toBe('SIGKILL')
  writeFileSync(join(source, 'pnpm-lock.yaml'), old.lock)
  writeFileSync(join(source, 'web/package.json'), old.manifest)
  withLockTiming(FAST_DEAD_LOCK, () => {
    prepareNodeDependencies({ ...options, install: false })
  })
  expect(createRequire(join(source, 'web/package.json'))('web-only')).toBe('web-only')
  expect(readdirSync(join(source, '.cache'))).toEqual([])
  expect(installs(source)).toBe(1)
}, 60000)

test.skipIf(process.platform === 'win32').each([
  ['Ctrl-C reaches the job', 'group', 'SIGINT'],
  ['a SIGTERM reaches the run alone', 'run', 'SIGTERM']
])('pnpm gets the signal when %s', async (_, target, signal) => {
  const { env, source } = fixture()
  prepareNodeDependencies({ env, reuse: true, source, workspaces: ['web'] })
  addExtraOnly(source, env)
  const dir = mkdtempSync(join(tmpdir(), 'signalled pnpm-'))
  roots.push(dir)
  writeFileSync(
    join(dir, 'pnpm'),
    [
      '#!/bin/sh',
      'if [ "$1" = install ]; then',
      `  trap 'echo INT >> "${dir}/got"; kill $!; exit 130' INT`,
      `  trap 'echo TERM >> "${dir}/got"; kill $!; exit 143' TERM`,
      `  sleep 30 & touch '${dir}/started'; wait $!; exit 1`,
      'fi',
      `exec '${pnpmCommand()}' "$@"`,
      ''
    ].join('\n')
  )
  chmodSync(join(dir, 'pnpm'), 0o755)
  json(join(dir, 'package.json'), { name: 'pnpm', version: pnpmVersion() })
  const run = background(source, { ...env, PATH: `${dir}${delimiter}${env.PATH}` }, '--workspace', 'web', '--reuse')
  await until(() => existsSync(join(dir, 'started')))
  run.signal(signal, target === 'group')
  await run.exit
  await until(() => existsSync(join(dir, 'got')))
  expect(readFileSync(join(dir, 'got'), 'utf8')).toBe(`${signal.slice(3)}\n`)
  await until(() => !run.alive())
  withLockTiming(FAST_DEAD_LOCK, () => {
    expect(() => prepareNodeDependencies({ env, install: false, reuse: true, source, workspaces: ['web'] })).toThrow(/disabled/)
  })
  expect(createRequire(join(source, 'web/package.json'))('web-only')).toBe('web-only')
  expect(readdirSync(join(source, '.cache'))).toEqual([])
}, 60000)

test.skipIf(process.platform === 'win32').each([
  ['SIGINT', 130],
  ['SIGHUP', 129]
])('%s to the job during the install leaves no lock and the previous trees in place', async (signal, status) => {
  const { env, source } = fixture()
  prepareNodeDependencies({ env, reuse: true, source, workspaces: ['web'] })
  addExtraOnly(source, env)
  const pnpm = slowPnpm(30)
  const run = background(source, pnpm.env(env), '--workspace', 'web', '--reuse')
  await until(() => existsSync(pnpm.started))
  run.signal(signal, true)
  const { code, output } = await run.exit
  await until(() => !run.alive())
  expect(output).toMatch(/restored the previously installed dependencies/)
  expect(code).toBe(status)
  expect(readdirSync(join(source, '.cache'))).toEqual([])
  expect(createRequire(join(source, 'web/package.json'))('web-only')).toBe('web-only')
}, 30000)

test.skipIf(process.platform === 'win32')('an install whose lock watcher cannot start never runs pnpm', async () => {
  const { env, source } = fixture()
  prepareNodeDependencies({ env, reuse: true, source, workspaces: ['web'] })
  addExtraOnly(source, env)
  const fault = join(dirname(source), 'watcher-spawn-fault.cjs')
  writeFileSync(
    fault,
    `
    const cp = require('node:child_process')
    const spawn = cp.spawn
    cp.spawn = (file, args = [], ...rest) => file === process.execPath && args.some(arg => String(arg).endsWith('node-deps.lock'))
      ? spawn('/nonexistent/node-for-the-watcher', args, ...rest)
      : spawn(file, args, ...rest)
  `
  )
  const pnpm = slowPnpm(1)
  const run = background(source, { ...pnpm.env(env), NODE_OPTIONS: `--require ${JSON.stringify(fault)}` }, '--workspace', 'web', '--reuse')
  const { code, output } = await run.exit

  try {
    expect(code).not.toBe(0)
    expect(output).toMatch(/cannot start the lock watcher/)
    expect(existsSync(pnpm.started)).toBe(false)
    expect(output).toMatch(/restored the previously installed dependencies/)
    expect(readdirSync(join(source, '.cache'))).toEqual([])
    expect(createRequire(join(source, 'web/package.json'))('web-only')).toBe('web-only')
  } finally {
    if (run.alive()) {
      run.kill()
    }
  }
}, 30000)

test.skipIf(process.platform === 'win32')('a run killed while recording the moved trees does not break later runs', () => {
  const { env, source } = fixture()
  prepareNodeDependencies({ env, nativeToolchain: 'first', reuse: true, source, workspaces: ['web'] })
  const preload = join(dirname(source), 'kill-in-record.mjs')
  writeFileSync(
    preload,
    `
    import fs from 'node:fs'
    import { syncBuiltinESMExports } from 'node:module'
    const writeFileSync = fs.writeFileSync
    fs.writeFileSync = (path, data, options) => {
      if (String(path).includes('trees.json')) { writeFileSync(path, ''); process.kill(process.pid, 'SIGKILL') }
      return writeFileSync(path, data, options)
    }
    syncBuiltinESMExports()
  `
  )
  const run = spawnSync(
    process.execPath,
    ['--import', pathToFileURL(preload).href, ...cli(source, '--workspace', 'web', '--reuse', '--native-toolchain', 'second')],
    { env, stdio: 'pipe' }
  )
  expect(run.signal).toBe('SIGKILL')
  withLockTiming(FAST_DEAD_LOCK, () => {
    prepareNodeDependencies({ env, install: false, reuse: true, source, workspaces: ['web'] })
  })
  expect(createRequire(join(source, 'web/package.json'))('web-only')).toBe('web-only')
  expect(readdirSync(join(source, '.cache'))).toEqual([])
}, 60000)

test.skipIf(process.platform === 'win32')('a run killed mid-install does not restore its old trees over a newer install', async () => {
  const { env, source } = fixture()
  prepareNodeDependencies({ env, reuse: true, source, workspaces: ['web'] })
  addExtraOnly(source, env)
  const pnpm = slowPnpm(30)
  const run = background(source, pnpm.env(env), '--workspace', 'web', '--reuse')
  await until(() => existsSync(pnpm.started))
  run.kill()
  await run.exit
  execFileSync(pnpmCommand(), ['install', '--frozen-lockfile'], { cwd: source, env, stdio: 'pipe' })
  withLockTiming(FAST_DEAD_LOCK, () => {
    expect(() => prepareNodeDependencies({ env, install: false, reuse: true, source, workspaces: ['web'] })).toThrow(/disabled/)
  })
  expect(createRequire(join(source, 'web/package.json'))('extra-only')).toBe('extra-only')
  expect(readdirSync(join(source, '.cache'))).toEqual([])
}, 60000)

test.skipIf(process.platform === 'win32')('a run killed while deleting the previous trees keeps the fresh ones', () => {
  const { env, source } = fixture()
  prepareNodeDependencies({ env, nativeToolchain: 'first', reuse: true, source, workspaces: ['web'] })
  const preload = join(dirname(source), 'kill-in-delete.mjs')
  writeFileSync(
    preload,
    `
    import fs from 'node:fs'
    import { syncBuiltinESMExports } from 'node:module'
    import { join } from 'node:path'
    const rmSync = fs.rmSync
    const find = dir => { for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
      const path = join(dir, entry.name)
      if (entry.isFile() && entry.name === 'index.cjs' && path.includes('web-only')) return path
      if (entry.isDirectory()) { const found = find(path); if (found) return found } } }
    fs.rmSync = (path, options) => {
      if (options?.recursive && String(path).startsWith(process.env.KILL_UNDER) && fs.existsSync(path)) {
        const victim = find(String(path))
        if (victim) { rmSync(victim); process.kill(process.pid, 'SIGKILL') }
      }
      return rmSync(path, options)
    }
    syncBuiltinESMExports()
  `
  )
  const run = spawnSync(
    process.execPath,
    ['--import', pathToFileURL(preload).href, ...cli(source, '--workspace', 'web', '--reuse', '--native-toolchain', 'second')],
    { env: { ...env, KILL_UNDER: join(source, '.cache') }, stdio: 'pipe' }
  )
  expect(run.signal).toBe('SIGKILL')
  withLockTiming(FAST_DEAD_LOCK, () => {
    prepareNodeDependencies({ env, install: false, reuse: true, source, workspaces: ['web'] })
  })
  expect(execFileSync(process.execPath, ['-e', "console.log(require('web-only'))"], { cwd: join(source, 'web') }).toString().trim()).toBe('web-only')
  expect(readdirSync(join(source, '.cache'))).toEqual([])
}, 60000)
