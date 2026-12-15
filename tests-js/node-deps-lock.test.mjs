import { spawn } from 'node:child_process'
import fs, { chmodSync, existsSync, mkdirSync, readdirSync, readFileSync, rmSync, utimesSync, writeFileSync } from 'node:fs'
import { createRequire, syncBuiltinESMExports } from 'node:module'
import { hostname } from 'node:os'
import { delimiter, dirname, join } from 'node:path'

import { afterAll, afterEach, expect, test } from 'vitest'

import { pnpmCommand, prepareNodeDependencies } from '../scripts/build/node-deps.mjs'
import {
  addExtraOnly,
  background,
  cli,
  createFixture,
  disposeTemplate,
  FAST_DEAD_LOCK,
  json,
  pnpmVersion,
  slowPnpm,
  until,
  webOnly,
  withLockTiming
} from './node-deps-fixture.mjs'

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

test.skipIf(process.platform === 'win32')('a reuse check waits for an install running in the same checkout', async () => {
  const { env, source } = fixture()
  prepareNodeDependencies({ env, reuse: true, source, workspaces: ['web'] })
  addExtraOnly(source, env)
  const pnpm = slowPnpm(roots, 1)
  const install = background(source, pnpm.env(env), '--workspace', 'web', '--reuse')
  await until(() => existsSync(pnpm.started))
  const reader = background(source, env, '--workspace', 'web', '--reuse', '--no-install')
  const { code, output } = await reader.exit
  expect((await install.exit).code).toBe(0)
  expect(output).toMatch(/waiting up to 10 min for another install in this checkout/)
  expect(output).toMatch(/reusing completed install/)
  expect(code).toBe(0)
  expect(createRequire(join(source, 'web/package.json'))('extra-only')).toBe('extra-only')
  expect(readdirSync(join(source, '.cache'))).toEqual([])
}, 60000)

test.skipIf(process.platform === 'win32')('a run that waited for the lock installs the inputs current when it got it', async () => {
  const { env, source } = fixture()
  prepareNodeDependencies({ env, reuse: true, source, workspaces: ['web'] })
  const lock = join(source, '.cache/node-deps.lock')
  json(lock, { host: hostname(), pid: process.pid, token: 'live' })
  const beat = setInterval(() => {
    const now = new Date()
    utimesSync(lock, now, now)
  }, 200)
  const waiter = spawn(process.execPath, cli(source, '--workspace', 'web', '--reuse'), { env, stdio: 'pipe' })
  let output = ''
  waiter.stdout.on('data', data => { output += data })
  waiter.stderr.on('data', data => { output += data })
  const exit = new Promise(done => waiter.on('close', done))

  try {
    await until(() => output.includes('waiting up to'))
    addExtraOnly(source, env)
  } finally {
    clearInterval(beat)
    rmSync(lock, { force: true })
  }

  expect(await exit).toBe(0)
  expect(output).not.toMatch(/reusing completed install/)
  expect(createRequire(join(source, 'web/package.json'))('extra-only')).toBe('extra-only')
  prepareNodeDependencies({ env, install: false, reuse: true, source, workspaces: ['web'] })
}, 30000)

test.each([
  ['a pid reused by another process', { host: hostname(), pid: 1 }],
  ['another host', { host: 'devcontainer-3f1a9c', pid: 4242 }],
  ['the current process', { host: hostname(), pid: process.pid }]
])('a lock left by a killed run is broken: %s', (_, owner) => {
  const { env, source } = fixture()
  mkdirSync(join(source, '.cache'), { recursive: true })
  writeFileSync(join(source, '.cache/node-deps.lock'), JSON.stringify(owner))
  withLockTiming(FAST_DEAD_LOCK, () => {
    prepareNodeDependencies({ env, reuse: true, source, workspaces: ['web'] })
  })
  expect(createRequire(join(source, 'web/package.json'))('web-only')).toBe('web-only')
  expect(readdirSync(join(source, '.cache'))).toEqual([])
}, 30000)

test.skipIf(process.platform === 'win32')('waiting for a live install gives up with the remedy first', async () => {
  const { env, source } = fixture()
  prepareNodeDependencies({ env, reuse: true, source, workspaces: ['web'] })
  addExtraOnly(source, env)
  const pnpm = slowPnpm(roots, 30)
  const install = background(source, pnpm.env(env), '--workspace', 'web', '--reuse')
  await until(() => existsSync(pnpm.started))

  try {
    withLockTiming({ poll: 50, stale: 1_500, wait: 3_000 }, () => {
      expect(() => prepareNodeDependencies({ env, install: false, reuse: true, source, workspaces: ['web'] })).toThrow(
        /^node-deps: another install in this checkout is still running after 3 s; run again once it finishes/
      )
    })
  } finally {
    install.kill()
    await install.exit
  }
}, 60000)

test.skipIf(process.platform === 'win32').each([
  ['failed', 'rc=1'],
  ['succeeded', `'${pnpmCommand()}' "$@"; rc=$?`]
])('a run resumed after losing its lock touches nothing: its pnpm %s', async (_, install) => {
  const { env, source } = fixture()
  prepareNodeDependencies({ env, nativeToolchain: 'first', reuse: true, source, workspaces: ['web'] })
  const dir = dirname(source)
  const shim = (name, body) => {
    mkdirSync(join(dir, name))
    writeFileSync(
      join(dir, name, 'pnpm'),
      ['#!/bin/sh', `if [ "$1" = install ]; then ${body}; fi`, `exec '${pnpmCommand()}' "$@"`, ''].join('\n')
    )
    chmodSync(join(dir, name, 'pnpm'), 0o755)
    json(join(dir, name, 'package.json'), { name: 'pnpm', version: pnpmVersion() })

    return { ...env, PATH: `${join(dir, name)}${delimiter}${env.PATH}` }
  }
  const ownerEnv = shim('owner', `${install}; echo $PPID > '${dir}/owner.pid'; kill -STOP $PPID; exit $rc`)
  const slow = join(dir, 'slow-heartbeat.cjs')
  writeFileSync(
    slow,
    `if (!require('node:worker_threads').isMainThread) {
      const setInterval = globalThis.setInterval
      globalThis.setInterval = (fn, ms, ...args) => setInterval(fn, Math.max(ms, 600_000), ...args)
    }`
  )
  const owner = spawn(
    '/bin/sh',
    ['-c', '"$@"; echo $? > "$EXIT_FILE"', 'sh', process.execPath, '--require', slow, ...cli(source, '--workspace', 'web', '--reuse', '--native-toolchain', 'third')],
    { detached: true, env: { ...ownerEnv, EXIT_FILE: join(dir, 'owner.exit') }, stdio: 'pipe' }
  )
  let output = ''
  owner.stdout.on('data', data => { output += data })
  owner.stderr.on('data', data => { output += data })
  const ownerClosed = new Promise(done => owner.on('close', done))
  await until(() => existsSync(join(dir, 'owner.pid')))
  const takeover = shim(
    'takeover',
    [
      `'${pnpmCommand()}' "$@" || exit 1`,
      `cp web/node_modules/web-only/built '${dir}/takeover.built'`,
      `kill -CONT "$(cat '${dir}/owner.pid')"`,
      `while [ ! -s '${dir}/owner.exit' ]; do sleep 0.05; done`,
      `cp web/node_modules/web-only/built '${dir}/after-owner.built'`,
      `ls node_modules/.hermes-node-deps* > '${dir}/after-owner.receipts' 2>/dev/null; exit 0`
    ].join('; ')
  )
  withLockTiming({ grace: 500, poll: 50, stale: 800 }, () => {
    prepareNodeDependencies({ env: takeover, nativeToolchain: 'second', reuse: true, source, workspaces: ['web'] })
  })
  await ownerClosed
  expect(readFileSync(join(dir, 'owner.exit'), 'utf8').trim()).not.toBe('0')
  expect(output).toMatch(/this run lost the checkout lock/)
  expect(output).not.toMatch(/restored the previously installed/)
  expect(readFileSync(join(dir, 'after-owner.built'), 'utf8')).toBe(readFileSync(join(dir, 'takeover.built'), 'utf8'))
  expect(readFileSync(join(dir, 'after-owner.receipts'), 'utf8')).toBe('')
  expect(readFileSync(join(source, 'web/node_modules/web-only/built'), 'utf8')).toBe(readFileSync(join(dir, 'takeover.built'), 'utf8'))
  expect(readFileSync(join(source, 'node_modules/.hermes-node-deps.native-toolchain'), 'utf8')).toMatch(/"second"\n$/)
  expect(readdirSync(join(source, '.cache'))).toEqual([])
  prepareNodeDependencies({ env, install: false, nativeToolchain: 'second', reuse: true, source, workspaces: ['web'] })
  expect(() => prepareNodeDependencies({ env, install: false, nativeToolchain: 'third', reuse: true, source, workspaces: ['web'] })).toThrow(/disabled/)
}, 60000)

test.skipIf(process.platform === 'win32')("an owner stopped during its pnpm install cannot write into the next owner's trees", async () => {
  const { env, source } = fixture()
  prepareNodeDependencies({ env, nativeToolchain: 'first', reuse: true, source, workspaces: ['web'] })
  const dir = dirname(source)
  mkdirSync(join(dir, 'owner'))
  writeFileSync(
    join(dir, 'owner/pnpm'),
    [
      '#!/bin/sh',
      'if [ "$1" = install ]; then',
      `  touch '${dir}/owner.started'; sleep 1`,
      `  echo third > node_modules/.written-by-the-stopped-pnpm; '${pnpmCommand()}' "$@"; exit $?`,
      'fi',
      `exec '${pnpmCommand()}' "$@"`,
      ''
    ].join('\n')
  )
  chmodSync(join(dir, 'owner/pnpm'), 0o755)
  json(join(dir, 'owner/package.json'), { name: 'pnpm', version: pnpmVersion() })
  const owner = background(
    source,
    { ...env, PATH: `${join(dir, 'owner')}${delimiter}${env.PATH}` },
    '--workspace',
    'web',
    '--reuse',
    '--native-toolchain',
    'third'
  )
  await until(() => existsSync(join(dir, 'owner.started')))
  owner.stop()
  withLockTiming({ poll: 50, stale: 800 }, () => {
    prepareNodeDependencies({ env, nativeToolchain: 'second', reuse: true, source, workspaces: ['web'] })
  })
  const built = readFileSync(join(webOnly(source), 'built'), 'utf8')
  owner.resume()
  const { code, output } = await owner.exit
  await new Promise(done => setTimeout(done, 800))
  expect(code).not.toBe(0)
  expect(output).toMatch(/this run lost the checkout lock/)
  expect(existsSync(join(source, 'node_modules/.written-by-the-stopped-pnpm'))).toBe(false)
  expect(readFileSync(join(webOnly(source), 'built'), 'utf8')).toBe(built)
  expect(readFileSync(join(source, 'node_modules/.hermes-node-deps.native-toolchain'), 'utf8')).toMatch(/"second"\n$/)
  expect(readdirSync(join(source, '.cache'))).toEqual([])
  prepareNodeDependencies({ env, install: false, nativeToolchain: 'second', reuse: true, source, workspaces: ['web'] })
}, 60000)

test.skipIf(process.platform === 'win32')('a stopped owner still loses its pnpm when the relay was stopped before sending the child pid', async () => {
  const { env, source } = fixture()
  prepareNodeDependencies({ env, nativeToolchain: 'first', reuse: true, source, workspaces: ['web'] })
  const dir = dirname(source)
  mkdirSync(join(dir, 'owner'))
  writeFileSync(
    join(dir, 'owner/pnpm'),
    [
      '#!/bin/sh',
      'if [ "$1" = install ]; then',
      `  touch '${dir}/owner.started'; sleep 1`,
      `  echo third > node_modules/.written-by-the-stopped-pnpm; '${pnpmCommand()}' "$@"; exit $?`,
      'fi',
      `exec '${pnpmCommand()}' "$@"`,
      ''
    ].join('\n')
  )
  chmodSync(join(dir, 'owner/pnpm'), 0o755)
  json(join(dir, 'owner/package.json'), { name: 'pnpm', version: pnpmVersion() })
  const fault = join(dir, 'drop-watcher-pid.cjs')
  writeFileSync(
    fault,
    `
    const cp = require('node:child_process')
    const spawn = cp.spawn
    cp.spawn = (file, args = [], ...rest) => {
      const child = spawn(file, args, ...rest)
      if (file === process.execPath && args.some(arg => String(arg).endsWith('node-deps-watcher.mjs'))) {
        child.stdin.write = () => true
      }
      return child
    }
  `
  )
  const owner = background(
    source,
    { ...env, NODE_OPTIONS: `--require ${JSON.stringify(fault)}`, PATH: `${join(dir, 'owner')}${delimiter}${env.PATH}` },
    '--workspace',
    'web',
    '--reuse',
    '--native-toolchain',
    'third'
  )
  await until(() => existsSync(join(dir, 'owner.started')))
  owner.stop()
  withLockTiming({ poll: 50, stale: 800 }, () => {
    prepareNodeDependencies({ env, nativeToolchain: 'second', reuse: true, source, workspaces: ['web'] })
  })
  const built = readFileSync(join(webOnly(source), 'built'), 'utf8')
  owner.resume()
  const { code, output } = await owner.exit
  await new Promise(done => setTimeout(done, 800))
  expect(code).not.toBe(0)
  expect(output).toMatch(/this run lost the checkout lock/)
  expect(existsSync(join(source, 'node_modules/.written-by-the-stopped-pnpm'))).toBe(false)
  expect(readFileSync(join(webOnly(source), 'built'), 'utf8')).toBe(built)
}, 60000)

test.skipIf(process.platform === 'win32')('a transient heartbeat error does not let another run break a live lock', async () => {
  const { env, source } = fixture()
  prepareNodeDependencies({ env, reuse: true, source, workspaces: ['web'] })
  addExtraOnly(source, env)
  const dir = dirname(source)
  const fault = join(dir, 'utimes-fault.cjs')
  const recovered = join(dir, 'beat-recovered')
  writeFileSync(
    fault,
    `
    const fs = require('node:fs')
    if (!require('node:worker_threads').isMainThread) {
      const utimesSync = fs.utimesSync
      let beats = 0
      fs.utimesSync = (...args) => {
        if (++beats === 2 || beats === 3) throw Object.assign(new Error('EBUSY: resource busy or locked, utime'), { code: 'EBUSY' })
        const res = utimesSync(...args)
        if (beats === 4) fs.writeFileSync(${JSON.stringify(recovered)}, 'ok')
        return res
      }
    }
  `
  )
  const pnpm = slowPnpm(roots, 30)
  const install = spawn(process.execPath, ['--require', fault, ...cli(source, '--workspace', 'web', '--reuse')], {
    detached: true,
    env: pnpm.env(env),
    stdio: 'pipe'
  })
  await until(() => existsSync(pnpm.started))

  try {
    // Two dropped 1 s beats create a ~3 s gap; stale (5 s) leaves 2 s margin above
    // scheduling jitter while wait (8 s) still outlasts a heartbeat that never resumes.
    withLockTiming({ poll: 50, stale: 5_000, wait: 8_000 }, () => {
      expect(() => prepareNodeDependencies({ env, install: false, reuse: true, source, workspaces: ['web'] })).toThrow(
        /^node-deps: another install in this checkout is still running after 8 s/
      )
    })
    expect(existsSync(recovered)).toBe(true)
  } finally {
    process.kill(-install.pid, 'SIGKILL')
  }
}, 60000)

test('a dead lock that cannot be replaced still ends the wait', () => {
  const { env, source } = fixture()
  json(join(source, '.cache/node-deps.lock'), { host: 'elsewhere', pid: 1, token: 'dead' })
  const rename = fs.renameSync
  fs.renameSync = (from, to) => {
    if (String(to).endsWith('node-deps.lock')) {
      throw Object.assign(new Error('EPERM: operation not permitted, rename'), { code: 'EPERM' })
    }

    return rename(from, to)
  }
  syncBuiltinESMExports()

  try {
    withLockTiming({ poll: 40, stale: 300, wait: 1_000 }, () => {
      expect(() => prepareNodeDependencies({ env, install: false, reuse: true, source, workspaces: ['web'] })).toThrow(
        /^node-deps: another install in this checkout is still running after 1 s/
      )
    })
  } finally {
    fs.renameSync = rename
    syncBuiltinESMExports()
  }
}, 20000)

test('a leaked lock guard dated in the future does not block forever', () => {
  const { env, source } = fixture()
  mkdirSync(join(source, '.cache'), { recursive: true })
  writeFileSync(join(source, '.cache/node-deps.lock'), JSON.stringify({ host: 'gone', pid: 4242 }))
  writeFileSync(join(source, '.cache/node-deps.lock.guard'), '')
  const future = new Date(Date.now() + 10 * 60_000)
  utimesSync(join(source, '.cache/node-deps.lock.guard'), future, future)
  withLockTiming({ grace: 150, poll: 40, stale: 250, wait: 10_000 }, () => {
    prepareNodeDependencies({ env, reuse: true, source, workspaces: ['web'] })
  })
  expect(createRequire(join(source, 'web/package.json'))('web-only')).toBe('web-only')
  expect(readdirSync(join(source, '.cache'))).toEqual([])
}, 30000)
