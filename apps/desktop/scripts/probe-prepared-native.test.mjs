import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import { spawnSync } from 'node:child_process'
import path from 'node:path'
import { test } from 'vitest'
import { spawnAdmissionChild } from './probe-prepared-native.mjs'
import { prepareDesktopNativeDependencies } from './stage-native-deps.mjs'

test('the native admission child refuses ordinary Node instead of certifying an Electron ABI', () => {
  const child = spawnSync(process.execPath, [path.join(import.meta.dirname, 'probe-prepared-native.mjs'), '--child', import.meta.dirname], {
    encoding: 'utf8', timeout: 5000, env: { ...process.env, ELECTRON_RUN_AS_NODE: '1' },
  })
  assert.notEqual(child.status, 0)
  assert.match(child.stderr, /Electron runtime required/)
})

test.runIf(process.platform === 'win32')('the Electron PTY probe exits after its shell despite ConPTY workers', async () => {
  const source = path.resolve(import.meta.dirname, '../../..')
  const out = fs.mkdtempSync(path.join(os.tmpdir(), 'native-exit-'))
  try {
    const native = path.join(out, 'native')
    prepareDesktopNativeDependencies({ source, out: native })
    const { default: electron } = await import('electron')
    const child = spawnSync(electron, [path.join(import.meta.dirname, 'probe-prepared-native.mjs'), '--child', native], {
      cwd: out, encoding: 'utf8', timeout: 15000, env: { ...process.env, ELECTRON_RUN_AS_NODE: '1' },
    })
    assert.equal(child.error, undefined)
    assert.equal(child.status, 0, child.stderr)
    const result = JSON.parse(child.stdout)
    assert.equal(result.arch, process.arch)
    assert.equal(result.exitCode, 0)
    assert.match(result.marker, /^hermes-pty-/)
  } finally {
    fs.rmSync(out, { recursive: true, force: true })
  }
}, 30000)

test('darwin admission gives cold first-exec Gatekeeper assessment a 90s budget while linux and win32 keep 15s', () => {
  const work = path.join(os.tmpdir(), 'probe-work')
  const nativeDeps = path.join(os.tmpdir(), 'native-deps')
  const timeouts = new Map()
  for (const platform of /** @type {const} */ (['darwin', 'linux', 'win32'])) {
    spawnAdmissionChild(path.join(work, 'Electron'), nativeDeps, {
      cwd: work,
      platform,
      spawn: (_cmd, _args, opts) => {
        timeouts.set(platform, { timeout: opts.timeout, runAsNode: opts.env?.ELECTRON_RUN_AS_NODE })
        return /** @type {any} */ ({ status: 0, stdout: '{}', stderr: '', error: undefined })
      },
    })
  }
  assert.deepEqual(timeouts.get('darwin'), { timeout: 90_000, runAsNode: '1' })
  assert.deepEqual(timeouts.get('linux'), { timeout: 15_000, runAsNode: '1' })
  assert.deepEqual(timeouts.get('win32'), { timeout: 15_000, runAsNode: '1' })
})

test('darwin admission retries once against the same extracted binary after a cold first-exec ETIMEDOUT', () => {
  const work = path.join(os.tmpdir(), 'probe-work')
  const electronBin = path.join(work, 'Electron.app', 'Contents', 'MacOS', 'Electron')
  const nativeDeps = path.join(os.tmpdir(), 'native-deps')
  /** @type {Array<{cmd: string, args: readonly string[]}>} */
  const calls = []
  const etimedout = Object.assign(new Error('spawnSync Electron ETIMEDOUT'), { code: 'ETIMEDOUT' })
  const result = spawnAdmissionChild(electronBin, nativeDeps, {
    cwd: work,
    platform: 'darwin',
    spawn: (cmd, args) => {
      calls.push({ cmd, args })
      if (calls.length === 1) {
        return /** @type {any} */ ({ status: null, stdout: '', stderr: '', error: etimedout })
      }
      return /** @type {any} */ ({ status: 0, stdout: '{"exitCode":0}\n', stderr: '', error: undefined })
    },
  })
  assert.equal(calls.length, 2)
  assert.equal(calls[0].cmd, electronBin)
  assert.equal(calls[1].cmd, calls[0].cmd)
  assert.equal(result.status, 0)
  assert.equal(result.error, undefined)
})

test('admission does not retry non-timeout child failures or non-darwin timeouts', () => {
  const work = path.join(os.tmpdir(), 'probe-work')
  const nativeDeps = path.join(os.tmpdir(), 'native-deps')
  let darwinNonTimeoutCalls = 0
  const childFailure = spawnAdmissionChild(path.join(work, 'Electron'), nativeDeps, {
    cwd: work,
    platform: 'darwin',
    spawn: () => {
      darwinNonTimeoutCalls += 1
      return /** @type {any} */ ({ status: 1, stdout: '', stderr: 'Prepared Electron PTY timed out', error: undefined })
    },
  })
  assert.equal(darwinNonTimeoutCalls, 1)
  assert.equal(childFailure.status, 1)

  let linuxTimeoutCalls = 0
  const etimedout = Object.assign(new Error('spawnSync electron ETIMEDOUT'), { code: 'ETIMEDOUT' })
  const linuxTimeout = spawnAdmissionChild(path.join(work, 'electron'), nativeDeps, {
    cwd: work,
    platform: 'linux',
    spawn: () => {
      linuxTimeoutCalls += 1
      return /** @type {any} */ ({ status: null, stdout: '', stderr: '', error: etimedout })
    },
  })
  assert.equal(linuxTimeoutCalls, 1)
  assert.equal(/** @type {NodeJS.ErrnoException} */ (linuxTimeout.error).code, 'ETIMEDOUT')
})
