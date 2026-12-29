import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, describe, expect, it, vi } from 'vitest'

import { BUNDLE_SWAP_RELAUNCH_FLAG, relaunchIntoSwappedBundle } from './bundle-swap'
import { bundleSwapRelaunchArgs, type BundleSwapRelaunchHost, usernsSandboxAvailable } from './bundle-swap-relaunch'
import {
  decideWindowsSandboxLaunch,
  markSandboxCleanExit,
  readSandboxMarker,
  writeSandboxMarker
} from './windows-sandbox-fallback'

const ARGV = ['--ozone-platform=wayland', 'hermes://session/abc']
const ROOT_HELPER = { uid: 0, mode: 0o104755, isFile: () => true }
const USER_HELPER = { uid: 1000, mode: 0o100755, isFile: () => true }

const missing = (): never => {
  throw new Error('ENOENT')
}

function args(argv: readonly string[], overrides: Partial<BundleSwapRelaunchHost> = {}) {
  return bundleSwapRelaunchArgs(argv, {
    platform: 'linux',
    env: {},
    executable: '/opt/hermes/hermes',
    lstat: () => USER_HELPER,
    usernsSandboxAvailable: async () => false,
    log: () => undefined,
    ...overrides
  })
}

const scratch: string[] = []

function tempDir() {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'bundle-swap-relaunch-'))
  scratch.push(dir)

  return dir
}

afterEach(() => {
  for (const dir of scratch.splice(0)) {
    fs.rmSync(dir, { force: true, recursive: true })
  }
})

describe('bundleSwapRelaunchArgs', () => {
  it.each(['darwin', 'win32'] as const)('restarts a sandboxed app sandboxed on %s', async platform => {
    expect(await args(ARGV, { platform })).toEqual(ARGV)
  })

  it('adds nothing when the helper beside the executable is setuid root', async () => {
    const lstat = vi.fn(() => ROOT_HELPER)

    expect(await args(ARGV, { lstat, usernsSandboxAvailable: async () => true })).toEqual(ARGV)
    expect(lstat).toHaveBeenCalledWith(path.join('/opt/hermes', 'chrome-sandbox'))
  })

  it.each([
    ['owned by the user', () => USER_HELPER],
    ['root-owned without setuid', () => ({ ...ROOT_HELPER, mode: 0o100755 })],
    ['setuid but not root', () => ({ ...ROOT_HELPER, uid: 1000 })],
    ['not a regular file', () => ({ ...ROOT_HELPER, isFile: () => false })],
    ['missing', missing]
  ])('uses the user-namespace sandbox when the helper is %s', async (_name, lstat) => {
    expect(await args(ARGV, { lstat, usernsSandboxAvailable: async () => true })).toEqual([
      ...ARGV,
      '--disable-setuid-sandbox'
    ])
  })

  it('drops the sandbox, and says so, only when nothing on the host can back it', async () => {
    const log = vi.fn()

    expect(await args(ARGV, { log })).toEqual([...ARGV, '--no-sandbox'])
    expect(log).toHaveBeenCalledOnce()
  })

  it.each([
    ['--no-sandbox', [...ARGV, '--no-sandbox'], {}],
    ['ELECTRON_DISABLE_SANDBOX', ARGV, { ELECTRON_DISABLE_SANDBOX: '1' }],
    ['--disable-setuid-sandbox', [...ARGV, '--disable-setuid-sandbox'], {}]
  ])('keeps the choice this launch already made with %s', async (_name, argv, env) => {
    expect(await args(argv, { env })).toEqual(argv)
    expect(await args(argv, { env, usernsSandboxAvailable: async () => true })).toEqual(argv)
  })
})

describe('relaunchIntoSwappedBundle', () => {
  function gate(unsaved: { edits: boolean }, relaunchArgs: () => Promise<string[]>) {
    const resourcesPath = tempDir()
    const stamp = { commit: 'b'.repeat(40), builtAt: '2' }
    fs.writeFileSync(path.join(resourcesPath, 'install-stamp.json'), JSON.stringify(stamp))
    const events: unknown[] = []

    const result = relaunchIntoSwappedBundle({
      isPackaged: true,
      argv: ['/opt/hermes/hermes', ...ARGV],
      running: { commit: 'a'.repeat(40), builtAt: '1' },
      resourcesPath,
      relaunchArgs,
      hasUnsavedEdits: () => unsaved.edits,
      relaunch: relaunched => events.push(relaunched),
      exit: () => events.push('exit'),
      log: () => undefined
    })

    return { events, result }
  }

  it('restarts a sandboxed app with its launch arguments and the one-shot flag, then exits', async () => {
    const { events, result } = gate({ edits: false }, () => args(ARGV, { platform: 'darwin' }))

    expect(await result).toBe(true)
    expect(events).toEqual([[...ARGV, BUNDLE_SWAP_RELAUNCH_FLAG], 'exit'])
  })

  it('stays up when an edit is typed while the sandbox is being probed', async () => {
    const unsaved = { edits: false }

    const { events, result } = gate(unsaved, async () => {
      unsaved.edits = true

      return []
    })

    expect(await result).toBe(false)
    expect(events).toEqual([])
  })
})

describe('usernsSandboxAvailable', () => {
  const probe = (restricted: null | string, exits: () => Promise<unknown>) =>
    usernsSandboxAvailable((() => restricted ?? missing()) as unknown as typeof fs.readFileSync, exits as never)

  it('follows unshare unless AppArmor restricts user namespaces', async () => {
    const works = async () => ({ stdout: '', stderr: '' })

    expect(await probe(null, works)).toBe(true)
    expect(await probe('0\n', works)).toBe(true)
    expect(await probe('1\n', works)).toBe(false)
    expect(await probe(null, () => Promise.reject(new Error('exit 1')))).toBe(false)
  })
})

describe('markSandboxCleanExit', () => {
  it('lets the restarted app try the sandbox when the interrupted boot was a post-update probe', () => {
    const dir = tempDir()
    const relaunched = () =>
      decideWindowsSandboxLaunch({
        platform: 'linux',
        argv: [],
        env: {},
        marker: readSandboxMarker(dir),
        appVersion: '2'
      })
    writeSandboxMarker(dir, { state: 'booting', reprobe: true, bootAborts: 0 })
    expect(relaunched().enable).toBe(true)

    markSandboxCleanExit(dir, false, 'linux')
    expect(relaunched().enable).toBe(false)
  })

  it('leaves an engaged fallback, and platforms without the marker, alone', () => {
    const dir = tempDir()
    markSandboxCleanExit(dir, false, 'darwin')
    expect(readSandboxMarker(dir)).toBeNull()

    writeSandboxMarker(dir, { state: 'fallback', reason: 'boot-loop', version: '2' })
    markSandboxCleanExit(dir, true, 'linux')
    expect(readSandboxMarker(dir)).toEqual({ state: 'fallback', reason: 'boot-loop', version: '2' })
  })
})
