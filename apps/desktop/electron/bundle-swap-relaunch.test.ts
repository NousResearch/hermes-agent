import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, describe, expect, it, vi } from 'vitest'

import {
  BUNDLE_SWAP_RELAUNCH_FLAG,
  relaunchIntoSwappedBundle,
  restartIntoSwappedBundle,
  type SwappedBundleRestartHost
} from './bundle-swap'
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

describe('restarting into a swapped bundle', () => {
  function restartHost(relaunchArgs: () => Promise<string[]>, state: { edits: boolean; quitting: boolean }) {
    const events: unknown[] = []

    const host = {
      relaunchArgs,
      isQuitting: () => state.quitting,
      relaunch: (relaunched: string[]) => void events.push(relaunched),
      markCleanExit: () => void events.push('clean exit'),
      exit: () => void events.push('exit'),
      log: () => undefined
    }

    return { events, host }
  }

  function atUpdateGate(host: SwappedBundleRestartHost, state: { edits: boolean }) {
    const resourcesPath = tempDir()
    const stamp = { commit: 'b'.repeat(40), builtAt: '2' }
    fs.writeFileSync(path.join(resourcesPath, 'install-stamp.json'), JSON.stringify(stamp))

    return relaunchIntoSwappedBundle({
      ...host,
      isPackaged: true,
      argv: ['/opt/hermes/hermes', ...ARGV],
      running: { commit: 'a'.repeat(40), builtAt: '1' },
      resourcesPath,
      hasUnsavedEdits: () => state.edits
    })
  }

  const fromAboutPage = (host: SwappedBundleRestartHost, state: { edits: boolean }) =>
    restartIntoSwappedBundle({ ...host, declinedForUnsavedEdits: async () => state.edits })

  const sandboxed = () => args(ARGV, { platform: 'darwin' })

  describe.each([
    ['the update gate', atUpdateGate, [...ARGV, BUNDLE_SWAP_RELAUNCH_FLAG]],
    ['the About page', fromAboutPage, ARGV]
  ])('from %s', (_name, restart, relaunched) => {
    it('keeps the launch arguments and records a clean exit before leaving', async () => {
      const state = { edits: false, quitting: false }
      const { events, host } = restartHost(sandboxed, state)

      await restart(host, state)
      expect(events).toEqual([relaunched, 'clean exit', 'exit'])
    })

    it.each(['edits', 'quitting'] as const)('does not relaunch when %s begins during the sandbox probe', async key => {
      const state = { edits: false, quitting: false }
      let finishProbe: (probed: string[]) => void = () => undefined
      const { events, host } = restartHost(() => new Promise(resolve => (finishProbe = resolve)), state)

      const restarting = restart(host, state)
      await Promise.resolve()
      state[key] = true
      finishProbe([])
      await restarting
      expect(events).toEqual([])
    })

    it('records nothing when the relaunch cannot be scheduled', async () => {
      const state = { edits: false, quitting: false }
      const { events, host } = restartHost(sandboxed, state)

      const relaunch = () => {
        throw new Error('spawn failed')
      }

      await restart({ ...host, relaunch }, state).catch(() => undefined)
      expect(events).toEqual([])
    })
  })

  it('does not relaunch when the user quits while the unsaved-edits question is open', async () => {
    const state = { edits: false, quitting: false }
    const { events, host } = restartHost(sandboxed, state)

    const declinedForUnsavedEdits = async () => {
      state.quitting = true

      return false
    }

    await restartIntoSwappedBundle({ ...host, declinedForUnsavedEdits })
    expect(events).toEqual([])
  })

  it('tells the update gate whether to park or to go on booting', async () => {
    const state = { edits: false, quitting: false }
    const { host } = restartHost(sandboxed, state)

    expect(await atUpdateGate(host, state)).toBe(true)
    state.edits = true
    expect(await atUpdateGate(host, state)).toBe(false)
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
