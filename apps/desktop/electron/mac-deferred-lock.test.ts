import { describe, expect, it, vi } from 'vitest'

import { acquirePrimaryOrSecondaryLock } from './bundle-launch-handoff'
import type { InstallStamp } from './install-stamp'
import { readMacLiveLockOwnerBundle } from './mac-lock-owner'

const DMG_EXEC = '/Volumes/Hermes Agent/Hermes Agent.app/Contents/MacOS/Hermes Agent'
const INSTALLED = '/Applications/Hermes Agent.app'
const USER_DATA = '/Users/u/Library/Application Support/Hermes'

const stamp = (tag = 'v1.0.3'): InstallStamp => ({
  schemaVersion: 1,
  distribution: 'desktop-app',
  payload: 'bundled',
  source: 'build',
  tag,
  commit: 'abc1234567890',
  commitDate: 1700000000,
  branch: 'main',
  builtAt: '2026-12-09T00:00:00Z',
  dirty: false,
  baseVersion: '1.0.3',
  displayVersion: '1.0.3',
  distance: 0,
  updateMechanism: 'electron-updater'
})

/**
 * Electron 44 on macOS, as measured: a `requestSingleInstanceLock()` that loses BEFORE
 * `ready` suppresses `ready` forever; one that loses after `ready` notifies the holder.
 */
function fakeElectronApp(otherHoldsLock: boolean) {
  const state = { ready: false, readySuppressed: false, secondInstanceDelivered: 0, exits: 0, lockCalls: [] as boolean[] }
  let fireReady: () => void = () => undefined
  const whenReady = new Promise<void>(resolve => {
    fireReady = resolve
  })

  const app = {
    isPackaged: true,
    getPath: () => USER_DATA,
    getVersion: () => '1.0.3',
    exit: vi.fn(() => {
      state.exits += 1
    }),
    requestSingleInstanceLock: () => {
      state.lockCalls.push(state.ready)

      if (!otherHoldsLock) {
        return true
      }

      state.secondInstanceDelivered += 1

      if (!state.ready) {
        state.readySuppressed = true
      }

      return false
    },
    whenReady: () => whenReady,
    launchFinished: async () => {
      if (!state.readySuppressed) {
        state.ready = true
        fireReady()
      }

      await new Promise(resolve => setTimeout(resolve, 0))
    }
  }

  return { app, state }
}

/** Mirrors main.ts: lock pre-ready, exit unless handing off, then hand off or boot after ready. */
async function launch(opts: {
  otherHoldsLock: boolean
  ownerBundle: string | null
  tag?: string
  dmgVersion?: string
  argv?: string[]
}) {
  const { app, state } = fakeElectronApp(opts.otherHoldsLock)
  const handoff = vi.fn()
  const primaryBoot = vi.fn()
  const lock = acquirePrimaryOrSecondaryLock({
    app: app as never,
    installStamp: stamp(opts.tag),
    platform: 'darwin',
    execPath: DMG_EXEC,
    env: {},
    argv: opts.argv ?? ['Hermes Agent'],
    handoffCheck: {
      homeDir: '/Users/u',
      access: () => {
        throw Object.assign(new Error('read-only'), { code: 'EROFS' })
      },
      exists: target => target === INSTALLED,
      readBundleVersion: target => (target === INSTALLED ? '1.0.2' : (opts.dmgVersion ?? '1.0.3'))
    },
    readMacLockOwnerBundle: () => opts.ownerBundle
  })

  void app.whenReady().then(() => {
    if (lock.secondaryBundleHandoff) {
      handoff()
    } else if (lock.isPrimaryInstance) {
      primaryBoot()
    }
  })
  await app.launchFinished()

  return { lock, state, handoff, primaryBoot }
}

describe('macOS handoff-only launch facing a live older GUI', () => {
  it('reproduces the hang: a pre-ready lock loss suppresses ready, so the handoff prompt never runs', async () => {
    // No live-owner evidence -> the old ordering: lock requested before ready and lost.
    const { lock, state, handoff } = await launch({ otherHoldsLock: true, ownerBundle: null })

    expect(lock).toEqual({ isPrimaryInstance: false, secondaryBundleHandoff: true })
    expect(state.lockCalls).toEqual([false])
    expect(state.readySuppressed).toBe(true)
    expect(handoff).not.toHaveBeenCalled()
  })

  it('never requests the lock, never notifies the running GUI, and runs the handoff prompt', async () => {
    const { lock, state, handoff } = await launch({ otherHoldsLock: true, ownerBundle: INSTALLED })

    expect(lock).toEqual({ isPrimaryInstance: false, secondaryBundleHandoff: true })
    expect(state.lockCalls).toEqual([])
    expect(state.readySuppressed).toBe(false)
    expect(state.secondInstanceDelivered).toBe(0)
    expect(state.exits).toBe(0)
    expect(handoff).toHaveBeenCalledTimes(1)
  })

  it('downgrade bundles take the same deferred handoff (warning prompt)', async () => {
    const { lock, handoff } = await launch({ otherHoldsLock: true, ownerBundle: INSTALLED, dmgVersion: '1.0.1' })

    expect(lock.secondaryBundleHandoff).toBe(true)
    expect(handoff).toHaveBeenCalledTimes(1)
  })

  it('older GUI quitting mid-handoff: the process stays a lockless handoff, never a primary', async () => {
    const { lock, state, handoff, primaryBoot } = await launch({ otherHoldsLock: false, ownerBundle: INSTALLED })

    expect(lock.isPrimaryInstance).toBe(false)
    expect(state.lockCalls).toEqual([])
    expect(handoff).toHaveBeenCalledTimes(1)
    expect(primaryBoot).not.toHaveBeenCalled()
  })

  it('a launch carrying a deep link or summon flag delivers it to the running GUI and exits, never hanging', async () => {
    for (const extra of ['hermes://blueprint/x', '--close-preview']) {
      const { lock, state, handoff } = await launch({
        otherHoldsLock: true,
        ownerBundle: INSTALLED,
        argv: ['Hermes Agent', extra]
      })

      expect(lock).toEqual({ isPrimaryInstance: false, secondaryBundleHandoff: false })
      expect(state.lockCalls).toEqual([false])
      expect(state.secondInstanceDelivered).toBe(1)
      expect(state.exits).toBe(1)
      expect(handoff).not.toHaveBeenCalled()
    }
  })

  it('keeps the ordinary pre-ready lock when no live GUI owns it (stale or absent lock)', async () => {
    const { lock, state, primaryBoot, handoff } = await launch({ otherHoldsLock: false, ownerBundle: null })

    expect(lock).toEqual({ isPrimaryInstance: true, secondaryBundleHandoff: false })
    expect(state.lockCalls).toEqual([false])
    expect(primaryBoot).toHaveBeenCalledTimes(1)
    expect(handoff).not.toHaveBeenCalled()
  })

  it('never defers for same version, Canary, the same bundle, or non-macOS platforms', async () => {
    const same = await launch({ otherHoldsLock: true, ownerBundle: INSTALLED, dmgVersion: '1.0.2' })
    expect(same.lock).toEqual({ isPrimaryInstance: false, secondaryBundleHandoff: false })
    expect(same.state.exits).toBe(1)

    const canary = await launch({ otherHoldsLock: true, ownerBundle: INSTALLED, tag: 'v1.0.3-canary.20261209T120000Z' })
    expect(canary.lock.secondaryBundleHandoff).toBe(false)
    expect(canary.state.exits).toBe(1)

    const self = await launch({ otherHoldsLock: true, ownerBundle: '/Volumes/Hermes Agent/Hermes Agent.app' })
    expect(self.state.lockCalls).toEqual([false])

    const { app, state } = fakeElectronApp(true)
    const linux = acquirePrimaryOrSecondaryLock({
      app: app as never,
      installStamp: stamp(),
      platform: 'linux',
      execPath: '/opt/Hermes/hermes',
      env: {},
      argv: ['hermes'],
      readMacLockOwnerBundle: () => INSTALLED
    })
    expect(linux.isPrimaryInstance).toBe(false)
    expect(state.lockCalls).toEqual([false])
  })
})

describe('readMacLiveLockOwnerBundle', () => {
  const host = 'Manageds-Virtual-Machine.local'
  const base = {
    userDataDir: USER_DATA,
    hostname: host,
    selfPid: 4242,
    readLink: () => `${host}-9578`,
    isAlive: () => true,
    readExecutable: () => `${INSTALLED}/Contents/MacOS/Hermes Agent`
  }

  it('resolves the live owner .app from the <hostname>-<pid> SingletonLock symlink', () => {
    expect(readMacLiveLockOwnerBundle(base)).toBe(INSTALLED)
  })

  it('returns null for a dead, foreign-host, self-owned, missing, or non-bundle owner', () => {
    expect(readMacLiveLockOwnerBundle({ ...base, isAlive: () => false })).toBeNull()
    expect(readMacLiveLockOwnerBundle({ ...base, readLink: () => 'other-host.local-9578' })).toBeNull()
    expect(readMacLiveLockOwnerBundle({ ...base, selfPid: 9578 })).toBeNull()
    expect(
      readMacLiveLockOwnerBundle({
        ...base,
        readLink: () => {
          throw new Error('ENOENT')
        }
      })
    ).toBeNull()
    expect(readMacLiveLockOwnerBundle({ ...base, readExecutable: () => '/usr/bin/osascript' })).toBeNull()
    expect(readMacLiveLockOwnerBundle({ ...base, readExecutable: () => null })).toBeNull()
  })
})
