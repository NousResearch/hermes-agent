import { EventEmitter } from 'node:events'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, describe, expect, it, onTestFinished, vi } from 'vitest'

import {
  MAC_VERIFY_TIMEOUT_MS,
  macReadOnlyBundleReason,
  MacStrategy,
  type MacStrategyDeps,
  prepareMacInstall
} from './mac'
import { consumePendingRelaunch } from './relaunch'

function fixture(version = '0.29.0') {
  const events: string[] = []
  const emitter = new EventEmitter()
  const info = { version, files: [], releaseDate: '', path: '', sha512: '' }

  const deps: MacStrategyDeps = {
    updater: {
      checkForUpdates: vi.fn(async () => {
        events.push('check')

        return { isUpdateAvailable: true, updateInfo: info, versionInfo: info }
      }),
      downloadUpdate: vi.fn(async () => {
        events.push('download')

        return []
      }),
      quitAndInstall: vi.fn(() => {
        events.push('install')
      }),
      on: emitter.on.bind(emitter) as MacStrategyDeps['updater']['on'],
      removeListener: emitter.removeListener.bind(emitter) as MacStrategyDeps['updater']['removeListener']
    },
    channel: 'canary',
    appVersion: '0.28.0',
    prepareInstall: vi.fn(async () => {
      events.push('verify')
    }),
    verifyStateCompat: vi.fn(async () => ({
      ok: true as const,
      status: 'compatible' as const,
      targetVersion: '0.29.0',
      profilesChecked: 1,
      reason: 'compatible'
    })),
    beforeInstall: vi.fn(async () => {
      events.push('stop')
    }),
    onInstallFailure: vi.fn(async () => {
      events.push('restore')
    }),
    emitProgress: vi.fn()
  }

  return { deps, events, emitter, strategy: new MacStrategy(deps) }
}

afterEach(() => vi.useRealTimers())

describe('macOS strategy', () => {
  function installation() {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'mac-handoff-'))
    onTestFinished(() => fs.rmSync(dir, { recursive: true, force: true }))
    return { getPath: () => dir }
  }

  it('counts joining a background download as the download step', async () => {
    const { deps, strategy } = fixture()
    const download = Promise.withResolvers<string[]>()
    vi.mocked(deps.updater.downloadUpdate).mockReturnValueOnce(download.promise)
    const background = strategy.prepare()
    await vi.waitFor(() => expect(deps.updater.downloadUpdate).toHaveBeenCalled())

    const steps: string[] = []
    const applied = strategy.apply({ onStep: step => steps.push(step) })
    expect(steps).toEqual(['fetch'])
    expect(deps.emitProgress).not.toHaveBeenCalledWith(expect.objectContaining({ stage: 'prepare' }))
    download.resolve([])
    await background
    await applied
    expect(deps.updater.downloadUpdate).toHaveBeenCalledTimes(1)
  })

  it('follows a joined background update from its download into its prepare step', async () => {
    const { deps } = fixture()
    const held = Promise.withResolvers<void>()
    const hold = vi.fn(() => held.promise)
    const strategy = new MacStrategy({ ...deps, light: true, prepareInstall: hold })
    const download = Promise.withResolvers<string[]>()
    vi.mocked(deps.updater.downloadUpdate).mockReturnValueOnce(download.promise)
    const background = strategy.prepare()
    await vi.waitFor(() => expect(deps.updater.downloadUpdate).toHaveBeenCalled())

    const steps: string[] = []
    const applied = strategy.apply({ onStep: step => steps.push(step) })
    download.resolve([])
    await vi.waitFor(() => expect(hold).toHaveBeenCalled())
    expect(steps).toEqual(['fetch', 'prepare'])
    expect(deps.emitProgress).toHaveBeenCalledWith(expect.objectContaining({ stage: 'prepare', percent: null }))
    held.resolve()
    await background
    await applied
  })

  it('reports light verification only once when Apply joins during download verification', async () => {
    const { deps } = fixture()
    const verify = Promise.withResolvers<void>()
    const verifyDownload = vi.fn(() => verify.promise)
    const strategy = new MacStrategy({ ...deps, light: true, verifyDownload })
    const preparing = strategy.prepare()
    await vi.waitFor(() => expect(verifyDownload).toHaveBeenCalled())
    expect(deps.emitProgress).not.toHaveBeenCalled()
    const applying = strategy.apply()
    expect(deps.emitProgress).toHaveBeenCalledWith(expect.objectContaining({ stage: 'prepare' }))
    verify.resolve()
    await preparing
    await applying
    const progress = vi.mocked(deps.emitProgress).mock.calls.map(([event]) => event.stage)
    expect(progress.filter(stage => stage === 'prepare')).toHaveLength(1)
    expect(progress.at(-1)).toBe('restart')
    expect(deps.prepareInstall).toHaveBeenCalledTimes(1)
  })

  it('stops reporting steps to an update that has ended', async () => {
    const { deps, strategy } = fixture()
    const steps: string[] = []
    vi.mocked(deps.updater.checkForUpdates).mockResolvedValueOnce(null)
    await expect(strategy.apply({ onStep: step => steps.push(step) })).rejects.toThrow('not active')
    await strategy.prepare()
    expect(deps.updater.downloadUpdate).toHaveBeenCalled()
    expect(steps).toEqual([])
  })

  it('does not carry the prepare step of an earlier background update into the next one', async () => {
    const { deps, strategy } = fixture()
    await strategy.prepare()

    const check = Promise.withResolvers<null>()
    vi.mocked(deps.updater.checkForUpdates).mockReturnValueOnce(check.promise)
    const background = strategy.prepare()
    const steps: string[] = []
    const applied = strategy.apply({ onStep: step => steps.push(step) })
    expect(steps).toEqual(['fetch'])
    check.resolve(null)
    await expect(background).rejects.toThrow('not active')
    await applied
  })

  it('counts joining a background update that is already downloaded as the prepare step', async () => {
    const { deps } = fixture()
    const verified = Promise.withResolvers<void>()
    const prepareInstall = vi.fn(() => verified.promise)
    const strategy = new MacStrategy({ ...deps, light: true, prepareInstall })
    const background = strategy.prepare()
    await vi.waitFor(() => expect(prepareInstall).toHaveBeenCalled())

    const steps: string[] = []
    const applied = strategy.apply({ onStep: step => steps.push(step) })
    expect(steps).toEqual(['prepare'])
    expect(deps.emitProgress).toHaveBeenCalledWith({
      stage: 'prepare',
      message: 'Verifying the signed macOS update.',
      percent: null
    })
    verified.resolve()
    await background
    await applied
  })

  it('marks the download before it starts and the install once the update can no longer be called back', async () => {
    const { events, strategy } = fixture()
    await strategy.apply({ onStep: step => events.push(`step:${step}`) })
    const start = events.indexOf('step:fetch')
    expect(events.slice(start, start + 6)).toEqual([
      'step:fetch',
      'download',
      'step:prepare',
      'verify',
      'step:install',
      'stop'
    ])
  })

  it('records the intended build only after teardown and reports the old build once', async () => {
    const app = installation()
    const { deps } = fixture()
    const noMarker = () => expect(consumePendingRelaunch(app, deps.appVersion)).toEqual({ wasUpdateRelaunch: false })
    const strategy = new MacStrategy({
      ...deps,
      relaunchApp: app,
      beforeInstall: async () => {
        noMarker()
      }
    })
    await strategy.prepare()
    noMarker()
    await strategy.apply()
    // ShipIt can exhaust all its retries without returning an error to the old process.
    expect(consumePendingRelaunch(app, deps.appVersion)).toMatchObject({
      wasUpdateRelaunch: false,
      failedTarget: '0.29.0'
    })
    expect(consumePendingRelaunch(app, deps.appVersion)).toEqual({ wasUpdateRelaunch: false })
  })

  it('distinguishes canary builds with the same base version', async () => {
    const app = installation()
    const current = '1.0.6+canary.20261210T065530Z'
    const target = '1.0.6+canary.20261213T065224Z'
    const { deps } = fixture(target)
    const strategy = new MacStrategy({ ...deps, appVersion: current, relaunchApp: app })
    await strategy.apply()
    expect(consumePendingRelaunch(app, current).failedTarget).toBe(target)
    await strategy.apply()
    expect(consumePendingRelaunch(app, target).wasUpdateRelaunch).toBe(true)
  })

  it('checks the release, verifies before teardown, and installs once', async () => {
    const { strategy, events, emitter } = fixture()
    expect(await strategy.check()).toMatchObject({ channel: 'canary', latestTag: 'v0.29.0', updateAvailable: true })
    events.length = 0
    expect(await strategy.apply()).toMatchObject({ ok: true, handedOff: true })
    expect(events).toEqual(['check', 'download', 'verify', 'stop', 'install'])
    expect(emitter.listenerCount('download-progress')).toBe(0)
  })

  it.each([
    ['App Translocation', '/private/var/folders/x/T/AppTranslocation/1F2E/d/Hermes.app', undefined],
    ['a mounted disk image', '/Volumes/Hermes/Hermes.app', 'EROFS']
  ])('refuses before any download or teardown when run from %s', async (_label, bundlePath, code) => {
    const { deps, events } = fixture()

    const access = vi.fn(() => {
      if (code) {
        throw Object.assign(new Error('read-only file system'), { code })
      }
    })

    const strategy = new MacStrategy({ ...deps, bundlePath, access })
    await expect(strategy.apply()).rejects.toThrow('drag Hermes into the Applications folder')
    expect(events).toEqual([])
    expect(deps.emitProgress).toHaveBeenCalledWith(expect.objectContaining({ stage: 'error' }))
  })

  it('leaves a writable or admin-owned Applications folder to Squirrel', () => {
    expect(macReadOnlyBundleReason('/Applications/Hermes.app', () => undefined)).toBeNull()

    const eacces = () => {
      throw Object.assign(new Error('permission denied'), { code: 'EACCES' })
    }

    expect(macReadOnlyBundleReason('/Applications/Hermes.app', eacces)).toBeNull()
  })

  it.each(['downloadUpdate', 'prepareInstall'] as const)('keeps backends alive on %s failure', async failure => {
    const { deps, strategy, events, emitter } = fixture()
    vi.mocked(failure === 'downloadUpdate' ? deps.updater.downloadUpdate : deps.prepareInstall).mockRejectedValueOnce(
      new Error('invalid update')
    )
    await expect(strategy.apply()).rejects.toThrow('invalid update')
    expect(events).not.toContain('stop')
    expect(events).not.toContain('install')
    expect(emitter.listenerCount('download-progress')).toBe(0)
  })

  it('does not install when the provider reports no newer release', async () => {
    const { deps, strategy, events } = fixture()
    const info = { version: '0.27.0', files: [], releaseDate: '', path: '', sha512: '' }
    vi.mocked(deps.updater.checkForUpdates).mockResolvedValue({
      isUpdateAvailable: false,
      updateInfo: info,
      versionInfo: info
    })
    await strategy.apply()
    expect(events).toEqual([])
    expect(deps.updater.downloadUpdate).not.toHaveBeenCalled()
  })

  it('refuses a substituted pinned version or artifact before native signature preparation', async (): Promise<void> => {
    const { deps, events } = fixture()
    deps.expectedVersion = '0.30.0'
    await expect(new MacStrategy(deps).apply()).rejects.toThrow('pinned channel version')
    expect(events).toEqual(['check'])
    deps.expectedVersion = '0.29.0'

    deps.verifyDownload = async (): Promise<void> => {
      throw new Error('artifact digest mismatch')
    }

    await expect(new MacStrategy(deps).apply()).rejects.toThrow('artifact digest')
    expect(events).not.toContain('verify')
    expect(events).not.toContain('stop')
  })

  it('restores the backend if install handoff throws', async () => {
    const { deps, strategy, events } = fixture()
    vi.mocked(deps.updater.quitAndInstall).mockImplementation(() => {
      throw new Error('handoff failed')
    })
    await expect(strategy.apply()).rejects.toThrow('handoff failed')
    expect(events.slice(-2)).toEqual(['stop', 'restore'])
  })

  it('preserves the handoff error when backend recovery also fails', async (): Promise<void> => {
    const { deps, strategy, emitter } = fixture()
    const handoff = new Error('native handoff failed')
    const recovery = new Error('backend recovery failed')
    vi.mocked(deps.updater.quitAndInstall).mockImplementation((): never => {
      throw handoff
    })
    vi.mocked(deps.onInstallFailure).mockRejectedValue(recovery)
    await expect(strategy.apply()).rejects.toMatchObject({ cause: handoff, errors: [handoff, recovery] })
    expect(deps.emitProgress).toHaveBeenLastCalledWith({
      stage: 'error',
      message: 'native handoff failed; backend recovery failed',
      percent: null
    })
    expect(emitter.listenerCount('download-progress')).toBe(0)
  })

  it('rejects simultaneous apply calls', async () => {
    const { deps, strategy } = fixture()
    let release!: () => void
    vi.mocked(deps.prepareInstall).mockImplementation(
      () =>
        new Promise(resolve => {
          release = resolve
        })
    )
    const applying = strategy.apply()
    await vi.waitFor(() => expect(deps.prepareInstall).toHaveBeenCalledOnce())
    await expect(strategy.apply()).rejects.toThrow('already in progress')
    await expect(strategy.check()).rejects.toThrow('already in progress')
    release()
    await applying
  })
})

describe('native signature verification', () => {
  it('waits for native readiness and removes both listeners', async () => {
    const native = Object.assign(new EventEmitter(), { checkForUpdates: vi.fn() })
    let ready = false

    const pending = prepareMacInstall(native).then(() => {
      ready = true
    })

    await Promise.resolve()
    expect(ready).toBe(false)
    native.emit('update-downloaded')
    await pending
    expect(native.listenerCount('error')).toBe(0)
    expect(native.listenerCount('update-downloaded')).toBe(0)
  })

  it('surfaces native rejection and bounds a missing readiness event', async () => {
    vi.useFakeTimers()
    const native = Object.assign(new EventEmitter(), { checkForUpdates: vi.fn() })
    const rejected = expect(prepareMacInstall(native)).rejects.toThrow('bad signature')
    native.emit('error', new Error('bad signature'))
    await rejected
    const timeout = expect(prepareMacInstall(native, 2000)).rejects.toThrow('timed out')
    await vi.advanceTimersByTimeAsync(2000)
    await timeout
    expect(native.listenerCount('error')).toBe(0)
    expect(native.listenerCount('update-downloaded')).toBe(0)
    expect(native.listenerCount('update-not-available')).toBe(0)
  })

  it('allows large macOS bundle verification past 2 minutes and bounds a stuck check at the default timeout', async () => {
    vi.useFakeTimers()
    const native = Object.assign(new EventEmitter(), { checkForUpdates: vi.fn() })

    let resolved = false
    const slowVerify = prepareMacInstall(native).then(() => {
      resolved = true
    })

    // Exceeds the former 120s timeout while Squirrel unpacks and verifies a bundled app.
    await vi.advanceTimersByTimeAsync(180_000)
    expect(resolved).toBe(false)
    native.emit('update-downloaded')
    await slowVerify
    expect(resolved).toBe(true)
    expect(native.listenerCount('error')).toBe(0)
    expect(native.listenerCount('update-downloaded')).toBe(0)
    expect(native.listenerCount('update-not-available')).toBe(0)

    const stuck = expect(prepareMacInstall(native)).rejects.toThrow('macOS update verification timed out.')
    await vi.advanceTimersByTimeAsync(MAC_VERIFY_TIMEOUT_MS)
    await stuck
    expect(native.listenerCount('error')).toBe(0)
    expect(native.listenerCount('update-downloaded')).toBe(0)
    expect(native.listenerCount('update-not-available')).toBe(0)
  })

  it('fails fast if Squirrel emits update-not-available instead of waiting for timeout', async () => {
    vi.useFakeTimers()
    const native = Object.assign(new EventEmitter(), { checkForUpdates: vi.fn() })
    const rejected = expect(prepareMacInstall(native)).rejects.toThrow('no update available to verify')
    native.emit('update-not-available')
    await rejected
    expect(native.listenerCount('error')).toBe(0)
    expect(native.listenerCount('update-downloaded')).toBe(0)
    expect(native.listenerCount('update-not-available')).toBe(0)
  })

  it('pre-stages download in the background and defers Squirrel handoff until apply passes D7b', async () => {
    const { deps, strategy, events } = fixture()

    expect(await strategy.prepare()).toEqual({ version: '0.29.0' })
    expect(events).toEqual(['check', 'download'])
    expect(deps.prepareInstall).not.toHaveBeenCalled()
    expect(await strategy.check()).toMatchObject({
      updateAvailable: true,
      preparedVersion: '0.29.0',
      prestageStatus: 'ready',
      prestageSupported: true
    })

    events.length = 0
    expect(await strategy.apply()).toEqual({ ok: true, bundled: true, handedOff: true, mechanism: 'electron-updater' })
    expect(events).toEqual(['check', 'verify', 'stop', 'install'])
    expect(deps.updater.downloadUpdate).toHaveBeenCalledTimes(1)
    expect(deps.prepareInstall).toHaveBeenCalledTimes(1)
  })

  it('blocks bundled macOS installs before Squirrel preparation or teardown when saved-state compatibility fails or is omitted, and skips Light', async () => {
    const { deps, events } = fixture()
    vi.mocked(deps.updater.downloadUpdate).mockImplementationOnce(async () => {
      events.push('download')

      return ['/cache/Hermes-0.29.0-mac.zip']
    })
    const blockedStrategy = new MacStrategy({
      ...deps,
      verifyStateCompat: vi.fn(async () => ({
        ok: false as const,
        stopClass: 'incompatible_saved_state' as const,
        status: 'incompatible_downgrade',
        reason: 'default (incompatible_downgrade: future_mac_feat)',
        explanation: { message: 'Hermes kept your install', detail: 'detail' },
        blockedProfiles: []
      }))
    })
    // Even after background prestage, Squirrel.Mac is never invoked when D7b blocks apply.
    expect(await blockedStrategy.prepare()).toEqual({ version: '0.29.0' })
    expect(deps.prepareInstall).not.toHaveBeenCalled()
    const blockedRes = await blockedStrategy.apply()
    expect(blockedRes).toMatchObject({
      ok: false,
      error: 'incompatible_saved_state',
      stopClass: 'incompatible_saved_state'
    })
    expect(blockedRes.message).toContain('future_mac_feat')
    expect(deps.prepareInstall).not.toHaveBeenCalled()
    expect(events).toEqual(['check', 'download', 'check'])

    // Omitted verifier on bundled build fails closed before prepareInstall.
    const omitted = fixture()
    const omittedRes = await new MacStrategy({ ...omitted.deps, verifyStateCompat: undefined }).apply()
    expect(omittedRes).toMatchObject({ ok: false, error: 'state_compat_unverified' })
    expect(omitted.deps.prepareInstall).not.toHaveBeenCalled()
    expect(omitted.events).toEqual(['check', 'download'])

    // Light build has no local agent payload and skips the gate.
    const light = fixture()
    const lightRes = await new MacStrategy({ ...light.deps, light: true, verifyStateCompat: undefined }).apply()
    expect(lightRes).toMatchObject({ ok: true, handedOff: true })
    expect(light.events).toEqual(['check', 'download', 'verify', 'stop', 'install'])
  })

  it('clears preparedVersion on prepareInstall failure so a retry re-downloads and re-verifies', async () => {
    const { deps } = fixture()
    const verifyDownload = vi.fn(async () => undefined)
    const strategy = new MacStrategy({ ...deps, verifyDownload })

    expect(await strategy.prepare()).toEqual({ version: '0.29.0' })
    expect(strategy.preparedVersion()).toBe('0.29.0')

    vi.mocked(deps.prepareInstall).mockRejectedValueOnce(new Error('squirrel rejected archive'))
    await expect(strategy.apply()).rejects.toThrow('squirrel rejected archive')
    expect(strategy.preparedVersion()).toBeUndefined()
    expect((await strategy.check()).preparedVersion).toBeUndefined()

    expect(await strategy.apply()).toMatchObject({ ok: true, handedOff: true })
    expect(deps.updater.downloadUpdate).toHaveBeenCalledTimes(2)
    expect(verifyDownload).toHaveBeenCalledTimes(2)
    expect(deps.prepareInstall).toHaveBeenCalledTimes(2)
  })

  it('verifies Light builds with Squirrel during prepare() and refuses to advertise rejected archives', async () => {
    const rejected = fixture()
    vi.mocked(rejected.deps.prepareInstall).mockRejectedValueOnce(new Error('bad light signature'))
    const rejectedStrategy = new MacStrategy({ ...rejected.deps, light: true, verifyStateCompat: undefined })

    await expect(rejectedStrategy.prepare()).rejects.toThrow('bad light signature')
    expect(rejected.deps.prepareInstall).toHaveBeenCalledTimes(1)
    expect(rejectedStrategy.preparedVersion()).toBeUndefined()
    expect((await rejectedStrategy.check()).preparedVersion).toBeUndefined()

    const { deps, events } = fixture()
    const lightStrategy = new MacStrategy({ ...deps, light: true, verifyStateCompat: undefined })
    expect(await lightStrategy.prepare()).toEqual({ version: '0.29.0' })
    expect(events).toEqual(['check', 'download', 'verify'])
    expect(lightStrategy.preparedVersion()).toBe('0.29.0')
    expect(deps.emitProgress).not.toHaveBeenCalled()

    events.length = 0
    expect(await lightStrategy.apply()).toEqual({
      ok: true,
      bundled: true,
      handedOff: true,
      mechanism: 'electron-updater'
    })
    expect(events).toEqual(['check', 'stop', 'install'])
    expect(deps.prepareInstall).toHaveBeenCalledTimes(1)
  })
})
