import { EventEmitter } from 'node:events'

import { afterEach, describe, expect, it, vi } from 'vitest'

import {
  MAC_VERIFY_TIMEOUT_MS,
  macReadOnlyBundleReason,
  MacStrategy,
  type MacStrategyDeps,
  prepareMacInstall
} from './mac'

function fixture() {
  const events: string[] = []
  const emitter = new EventEmitter()
  const info = { version: '0.29.0', files: [], releaseDate: '', path: '', sha512: '' }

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

  it('pre-stages download and Squirrel verification in the background so apply jumps straight to stop and quitAndInstall', async () => {
    const { deps, strategy, events } = fixture()

    expect(await strategy.prepare()).toEqual({ version: '0.29.0' })
    expect(events).toEqual(['check', 'download', 'verify'])
    expect(await strategy.check()).toMatchObject({
      updateAvailable: true,
      preparedVersion: '0.29.0',
      prestageStatus: 'ready',
      prestageSupported: true
    })

    events.length = 0
    expect(await strategy.apply()).toEqual({ ok: true, bundled: true, handedOff: true, mechanism: 'electron-updater' })
    expect(events).toEqual(['check', 'stop', 'install'])
    expect(deps.updater.downloadUpdate).toHaveBeenCalledTimes(1)
    expect(deps.prepareInstall).toHaveBeenCalledTimes(1)
  })
})
