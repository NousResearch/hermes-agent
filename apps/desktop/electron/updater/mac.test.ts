import { EventEmitter } from 'node:events'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, describe, expect, it, onTestFinished, vi } from 'vitest'

import { macReadOnlyBundleReason, MacStrategy, type MacStrategyDeps, prepareMacInstall } from './mac'
import { consumePendingRelaunch, reportFailedMacUpdate } from './relaunch'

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

  it('does not repeat a warning when the launch cannot claim the marker', async () => {
    const app = installation()
    const { deps } = fixture()
    await new MacStrategy({ ...deps, relaunchApp: app }).apply()
    const unlinkSync = () => {
      throw new Error('marker unavailable')
    }
    expect(consumePendingRelaunch(app, deps.appVersion, { unlinkSync }).failedTarget).toBeUndefined()
    expect(consumePendingRelaunch(app, deps.appVersion).failedTarget).toBe('0.29.0')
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

  it('does not interpret a same-version feed entry as a failed upgrade', async () => {
    const app = installation()
    const { deps } = fixture()
    await new MacStrategy({ ...deps, appVersion: '0.29.0', relaunchApp: app }).apply()
    const result = consumePendingRelaunch(app, '0.29.0')
    expect(result.failedTarget).toBeUndefined()
    expect(result.wasUpdateRelaunch).toBe(false)
  })

  it('recognizes the installed target and does not report an unrelated build as success', async () => {
    const app = installation()
    for (const current of ['0.29.0', '0.30.0']) {
      const { deps } = fixture()
      await new MacStrategy({ ...deps, relaunchApp: app }).apply()
      const result = consumePendingRelaunch(app, current)
      expect(result.wasUpdateRelaunch).toBe(current === '0.29.0')
      expect(result.failedTarget).toBeUndefined()
    }
  })

  it.each([0, 1])('only opens Updates on explicit consent (button %i)', async response => {
    const open = vi.fn()
    const showMessageBox = vi.fn(async () => ({ response, checkboxChecked: false }))
    await reportFailedMacUpdate('0.28.0', '0.29.0', { showMessageBox }, open, vi.fn())
    expect(showMessageBox).toHaveBeenCalledWith(expect.objectContaining({ cancelId: 1, type: 'warning' }))
    expect(open).toHaveBeenCalledTimes(response === 0 ? 1 : 0)
  })

  it('never records a handoff when gateway shutdown fails', async () => {
    const app = installation()
    const { deps } = fixture()
    vi.mocked(deps.beforeInstall).mockRejectedValueOnce(new Error('gateway busy'))
    await expect(new MacStrategy({ ...deps, relaunchApp: app }).apply()).rejects.toThrow('gateway busy')
    expect(deps.updater.quitAndInstall).not.toHaveBeenCalled()
    expect(consumePendingRelaunch(app, deps.appVersion)).toEqual({ wasUpdateRelaunch: false })
  })

  it('does not leave a failed swap notice when quit throws synchronously', async () => {
    const app = installation()
    const { deps } = fixture()
    deps.updater.quitAndInstall = () => {
      throw new Error('quit refused')
    }
    await expect(new MacStrategy({ ...deps, relaunchApp: app }).apply()).rejects.toThrow('quit refused')
    expect(consumePendingRelaunch(app, deps.appVersion)).toEqual({ wasUpdateRelaunch: false })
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
