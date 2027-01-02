import { EventEmitter } from 'node:events'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { describe, expect, it, vi } from 'vitest'

import { appImageReplaceable, AppImageStrategy, type AppImageStrategyDeps } from './appimage'

function fixture(overrides: Partial<AppImageStrategyDeps> = {}) {
  const events: string[] = []
  const emitter = new EventEmitter()

  const info = {
    version: '0.99.1',
    files: [{ url: 'Hermes-0.99.1-linux-arm64.AppImage', sha512: 'x' }],
    releaseDate: '',
    path: '',
    sha512: ''
  }

  const deps: AppImageStrategyDeps = {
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
      on: emitter.on.bind(emitter) as AppImageStrategyDeps['updater']['on'],
      removeListener: emitter.removeListener.bind(emitter) as AppImageStrategyDeps['updater']['removeListener']
    },
    channel: 'canary',
    appVersion: '0.99.0',
    appImage: '/home/u/Applications/Hermes-0.99.0-linux-arm64.AppImage',
    feedUrl: 'https://updates.example/releases/linux/canary/',
    canReplace: () => true,
    beforeInstall: vi.fn(async () => {
      events.push('stop')
    }),
    verifyStateCompat: vi.fn(async () => ({
      ok: true as const,
      status: 'compatible' as const,
      targetVersion: '0.99.1',
      profilesChecked: 1,
      reason: 'compatible'
    })),
    onInstallFailure: vi.fn(async () => {
      events.push('restore')
    }),
    emitProgress: vi.fn(),
    ...overrides
  }

  return { deps, events, emitter, strategy: new AppImageStrategy(deps) }
}

describe('AppImage strategy', () => {
  it('stops nothing until the companion of the update is ready', async () => {
    const prepareCompanion = vi.fn(async (_version: string) => {
      events.push('companion')
    })
    const { events, strategy } = fixture({ light: true, prepareCompanion })
    prepareCompanion.mockRejectedValueOnce(new Error('offline'))

    await expect(strategy.apply()).rejects.toThrow('offline')
    expect(events).not.toContain('stop')

    await strategy.apply()
    expect(prepareCompanion).toHaveBeenLastCalledWith('0.99.1', expect.any(Function))
    expect(events.slice(-3)).toEqual(['companion', 'stop', 'install'])
  })

  it('counts joining a background download as the download step', async () => {
    const { deps, strategy } = fixture()
    const download = Promise.withResolvers<string[]>()
    vi.mocked(deps.updater.downloadUpdate).mockReturnValueOnce(download.promise)
    const background = strategy.prepare()
    await vi.waitFor(() => expect(deps.updater.downloadUpdate).toHaveBeenCalled())

    const steps: string[] = []
    const applied = strategy.apply({ onStep: step => steps.push(step) })
    expect(steps).toEqual(['fetch'])
    download.resolve([])
    await background
    await applied
    expect(deps.updater.downloadUpdate).toHaveBeenCalledTimes(1)
  })

  it('follows a joined background update from its download into its prepare step', async () => {
    const held = Promise.withResolvers<void>()
    const hold = vi.fn(() => held.promise)
    const { deps, strategy } = fixture({ unpackDownload: hold })
    const download = Promise.withResolvers<string[]>()
    vi.mocked(deps.updater.downloadUpdate).mockReturnValueOnce(download.promise)
    const background = strategy.prepare()
    await vi.waitFor(() => expect(deps.updater.downloadUpdate).toHaveBeenCalled())

    const steps: string[] = []
    const applied = strategy.apply({ onStep: step => steps.push(step) })
    download.resolve(['update.AppImage.zst'])
    await vi.waitFor(() => expect(hold).toHaveBeenCalled())
    expect(steps).toEqual(['fetch', 'prepare'])
    held.resolve()
    await background
    await applied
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
    const unpacked = Promise.withResolvers<void>()
    const unpackDownload = vi.fn(() => unpacked.promise)
    const { deps, strategy } = fixture({ unpackDownload })
    vi.mocked(deps.updater.downloadUpdate).mockResolvedValueOnce(['update.AppImage.zst'])
    const background = strategy.prepare()
    await vi.waitFor(() => expect(unpackDownload).toHaveBeenCalled())

    const steps: string[] = []
    const applied = strategy.apply({ onStep: step => steps.push(step) })
    expect(steps).toEqual(['prepare'])
    unpacked.resolve()
    await background
    await applied
  })

  it('marks the download before it starts and the install after teardown', async () => {
    const { events, strategy } = fixture()
    await strategy.apply({ onStep: step => events.push(`step:${step}`) })
    expect(events.slice(events.indexOf('step:fetch'))).toEqual([
      'step:fetch',
      'download',
      'step:prepare',
      'stop',
      'step:install',
      'install'
    ])
  })

  it('checks without downloading, then downloads before stopping the backends and installs once', async () => {
    const { strategy, events, emitter } = fixture()
    expect(await strategy.check()).toMatchObject({
      supported: true,
      mechanism: 'electron-updater',
      channel: 'canary',
      currentVersion: '0.99.0',
      latestTag: 'v0.99.1',
      updateAvailable: true
    })
    expect(events).toEqual(['check'])
    events.length = 0
    expect(await strategy.apply()).toMatchObject({ ok: true, handedOff: true, bundled: true })
    expect(events).toEqual(['check', 'download', 'stop', 'install'])
    expect(emitter.listenerCount('download-progress')).toBe(0)
    expect(emitter.listenerCount('error')).toBe(0)
  })

  it('offers the new AppImage from the feed instead of downloading when its folder is not writable', async () => {
    const { strategy, events, deps } = fixture({ canReplace: () => false })
    const result = await strategy.apply()
    expect(result).toMatchObject({
      ok: false,
      error: 'appimage-not-writable',
      downloadUrl: 'https://updates.example/releases/linux/canary/Hermes-0.99.1-linux-arm64.AppImage'
    })
    expect(result.message).toContain('/home/u/Applications is not writable')
    expect(result.message).toContain(String(result.downloadUrl))
    expect(events).toEqual(['check'])
    expect(deps.onInstallFailure).not.toHaveBeenCalled()
  })

  it('restarts the backends when the replacement fails, which electron-updater reports only as an event', async () => {
    const { strategy, events, deps, emitter } = fixture()
    vi.mocked(deps.updater.quitAndInstall).mockImplementationOnce(() => {
      events.push('install')
      emitter.emit('error', new Error('EACCES: permission denied, unlink'))
    })
    await expect(strategy.apply()).rejects.toThrow('EACCES')
    expect(events).toEqual(['check', 'download', 'stop', 'install', 'restore'])
    expect(emitter.listenerCount('error')).toBe(0)
  })

  it('keeps the backends running when the download fails', async () => {
    const { strategy, events, deps } = fixture()
    vi.mocked(deps.updater.downloadUpdate).mockRejectedValueOnce(new Error('sha512 checksum mismatch'))
    await expect(strategy.apply()).rejects.toThrow('sha512')
    expect(events).toEqual(['check'])
  })

  it('does nothing when the feed has no newer release, and reports no update so no restart notice shows', async () => {
    const { deps, strategy, events } = fixture()
    const info = { version: '0.99.0', files: [], releaseDate: '', path: '', sha512: '' }
    vi.mocked(deps.updater.checkForUpdates).mockResolvedValue({
      isUpdateAvailable: false,
      updateInfo: info,
      versionInfo: info
    })
    expect(await strategy.apply()).toEqual({ ok: true, updateAvailable: false, mechanism: 'electron-updater' })
    expect(events).toEqual([])
  })

  it('names an inactive updater instead of reporting no update', async () => {
    const { deps, strategy } = fixture()
    vi.mocked(deps.updater.checkForUpdates).mockResolvedValue(null)
    await expect(strategy.check()).rejects.toThrow('AppImage updater is not active')
  })

  it('pre-stages the delta download in the background so apply skips downloading and restarts immediately', async () => {
    const { deps, strategy, events } = fixture()

    expect(await strategy.prepare()).toEqual({ version: '0.99.1' })
    expect(events).toEqual(['check', 'download'])
    expect(await strategy.check()).toMatchObject({
      updateAvailable: true,
      preparedVersion: '0.99.1',
      prestageStatus: 'ready',
      prestageSupported: true
    })

    events.length = 0
    expect(await strategy.apply()).toEqual({ ok: true, bundled: true, handedOff: true, mechanism: 'electron-updater' })
    expect(events).toEqual(['check', 'stop', 'install'])
    expect(deps.updater.downloadUpdate).toHaveBeenCalledTimes(1)
  })

  it('is ready to restart only once the update is unpacked, and unpacks it once', async () => {
    let unpacked = (): void => undefined
    const unpackDownload = vi.fn(() => new Promise<void>(resolve => (unpacked = resolve)))
    const { deps, strategy, events } = fixture({ unpackDownload })
    vi.mocked(deps.updater.downloadUpdate).mockResolvedValue(['/cache/Hermes-0.99.1.AppImage'])

    const preparing = strategy.prepare()
    await vi.waitFor(() => expect(unpackDownload).toHaveBeenCalledWith('/cache/Hermes-0.99.1.AppImage'))
    expect(strategy.preparedVersion()).toBeUndefined()
    expect((await strategy.check()).prestageStatus).toBeUndefined()

    // Clicking now waits for the unpack instead of restarting into another one.
    const applying = strategy.apply()
    await new Promise(resolve => setImmediate(resolve))
    expect(events).not.toContain('stop')
    expect(deps.emitProgress).toHaveBeenLastCalledWith(expect.objectContaining({ stage: 'prepare' }))

    unpacked()
    expect(await preparing).toEqual({ version: '0.99.1' })
    expect(await applying).toMatchObject({ ok: true, handedOff: true })
    expect(events.slice(-2)).toEqual(['stop', 'install'])
    expect(unpackDownload).toHaveBeenCalledTimes(1)
  })

  it('unpacks while the running version still works when nothing was prepared ahead', async () => {
    const { deps, strategy, events } = fixture({
      unpackDownload: vi.fn(async () => {
        events.push('unpack')
      })
    })
    vi.mocked(deps.updater.downloadUpdate).mockResolvedValue(['/cache/Hermes-0.99.1.AppImage'])

    await strategy.apply()

    expect(events).toEqual(['check', 'unpack', 'stop', 'install'])
    expect(deps.emitProgress).toHaveBeenCalledWith({
      stage: 'prepare',
      message: 'Unpacking the update.',
      percent: null
    })
  })

  it('blocks before teardown and install when saved-state compatibility fails (incompatible, unverified, or omitted)', async () => {
    const blocked = {
      ok: false as const,
      stopClass: 'incompatible_saved_state' as const,
      status: 'incompatible_upgrade',
      reason: 'default (incompatible_upgrade: retired_feat)',
      explanation: { message: 'Hermes kept your install', detail: 'detail' },
      blockedProfiles: []
    }
    const { strategy, events, deps } = fixture({ verifyStateCompat: vi.fn(async () => blocked) })
    vi.mocked(deps.updater.downloadUpdate).mockImplementationOnce(async () => {
      events.push('download')

      return ['/cache/Hermes-0.99.1.AppImage']
    })

    const result = await strategy.apply()
    expect(result).toMatchObject({
      ok: false,
      mechanism: 'electron-updater',
      error: 'incompatible_saved_state',
      stopClass: 'incompatible_saved_state'
    })
    expect(result.message).toContain('retired_feat')
    expect(deps.verifyStateCompat).toHaveBeenCalledWith(['/cache/Hermes-0.99.1.AppImage'])
    expect(events).toEqual(['check', 'download'])

    // Missing verifier fails closed without stopping the running backend.
    const omitted = fixture({ verifyStateCompat: undefined })
    const omittedRes = await omitted.strategy.apply()
    expect(omittedRes).toMatchObject({
      ok: false,
      error: 'state_compat_unverified',
      stopClass: 'state_compat_unverified'
    })
    expect(omitted.events).toEqual(['check', 'download'])

    // Throwing verifier fails closed and drops stale prepared entry when cached file is gone.
    const throwing = fixture({
      verifyStateCompat: vi.fn(async () => {
        throw new Error('probe crashed')
      })
    })
    vi.mocked(throwing.deps.updater.downloadUpdate).mockImplementationOnce(async () => {
      throwing.events.push('download')

      return ['/nonexistent/Hermes-0.99.1.AppImage']
    })
    await throwing.strategy.prepare()
    expect(throwing.strategy.preparedVersion()).toBe('0.99.1')
    const throwRes = await throwing.strategy.apply()
    expect(throwRes).toMatchObject({ ok: false, error: 'state_compat_unverified' })
    expect(throwing.strategy.preparedVersion()).toBeUndefined()
    expect(throwing.events).toEqual(['check', 'download', 'check'])
  })
})

describe('appImageReplaceable', () => {
  it('needs write access to the folder holding the AppImage, not to the file', () => {
    const dir: string = fs.mkdtempSync(path.join(os.tmpdir(), 'appimage-dir-'))

    try {
      const image: string = path.join(dir, 'Hermes.AppImage')
      fs.writeFileSync(image, '')
      fs.chmodSync(image, 0o555)
      expect(appImageReplaceable(image)).toBe(true)
      fs.chmodSync(dir, 0o555)
      expect(appImageReplaceable(image)).toBe(process.getuid?.() === 0)
    } finally {
      fs.chmodSync(dir, 0o755)
      fs.rmSync(dir, { recursive: true, force: true })
    }
  })
})
