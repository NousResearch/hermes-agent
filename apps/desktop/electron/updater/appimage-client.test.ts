import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, describe, expect, it, vi } from 'vitest'

const { client } = vi.hoisted(() => ({
  client: {
    autoDownload: true,
    autoInstallOnAppQuit: true,
    autoRunAppAfterInstall: false,
    channel: '',
    allowPrerelease: true,
    allowDowngrade: true,
    on: vi.fn(),
    setFeedURL: vi.fn(),
    checkForUpdates: vi.fn(async () => null)
  }
}))

vi.mock('electron-updater', () => ({
  default: {
    AppImageUpdater: class {
      constructor() {
        return client
      }
    }
  }
}))

import { APPIMAGE_ROLLBACK_BACKUP_ENV } from '../relaunch-target'

import { createAppImageStrategy, type RelaunchHost, relaunchUpdatedAppImage } from './appimage-client'

let resources: string | undefined

afterEach((): void => {
  vi.clearAllMocks()

  if (resources) {
    fs.rmSync(resources, { recursive: true, force: true })
    resources = undefined
  }

  Reflect.deleteProperty(process, 'resourcesPath')
})

const IMAGE = '/home/u/Applications/Hermes-0.99.0-linux-arm64.AppImage'

/** The packaged build's resources: electron-builder writes app-update.yml only when the build had a feed. */
function packagedResources(feedUrl: string | null): void {
  resources = fs.mkdtempSync(path.join(os.tmpdir(), 'appimage-resources-'))

  if (feedUrl) {
    fs.writeFileSync(path.join(resources, 'app-update.yml'), `provider: generic\nurl: ${feedUrl}\nchannel: stable\n`)
  }

  Object.defineProperty(process, 'resourcesPath', { value: resources, configurable: true })
}

function deps(feedBaseUrl = '', channel: 'stable' | 'canary' = 'stable'): Parameters<typeof createAppImageStrategy>[0] {
  return {
    channel,
    feedBaseUrl,
    appVersion: '0.99.0',
    log: vi.fn(),
    emitProgress: vi.fn(),
    beforeInstall: vi.fn(),
    onInstallFailure: vi.fn()
  }
}

describe('AppImage client wiring', () => {
  it('uses the baked app-update.yml by default and forbids implicit installs or downgrades', async () => {
    packagedResources('https://updates.example/releases/linux/stable/')
    const strategy = createAppImageStrategy(deps(), IMAGE, 'arm64')
    expect(strategy.mechanism).toBe('electron-updater')
    expect(client.setFeedURL).not.toHaveBeenCalled()
    await expect(strategy.check()).rejects.toThrow('not active')
    expect(client.autoDownload).toBe(false)
    expect(client.autoInstallOnAppQuit).toBe(false)
    expect(client.autoRunAppAfterInstall).toBe(true)
    expect(client.allowDowngrade).toBe(false)
    expect(client.channel).toBe('stable')
    expect(client.allowPrerelease).toBe(false)
  })

  it.each(['', 'https://updates.example/'])(
    'leaves a build made without app-update.yml to be updated by hand (feed base %j)',
    async feedBaseUrl => {
      packagedResources(null)
      const strategy = createAppImageStrategy(deps(feedBaseUrl), IMAGE, 'arm64')
      expect(strategy.mechanism).toBe('external')
      await expect(strategy.check()).resolves.toMatchObject({ supported: false, mechanism: 'external' })
      expect(client.on).not.toHaveBeenCalled()
      expect(client.setFeedURL).not.toHaveBeenCalled()
    }
  )

  it.each(['stable', 'canary'] as const)('overrides the %s feed with the directory the release publishes', channel => {
    packagedResources('https://baked.example/releases/linux/stable/')
    createAppImageStrategy(deps('https://updates.example/', channel), IMAGE, 'arm64')
    expect(client.setFeedURL).toHaveBeenCalledWith({
      provider: 'generic',
      url: `https://updates.example/releases/linux/${channel}/`,
      channel,
      useMultipleRangeRequest: false
    })
    expect(client.channel).toBe(channel)
    expect(client.allowPrerelease).toBe(channel === 'canary')
  })

  it('takes a loopback test feed but never a plain-http remote one', () => {
    packagedResources('https://baked.example/releases/linux/canary/')
    createAppImageStrategy(deps('http://127.0.0.1:8765', 'canary'), IMAGE, 'arm64')
    expect(client.setFeedURL).toHaveBeenCalledWith({
      provider: 'generic',
      url: 'http://127.0.0.1:8765/releases/linux/canary/',
      channel: 'canary',
      useMultipleRangeRequest: false
    })
    expect(() => createAppImageStrategy(deps('http://updates.example'), IMAGE, 'arm64')).toThrow('HTTPS')
  })

  it('updates Light from its own feed, with no bundled agent to check or unpack', async () => {
    packagedResources('https://baked.example/releases/linux/light/canary/')
    const appDir = fs.mkdtempSync(path.join(os.tmpdir(), 'appimage-light-'))
    const image = path.join(appDir, 'HermesLight-0.99.0-linux-arm64.AppImage')
    const info = { version: '0.99.1', files: [], releaseDate: '', path: '', sha512: '' }

    const updater = {
      on: vi.fn(),
      removeListener: vi.fn(),
      setFeedURL: vi.fn(),
      checkForUpdates: vi.fn(async () => ({ isUpdateAvailable: true, updateInfo: info, versionInfo: info })),
      downloadUpdate: vi.fn(async () => [path.join(appDir, 'download.AppImage')]),
      quitAndInstall: vi.fn()
    }

    // No hermesHome: full Desktop refuses to install without one, and Light has no saved state to check.
    const light = { ...deps('https://updates.example/', 'canary'), light: true }

    try {
      const strategy = createAppImageStrategy(light, image, 'arm64', updater as never)
      expect(updater.setFeedURL).toHaveBeenCalledWith(
        expect.objectContaining({ url: 'https://updates.example/releases/linux/light/canary/', channel: 'canary' })
      )
      await expect(strategy.apply()).resolves.toMatchObject({ ok: true, handedOff: true })
      expect(updater.quitAndInstall).toHaveBeenCalledOnce()
      // Unpacking an image that has no payload would log a failure on every update.
      expect(light.log).not.toHaveBeenCalled()
    } finally {
      fs.rmSync(appDir, { recursive: true, force: true })
    }
  })

  it('fails closed in apply() when hermesHome is missing or download yields != 1 file', async () => {
    packagedResources('https://updates.example/releases/linux/stable/')
    const appDir = fs.mkdtempSync(path.join(os.tmpdir(), 'appimage-writable-'))
    const image = path.join(appDir, 'Hermes-0.99.0-linux-arm64.AppImage')
    const info = { version: '0.99.1', files: [], releaseDate: '', path: '', sha512: '' }
    const makeUpdater = (files: string[]) =>
      ({
        on: vi.fn(),
        removeListener: vi.fn(),
        checkForUpdates: vi.fn(async () => ({ isUpdateAvailable: true, updateInfo: info, versionInfo: info })),
        downloadUpdate: vi.fn(async () => files),
        quitAndInstall: vi.fn()
      }) as never

    try {
      const noHome = deps()
      const strategy = createAppImageStrategy(noHome, image, 'arm64', makeUpdater(['/tmp/a.AppImage']))
      await expect(strategy.apply()).resolves.toMatchObject({ ok: false, error: 'state_compat_unverified' })
      expect(noHome.beforeInstall).not.toHaveBeenCalled()

      const badCount = { ...deps(), hermesHome: path.join(appDir, '.hermes') }
      await expect(createAppImageStrategy(badCount, image, 'arm64', makeUpdater([])).apply()).resolves.toMatchObject({
        ok: false,
        error: 'state_compat_unverified'
      })
      expect(badCount.beforeInstall).not.toHaveBeenCalled()
    } finally {
      fs.rmSync(appDir, { recursive: true, force: true })
    }
  })
})

describe('relaunchUpdatedAppImage', () => {
  const mount = '/tmp/.mount_HermesAb12'

  function launch(env: NodeJS.ProcessEnv) {
    const dir: string = fs.mkdtempSync(path.join(os.tmpdir(), 'appimage-relaunch-'))
    const target: string = path.join(dir, 'Hermes-0.99.1-linux-arm64.AppImage')
    fs.writeFileSync(target, '#!/bin/sh\n', { mode: 0o755 })
    const spawn = vi.fn() as unknown as RelaunchHost['spawn']

    relaunchUpdatedAppImage(target, env, {
      argv: [`${mount}/hermes`, '--no-sandbox', '--remote-debugging-port=9222', 'hermes://open'],
      execPath: `${mount}/hermes`,
      spawn
    })

    return { target, spawn: vi.mocked(spawn) }
  }

  it('hands the new image to the after-exit relauncher with launch flags and without this mount', () => {
    const { target, spawn } = launch({
      APPIMAGE: IMAGE,
      APPDIR: mount,
      PATH: `${mount}/usr/bin:/usr/bin`,
      LD_LIBRARY_PATH: `${mount}/usr/lib`,
      HERMES_DESKTOP_READY_FD: '5',
      [APPIMAGE_ROLLBACK_BACKUP_ENV]: '.stale.hermes-rollback-11111111-1111-1111-1111-111111111111',
      APPIMAGE_SILENT_INSTALL: 'true'
    })

    expect(spawn).toHaveBeenCalledTimes(1)
    expect(spawn.mock.calls[0]).toHaveLength(4)
    const [file, args, env] = spawn.mock.calls[0]
    expect(file).toBe(target)
    expect(args).toEqual(['--no-sandbox', 'hermes://open'])
    expect(env).toMatchObject({ PATH: '/usr/bin', APPIMAGE_SILENT_INSTALL: 'true' })
    expect(env).not.toHaveProperty('APPDIR')
    expect(env).not.toHaveProperty('LD_LIBRARY_PATH')
    expect(env).not.toHaveProperty('HERMES_DESKTOP_READY_FD')
    expect(env).not.toHaveProperty(APPIMAGE_ROLLBACK_BACKUP_ENV)
    expect(env).not.toHaveProperty('APPIMAGE_EXTRACT_AND_RUN')
  })

  it('starts the new image without FUSE when this one ran extracted', () => {
    const extracted = '/tmp/appimage_extracted_0123abcd'
    const { spawn } = launch({ APPIMAGE: IMAGE, APPDIR: extracted, PATH: `${extracted}/usr/bin:/usr/bin` })
    expect(spawn.mock.calls[0][2]).toMatchObject({ APPIMAGE_EXTRACT_AND_RUN: '1' })
  })

  it('refuses before quitting when the new image cannot be started', () => {
    const spawn = vi.fn() as unknown as RelaunchHost['spawn']
    expect(() =>
      relaunchUpdatedAppImage(
        '/nonexistent/Hermes.AppImage',
        { APPIMAGE: IMAGE, APPDIR: mount },
        {
          argv: [],
          execPath: `${mount}/hermes`,
          spawn
        }
      )
    ).toThrow('cannot be started')
    expect(spawn).not.toHaveBeenCalled()
  })

  it('forwards rollback options as the 5th spawn argument only when supplied', () => {
    const dir: string = fs.mkdtempSync(path.join(os.tmpdir(), 'appimage-relaunch-rb-'))
    const target: string = path.join(dir, 'Hermes-0.99.1-linux-arm64.AppImage')
    fs.writeFileSync(target, '#!/bin/sh\n', { mode: 0o755 })
    const spawn = vi.fn() as unknown as RelaunchHost['spawn']
    const rollback = { backup: path.join(dir, '.bak'), current: IMAGE, removeOnRestore: target }

    try {
      relaunchUpdatedAppImage(
        target,
        { APPIMAGE: IMAGE, APPDIR: mount },
        { argv: [`${mount}/hermes`], execPath: `${mount}/hermes`, spawn },
        rollback
      )
      expect(spawn).toHaveBeenCalledWith(target, [], expect.any(Object), `${mount}/hermes`, { rollback })
    } finally {
      fs.rmSync(dir, { recursive: true, force: true })
    }
  })
})
