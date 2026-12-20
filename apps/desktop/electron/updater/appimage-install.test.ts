import { type ChildProcess, spawn } from 'node:child_process'
import { EventEmitter } from 'node:events'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import type { AppAdapter } from 'electron-updater/out/AppAdapter'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { RelaunchingAppImageUpdater, relaunchUpdatedAppImage } from './appimage-client'

let dir: string
let appImage: string | undefined

beforeEach((): void => {
  dir = fs.mkdtempSync(path.join(os.tmpdir(), 'appimage-install-'))
  appImage = process.env.APPIMAGE
})

afterEach((): void => {
  vi.restoreAllMocks()
  process.env.APPIMAGE = appImage

  if (appImage === undefined) {
    delete process.env.APPIMAGE
  }

  fs.rmSync(dir, { recursive: true, force: true })
})

function app(): AppAdapter {
  return {
    version: '0.99.0',
    name: 'Hermes',
    isPackaged: true,
    appUpdateConfigPath: path.join(dir, 'app-update.yml'),
    userDataPath: dir,
    baseCachePath: dir,
    whenReady: async () => undefined,
    relaunch: vi.fn(),
    quit: vi.fn(),
    onQuit: vi.fn()
  }
}

/** Exercise the real updater install entry point with a local download fixture. */
function install(
  oldName: string,
  newName: string,
  fixture?: 'missing-download' | 'blocked-destination' | 'dotted-path'
) {
  const old: string = path.join(dir, 'Applications', oldName)
  const downloaded: string = path.join(dir, 'pending', newName)
  fs.mkdirSync(path.dirname(old))
  fs.mkdirSync(path.dirname(downloaded))
  fs.writeFileSync(old, 'old build', { mode: 0o755 })
  fs.writeFileSync(downloaded, 'new build', { mode: 0o755 })
  process.env.APPIMAGE = old

  const relaunch = vi.fn()
  const updater = new RelaunchingAppImageUpdater(relaunch, app())
  const errors: Error[] = []
  updater.on('error', (error: Error) => errors.push(error))
  Object.assign(updater, { downloadedUpdateHelper: { file: downloaded, downloadedFileInfo: {} } })

  if (fixture === 'missing-download') {
    fs.unlinkSync(downloaded)
  } else if (fixture === 'blocked-destination') {
    // A directory at the versioned destination blocks rename. Give GNU mv no
    // way to move into that directory either: its nested target is a directory.
    fs.mkdirSync(path.join(path.dirname(old), newName, newName), { recursive: true })
  } else if (fixture === 'dotted-path') {
    process.env.APPIMAGE = `${path.dirname(old)}/./${oldName}`
  }

  const installed: boolean = updater.install(false, true)

  return { old, downloaded, installed, relaunch, errors }
}

/** The download cache on another filesystem: renaming out of it fails as rename(2) does. */
function crossDevice(): void {
  const rename = fs.renameSync

  vi.spyOn(fs, 'renameSync').mockImplementation((from: fs.PathLike, to: fs.PathLike): void => {
    if (String(from).startsWith(path.join(dir, 'pending'))) {
      throw Object.assign(new Error(`EXDEV: cross-device link not permitted, rename '${from}'`), { code: 'EXDEV' })
    }

    rename(from, to)
  })
}

it('replaces an unversioned AppImage in place and relaunches it through Hermes, not a direct spawn', () => {
  const { old, installed, relaunch, errors } = install('Hermes.AppImage', 'Hermes-0.99.1-linux-arm64.AppImage')
  expect(errors).toEqual([])
  expect(installed).toBe(true)
  expect(fs.readFileSync(old, 'utf8')).toBe('new build')
  expect(relaunch).toHaveBeenCalledWith(old, expect.objectContaining({ APPIMAGE_SILENT_INSTALL: 'true' }))
})

it('relaunches the new file when a versioned AppImage takes the new name', () => {
  const { old, installed, relaunch } = install(
    'Hermes-0.99.0-linux-arm64.AppImage',
    'Hermes-0.99.1-linux-arm64.AppImage'
  )

  const renamed: string = path.join(path.dirname(old), 'Hermes-0.99.1-linux-arm64.AppImage')
  expect(installed).toBe(true)
  expect(fs.existsSync(old)).toBe(false)
  expect(fs.readFileSync(renamed, 'utf8')).toBe('new build')
  expect(relaunch).toHaveBeenCalledWith(renamed, expect.any(Object))
})

it('installs over an APPIMAGE path spelled with ./ that already has the download name', () => {
  const name = 'Hermes-0.99.1-linux-arm64.AppImage'
  const { old, installed, relaunch, errors } = install(name, name, 'dotted-path')

  expect(errors).toEqual([])
  expect(installed).toBe(true)
  expect(fs.readFileSync(old, 'utf8')).toBe('new build')
  expect(relaunch).toHaveBeenCalledWith(process.env.APPIMAGE, expect.any(Object))
})

it('keeps the previous AppImage when the cached download disappears before install', () => {
  const { old, installed, relaunch, errors } = install(
    'Hermes.AppImage',
    'Hermes-0.99.1-linux-arm64.AppImage',
    'missing-download'
  )

  expect(installed).toBe(false)
  expect(errors).toHaveLength(1)
  expect(relaunch).not.toHaveBeenCalled()
  expect(fs.readFileSync(old, 'utf8')).toBe('old build')
  expect(fs.statSync(old).mode & 0o111).toBe(0o111)
})

it('keeps the previous AppImage when replacing the destination fails with the download present', () => {
  const oldName = 'Hermes-0.99.0-linux-arm64.AppImage'
  const newName = 'Hermes-0.99.1-linux-arm64.AppImage'
  const { old, downloaded, installed, relaunch, errors } = install(oldName, newName, 'blocked-destination')

  expect(installed).toBe(false)
  expect(errors).toHaveLength(1)
  expect(relaunch).not.toHaveBeenCalled()
  expect(fs.readFileSync(downloaded, 'utf8')).toBe('new build')
  expect(fs.readFileSync(old, 'utf8')).toBe('old build')
  expect(fs.statSync(old).mode & 0o111).toBe(0o111)
  expect(fs.readdirSync(path.dirname(old)).sort()).toEqual([oldName, newName])
})

it('copies a download from another filesystem beside the AppImage, then swaps it in', () => {
  crossDevice()

  const { old, downloaded, installed, relaunch, errors } = install(
    'Hermes.AppImage',
    'Hermes-0.99.1-linux-arm64.AppImage'
  )

  expect(errors).toEqual([])
  expect(installed).toBe(true)
  expect(fs.readFileSync(old, 'utf8')).toBe('new build')
  expect(fs.statSync(old).mode & 0o111).toBe(0o111)
  expect(fs.existsSync(downloaded)).toBe(false)
  expect(fs.readdirSync(path.dirname(old))).toEqual(['Hermes.AppImage'])
  expect(relaunch).toHaveBeenCalledWith(old, expect.any(Object))
})

it('keeps the AppImage whole when the disk fills while copying from another filesystem', () => {
  crossDevice()
  vi.spyOn(fs, 'copyFileSync').mockImplementation((_from: fs.PathLike, to: fs.PathLike): void => {
    fs.writeFileSync(to, 'half a build')
    throw Object.assign(new Error('ENOSPC: no space left on device, copyfile'), { code: 'ENOSPC' })
  })

  const { old, downloaded, installed, relaunch, errors } = install(
    'Hermes.AppImage',
    'Hermes-0.99.1-linux-arm64.AppImage'
  )

  expect(installed).toBe(false)
  expect(errors).toHaveLength(1)
  expect(relaunch).not.toHaveBeenCalled()
  expect(fs.readFileSync(old, 'utf8')).toBe('old build')
  expect(fs.readFileSync(downloaded, 'utf8')).toBe('new build')
  expect(fs.readdirSync(path.dirname(old))).toEqual(['Hermes.AppImage'])
})

it('keeps the AppImage and the download, and no staging copy, when a cross-filesystem swap fails', () => {
  crossDevice()
  const oldName = 'Hermes-0.99.0-linux-arm64.AppImage'
  const newName = 'Hermes-0.99.1-linux-arm64.AppImage'
  const { old, downloaded, installed, relaunch, errors } = install(oldName, newName, 'blocked-destination')

  expect(installed).toBe(false)
  expect(errors).toHaveLength(1)
  expect(relaunch).not.toHaveBeenCalled()
  expect(fs.readFileSync(downloaded, 'utf8')).toBe('new build')
  expect(fs.readFileSync(old, 'utf8')).toBe('old build')
  expect(fs.readdirSync(path.dirname(old)).sort()).toEqual([oldName, newName])
})

it('rolls back an unversioned AppImage when relaunch fails after swapping it into place', () => {
  const old = path.join(dir, 'Applications', 'Hermes.AppImage')
  const downloaded = path.join(dir, 'pending', 'Hermes-0.99.1-linux-arm64.AppImage')
  fs.mkdirSync(path.dirname(old), { recursive: true })
  fs.mkdirSync(path.dirname(downloaded), { recursive: true })
  fs.writeFileSync(old, 'old build', { mode: 0o755 })
  fs.writeFileSync(downloaded, 'new build', { mode: 0o755 })
  process.env.APPIMAGE = old

  const updater = new RelaunchingAppImageUpdater(() => {
    throw new Error('cannot start updated image')
  }, app())
  const errors: Error[] = []
  updater.on('error', (error: Error) => errors.push(error))
  Object.assign(updater, { downloadedUpdateHelper: { file: downloaded, downloadedFileInfo: {} } })

  expect(updater.install(false, true)).toBe(false)
  expect(errors).toHaveLength(1)
  expect(fs.readFileSync(old, 'utf8')).toBe('old build')
  expect(fs.statSync(old).mode & 0o111).toBe(0o111)
  expect(fs.readdirSync(path.dirname(old))).toEqual(['Hermes.AppImage'])
})

it('rolls back a versioned AppImage and suppresses filename-updated when relaunch fails', () => {
  const oldName = 'Hermes-0.99.0-linux-arm64.AppImage'
  const newName = 'Hermes-0.99.1-linux-arm64.AppImage'
  const old = path.join(dir, 'Applications', oldName)
  const downloaded = path.join(dir, 'pending', newName)
  fs.mkdirSync(path.dirname(old), { recursive: true })
  fs.mkdirSync(path.dirname(downloaded), { recursive: true })
  fs.writeFileSync(old, 'old build', { mode: 0o755 })
  fs.writeFileSync(downloaded, 'new build', { mode: 0o755 })
  process.env.APPIMAGE = old

  const updater = new RelaunchingAppImageUpdater(() => {
    throw new Error('cannot start updated image')
  }, app())
  const errors: Error[] = []
  const renamed: string[] = []
  updater.on('error', (error: Error) => errors.push(error))
  updater.on('appimage-filename-updated', (dest: string) => renamed.push(dest))
  Object.assign(updater, { downloadedUpdateHelper: { file: downloaded, downloadedFileInfo: {} } })

  expect(updater.install(false, true)).toBe(false)
  expect(errors).toHaveLength(1)
  expect(renamed).toEqual([])
  expect(fs.readFileSync(old, 'utf8')).toBe('old build')
  expect(fs.statSync(old).mode & 0o111).toBe(0o111)
  expect(fs.readdirSync(path.dirname(old))).toEqual([oldName])
  expect(fs.readFileSync(downloaded, 'utf8')).toBe('new build')
})

it.each(['staging', 'download'] as const)(
  'rolls back an unversioned AppImage on EXDEV when removing %s throws after rename',
  failTarget => {
    crossDevice()
    const realRm = fs.rmSync
    vi.spyOn(fs, 'rmSync').mockImplementation((target: fs.PathLike, options?: fs.RmOptions): void => {
      const targetStr = String(target)

      if (
        (failTarget === 'staging' && targetStr.includes('.hermes-update-')) ||
        (failTarget === 'download' && targetStr.startsWith(path.join(dir, 'pending')))
      ) {
        throw new Error(`simulated ${failTarget} cleanup failure`)
      }

      realRm(target, options)
    })

    const { old, downloaded, installed, relaunch, errors } = install(
      'Hermes.AppImage',
      'Hermes-0.99.1-linux-arm64.AppImage'
    )

    expect(installed).toBe(false)
    expect(errors).toHaveLength(1)
    expect(relaunch).not.toHaveBeenCalled()
    expect(fs.readFileSync(old, 'utf8')).toBe('old build')
    expect(fs.readFileSync(downloaded, 'utf8')).toBe('new build')
    expect(fs.readdirSync(path.dirname(old)).filter(entry => !entry.startsWith('.hermes-update-'))).toEqual([
      'Hermes.AppImage'
    ])
  }
)

it('rolls back through relaunchUpdatedAppImage when the relaunch helper fails to start', async () => {
  const oldName = 'Hermes-0.99.0-linux-arm64.AppImage'
  const newName = 'Hermes-0.99.1-linux-arm64.AppImage'
  const old = path.join(dir, 'Applications', oldName)
  const downloaded = path.join(dir, 'pending', newName)
  fs.mkdirSync(path.dirname(old), { recursive: true })
  fs.mkdirSync(path.dirname(downloaded), { recursive: true })
  fs.writeFileSync(old, '#!/bin/sh\necho old\n', { mode: 0o755 })
  fs.writeFileSync(downloaded, '#!/bin/sh\necho new\n', { mode: 0o755 })
  process.env.APPIMAGE = old

  const missingBin = path.join(dir, 'missing-shell')
  const updater = new RelaunchingAppImageUpdater(
    (target, env) =>
      relaunchUpdatedAppImage(target, env, {
        argv: ['hermes-desktop'],
        execPath: old,
        spawn: () => spawn(missingBin, [], { detached: true, stdio: 'ignore' })
      }),
    app()
  )
  const errors: Error[] = []
  const renamed: string[] = []
  updater.on('error', (error: Error) => errors.push(error))
  updater.on('appimage-filename-updated', (dest: string) => renamed.push(dest))
  Object.assign(updater, { downloadedUpdateHelper: { file: downloaded, downloadedFileInfo: {} } })

  expect(updater.install(false, true)).toBe(false)
  await new Promise(resolve => setImmediate(resolve))
  expect(errors).toHaveLength(1)
  expect(renamed).toEqual([])
  expect(fs.readFileSync(old, 'utf8')).toBe('#!/bin/sh\necho old\n')
  expect(fs.readdirSync(path.dirname(old))).toEqual([oldName])
  expect(fs.readFileSync(downloaded, 'utf8')).toBe('#!/bin/sh\necho new\n')
})

it.each(['error', 'spawn'] as const)('retains rollback backup until an async relaunch child emits %s', outcome => {
  const oldName = 'Hermes-0.99.0-linux-arm64.AppImage'
  const newName = 'Hermes-0.99.1-linux-arm64.AppImage'
  const old = path.join(dir, 'Applications', oldName)
  const downloaded = path.join(dir, 'pending', newName)
  const dest = path.join(dir, 'Applications', newName)
  fs.mkdirSync(path.dirname(old), { recursive: true })
  fs.mkdirSync(path.dirname(downloaded), { recursive: true })
  fs.writeFileSync(old, 'old build', { mode: 0o755 })
  fs.writeFileSync(downloaded, 'new build', { mode: 0o755 })
  process.env.APPIMAGE = old

  const fakeChild = Object.assign(new EventEmitter(), { pid: 4242 }) as unknown as ChildProcess
  const updater = new RelaunchingAppImageUpdater(() => fakeChild, app())
  const errors: Error[] = []
  const renamed: string[] = []
  updater.on('error', (error: Error) => errors.push(error))
  updater.on('appimage-filename-updated', (target: string) => renamed.push(target))
  Object.assign(updater, { downloadedUpdateHelper: { file: downloaded, downloadedFileInfo: {} } })

  expect(updater.install(false, true)).toBe(true)
  expect(renamed).toEqual([])
  expect(fs.readdirSync(path.dirname(old)).some(entry => entry.includes('.hermes-rollback-'))).toBe(true)

  if (outcome === 'error') {
    fakeChild.emit('error', new Error('async spawn failure'))
    expect(errors).toHaveLength(1)
    expect(renamed).toEqual([])
    expect(fs.readFileSync(old, 'utf8')).toBe('old build')
    expect(fs.readdirSync(path.dirname(old))).toEqual([oldName])
    expect(fs.readFileSync(downloaded, 'utf8')).toBe('new build')
  } else {
    fakeChild.emit('spawn')
    expect(errors).toEqual([])
    expect(renamed).toEqual([dest])
    expect(fs.readdirSync(path.dirname(old))).toEqual([newName])
    expect(fs.readFileSync(dest, 'utf8')).toBe('new build')
  }
})
