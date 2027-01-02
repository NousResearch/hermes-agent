import type * as childProcess from 'node:child_process'
import { type ChildProcess, spawn } from 'node:child_process'
import { EventEmitter } from 'node:events'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import type { AppAdapter } from 'electron-updater/out/AppAdapter'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { replaceAppImage, startAppImage } from '../previous-appimage'
import { APPIMAGE_ROLLBACK_BACKUP_ENV, releasePendingAppImageRollback, retireAppImageBackup, spawnRelaunch } from '../relaunch-target'

import { RelaunchingAppImageUpdater, relaunchUpdatedAppImage } from './appimage-client'

vi.mock('node:child_process', async importOriginal => {
  const actual = await importOriginal<typeof childProcess>()

  return { ...actual, spawn: vi.fn(actual.spawn) }
})

const EXITING_PARENT = 'exec 4<&0; "$@" <&4 4<&- &'

function isProcessAlive(pid: number): boolean {
  try {
    const stat = fs.readFileSync(`/proc/${pid}/stat`, 'utf8')
    const close = stat.lastIndexOf(')')
    const state = close >= 0 ? stat.slice(close + 2, close + 3) : ''

    return state !== '' && state !== 'Z' && state !== 'X'
  } catch {
    return false
  }
}

function killPidBestEffort(pid: number | undefined): void {
  if (!pid || pid <= 1) {
    return
  }

  try {
    process.kill(pid, 'SIGKILL')
  } catch {
    // Already exited.
  }
}

let dir: string
let appImage: string | undefined

beforeEach(async (): Promise<void> => {
  const actual = await vi.importActual<typeof childProcess>('node:child_process')
  vi.mocked(spawn).mockImplementation(actual.spawn)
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
  expect(relaunch).toHaveBeenCalledWith(
    old,
    expect.objectContaining({ APPIMAGE_SILENT_INSTALL: 'true' }),
    expect.objectContaining({ current: old, backup: expect.stringContaining('.hermes-rollback-') })
  )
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
  expect(relaunch).toHaveBeenCalledWith(
    renamed,
    expect.any(Object),
    expect.objectContaining({ current: old, removeOnRestore: renamed })
  )
})

it('still knows that a version never connected when its backup has to be a copy', () => {
  const [works, current, download] = ['Works.AppImage', 'Hermes.AppImage', 'Hermes-0.99.1.AppImage'].map(name => {
    fs.writeFileSync(path.join(dir, name), name, { mode: 0o755 })

    return path.join(dir, name)
  })

  startAppImage({ userDataDir: dir, build: 'works', running: works }, () => undefined)()
  startAppImage({ userDataDir: dir, build: 'old', running: current }, () => undefined)
  process.env.APPIMAGE = current
  vi.spyOn(fs, 'linkSync').mockImplementation(() => {
    throw Object.assign(new Error('EPERM'), { code: 'EPERM' })
  })

  const swap = vi.fn(() => ({ activeAppImage: current, replaced: true }))

  const updater = new RelaunchingAppImageUpdater((running, _env, rollback) => {
    replaceAppImage({ userDataDir: dir, build: 'new', running }, rollback!.backup, swap)
  }, app())

  Object.assign(updater, { downloadedUpdateHelper: { file: download, downloadedFileInfo: {} } })
  updater.install(false, true)

  expect(swap).toHaveBeenCalledExactlyOnceWith(false)
})

it('installs over an APPIMAGE path spelled with ./ that already has the download name', () => {
  const name = 'Hermes-0.99.1-linux-arm64.AppImage'
  const { old, installed, relaunch, errors } = install(name, name, 'dotted-path')

  expect(errors).toEqual([])
  expect(installed).toBe(true)
  expect(fs.readFileSync(old, 'utf8')).toBe('new build')
  expect(relaunch).toHaveBeenCalledWith(
    process.env.APPIMAGE,
    expect.any(Object),
    expect.objectContaining({ current: process.env.APPIMAGE })
  )
  expect(relaunch.mock.calls[0][2]).not.toHaveProperty('removeOnRestore')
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
  expect(relaunch).toHaveBeenCalledWith(
    old,
    expect.any(Object),
    expect.objectContaining({ current: old, backup: expect.stringContaining('.hermes-rollback-') })
  )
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
    (target, env, rollback) =>
      relaunchUpdatedAppImage(
        target,
        env,
        {
          argv: ['hermes-desktop'],
          execPath: old,
          spawn: () => spawn(missingBin, [], { detached: true, stdio: 'ignore' })
        },
        rollback
      ),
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

it.each(['error', 'spawn-exit', 'spawn-sigkill'] as const)(
  'retains rollback backup across spawn and rolls back on %s before handoff',
  outcome => {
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
    } else {
      fakeChild.emit('spawn')
      expect(errors).toEqual([])
      expect(renamed).toEqual([])
      expect(fs.readdirSync(path.dirname(old)).some(entry => entry.includes('.hermes-rollback-'))).toBe(true)
      expect(fs.readFileSync(dest, 'utf8')).toBe('new build')

      if (outcome === 'spawn-exit') {
        fakeChild.emit('exit', 1, null)
      } else {
        fakeChild.emit('exit', null, 'SIGKILL')
      }
    }

    expect(errors).toHaveLength(1)
    expect(renamed).toEqual([])
    expect(fs.readFileSync(old, 'utf8')).toBe('old build')
    expect(fs.readdirSync(path.dirname(old))).toEqual([oldName])
    expect(fs.readFileSync(downloaded, 'utf8')).toBe('new build')
  }
)

it('does not roll back when an async relaunch child exits cleanly or after stdin closes', () => {
  for (const [stdin, code] of [
    [{ writableEnded: false }, 0],
    [{ writableEnded: true }, 1]
  ] as const) {
    const sub = path.join(dir, `code-${code}`)
    const old = path.join(sub, 'Applications', 'Hermes.AppImage')
    const downloaded = path.join(sub, 'pending', 'Hermes-0.99.1-linux-arm64.AppImage')
    fs.mkdirSync(path.dirname(old), { recursive: true })
    fs.mkdirSync(path.dirname(downloaded), { recursive: true })
    fs.writeFileSync(old, 'old build', { mode: 0o755 })
    fs.writeFileSync(downloaded, 'new build', { mode: 0o755 })
    process.env.APPIMAGE = old

    const fakeChild = Object.assign(new EventEmitter(), { pid: 4242, stdin }) as unknown as ChildProcess
    const updater = new RelaunchingAppImageUpdater(() => fakeChild, app())
    const errors: Error[] = []
    updater.on('error', (error: Error) => errors.push(error))
    Object.assign(updater, { downloadedUpdateHelper: { file: downloaded, downloadedFileInfo: {} } })

    expect(updater.install(false, true)).toBe(true)
    fakeChild.emit('exit', code, null)
    expect(errors).toEqual([])
    expect(fs.readFileSync(old, 'utf8')).toBe('new build')
    expect(fs.readdirSync(path.dirname(old)).some(entry => entry.includes('.hermes-rollback-'))).toBe(true)
  }
})

it.skipIf(process.platform !== 'linux').each([
  { label: 'bash', expectedShell: '/bin/bash', extraEnv: {} as NodeJS.ProcessEnv },
  { label: 'sh', expectedShell: '/bin/sh', extraEnv: { BASHOPTS: '' } as NodeJS.ProcessEnv }
])(
  'restores on exec failure and preserves backup until startup cleanup via real $label trampoline',
  async ({ expectedShell, extraEnv }) => {
    const actualSpawn = (await vi.importActual<typeof childProcess>('node:child_process')).spawn
    const corruptElf = Buffer.concat([Buffer.from('\x7fELF'), Buffer.alloc(128, 0xff)])
    const failureCases = [
      {
        sub: "unversioned 'with' $pace",
        oldName: 'Hermes.AppImage',
        newName: 'Hermes-0.99.1-linux-arm64.AppImage',
        payload: corruptElf,
        chmodAfterSpawn: false
      },
      {
        sub: 'noexec-after-spawn',
        oldName: 'Hermes.AppImage',
        newName: 'Hermes-0.99.1-linux-arm64.AppImage',
        payload: Buffer.from('#!/bin/sh\necho new\n'),
        chmodAfterSpawn: true
      },
      {
        sub: 'versioned',
        oldName: 'Hermes-0.99.0-linux-arm64.AppImage',
        newName: 'Hermes-0.99.1-linux-arm64.AppImage',
        payload: corruptElf,
        chmodAfterSpawn: false
      },
      {
        sub: 'state-compat-refusal',
        oldName: 'Hermes.AppImage',
        newName: 'Hermes-0.99.1-linux-arm64.AppImage',
        payload: Buffer.from('#!/bin/sh\nexit 4\n'),
        chmodAfterSpawn: false
      },
      {
        sub: 'exit-nonzero-after-exec',
        oldName: 'Hermes-0.99.0-linux-arm64.AppImage',
        newName: 'Hermes-0.99.1-linux-arm64.AppImage',
        payload: Buffer.from(
          `#!/bin/sh\necho started > "${path.join(dir, 'exit-nonzero-after-exec', 'started')}"\nexit 1\n`
        ),
        chmodAfterSpawn: false,
        startedMarker: path.join(dir, 'exit-nonzero-after-exec', 'started')
      },
      {
        sub: 'sigsegv-after-exec',
        oldName: 'Hermes.AppImage',
        newName: 'Hermes-0.99.1-linux-arm64.AppImage',
        payload: Buffer.from(
          `#!/bin/sh\necho started > "${path.join(dir, 'sigsegv-after-exec', 'started')}"\nkill -SEGV $$\n`
        ),
        chmodAfterSpawn: false,
        startedMarker: path.join(dir, 'sigsegv-after-exec', 'started')
      }
    ]

    for (const item of failureCases) {
      const appsDir = path.join(dir, item.sub, 'Applications')
      const pendingDir = path.join(dir, item.sub, 'pending')
      const old = path.join(appsDir, item.oldName)
      const downloaded = path.join(pendingDir, item.newName)
      fs.mkdirSync(appsDir, { recursive: true })
      fs.mkdirSync(pendingDir, { recursive: true })
      fs.writeFileSync(old, '#!/bin/sh\necho old\n', { mode: 0o755 })
      fs.writeFileSync(downloaded, item.payload, { mode: 0o755 })
      process.env.APPIMAGE = old

      let chosenShell: string | undefined
      let helper: ChildProcess | undefined
      vi.mocked(spawn).mockImplementationOnce((file, args, options) => {
        chosenShell = file

        return actualSpawn('/bin/sh', ['-c', EXITING_PARENT, 'sh', file, ...args], options)
      })

      const updater = new RelaunchingAppImageUpdater((target, env, rollback) => {
        helper = relaunchUpdatedAppImage(
          target,
          { ...env, ...extraEnv },
          { argv: ['hermes-desktop'], execPath: old, spawn: spawnRelaunch },
          rollback
        )

        return helper
      }, app())
      Object.assign(updater, { downloadedUpdateHelper: { file: downloaded, downloadedFileInfo: {} } })
      expect(updater.install(false, true)).toBe(true)
      expect(chosenShell).toBe(expectedShell)

      const installedPath = item.oldName === 'Hermes.AppImage' ? old : path.join(appsDir, item.newName)
      if (item.chmodAfterSpawn) {
        fs.chmodSync(installedPath, 0o644)
      }

      helper!.stdin!.end()
      await vi.waitFor(
        () => {
          expect(fs.readdirSync(appsDir)).toEqual([item.oldName])
          expect(fs.readFileSync(old, 'utf8')).toBe('#!/bin/sh\necho old\n')
        },
        { timeout: 5000 }
      )
      expect(fs.statSync(old).mode & 0o111).toBe(0o111)

      if (item.startedMarker) {
        expect(fs.existsSync(item.startedMarker)).toBe(true)
      }
    }

    // Valid executable launches, retains its backup until startup cleanup runs, and is not rolled back.
    const okApps = path.join(dir, 'ok', 'Applications')
    const okPending = path.join(dir, 'ok', 'pending')
    const oldOk = path.join(okApps, 'Hermes-0.99.0-linux-arm64.AppImage')
    const newNameOk = 'Hermes-0.99.1-linux-arm64.AppImage'
    const newOk = path.join(okApps, newNameOk)
    const downloadedOk = path.join(okPending, newNameOk)
    const report = path.join(dir, 'ok', 'ran')
    fs.mkdirSync(okApps, { recursive: true })
    fs.mkdirSync(okPending, { recursive: true })
    fs.writeFileSync(oldOk, '#!/bin/sh\necho old\n', { mode: 0o755 })
    fs.writeFileSync(
      downloadedOk,
      `#!/bin/sh\nprintf '%s' "\${${APPIMAGE_ROLLBACK_BACKUP_ENV}-UNSET}" > "${report}.part"\nmv "${report}.part" "${report}"\n`,
      { mode: 0o755 }
    )
    process.env.APPIMAGE = oldOk

    let helperOk: ChildProcess | undefined
    vi.mocked(spawn).mockImplementationOnce((file, args, options) =>
      actualSpawn('/bin/sh', ['-c', EXITING_PARENT, 'sh', file, ...args], options)
    )
    const updaterOk = new RelaunchingAppImageUpdater((target, env, rollback) => {
      helperOk = relaunchUpdatedAppImage(
        target,
        { ...env, ...extraEnv },
        { argv: ['hermes-desktop'], execPath: oldOk, spawn: spawnRelaunch },
        rollback
      )

      return helperOk
    }, app())
    Object.assign(updaterOk, { downloadedUpdateHelper: { file: downloadedOk, downloadedFileInfo: {} } })
    expect(updaterOk.install(false, true)).toBe(true)

    const backupName = fs.readdirSync(okApps).find(entry => entry.includes('.hermes-rollback-'))
    expect(backupName).toBeDefined()
    helperOk!.stdin!.end()
    await vi.waitFor(() => expect(fs.existsSync(report)).toBe(true), { timeout: 5000 })
    expect(fs.readFileSync(report, 'utf8')).toBe(backupName)
    expect(fs.existsSync(path.join(okApps, backupName!))).toBe(true)

    const mount = path.join(dir, '.mount_HermesNew')
    const nextEnv: NodeJS.ProcessEnv = {
      APPDIR: mount,
      APPIMAGE: newOk,
      [APPIMAGE_ROLLBACK_BACKUP_ENV]: backupName
    }
    const previousOk = path.join(okApps, 'Hermes-0.99.0-linux-arm64-previous.AppImage')
    releasePendingAppImageRollback(backup => void retireAppImageBackup(backup, true), path.join(mount, 'hermes'), nextEnv)
    expect(nextEnv).not.toHaveProperty(APPIMAGE_ROLLBACK_BACKUP_ENV)
    expect(fs.readdirSync(okApps).sort()).toEqual([path.basename(previousOk), newNameOk])

    // Once the replacement removes its backup (acknowledgement), a later nonzero exit does not roll back.
    const ackApps = path.join(dir, 'ack-then-exit', 'Applications')
    const ackPending = path.join(dir, 'ack-then-exit', 'pending')
    const oldAck = path.join(ackApps, 'Hermes-0.99.0-linux-arm64.AppImage')
    const newAck = path.join(ackApps, newNameOk)
    const dlAck = path.join(ackPending, newNameOk)
    const ackDone = path.join(dir, 'ack-then-exit', 'done')
    fs.mkdirSync(ackApps, { recursive: true })
    fs.mkdirSync(ackPending, { recursive: true })
    fs.writeFileSync(oldAck, '#!/bin/sh\necho old\n', { mode: 0o755 })
    fs.writeFileSync(
      dlAck,
      [
        '#!/bin/sh',
        `printf '%s' "$PPID" > "${ackDone}.part"`,
        `rm -f -- "${ackApps}/$${APPIMAGE_ROLLBACK_BACKUP_ENV}"`,
        `mv "${ackDone}.part" "${ackDone}"`,
        'exit 1',
        ''
      ].join('\n'),
      { mode: 0o755 }
    )
    process.env.APPIMAGE = oldAck
    let helperAck: ChildProcess | undefined
    vi.mocked(spawn).mockImplementationOnce((file, args, options) =>
      actualSpawn('/bin/sh', ['-c', EXITING_PARENT, 'sh', file, ...args], options)
    )
    const updaterAck = new RelaunchingAppImageUpdater((target, env, rollback) => {
      helperAck = relaunchUpdatedAppImage(
        target,
        { ...env, ...extraEnv },
        { argv: ['hermes-desktop'], execPath: oldAck, spawn: spawnRelaunch },
        rollback
      )

      return helperAck
    }, app())
    Object.assign(updaterAck, { downloadedUpdateHelper: { file: dlAck, downloadedFileInfo: {} } })
    expect(updaterAck.install(false, true)).toBe(true)
    helperAck!.stdin!.end()
    await vi.waitFor(() => expect(fs.existsSync(ackDone)).toBe(true), { timeout: 5000 })
    const ackSupPid = Number(fs.readFileSync(ackDone, 'utf8'))
    expect(ackSupPid).toBeGreaterThan(1)
    await vi.waitFor(() => expect(() => process.kill(ackSupPid, 0)).toThrow(), { timeout: 5000 })
    expect(fs.existsSync(newAck)).toBe(true)
    expect(fs.readdirSync(ackApps)).toEqual([newNameOk])

    // Long-running replacement: supervisor exits promptly once backup is cleaned up, leaving child alive.
    const longApps = path.join(dir, 'longrun', 'Applications')
    const longPending = path.join(dir, 'longrun', 'pending')
    const oldLong = path.join(longApps, 'Hermes.AppImage')
    const dlLong = path.join(longPending, newNameOk)
    const pidFile = path.join(dir, 'longrun', 'pids')
    fs.mkdirSync(longApps, { recursive: true })
    fs.mkdirSync(longPending, { recursive: true })
    fs.writeFileSync(oldLong, '#!/bin/sh\necho old\n', { mode: 0o755 })
    fs.writeFileSync(
      dlLong,
      `#!/bin/sh\nprintf '%s %s' "$PPID" "$$" > "${pidFile}.part"\nmv "${pidFile}.part" "${pidFile}"\nexec sleep 30\n`,
      { mode: 0o755 }
    )
    process.env.APPIMAGE = oldLong
    let helperLong: ChildProcess | undefined
    vi.mocked(spawn).mockImplementationOnce((file, args, options) =>
      actualSpawn('/bin/sh', ['-c', EXITING_PARENT, 'sh', file, ...args], options)
    )
    const updaterLong = new RelaunchingAppImageUpdater((target, env, rollback) => {
      helperLong = relaunchUpdatedAppImage(
        target,
        { ...env, ...extraEnv },
        { argv: ['hermes-desktop'], execPath: oldLong, spawn: spawnRelaunch },
        rollback
      )

      return helperLong
    }, app())
    Object.assign(updaterLong, { downloadedUpdateHelper: { file: dlLong, downloadedFileInfo: {} } })
    expect(updaterLong.install(false, true)).toBe(true)
    const longBackup = fs.readdirSync(longApps).find(entry => entry.includes('.hermes-rollback-'))!
    helperLong!.stdin!.end()
    let childPid: number | undefined

    try {
      await vi.waitFor(() => expect(fs.existsSync(pidFile)).toBe(true), { timeout: 5000 })
      const [supPid, cPid] = fs.readFileSync(pidFile, 'utf8').split(' ').map(Number)
      childPid = cPid
      const longEnv: NodeJS.ProcessEnv = {
        APPDIR: mount,
        APPIMAGE: oldLong,
        [APPIMAGE_ROLLBACK_BACKUP_ENV]: longBackup
      }
      releasePendingAppImageRollback(backup => void retireAppImageBackup(backup, true), path.join(mount, 'hermes'), longEnv)
      await vi.waitFor(
        () => {
          expect(() => process.kill(supPid, 0)).toThrow()
        },
        { timeout: 5000 }
      )
      expect(() => process.kill(cPid, 0)).not.toThrow()
    } finally {
      killPidBestEffort(childPid)
    }
  }
)

it
  .skipIf(process.platform === 'win32')
  .each(['sync-no-pid', 'async-error', 'async-error-symlink', 'exit-backup-missing'] as const)(
  'cleans up a regular rollback-requested marker on %s trampoline failure without touching symlinks',
  mode => {
    const appsDir = path.join(dir, `marker-${mode}`, 'Applications')
    const pendingDir = path.join(dir, `marker-${mode}`, 'pending')
    const oldName = 'Hermes-0.99.0-linux-arm64.AppImage'
    const newName = 'Hermes-0.99.1-linux-arm64.AppImage'
    const old = path.join(appsDir, oldName)
    const downloaded = path.join(pendingDir, newName)
    const victim = path.join(dir, `marker-${mode}`, 'victim')
    fs.mkdirSync(appsDir, { recursive: true })
    fs.mkdirSync(pendingDir, { recursive: true })
    fs.writeFileSync(old, 'old build', { mode: 0o755 })
    fs.writeFileSync(downloaded, 'new build', { mode: 0o755 })
    fs.writeFileSync(victim, 'keep')
    process.env.APPIMAGE = old

    const fakeChild = Object.assign(
      new EventEmitter(),
      mode === 'sync-no-pid' ? {} : { pid: 4242 }
    ) as unknown as ChildProcess
    let backupPath = ''
    const updater = new RelaunchingAppImageUpdater((_target, _env, rollback) => {
      backupPath = rollback!.backup

      if (mode === 'sync-no-pid') {
        fs.writeFileSync(`${backupPath}.rollback-requested`, '')
      }

      return fakeChild
    }, app())
    const errors: Error[] = []
    updater.on('error', (error: Error) => errors.push(error))
    Object.assign(updater, { downloadedUpdateHelper: { file: downloaded, downloadedFileInfo: {} } })

    const installed = updater.install(false, true)
    const markerPath = `${backupPath}.rollback-requested`

    if (mode === 'sync-no-pid') {
      expect(installed).toBe(false)
      expect(errors).toHaveLength(1)
      expect(fs.readdirSync(appsDir)).toEqual([oldName])
      expect(fs.readFileSync(old, 'utf8')).toBe('old build')

      return
    }

    expect(installed).toBe(true)

    if (mode === 'async-error-symlink') {
      fs.symlinkSync(victim, markerPath)
      fakeChild.emit('error', new Error('spawn failed'))
      expect(errors).toHaveLength(1)
      expect(fs.lstatSync(markerPath).isSymbolicLink()).toBe(true)
      expect(fs.readFileSync(victim, 'utf8')).toBe('keep')

      return
    }

    fs.writeFileSync(markerPath, '')

    if (mode === 'async-error') {
      fakeChild.emit('error', new Error('spawn failed'))
      expect(errors).toHaveLength(1)
      expect(fs.readdirSync(appsDir)).toEqual([oldName])
    } else {
      fs.unlinkSync(backupPath)
      fakeChild.emit('exit', 1, null)
      expect(errors).toHaveLength(1)
      expect(fs.existsSync(markerPath)).toBe(false)
    }
  }
)

it.skipIf(process.platform !== 'linux').each([
  { label: 'bash', expectedShell: '/bin/bash', extraEnv: {} as NodeJS.ProcessEnv },
  { label: 'sh', expectedShell: '/bin/sh', extraEnv: { BASHOPTS: '' } as NodeJS.ProcessEnv }
])(
  'pauses supervision timeout while .rollback-requested exists and expires without it via real $label trampoline',
  async ({ expectedShell, extraEnv }) => {
    const actualSpawn = (await vi.importActual<typeof childProcess>('node:child_process')).spawn
    const oldName = 'Hermes-0.99.0-linux-arm64.AppImage'
    const newName = 'Hermes-0.99.1-linux-arm64.AppImage'
    const childScript = [
      '#!/bin/sh',
      'if [ "${CREATE_MARKER:-}" = 1 ]; then',
      `  : > "\${0%/*}/\${${APPIMAGE_ROLLBACK_BACKUP_ENV}}.rollback-requested"`,
      'fi',
      'printf \'%s %s\' "$PPID" "$$" > "${READY_FILE}.part"',
      'mv "${READY_FILE}.part" "${READY_FILE}"',
      '_i=0',
      'while [ $_i -lt 200 ] && [ ! -f "${DISMISS_FILE}" ]; do',
      '  sleep 0.05',
      '  _i=$((_i + 1))',
      'done',
      'exit 4',
      ''
    ].join('\n')

    const startCase = (
      sub: string,
      opts: { createMarker: boolean; symlinkVictim?: string }
    ): {
      appsDir: string
      old: string
      installedNew: string
      backupPath: string
      markerPath: string
      readyFile: string
      dismissFile: string
      helper: ChildProcess
    } => {
      const caseDir = path.join(dir, sub)
      const appsDir = path.join(caseDir, 'Applications')
      const pendingDir = path.join(caseDir, 'pending')
      const ctlDir = path.join(caseDir, 'ctl')
      const old = path.join(appsDir, oldName)
      const installedNew = path.join(appsDir, newName)
      const downloaded = path.join(pendingDir, newName)
      const readyFile = path.join(ctlDir, 'ready')
      const dismissFile = path.join(ctlDir, 'dismiss')
      fs.mkdirSync(appsDir, { recursive: true })
      fs.mkdirSync(pendingDir, { recursive: true })
      fs.mkdirSync(ctlDir, { recursive: true })
      fs.writeFileSync(old, '#!/bin/sh\necho old\n', { mode: 0o755 })
      fs.writeFileSync(downloaded, childScript, { mode: 0o755 })
      process.env.APPIMAGE = old

      let chosenShell: string | undefined
      let helper: ChildProcess | undefined
      vi.mocked(spawn).mockImplementationOnce((file, args, options) => {
        chosenShell = file

        return actualSpawn('/bin/sh', ['-c', EXITING_PARENT, 'sh', file, ...args], options)
      })

      const updater = new RelaunchingAppImageUpdater((target, env, rollback) => {
        helper = relaunchUpdatedAppImage(
          target,
          {
            ...env,
            ...extraEnv,
            CREATE_MARKER: opts.createMarker ? '1' : '0',
            READY_FILE: readyFile,
            DISMISS_FILE: dismissFile
          },
          { argv: ['hermes-desktop'], execPath: old, spawn: spawnRelaunch },
          rollback ? { ...rollback, maxPolls: 6, pollIntervalSeconds: 0.05 } : undefined
        )

        return helper
      }, app())
      Object.assign(updater, { downloadedUpdateHelper: { file: downloaded, downloadedFileInfo: {} } })
      expect(updater.install(false, true)).toBe(true)
      expect(chosenShell).toBe(expectedShell)

      const backupName = fs.readdirSync(appsDir).find(entry => entry.includes('.hermes-rollback-'))!
      const backupPath = path.join(appsDir, backupName)
      const markerPath = `${backupPath}.rollback-requested`

      if (opts.symlinkVictim) {
        fs.symlinkSync(opts.symlinkVictim, markerPath)
      }

      return { appsDir, old, installedNew, backupPath, markerPath, readyFile, dismissFile, helper: helper! }
    }

    const pidsToKill: number[] = []

    try {
      // 1. Marker pauses timeout beyond maxPolls * pollIntervalSeconds (300 ms); exit 4 restores and cleans marker.
      const paused = startCase("delayed 'dismiss' $pace", { createMarker: true })
      paused.helper.stdin!.end()
      await vi.waitFor(() => expect(fs.existsSync(paused.readyFile)).toBe(true), { timeout: 5000 })
      const [pausedSup, pausedChild] = fs.readFileSync(paused.readyFile, 'utf8').split(' ').map(Number)
      pidsToKill.push(pausedSup, pausedChild)
      expect(fs.lstatSync(paused.markerPath).isFile()).toBe(true)

      await new Promise(resolve => setTimeout(resolve, 600))
      expect(isProcessAlive(pausedSup)).toBe(true)
      expect(isProcessAlive(pausedChild)).toBe(true)

      fs.writeFileSync(paused.dismissFile, '')
      await vi.waitFor(
        () => {
          expect(fs.readdirSync(paused.appsDir)).toEqual([oldName])
          expect(fs.readFileSync(paused.old, 'utf8')).toBe('#!/bin/sh\necho old\n')
          expect(isProcessAlive(pausedSup)).toBe(false)
        },
        { timeout: 5000 }
      )

      // 2. Without marker, supervisor expires early and leaves the new image installed even after later exit 4.
      const timedOut = startCase('no-marker-timeout', { createMarker: false })
      timedOut.helper.stdin!.end()
      await vi.waitFor(() => expect(fs.existsSync(timedOut.readyFile)).toBe(true), { timeout: 5000 })
      const [timeoutSup, timeoutChild] = fs.readFileSync(timedOut.readyFile, 'utf8').split(' ').map(Number)
      pidsToKill.push(timeoutSup, timeoutChild)

      await vi.waitFor(() => expect(isProcessAlive(timeoutSup)).toBe(false), { timeout: 5000 })
      expect(isProcessAlive(timeoutChild)).toBe(true)
      fs.writeFileSync(timedOut.dismissFile, '')
      await vi.waitFor(() => expect(isProcessAlive(timeoutChild)).toBe(false), { timeout: 5000 })
      expect(fs.existsSync(timedOut.installedNew)).toBe(true)
      expect(fs.existsSync(timedOut.old)).toBe(false)

      // 3. Symlink marker neither pauses supervision nor gets unlinked.
      const victim = path.join(dir, 'symlink-victim')
      fs.writeFileSync(victim, 'keep')
      const symlinked = startCase('symlink-marker', { createMarker: false, symlinkVictim: victim })
      symlinked.helper.stdin!.end()
      await vi.waitFor(() => expect(fs.existsSync(symlinked.readyFile)).toBe(true), { timeout: 5000 })
      const [symSup, symChild] = fs.readFileSync(symlinked.readyFile, 'utf8').split(' ').map(Number)
      pidsToKill.push(symSup, symChild)

      await vi.waitFor(() => expect(isProcessAlive(symSup)).toBe(false), { timeout: 5000 })
      fs.writeFileSync(symlinked.dismissFile, '')
      await vi.waitFor(() => expect(isProcessAlive(symChild)).toBe(false), { timeout: 5000 })
      expect(fs.lstatSync(symlinked.markerPath).isSymbolicLink()).toBe(true)
      expect(fs.readFileSync(victim, 'utf8')).toBe('keep')
      expect(fs.existsSync(symlinked.installedNew)).toBe(true)

      // 4. Removing the backup while the marker exists removes the marker and stops supervision without killing child.
      const removed = startCase('backup-removed-with-marker', { createMarker: true })
      removed.helper.stdin!.end()
      await vi.waitFor(() => expect(fs.existsSync(removed.readyFile)).toBe(true), { timeout: 5000 })
      const [remSup, remChild] = fs.readFileSync(removed.readyFile, 'utf8').split(' ').map(Number)
      pidsToKill.push(remSup, remChild)
      expect(fs.lstatSync(removed.markerPath).isFile()).toBe(true)

      fs.unlinkSync(removed.backupPath)
      await vi.waitFor(
        () => {
          expect(isProcessAlive(remSup)).toBe(false)
          expect(fs.existsSync(removed.markerPath)).toBe(false)
        },
        { timeout: 5000 }
      )
      expect(isProcessAlive(remChild)).toBe(true)
      fs.writeFileSync(removed.dismissFile, '')
    } finally {
      for (const pid of pidsToKill) {
        killPidBestEffort(pid)
      }
    }
  }
)

it.skipIf(process.platform !== 'linux')(
  'opens the old AppImage again, once, after the new one crashes, and not when the user ended that start',
  async () => {
    const actualSpawn = (await vi.importActual<typeof childProcess>('node:child_process')).spawn
    const starts: Record<string, string> = {}

    for (const [ending, command] of Object.entries({
      crash: 'kill -SEGV $$',
      exit: 'exit 1',
      quit: 'kill -TERM $$',
      refusal: 'exit 4'
    })) {
      const apps = path.join(dir, ending)
      const old = path.join(apps, 'Hermes.AppImage')
      const downloaded = path.join(dir, `${ending}-pending`, 'Hermes-0.99.1-linux-arm64.AppImage')
      const supervisor = path.join(dir, `${ending}-supervisor`)
      const log = path.join(dir, `${ending}-starts`)
      fs.mkdirSync(apps)
      fs.mkdirSync(path.dirname(downloaded))
      fs.writeFileSync(log, '')
      // The old one fails as well, so a second start would show a loop.
      fs.writeFileSync(old, `#!/bin/sh\necho "$APPIMAGE_SILENT_INSTALL" >> "${log}"\nexit 1\n`, { mode: 0o755 })
      fs.writeFileSync(downloaded, `#!/bin/sh\necho $PPID > "${supervisor}"\n${command}\n`, { mode: 0o755 })
      process.env.APPIMAGE = old

      let helper: ChildProcess | undefined
      vi.mocked(spawn).mockImplementationOnce((file, args, options) =>
        actualSpawn('/bin/sh', ['-c', EXITING_PARENT, 'sh', file, ...args], options)
      )
      const updater = new RelaunchingAppImageUpdater((target, env, rollback) => {
        helper = relaunchUpdatedAppImage(
          target,
          env,
          { argv: ['hermes-desktop'], execPath: old, spawn: spawnRelaunch },
          rollback
        )

        return helper
      }, app())
      Object.assign(updater, { downloadedUpdateHelper: { file: downloaded, downloadedFileInfo: {} } })
      expect(updater.install(false, true)).toBe(true)
      helper!.stdin!.end()

      // The supervisor becomes the old AppImage, so once its pid is gone every start is on record.
      await vi.waitFor(
        () => {
          const pid = Number(fs.readFileSync(supervisor, 'utf8'))
          expect(pid).toBeGreaterThan(1)
          expect(isProcessAlive(pid)).toBe(false)
        },
        { timeout: 5000 }
      )
      expect(fs.readdirSync(apps)).toEqual(['Hermes.AppImage'])
      starts[ending] = fs.readFileSync(log, 'utf8')
    }

    expect(starts).toEqual({ crash: 'rolled-back\n', exit: 'rolled-back\n', quit: '', refusal: '' })
  }
)
