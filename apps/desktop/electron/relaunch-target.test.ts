import type * as childProcess from 'node:child_process'
import { type ChildProcess, spawn } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { describe, expect, it, vi } from 'vitest'

import {
  APPIMAGE_ROLLBACK_BACKUP_ENV,
  markPendingAppImageRollbackRequested,
  mountFreeEnv,
  ownAppImage,
  pausePendingAppImageRollbackTimeout,
  releasePendingAppImageRollback,
  retireAppImageBackup,
  spawnRelaunch
} from './relaunch-target'

vi.mock('node:child_process', async importOriginal => {
  const actual = await importOriginal<typeof childProcess>()

  return { ...actual, spawn: vi.fn(actual.spawn) }
})

describe('ownAppImage', () => {
  // The runtime builds APPDIR from the raw $TMPDIR; process.execPath has its
  // symlinks resolved (TMPDIR=~/tmp on Fedora Atomic, /home -> /var/home).
  it.skipIf(process.platform === 'win32')('follows a symlinked TMPDIR to the mount it names', () => {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-appdir-link-'))

    try {
      const mount = path.join(root, 'var-home', '.mount_HermesQ7x2Lp')
      fs.mkdirSync(mount, { recursive: true })
      fs.writeFileSync(path.join(mount, 'hermes'), '')
      fs.mkdirSync(path.join(root, 'other', '.mount_HermesQ7x2Lp'), { recursive: true })
      fs.symlinkSync(path.join(root, 'var-home'), path.join(root, 'home'))
      fs.symlinkSync(path.join(root, 'other'), path.join(root, 'elsewhere'))
      const exe = fs.realpathSync(path.join(mount, 'hermes'))
      const appImage = '/home/u/Apps/Hermes.AppImage'

      expect(ownAppImage(exe, { APPIMAGE: appImage, APPDIR: path.join(root, 'home', '.mount_HermesQ7x2Lp') })).toBe(
        appImage
      )
      expect(
        ownAppImage(exe, { APPIMAGE: appImage, APPDIR: path.join(root, 'elsewhere', '.mount_HermesQ7x2Lp') })
      ).toBeUndefined()
    } finally {
      fs.rmSync(root, { recursive: true, force: true })
    }
  })
})

// The helper waits while it is still this process's child and this runner stays, so a shell that
// starts the helper in the background (stdin kept: an async list's is /dev/null) and exits stands in.
const EXITING_PARENT = 'exec 4<&0; "$@" <&4 4<&- &'

describe('spawnRelaunch', () => {
  // Chromium's relauncher closes inherited fds; a libuv spawn does not. The
  // AppImage runtime's keepalive pipe (fd 3) in the new image kept the old
  // mount and its squashfuse daemon alive for the new app's whole life; once
  // it is closed, the new image must not look anything up through that mount.
  // A spawn error can arrive after the caller exited, so an image that cannot
  // run must keep this instance, its lock and its env instead.
  it.skipIf(process.platform !== 'linux')(
    'starts the image free of this mount, and stays put when it cannot',
    async () => {
      const saved = { ...process.env }
      const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-relaunch-fds-'))
      const image = path.join(dir, 'Hermes.AppImage')
      const report = path.join(dir, 'fds')
      const held = path.join(dir, 'held')
      const events: string[] = []

      try {
        process.env.TMPDIR = dir
        process.env.APPIMAGE = image
        process.env.APPDIR = path.dirname(process.execPath)
        delete process.env.ELECTRON_DISABLE_SANDBOX
        vi.resetModules()
        const { relaunchIfNoSandboxCameTooLate } = await import('./linux-sandbox-relaunch')

        expect(
          relaunchIfNoSandboxCameTooLate(
            {
              commandLine: { hasSwitch: name => name === 'no-sandbox' },
              relaunch: () => events.push('relaunch'),
              exit: () => events.push('exit')
            },
            () => events.push('beforeExit')
          )
        ).toBe(false)
        expect(events).toEqual([])
        expect(process.env.TMPDIR).toBe(dir)

        fs.writeFileSync(
          image,
          `#!/bin/sh\n{ echo "$PATH"; ls -l /proc/$$/fd; } > "${report}.part"\nmv "${report}.part" "${report}"\n`,
          { mode: 0o755 }
        )
        // Node marks every inherited fd close-on-exec at startup and Electron's
        // main does not, so the command spawnRelaunch spawns runs from a shell
        // that holds fds 3 and 9 open on a marker file, as Electron holds the
        // runtime's keepalive pipe. That shell exits at once, as the app would.
        const realSpawn = (await vi.importActual<typeof childProcess>('node:child_process')).spawn
        vi.mocked(spawn).mockImplementationOnce((file, args, options) =>
          realSpawn('/bin/sh', ['-c', `exec 3<"$0" 9<"$0"; ${EXITING_PARENT}`, held, file, ...args], options)
        )
        fs.writeFileSync(held, '')
        // This mount's AppRun prepended it to PATH; the mount is gone soon after the child starts.
        const mount = path.join(dir, '.mount_HermesQ7x2Lp')

        const helper = spawnRelaunch(image, [], {
          ...process.env,
          APPDIR: mount,
          PATH: `${mount}:${mount}/usr/sbin:/usr/bin:/bin`
        })

        // The helper's stdin closes when this process is gone.
        helper.stdin!.end()
        await vi.waitFor(() => expect(fs.existsSync(report)).toBe(true), { timeout: 5000 })
        const [childPath, ...fds] = fs.readFileSync(report, 'utf8').split('\n')
        expect(childPath).toBe('/usr/bin:/bin')
        expect(fds.join('\n')).not.toContain(held)
      } finally {
        for (const key of Object.keys(process.env)) {
          if (!(key in saved)) {
            delete process.env[key]
          }
        }

        Object.assign(process.env, saved)
        fs.rmSync(dir, { recursive: true, force: true })
      }
    }
  )

  // A launch that lost APPDIR still runs from its type-2 mount, which ownAppImage
  // reads off process.execPath; the restart drops that mount's entries all the same.
  it('strips the mount it runs from when APPDIR was lost', () => {
    let childEnv: NodeJS.ProcessEnv | undefined
    vi.mocked(spawn).mockImplementationOnce(((_file: string, _args: string[], options: childProcess.SpawnOptions) => {
      childEnv = options.env

      return { on: () => undefined, unref: () => undefined } as unknown as ChildProcess
    }) as typeof spawn)
    const mount = '/run/user/1000/.mount_HermesQ7x2Lp'
    const image = '/home/u/Apps/Hermes.AppImage'

    spawnRelaunch(
      image,
      [],
      {
        APPIMAGE: image,
        LD_LIBRARY_PATH: `${mount}/usr/lib`,
        PATH: `${mount}:${mount}/usr/bin:/tmp/.mount_IdeAbC123/usr/bin:/usr/bin`
      },
      `${mount}/hermes`
    )

    expect(childEnv).toEqual({ APPIMAGE: image, PATH: '/tmp/.mount_IdeAbC123/usr/bin:/usr/bin' })
  })

  // --appimage-extract-and-run restarts the executable inside APPDIR, a plain
  // directory no AppRun re-enters: dropping APPDIR there left ownAppImage blind
  // and uninstall unable to find the image file.
  it.skipIf(process.platform !== 'linux')('keeps APPDIR for an executable inside it', async () => {
    const appDir = path.join(os.tmpdir(), 'appimage_extracted_0123abcd')
    const env: NodeJS.ProcessEnv = { APPDIR: appDir, APPIMAGE: '/apps/Hermes.AppImage', PATH: `${appDir}/usr/bin:/bin` }
    const realSpawn = (await vi.importActual<typeof childProcess>('node:child_process')).spawn
    let childEnv: NodeJS.ProcessEnv | undefined
    vi.mocked(spawn).mockImplementationOnce((_file, _args, options) => {
      childEnv = (options as childProcess.SpawnOptions).env

      return realSpawn('true', [], { stdio: 'pipe' })
    })

    spawnRelaunch(path.join(appDir, 'hermes'), [], env).stdin!.end()

    expect(childEnv).toMatchObject(env)
  })

  // APPDIR keeps the raw $TMPDIR (a symlink on Fedora Atomic, /home -> /var/home)
  // while process.execPath is resolved: the containment check must agree with ownAppImage.
  it.skipIf(process.platform !== 'linux')(
    'keeps APPDIR when the extracted dir is reached through a symlink',
    async () => {
      const root = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-extracted-link-'))

      try {
        const realDir = path.join(root, 'var-home', 'appimage_extracted_0123abcd')
        fs.mkdirSync(realDir, { recursive: true })
        fs.writeFileSync(path.join(realDir, 'hermes'), '')
        fs.symlinkSync(path.join(root, 'var-home'), path.join(root, 'home'))
        const appDir = path.join(root, 'home', 'appimage_extracted_0123abcd')
        const exe = fs.realpathSync(path.join(realDir, 'hermes'))

        const env: NodeJS.ProcessEnv = {
          APPDIR: appDir,
          APPIMAGE: '/apps/Hermes.AppImage',
          PATH: `${appDir}/usr/bin:/bin`
        }

        const realSpawn = (await vi.importActual<typeof childProcess>('node:child_process')).spawn
        let childEnv: NodeJS.ProcessEnv | undefined
        vi.mocked(spawn).mockImplementationOnce((_file, _args, options) => {
          childEnv = (options as childProcess.SpawnOptions).env

          return realSpawn('true', [], { stdio: 'pipe' })
        })

        expect(ownAppImage(exe, env)).toBe('/apps/Hermes.AppImage')
        spawnRelaunch(exe, [], env).stdin!.end()

        expect(childEnv).toMatchObject(env)
        expect(ownAppImage(exe, childEnv!)).toBe('/apps/Hermes.AppImage')
      } finally {
        fs.rmSync(root, { recursive: true, force: true })
      }
    }
  )

  // Started from another app's AppImage (an AppImage terminal), Hermes inherits
  // that app's APPDIR/APPIMAGE and its mount on PATH and EDITOR; app.relaunch
  // kept them, so a restart must not strip half of that env.
  it.skipIf(process.platform !== 'linux')("keeps another app's AppImage env intact", async () => {
    const mount = path.join(os.tmpdir(), '.mount_TermAbC123')

    const env: NodeJS.ProcessEnv = {
      APPDIR: mount,
      APPIMAGE: '/apps/Terminal.AppImage',
      EDITOR: `${mount}/usr/bin/nvim`,
      PATH: `${mount}/usr/bin:/bin`
    }

    const realSpawn = (await vi.importActual<typeof childProcess>('node:child_process')).spawn
    let childEnv: NodeJS.ProcessEnv | undefined
    vi.mocked(spawn).mockImplementationOnce((_file, _args, options) => {
      childEnv = (options as childProcess.SpawnOptions).env

      return realSpawn('true', [], { stdio: 'pipe' })
    })

    spawnRelaunch('/opt/Hermes/hermes', [], env).stdin!.end()

    expect(childEnv).toEqual(env)
  })

  // After `ready` Chromium holds dozens of fds above 9 without O_CLOEXEC
  // (crashpad client socket, DevTools listener, caches); dash, Debian's
  // /bin/sh, cannot close them, and each relaunch carried the last one's.
  it.skipIf(process.platform !== 'linux')('starts the target without an fd above 9 this process holds', async () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-relaunch-high-fd-'))
    const exe = path.join(dir, 'hermes')
    const report = path.join(dir, 'fds')
    const held = path.join(dir, 'held')
    const fd = fs.openSync(held, 'w')

    try {
      fs.writeFileSync(exe, `#!/bin/sh\nls -l /proc/$$/fd > "${report}.part"\nmv "${report}.part" "${report}"\n`, {
        mode: 0o755
      })
      // Electron's main keeps such fds across exec; Node marks its own close-on-exec, so hand one down as fd 12.
      const realSpawn = (await vi.importActual<typeof childProcess>('node:child_process')).spawn
      vi.mocked(spawn).mockImplementationOnce((file, args, options) =>
        realSpawn('/bin/sh', ['-c', EXITING_PARENT, 'sh', file, ...args], {
          ...options,
          stdio: ['pipe', ...Array<'ignore'>(11).fill('ignore'), fd]
        })
      )

      spawnRelaunch(exe, [], { PATH: process.env.PATH }).stdin!.end()

      await vi.waitFor(() => expect(fs.existsSync(report)).toBe(true), { timeout: 5000 })
      expect(fs.readFileSync(report, 'utf8')).not.toContain(held)
    } finally {
      fs.closeSync(fd)
      fs.rmSync(dir, { recursive: true, force: true })
    }
  })

  // An image that restarts itself exits 0 and hands the marker to the restarted process, whose dialog
  // can already be open when a slow supervisor notices the exit. Deleting it restarts that timeout.
  it.skipIf(process.platform !== 'linux')(
    'leaves the pause marker alone when the image exits cleanly with its rollback still pending',
    async () => {
      const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-relaunch-marker-'))
      const image = path.join(dir, 'Hermes.AppImage')
      const backup = path.join(dir, '.Hermes.AppImage.hermes-rollback-12345678-1234-1234-1234-123456789abc')
      const report = path.join(dir, 'supervisor')

      try {
        fs.writeFileSync(backup, 'old')
        fs.writeFileSync(
          image,
          `#!/bin/sh\n: > "${backup}.rollback-requested"\necho "$PPID" > "${report}.part"\nmv "${report}.part" "${report}"\n`,
          { mode: 0o755 }
        )
        const realSpawn = (await vi.importActual<typeof childProcess>('node:child_process')).spawn
        vi.mocked(spawn).mockImplementationOnce((file, args, options) =>
          realSpawn('/bin/sh', ['-c', EXITING_PARENT, 'sh', file, ...args], options)
        )

        spawnRelaunch(image, [], { PATH: process.env.PATH }, '/mount/hermes', {
          rollback: { backup, current: image }
        }).stdin!.end()

        await vi.waitFor(() => expect(fs.existsSync(report)).toBe(true), { timeout: 5000 })
        const supervisor = fs.readFileSync(report, 'utf8').trim()
        // Gone, or a zombie its new parent has not collected yet.
        const state = (): string => {
          try {
            return /\) (\S)/.exec(fs.readFileSync(`/proc/${supervisor}/stat`, 'utf8'))?.[1] ?? 'gone'
          } catch {
            return 'gone'
          }
        }
        await vi.waitFor(() => expect(['gone', 'Z']).toContain(state()), { timeout: 5000 })

        expect(fs.existsSync(`${backup}.rollback-requested`)).toBe(true)
        expect(fs.readFileSync(backup, 'utf8')).toBe('old')
      } finally {
        fs.rmSync(dir, { recursive: true, force: true })
      }
    }
  )

  it('rejects relative or NUL-containing rollback paths before spawning', () => {
    expect(() =>
      spawnRelaunch('/apps/Hermes.AppImage', [], {}, '/mount/hermes', {
        rollback: { backup: 'rel.bak', current: '/apps/Hermes.AppImage' }
      })
    ).toThrow('Invalid AppImage rollback path')
    expect(() =>
      spawnRelaunch('/apps/Hermes.AppImage', [], {}, '/mount/hermes', {
        rollback: { backup: '/apps/.a', current: '/apps/b\0c' }
      })
    ).toThrow('Invalid AppImage rollback path')
  })

  it('rejects invalid rollback poll timing before spawning', () => {
    for (const maxPolls of [0, -1, 1.5, Number.NaN, Number.POSITIVE_INFINITY]) {
      expect(() =>
        spawnRelaunch('/apps/Hermes.AppImage', [], {}, '/mount/hermes', {
          rollback: { backup: '/apps/.a', current: '/apps/Hermes.AppImage', maxPolls }
        })
      ).toThrow('Invalid AppImage rollback poll count')
    }

    for (const pollIntervalSeconds of [0, -0.1, 0.0001, 3601, Number.NaN, Number.POSITIVE_INFINITY]) {
      expect(() =>
        spawnRelaunch('/apps/Hermes.AppImage', [], {}, '/mount/hermes', {
          rollback: { backup: '/apps/.a', current: '/apps/Hermes.AppImage', pollIntervalSeconds }
        })
      ).toThrow('Invalid AppImage rollback poll interval')
    }
  })

  it('preserves an inherited rollback backup env var when relaunching without new rollback state', () => {
    let childEnv: NodeJS.ProcessEnv | undefined
    vi.mocked(spawn).mockImplementationOnce(((_file: string, _args: string[], options: childProcess.SpawnOptions) => {
      childEnv = options.env

      return { on: () => undefined, unref: () => undefined } as unknown as ChildProcess
    }) as typeof spawn)
    const pending = '.Hermes.AppImage.hermes-rollback-11111111-1111-1111-1111-111111111111'

    spawnRelaunch('/apps/Hermes.AppImage', [], { [APPIMAGE_ROLLBACK_BACKUP_ENV]: pending }, '/apps/Hermes.AppImage')
    expect(childEnv?.[APPIMAGE_ROLLBACK_BACKUP_ENV]).toBe(pending)
  })
})

describe('releasePendingAppImageRollback', () => {
  it.skipIf(process.platform === 'win32')(
    'hands on only a sibling regular rollback file for ownAppImage and always clears the env var',
    () => {
      const root = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-rb-cleanup-'))
      const apps = path.join(root, 'apps')
      const mount = path.join(root, '.mount_HermesAb12')
      const image = path.join(apps, 'Hermes.AppImage')
      const exe = path.join(mount, 'hermes')
      const uuid = '12345678-1234-1234-1234-123456789abc'
      const validName = `.Hermes.AppImage.hermes-rollback-${uuid}`
      const symlinkName = `.Link.AppImage.hermes-rollback-${uuid}`
      const dirName = `.Dir.AppImage.hermes-rollback-${uuid}`
      const outside = path.join(root, validName)
      const victim = path.join(root, 'victim')
      const regular = path.join(apps, validName)
      const previous = path.join(apps, 'Hermes-previous.AppImage')
      const kept: Array<string | null> = []

      const release = (env: NodeJS.ProcessEnv) => {
        kept.length = 0
        releasePendingAppImageRollback(backup => kept.push(retireAppImageBackup(backup, true)), exe, env)

        return kept
      }

      try {
        fs.mkdirSync(apps, { recursive: true })
        fs.mkdirSync(path.join(apps, dirName))
        fs.writeFileSync(image, 'app')
        fs.writeFileSync(outside, 'outside')
        fs.writeFileSync(victim, 'victim')
        fs.writeFileSync(regular, 'backup')
        fs.symlinkSync(victim, path.join(apps, symlinkName))

        for (const bad of [`../${validName}`, 'Hermes.AppImage', symlinkName, dirName, `sub/${validName}`]) {
          const env: NodeJS.ProcessEnv = { APPDIR: mount, APPIMAGE: image, [APPIMAGE_ROLLBACK_BACKUP_ENV]: bad }
          expect(release(env)).toEqual([])
          expect(env).not.toHaveProperty(APPIMAGE_ROLLBACK_BACKUP_ENV)
        }

        // Foreign APPIMAGE (exe outside APPDIR) is ignored.
        const foreignEnv: NodeJS.ProcessEnv = {
          APPDIR: path.join(root, '.mount_Other'),
          APPIMAGE: image,
          [APPIMAGE_ROLLBACK_BACKUP_ENV]: validName
        }
        expect(release(foreignEnv)).toEqual([])
        expect(fs.existsSync(regular)).toBe(true)

        // Matching sibling regular file gets its visible name and a regular refusal marker goes.
        const marker = `${regular}.rollback-requested`
        fs.writeFileSync(marker, '')
        const okEnv: NodeJS.ProcessEnv = { APPDIR: mount, APPIMAGE: image, [APPIMAGE_ROLLBACK_BACKUP_ENV]: validName }
        expect(release(okEnv)).toEqual([previous])
        expect(okEnv).not.toHaveProperty(APPIMAGE_ROLLBACK_BACKUP_ENV)
        expect(fs.existsSync(regular)).toBe(false)
        expect(fs.existsSync(marker)).toBe(false)
        expect(fs.existsSync(outside)).toBe(true)
        expect(fs.existsSync(victim)).toBe(true)
        expect(fs.existsSync(image)).toBe(true)

        // Regular backup is handed on while a symlink refusal marker (and its target) stay untouched.
        fs.rmSync(previous)
        fs.writeFileSync(regular, 'backup')
        fs.symlinkSync(victim, marker)
        const symlinkMarkerEnv: NodeJS.ProcessEnv = {
          APPDIR: mount,
          APPIMAGE: image,
          [APPIMAGE_ROLLBACK_BACKUP_ENV]: validName
        }
        expect(release(symlinkMarkerEnv)).toEqual([previous])
        expect(fs.existsSync(regular)).toBe(false)
        expect(fs.lstatSync(marker).isSymbolicLink()).toBe(true)
        expect(fs.readFileSync(victim, 'utf8')).toBe('victim')
        fs.unlinkSync(marker)

        // Stale regular marker is removed when backup is already gone; marker beside a symlink backup stays put.
        fs.writeFileSync(marker, '')
        const staleEnv: NodeJS.ProcessEnv = {
          APPDIR: mount,
          APPIMAGE: image,
          [APPIMAGE_ROLLBACK_BACKUP_ENV]: validName
        }
        expect(release(staleEnv)).toEqual([])
        expect(fs.existsSync(marker)).toBe(false)

        const symlinkBackupMarker = path.join(apps, `${symlinkName}.rollback-requested`)
        fs.writeFileSync(symlinkBackupMarker, '')
        const symlinkBackupEnv: NodeJS.ProcessEnv = {
          APPDIR: mount,
          APPIMAGE: image,
          [APPIMAGE_ROLLBACK_BACKUP_ENV]: symlinkName
        }
        expect(release(symlinkBackupEnv)).toEqual([])
        expect(fs.existsSync(symlinkBackupMarker)).toBe(true)
      } finally {
        fs.rmSync(root, { recursive: true, force: true })
      }
    }
  )
})

describe('markPendingAppImageRollbackRequested', () => {
  it.skipIf(process.platform === 'win32')(
    'creates a 0600 regular sibling marker only for a validated Linux regular backup and never follows symlinks',
    () => {
      const root = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-rb-mark-'))
      const apps = path.join(root, 'apps')
      const mount = path.join(root, '.mount_HermesAb12')
      const image = path.join(apps, 'Hermes.AppImage')
      const exe = path.join(mount, 'hermes')
      const uuid = '12345678-1234-1234-1234-123456789abc'
      const validName = `.Hermes.AppImage.hermes-rollback-${uuid}`
      const symlinkName = `.Link.AppImage.hermes-rollback-${uuid}`
      const dirName = `.Dir.AppImage.hermes-rollback-${uuid}`
      const missingName = `.Missing.AppImage.hermes-rollback-${uuid}`
      const backup = path.join(apps, validName)
      const marker = `${backup}.rollback-requested`
      const victim = path.join(root, 'victim')
      const dangling = path.join(root, 'dangling-target')

      try {
        fs.mkdirSync(apps, { recursive: true })
        fs.mkdirSync(path.join(apps, dirName))
        fs.writeFileSync(image, 'app')
        fs.writeFileSync(backup, 'backup')
        fs.writeFileSync(victim, 'keep')
        fs.symlinkSync(victim, path.join(apps, symlinkName))

        const okEnv: NodeJS.ProcessEnv = { APPDIR: mount, APPIMAGE: image, [APPIMAGE_ROLLBACK_BACKUP_ENV]: validName }

        // Non-Linux platforms are a no-op.
        expect(markPendingAppImageRollbackRequested(exe, okEnv, 'darwin')).toBe(false)
        expect(fs.existsSync(marker)).toBe(false)

        // Invalid names, missing/symlink/dir backups, relative APPIMAGE, and foreign mounts are refused.
        for (const bad of [
          '',
          `../${validName}`,
          `sub/${validName}`,
          'Hermes.AppImage',
          symlinkName,
          dirName,
          missingName
        ]) {
          expect(
            markPendingAppImageRollbackRequested(
              exe,
              { APPDIR: mount, APPIMAGE: image, [APPIMAGE_ROLLBACK_BACKUP_ENV]: bad },
              'linux'
            )
          ).toBe(false)
        }

        expect(fs.existsSync(path.join(apps, `${symlinkName}.rollback-requested`))).toBe(false)
        expect(fs.existsSync(path.join(apps, `${dirName}.rollback-requested`))).toBe(false)
        expect(fs.existsSync(path.join(apps, `${missingName}.rollback-requested`))).toBe(false)
        expect(
          markPendingAppImageRollbackRequested(
            exe,
            { APPDIR: path.join(root, '.mount_Other'), APPIMAGE: image, [APPIMAGE_ROLLBACK_BACKUP_ENV]: validName },
            'linux'
          )
        ).toBe(false)
        expect(
          markPendingAppImageRollbackRequested(
            exe,
            { APPDIR: mount, APPIMAGE: 'Hermes.AppImage', [APPIMAGE_ROLLBACK_BACKUP_ENV]: validName },
            'linux'
          )
        ).toBe(false)

        // Pre-existing symlink marker (existing or dangling) is rejected without touching its target.
        fs.symlinkSync(victim, marker)
        expect(markPendingAppImageRollbackRequested(exe, okEnv, 'linux')).toBe(false)
        expect(fs.lstatSync(marker).isSymbolicLink()).toBe(true)
        expect(fs.readFileSync(victim, 'utf8')).toBe('keep')
        fs.unlinkSync(marker)

        fs.symlinkSync(dangling, marker)
        expect(markPendingAppImageRollbackRequested(exe, okEnv, 'linux')).toBe(false)
        expect(fs.existsSync(dangling)).toBe(false)
        fs.unlinkSync(marker)

        // Pre-existing directory at marker path is rejected without throwing.
        fs.mkdirSync(marker)
        expect(markPendingAppImageRollbackRequested(exe, okEnv, 'linux')).toBe(false)
        fs.rmdirSync(marker)

        // Read-only parent directory returns false without throwing.
        if (process.getuid?.() !== 0) {
          fs.chmodSync(apps, 0o500)
          try {
            expect(markPendingAppImageRollbackRequested(exe, okEnv, 'linux')).toBe(false)
            expect(fs.existsSync(marker)).toBe(false)
          } finally {
            fs.chmodSync(apps, 0o700)
          }
        }

        // Valid Linux call creates a 0600 regular file, preserves the env var, and is idempotent.
        expect(markPendingAppImageRollbackRequested(exe, okEnv, 'linux')).toBe(true)
        expect(okEnv[APPIMAGE_ROLLBACK_BACKUP_ENV]).toBe(validName)
        const stat = fs.lstatSync(marker)
        expect(stat.isFile()).toBe(true)
        expect(stat.mode & 0o777).toBe(0o600)
        expect(markPendingAppImageRollbackRequested(exe, okEnv, 'linux')).toBe(true)
      } finally {
        fs.chmodSync(apps, 0o700)
        fs.rmSync(root, { recursive: true, force: true })
      }
    }
  )

  it.skipIf(process.platform !== 'linux')('uses the default process.platform on Linux', () => {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-rb-mark-linux-'))
    const apps = path.join(root, 'apps')
    const mount = path.join(root, '.mount_HermesAb12')
    const image = path.join(apps, 'Hermes.AppImage')
    const validName = '.Hermes.AppImage.hermes-rollback-12345678-1234-1234-1234-123456789abc'
    const backup = path.join(apps, validName)

    try {
      fs.mkdirSync(apps, { recursive: true })
      fs.writeFileSync(image, 'app')
      fs.writeFileSync(backup, 'backup')
      const env: NodeJS.ProcessEnv = { APPDIR: mount, APPIMAGE: image, [APPIMAGE_ROLLBACK_BACKUP_ENV]: validName }
      expect(markPendingAppImageRollbackRequested(path.join(mount, 'hermes'), env)).toBe(true)
      expect(fs.lstatSync(`${backup}.rollback-requested`).isFile()).toBe(true)
    } finally {
      fs.rmSync(root, { recursive: true, force: true })
    }
  })

  it.skipIf(process.platform !== 'linux')(
    'pausePendingAppImageRollbackTimeout creates and removes only its own regular marker',
    () => {
      const root = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-rb-pause-'))
      const apps = path.join(root, 'apps')
      const mount = path.join(root, '.mount_HermesAb12')
      const image = path.join(apps, 'Hermes.AppImage')
      const exe = path.join(mount, 'hermes')
      const validName = '.Hermes.AppImage.hermes-rollback-12345678-1234-1234-1234-123456789abc'
      const backup = path.join(apps, validName)
      const marker = `${backup}.rollback-requested`
      const victim = path.join(root, 'victim')
      const env: NodeJS.ProcessEnv = { APPDIR: mount, APPIMAGE: image, [APPIMAGE_ROLLBACK_BACKUP_ENV]: validName }

      try {
        fs.mkdirSync(apps, { recursive: true })
        fs.writeFileSync(image, 'app')
        fs.writeFileSync(backup, 'backup')
        fs.writeFileSync(victim, 'victim')

        const release = pausePendingAppImageRollbackTimeout(exe, env, 'linux')
        const stat = fs.lstatSync(marker)
        expect(stat.isFile()).toBe(true)
        expect(stat.mode & 0o777).toBe(0o600)
        expect(env[APPIMAGE_ROLLBACK_BACKUP_ENV]).toBe(validName)
        release()
        expect(fs.existsSync(marker)).toBe(false)
        // Idempotent second release does not remove a later marker created after release.
        expect(markPendingAppImageRollbackRequested(exe, env, 'linux')).toBe(true)
        release()
        expect(fs.lstatSync(marker).isFile()).toBe(true)

        // Pre-existing refusal marker stays intact when pause releases.
        const releaseExisting = pausePendingAppImageRollbackTimeout(exe, env, 'linux')
        releaseExisting()
        expect(fs.lstatSync(marker).isFile()).toBe(true)
        fs.unlinkSync(marker)

        // Symlink marker is never followed or unlinked, and non-Linux is a no-op.
        fs.symlinkSync(victim, marker)
        const releaseSym = pausePendingAppImageRollbackTimeout(exe, env, 'linux')
        releaseSym()
        expect(fs.lstatSync(marker).isSymbolicLink()).toBe(true)
        expect(fs.readFileSync(victim, 'utf8')).toBe('victim')
        fs.unlinkSync(marker)

        const releaseMac = pausePendingAppImageRollbackTimeout(exe, env, 'darwin')
        expect(fs.existsSync(marker)).toBe(false)
        releaseMac()

        // If marker is replaced by a symlink while paused, release refuses to unlink it.
        const releaseSwapped = pausePendingAppImageRollbackTimeout(exe, env, 'linux')
        fs.unlinkSync(marker)
        fs.symlinkSync(victim, marker)
        releaseSwapped()
        expect(fs.lstatSync(marker).isSymbolicLink()).toBe(true)
        fs.unlinkSync(marker)

        // Missing backup is a no-op without throwing.
        fs.unlinkSync(backup)
        const releaseMissing = pausePendingAppImageRollbackTimeout(exe, env, 'linux')
        expect(fs.existsSync(marker)).toBe(false)
        releaseMissing()
      } finally {
        fs.rmSync(root, { recursive: true, force: true })
      }
    }
  )
})

describe('mountFreeEnv', () => {
  const env = {
    APPIMAGE: '/home/x/Hermes.AppImage',
    APPDIR: '/tmp/.mount_HermesAb12',
    ARGV0: './Hermes.AppImage',
    LD_LIBRARY_PATH: '/tmp/.mount_HermesAb12/usr/lib',
    OWD: '/home/x',
    PATH: '/tmp/.mount_HermesAb12:/usr/bin'
  }

  it('keeps the env whole for a command that still runs from the mount', () => {
    expect(
      mountFreeEnv(env, '/tmp/.mount_HermesAb12/resources/agent-payload/bin/hermes', '/tmp/.mount_HermesAb12/hermes')
    ).toBe(env)
  })

  it('drops this app mount from a command run from outside it', () => {
    expect(
      mountFreeEnv(
        env,
        '/home/x/.local/share/hermes/bundles/k/agent-payload/bin/hermes',
        '/tmp/.mount_HermesAb12/hermes'
      )
    ).toEqual({
      APPIMAGE: '/home/x/Hermes.AppImage',
      PATH: '/usr/bin'
    })
  })

  it('leaves a mount inherited from another AppImage alone', () => {
    // A .deb Hermes started from a terminal AppImage inherits the terminal's APPIMAGE and APPDIR.
    const terminal = {
      APPIMAGE: '/home/x/Term.AppImage',
      APPDIR: '/tmp/.mount_TermCd34',
      ARGV0: './Term.AppImage',
      PATH: '/tmp/.mount_TermCd34/usr/bin:/usr/bin',
      EDITOR: '/tmp/.mount_TermCd34/usr/bin/nvim'
    }

    expect(mountFreeEnv(terminal, '/opt/Hermes/resources/agent-payload/bin/hermes', '/opt/Hermes/hermes')).toBe(
      terminal
    )
  })

  it('keeps the env whole outside an AppImage', () => {
    const plain = { PATH: '/tmp/.mount_x:/usr/bin', LD_LIBRARY_PATH: '/opt/lib' }

    expect(mountFreeEnv(plain, '/home/x/.local/share/hermes/bundles/k/agent-payload/bin/hermes')).toBe(plain)
  })
})
