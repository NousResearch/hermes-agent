import fs from 'node:fs'
import path from 'node:path'

import type { MessageBoxOptions } from 'electron'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { runBundleLaunchGuards } from './bundle-launch-handoff'
import type { InstallStamp } from './install-stamp'

const ipc = vi.hoisted(() => ({ once: vi.fn() }))

vi.mock('electron', () => ({ ipcMain: ipc }))
vi.mock('./updater/appimage-client', () => ({ relaunchUpdatedAppImage: vi.fn() }))

/** A window reports that its gateway connected. */
const windowConnects = () => ipc.once.mock.calls.findLast(([channel]) => channel === 'hermes:gateway:connected')![1]()

const STAMP: InstallStamp = {
  schemaVersion: 1,
  distribution: 'desktop-app',
  payload: 'bundled',
  source: 'build',
  tag: 'v0.25.0',
  commit: 'abc1234567890',
  commitDate: 1700000000,
  branch: 'main',
  builtAt: '2026-12-20T00:00:00Z',
  dirty: false,
  baseVersion: '0.25.0',
  displayVersion: '0.25.0',
  distance: 0,
  updateMechanism: 'electron-updater',
  runtime: {
    repoDir: 'hermes-agent',
    toolsDir: 'tools',
    storePython: 'tools/python/bin/python3',
    sitePackages: 'venv/lib/python3/site-packages',
    commands: { hermes: 'bin/hermes' }
  }
}

const roots: string[] = []

afterEach(() => {
  ipc.once.mockClear()
  vi.unstubAllEnvs()
  vi.restoreAllMocks()

  for (const root of roots.splice(0)) {
    fs.rmSync(root, { recursive: true, force: true })
  }
})

function installedPayload(build: string, version: string, appImagePath: string): void {
  fs.mkdirSync(path.join(build, 'agent-payload', 'bin'), { recursive: true })
  fs.writeFileSync(path.join(build, 'agent-payload', 'bin', 'hermes'), '#!/bin/sh\n', { mode: 0o755 })
  fs.writeFileSync(
    path.join(build, 'complete.json'),
    JSON.stringify({ key: path.basename(build), version, appImagePath, channel: 'stable' })
  )
}

/** The updater has put 0.25.0 at the running 0.24.0's path and started it, as `doInstall` leaves things. */
function updatedLaunch(running = 'Hermes.AppImage') {
  const backup = `.${running}.hermes-rollback-12345678-1234-1234-1234-123456789abc`
  // Short and outside the profile: the stand-in AppImage is executed from here.
  const root = fs.realpathSync(fs.mkdtempSync(path.join(process.env.TMPDIR || '/tmp', 'appimage-update-')))
  roots.push(root)
  const image = path.join(root, 'Apps', running)
  const installed = path.join(root, 'Apps', 'Hermes.AppImage')
  const marker = path.join(root, 'Apps', `${backup}.rollback-requested`)
  const resources = path.join(root, 'mount', 'resources')
  const store = path.join(root, 'data', 'hermes', 'bundles')
  const oldBuild = path.join(store, '0.24.0-old')
  const cliLink = path.join(root, 'home', '.local', 'bin', 'hermes')
  const extraction = path.join(root, 'extraction')

  for (const dir of [
    path.join(root, 'user-data'),
    path.dirname(image),
    path.dirname(cliLink),
    path.join(resources, 'agent-payload', 'bin')
  ]) {
    fs.mkdirSync(dir, { recursive: true })
  }

  fs.writeFileSync(path.join(resources, 'agent-payload', 'bin', 'hermes'), '#!/bin/sh\n', { mode: 0o755 })
  fs.writeFileSync(
    image,
    [
      '#!/bin/sh',
      `[ "$1" = --appimage-extract ] || exit 64`,
      `if [ -f '${marker}' ]; then echo paused; else echo running; fi > '${extraction}'`,
      `mkdir -p squashfs-root/resources && cp -a '${path.join(resources, 'agent-payload')}' squashfs-root/resources/`
    ].join('\n'),
    { mode: 0o755 }
  )
  fs.writeFileSync(path.join(path.dirname(image), backup), 'the 0.24.0 image')
  installedPayload(oldBuild, '0.24.0', installed)
  fs.symlinkSync(path.join(oldBuild, 'agent-payload', 'bin', 'hermes'), cliLink)

  vi.stubEnv('HOME', path.join(root, 'home'))
  vi.stubEnv('XDG_DATA_HOME', path.join(root, 'data'))
  vi.stubEnv('XDG_CONFIG_HOME', path.join(root, 'config'))
  vi.stubEnv('APPDIR', path.dirname(process.execPath))
  vi.stubEnv('APPIMAGE', image)
  vi.stubEnv('APPIMAGE_SILENT_INSTALL', 'true')
  vi.stubEnv('HERMES_APPIMAGE_ROLLBACK_BACKUP', backup)

  for (const name of ['CI', 'GITHUB_ACTIONS', 'HERMES_DESKTOP_SKIP_QUIT_CONFIRM', 'HERMES_DESKTOP_USER_DATA_DIR']) {
    vi.stubEnv(name, undefined)
  }

  const realReadFile = fs.readFileSync
  vi.spyOn(fs, 'readFileSync').mockImplementation(((file: fs.PathOrFileDescriptor, options?: never) =>
    file === '/proc/self/mountinfo'
      ? `640 22 0:77 / ${path.join(root, 'mount')} ro,nosuid,nodev - fuse.Hermes.AppImage Hermes.AppImage ro`
      : realReadFile(file, options)) as typeof fs.readFileSync)

  const shown: MessageBoxOptions[] = []
  const pausedAtChecks: boolean[] = []
  const logged: Array<{ line: string; paused: boolean }> = []

  const exit = vi.fn()

  const launch = (over: Partial<Parameters<typeof runBundleLaunchGuards>[0]> = {}) =>
    runBundleLaunchGuards({
      app: {
        getPath: () => path.join(root, 'user-data'),
        getVersion: () => '0.25.0',
        isInApplicationsFolder: () => true,
        moveToApplicationsFolder: () => false,
        exit
      },
      dialog: {
        // A native box: open until the app aborts it, or answered with its default button.
        showMessageBox: (async (options: MessageBoxOptions) => {
          shown.push(options)

          if (options.signal) {
            await new Promise(resolve => options.signal!.addEventListener('abort', resolve, { once: true }))
          }

          return { response: 0, checkboxChecked: false }
        }) as never
      },
      appName: 'Hermes Agent',
      isPackaged: true,
      installStamp: STAMP,
      hermesHome: path.join(root, 'home', '.hermes'),
      resourcesPath: resources,
      checkStateCompat: async () => {
        pausedAtChecks.push(fs.existsSync(marker))

        return { ok: true, status: 'compatible', targetVersion: '0.25.0', profilesChecked: 1, reason: 'compatible' }
      },
      log: line => void logged.push({ line, paused: fs.existsSync(marker) }),
      ...over
    })

  return {
    backup: path.join(root, 'Apps', backup),
    exit,
    image,
    store,
    oldBuild,
    cliLink,
    extraction,
    shown,
    pausedAtChecks,
    logged,
    launch
  }
}

describe.skipIf(process.platform !== 'linux')('the first launch after an in-app AppImage update', () => {
  it('unpacks behind a notice instead of asking to update again', async () => {
    const { shown, launch, cliLink, store, oldBuild } = updatedLaunch()

    const result = await launch()

    expect(result.linuxGuardResult).toEqual({ action: 'continue', reason: 'upgraded' })
    expect(shown.map(box => box.message)).toEqual(['Preparing Hermes Agent 0.25.0…'])
    expect(shown[0].signal?.aborted).toBe(true)
    expect(fs.readlinkSync(cliLink)).toMatch(new RegExp(`^${store}/0\\.25\\.0-`))
    await vi.waitFor(() => expect(fs.existsSync(oldBuild)).toBe(false))
  })

  it('holds the rollback timeout only while it unpacks and checks saved state', async () => {
    const { launch, extraction, pausedAtChecks, logged, image } = updatedLaunch()

    await launch()

    expect(fs.readFileSync(extraction, 'utf8').trim()).toBe('paused')
    // Checked once before the unpack and once on the unpacked copy.
    expect(pausedAtChecks).toEqual([true, true])
    expect(logged.find(({ line }) => line.includes('upgraded Linux AppImage'))?.paused).toBe(false)
    expect(fs.readdirSync(path.dirname(image)).sort()).toEqual(['Hermes-previous.AppImage', 'Hermes.AppImage'])
  })

  it('keeps the version it updated, not a broken one still installed beside it', async () => {
    const { image, launch } = updatedLaunch('Hermes-previous.AppImage')
    const apps = path.dirname(image)
    fs.writeFileSync(path.join(apps, 'Hermes.AppImage'), 'the image that never opened')
    const { ino, size, mtimeMs } = fs.lstatSync(path.join(apps, 'Hermes.AppImage'))
    fs.writeFileSync(
      path.join(apps, '..', 'user-data', 'previous-appimage.json'),
      JSON.stringify({ connected: { [`${ino}:${size}:${mtimeMs}`]: false } })
    )

    const result = await launch()

    expect(result.linuxGuardResult).toMatchObject({ action: 'relaunching', target: path.join(apps, 'Hermes.AppImage') })
    expect(fs.readdirSync(apps).sort()).toEqual(['Hermes-previous-2.AppImage', 'Hermes.AppImage'])
    expect(fs.readFileSync(path.join(apps, 'Hermes-previous-2.AppImage'), 'utf8')).toBe('the 0.24.0 image')
  })

  it('can still be rolled back when the last check fails, also with an older versioned one installed beside it', async () => {
    const { backup, exit, image, oldBuild, launch } = updatedLaunch('Side.AppImage')
    const installed = path.join(path.dirname(image), 'H-0.23.0.AppImage')
    fs.writeFileSync(installed, 'the 0.23.0 image')
    installedPayload(oldBuild, '0.23.0', installed)

    const failing = async () => {
      throw new Error('the unpacked copy cannot run')
    }

    await launch({ resolveRunnablePayload: failing })
    expect(exit).toHaveBeenLastCalledWith(4)
    expect(fs.readFileSync(backup, 'utf8')).toBe('the 0.24.0 image')
    expect(fs.existsSync(installed)).toBe(true)
  })

  it('sets an older versioned one beside it aside too once every check has passed', async () => {
    const { image, oldBuild, launch } = updatedLaunch('Side.AppImage')
    const apps = path.dirname(image)
    fs.writeFileSync(path.join(apps, 'H-0.23.0.AppImage'), 'the 0.23.0 image')
    installedPayload(oldBuild, '0.23.0', path.join(apps, 'H-0.23.0.AppImage'))

    await launch()
    expect(fs.readdirSync(apps).sort()).toEqual([
      'H-0.23.0-previous.AppImage',
      'Side-previous.AppImage',
      'Side.AppImage'
    ])

    windowConnects()
    expect(fs.readdirSync(apps)).toEqual(['Side.AppImage'])
  })

  it('leaves a file alone that took the place of the older versioned one while the checks ran', async () => {
    const { image, oldBuild, launch } = updatedLaunch('Side.AppImage')
    const installed = path.join(path.dirname(image), 'H-0.23.0.AppImage')
    fs.writeFileSync(installed, 'the 0.23.0 image')
    installedPayload(oldBuild, '0.23.0', installed)

    const slowCheck = async () => {
      fs.rmSync(installed)
      fs.writeFileSync(installed, 'saved by the user meanwhile')

      return null
    }

    await launch({ resolveRunnablePayload: slowCheck })
    windowConnects()
    expect(fs.readFileSync(installed, 'utf8')).toBe('saved by the user meanwhile')
    expect(fs.readdirSync(path.dirname(image)).sort()).toEqual(['H-0.23.0.AppImage', 'Side.AppImage'])
  })

  it('leaves a file alone that took its place while the question about saved chats was still open', async () => {
    const { image, oldBuild, launch } = updatedLaunch('Side.AppImage')
    const installed = path.join(path.dirname(image), 'H-0.23.0.AppImage')
    fs.writeFileSync(installed, 'the 0.23.0 image')
    installedPayload(oldBuild, '0.23.0', installed)

    const checkStateCompat = async () => {
      fs.rmSync(installed, { force: true })
      fs.writeFileSync(installed, 'saved by the user meanwhile')

      return {
        ok: true,
        status: 'compatible',
        targetVersion: '0.25.0',
        profilesChecked: 1,
        reason: 'compatible'
      } as const
    }

    await launch({ checkStateCompat })
    windowConnects()
    expect(fs.readFileSync(installed, 'utf8')).toBe('saved by the user meanwhile')
  })

  it('leaves a link to an older versioned one alone', async () => {
    const { image, oldBuild, launch } = updatedLaunch('Side.AppImage')
    const [apps, elsewhere] = [path.dirname(image), path.join(path.dirname(image), '..', 'older')]
    fs.writeFileSync(elsewhere, 'the 0.23.0 image')
    fs.symlinkSync(elsewhere, path.join(apps, 'H-0.23.0.AppImage'))
    installedPayload(oldBuild, '0.23.0', path.join(apps, 'H-0.23.0.AppImage'))

    await launch()
    windowConnects()
    expect(fs.readdirSync(apps).sort()).toEqual(['H-0.23.0.AppImage', 'Side.AppImage'])
    expect(fs.readFileSync(path.join(apps, 'H-0.23.0.AppImage'), 'utf8')).toBe('the 0.23.0 image')
  })

  it('removes the version it replaced once a window has connected', async () => {
    const { image, launch } = updatedLaunch()
    await launch()
    expect(fs.readdirSync(path.dirname(image))).toContain('Hermes-previous.AppImage')

    windowConnects()
    expect(fs.readdirSync(path.dirname(image))).toEqual(['Hermes.AppImage'])
  })

  it('leaves the kept version in place when it is installed again over an even older one', async () => {
    const { image, oldBuild, launch } = updatedLaunch('H-0.25.0-previous.AppImage')
    const apps = path.dirname(image)
    fs.writeFileSync(path.join(apps, 'H-0.24.0.AppImage'), 'the 0.24.0 image')
    installedPayload(oldBuild, '0.24.0', path.join(apps, 'H-0.24.0.AppImage'))
    vi.stubEnv('APPIMAGE_SILENT_INSTALL', undefined)
    vi.stubEnv('HERMES_APPIMAGE_ROLLBACK_BACKUP', undefined)
    const { ino, size, mtimeMs } = fs.lstatSync(image)
    fs.writeFileSync(
      path.join(apps, '..', 'user-data', 'previous-appimage.json'),
      JSON.stringify({ file: image, id: `${ino}:${size}:${mtimeMs}`, replacedBy: '0.26.0-broken', connected: {} })
    )

    expect((await launch()).linuxGuardResult).toEqual({ action: 'continue', reason: 'upgraded' })
    windowConnects()
    expect(fs.existsSync(image)).toBe(true)
  })

  it('knows which file connected when a step after replacing the installed one failed', async () => {
    const { image, oldBuild, launch } = updatedLaunch('H-0.25.0.AppImage')
    const installed = path.join(path.dirname(image), 'Hermes.AppImage')
    fs.writeFileSync(installed, 'the 0.24.0 image')
    installedPayload(oldBuild, '0.24.0', installed)
    vi.stubEnv('APPIMAGE_SILENT_INSTALL', undefined)
    vi.stubEnv('HERMES_APPIMAGE_ROLLBACK_BACKUP', undefined)
    const rename = fs.promises.rename
    vi.spyOn(fs.promises, 'rename').mockImplementation(async (from, to) => {
      if (path.basename(String(to)) === 'complete.json' && !fs.existsSync(image)) {
        throw Object.assign(new Error('EACCES'), { code: 'EACCES' })
      }

      await rename(from, to)
    })

    expect((await launch()).linuxGuardResult).toMatchObject({ reason: 'upgrade-failed', activeAppImage: installed })
    expect(fs.readdirSync(path.dirname(image))).toContain('Hermes-previous.AppImage')
    windowConnects()
    expect(fs.readdirSync(path.dirname(image)).filter(name => !name.startsWith('.'))).toEqual(['Hermes.AppImage'])
  })

  it('does not leave the updater flag for the processes Hermes starts later', async () => {
    const { launch } = updatedLaunch()

    await launch()

    expect(process.env.APPIMAGE_SILENT_INSTALL).toBeUndefined()
  })
})
