import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, describe, expect, it, vi } from 'vitest'

import { payloadCopiesRoot } from './appimage-payload'
import { maybeProvisionBundledCliLinks, runBundleLaunchGuards } from './bundle-launch-handoff'
import type { InstallStamp } from './install-stamp'
import { guardLinuxAppImageLaunch } from './linux-appimage-guard'
import { stateCompatBlocked } from './state-compat-guard'

vi.mock('electron', () => ({ ipcMain: { once: () => undefined } }))

const tempDirs: string[] = []

function makeTempDir(): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-state-check-'))
  tempDirs.push(dir)

  return dir
}

afterEach(() => {
  while (tempDirs.length > 0) {
    fs.rmSync(tempDirs.pop()!, { recursive: true, force: true })
  }
})

const STABLE_STAMP: InstallStamp = {
  schemaVersion: 1,
  distribution: 'desktop-app',
  payload: 'bundled',
  source: 'build',
  tag: 'v0.25.0',
  commit: 'abc1234567890',
  commitDate: 1700000000,
  branch: 'main',
  builtAt: '2026-12-09T00:00:00Z',
  dirty: false,
  baseVersion: '0.25.0',
  displayVersion: '0.25.0',
  distance: 0,
  updateMechanism: 'electron-updater'
}

describe('an update in its start-up checks', () => {
  it.skipIf(process.platform !== 'linux')(
    'leaves the version it replaced able to open until those checks are done, and takes over after them',
    async () => {
      const root = makeTempDir()
      const xdg = path.join(root, 'xdg')
      const store = payloadCopiesRoot({ ...process.env, XDG_DATA_HOME: xdg }, root)
      const appImage = path.join(root, 'Hermes.AppImage')
      const backup = path.join(root, '.Hermes.AppImage.hermes-rollback-12345678-1234-1234-1234-123456789abc')
      const link = path.join(root, '.local', 'bin', 'hermes')
      const [checking, go] = [path.join(root, 'checking'), path.join(root, 'go')]
      const cli = (key: string) => path.join(store, key, 'agent-payload', 'bin', 'hermes')
      const runtime = {
        repoDir: 'hermes-agent',
        toolsDir: 'tools',
        storePython: 'python3',
        sitePackages: 'site-packages',
        commands: { hermes: 'bin/hermes' }
      }

      for (const [key, version, staged] of [
        ['0.24.0-old', '0.24.0', {}],
        ['0.25.0-new', '0.25.0', { staged: true, prestaged: true }]
      ] as const) {
        fs.mkdirSync(path.dirname(cli(key)), { recursive: true })
        fs.writeFileSync(cli(key), '#!/bin/sh\n', { mode: 0o755 })
        fs.writeFileSync(
          path.join(store, key, 'complete.json'),
          JSON.stringify({ key, version, appImagePath: appImage, channel: 'stable', ...staged })
        )
      }

      // The source install check, the last of them, runs the new payload's Python: stop there.
      fs.writeFileSync(
        path.join(store, '0.25.0-new', 'agent-payload', 'python3'),
        `#!/bin/sh\n: > "${checking}"\nwhile [ ! -e "${go}" ]; do sleep 0.05; done\necho '{"found":false}'\n`,
        { mode: 0o755 }
      )
      fs.mkdirSync(path.dirname(link), { recursive: true })
      fs.symlinkSync(cli('0.24.0-old'), link)
      fs.writeFileSync(appImage, 'new')
      fs.writeFileSync(backup, 'old')

      const launch = {
        APPDIR: path.dirname(process.execPath),
        APPIMAGE: appImage,
        XDG_DATA_HOME: xdg
      }

      for (const [name, value] of Object.entries({
        ...launch,
        HOME: root,
        APPIMAGE_SILENT_INSTALL: 'true',
        HERMES_APPIMAGE_ROLLBACK_BACKUP: path.basename(backup)
      })) {
        vi.stubEnv(name, value)
      }

      for (const name of ['CI', 'GITHUB_ACTIONS', 'HERMES_DESKTOP_SKIP_QUIT_CONFIRM', 'HERMES_DESKTOP_USER_DATA_DIR']) {
        vi.stubEnv(name, undefined)
      }

      const showMessageBox = vi.fn(async () => ({ response: 0, checkboxChecked: false }))
      const shared = {
        dialog: { showMessageBox },
        appName: 'Hermes Agent',
        isPackaged: true,
        checkStateCompat: async () => ({
          ok: true as const,
          status: 'compatible' as const,
          targetVersion: '0.25.0',
          profilesChecked: 1,
          reason: 'ok'
        }),
        log: () => undefined
      }
      // What the old version decides when it is opened now.
      const openOld = (after: Partial<Parameters<typeof guardLinuxAppImageLaunch>[0]> = {}) =>
        guardLinuxAppImageLaunch({
          ...shared,
          ...after,
          installStamp: { ...STABLE_STAMP, tag: 'v0.24.0', baseVersion: '0.24.0', displayVersion: '0.24.0' },
          execPath: process.execPath,
          homeDir: root,
          env: launch,
          argv: ['hermes-desktop'],
          runningBuildKey: '0.24.0-old'
        })

      const updated = runBundleLaunchGuards({
        ...shared,
        app: {
          getPath: () => root,
          getVersion: () => '0.25.0',
          isInApplicationsFolder: () => true,
          moveToApplicationsFolder: () => false,
          exit: () => undefined
        } as never,
        installStamp: { ...STABLE_STAMP, runtime },
        hermesHome: path.join(root, '.hermes'),
        resourcesPath: path.join(store, '0.25.0-new')
      })

      try {
        await vi.waitFor(() => expect(fs.existsSync(checking)).toBe(true), { timeout: 5000 })
        expect(fs.existsSync(backup)).toBe(true)
        expect(await openOld()).toEqual({ action: 'continue', reason: 'already-active' })
        expect(fs.readlinkSync(link)).toBe(cli('0.24.0-old'))
        // Not if the version that failed already saved something the old one cannot read.
        expect(
          await openOld({
            updatePending: true,
            checkStateCompat: async () => stateCompatBlocked('incompatible_saved_state', 'newer saved work')
          })
        ).toMatchObject({ action: 'exit', reason: 'state-compat-blocked' })
        showMessageBox.mockClear()

        fs.writeFileSync(go, '')
        expect(await updated).toMatchObject({ shouldStopStartup: false, suppressCliProvision: false })
        expect(fs.existsSync(backup)).toBe(false)
        expect(fs.readlinkSync(link)).toBe(cli('0.25.0-new'))
        expect(showMessageBox).not.toHaveBeenCalled()
        expect(await openOld()).toEqual({ action: 'exit', reason: 'downgrade-refused' })
      } finally {
        fs.writeFileSync(go, '')
        await updated
        vi.unstubAllEnvs()
      }
    }
  )
})

describe('the saved-state check at launch', () => {
  it.skipIf(process.platform === 'win32')(
    'checks saved state with the payload Python before switching CLI links, not through the slow launcher',
    async () => {
      const store = makeTempDir()
      const payloadRoot = path.join(store, '0.25.0-b', 'agent-payload')
      const oldCmd = path.join(store, '0.24.0-a', 'agent-payload', 'bin', 'hermes')
      const shim = path.join(payloadRoot, 'bin', 'hermes')
      const storePython = path.join(payloadRoot, 'tools', 'python3')
      const binDir = path.join(store, 'bin')
      const report = JSON.stringify({
        schema: 1,
        compatible: true,
        status: 'compatible',
        stop_class: null,
        target: { state: 'ok', version: '0.25.0' },
        profiles: [{ profile: 'default', status: 'compatible', compatible: true }]
      })

      for (const [file, body] of [
        [oldCmd, ''],
        [shim, 'exit 1\n'],
        [storePython, `echo '${report}'\n`]
      ]) {
        fs.mkdirSync(path.dirname(file), { recursive: true })
        fs.writeFileSync(file, `#!/bin/sh\n${body}`, { mode: 0o755 })
      }

      fs.mkdirSync(binDir)
      fs.symlinkSync(oldCmd, path.join(binDir, 'hermes'))

      const blocked = await maybeProvisionBundledCliLinks(
        {
          root: payloadRoot,
          commands: { hermes: shim },
          shim,
          repoDir: path.join(payloadRoot, 'hermes-agent'),
          toolsDir: path.join(payloadRoot, 'tools'),
          storePython,
          sitePackages: path.join(payloadRoot, 'site-packages')
        },
        false,
        () => undefined,
        { binDir, hermesHome: path.join(store, '.hermes') }
      )

      expect(blocked).toBeNull()
      expect(fs.readlinkSync(path.join(binDir, 'hermes'))).toBe(shim)
    }
  )

  it.skipIf(process.platform !== 'linux').each([true, false])(
    'holds the rollback timeout during the saved-state check and says it is running only when slow (slow: %s)',
    async slow => {
      const root = makeTempDir()
      const xdg = path.join(root, 'xdg')
      const appImage = path.join(root, 'Hermes.AppImage')
      const backup = path.join(root, '.Hermes.AppImage.hermes-rollback-12345678-1234-1234-1234-123456789abc')
      const marker = `${backup}.rollback-requested`
      const build = path.join(payloadCopiesRoot({ ...process.env, XDG_DATA_HOME: xdg }, root), '0.24.0-old')
      fs.mkdirSync(path.join(build, 'agent-payload'), { recursive: true })
      fs.writeFileSync(
        path.join(build, 'complete.json'),
        JSON.stringify({ key: '0.24.0-old', version: '0.24.0', appImagePath: appImage, channel: 'stable' })
      )
      fs.writeFileSync(appImage, 'new')
      fs.writeFileSync(backup, 'old')
      vi.stubEnv('HOME', root)
      vi.stubEnv('XDG_DATA_HOME', xdg)
      vi.stubEnv('APPDIR', path.dirname(process.execPath))
      vi.stubEnv('APPIMAGE', appImage)
      vi.stubEnv('HERMES_APPIMAGE_ROLLBACK_BACKUP', path.basename(backup))

      for (const name of ['CI', 'GITHUB_ACTIONS', 'HERMES_DESKTOP_SKIP_QUIT_CONFIRM', 'HERMES_DESKTOP_USER_DATA_DIR']) {
        vi.stubEnv(name, undefined)
      }

      vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })

      try {
        const blocked = {
          ok: false as const,
          stopClass: 'incompatible_saved_state' as const,
          status: 'incompatible_upgrade',
          reason: 'blocked',
          explanation: { message: 'Hermes kept your install', detail: 'detail' },
          blockedProfiles: []
        }
        let started!: () => void
        let answer!: () => void
        const checking = new Promise<void>(resolve => {
          started = resolve
        })
        const shown: Array<{ message: string; buttons: string[]; signal?: AbortSignal }> = []
        const exit = vi.fn()
        const launch = runBundleLaunchGuards({
          app: {
            getPath: () => root,
            getVersion: () => '0.25.0',
            isInApplicationsFolder: () => true,
            moveToApplicationsFolder: () => false,
            exit
          } as never,
          dialog: {
            showMessageBox: async (box: (typeof shown)[number]) => {
              shown.push(box)

              return { response: 0, checkboxChecked: false }
            }
          } as never,
          appName: 'Hermes Agent',
          isPackaged: true,
          installStamp: STABLE_STAMP,
          hermesHome: path.join(root, '.hermes'),
          resourcesPath: path.join(root, 'resources'),
          checkStateCompat: () =>
            new Promise<typeof blocked>(resolve => {
              answer = () => resolve(blocked)
              started()
            }),
          log: () => undefined
        })

        await checking
        expect(fs.existsSync(marker)).toBe(true)
        expect(shown).toEqual([])
        await vi.advanceTimersByTimeAsync(slow ? 10_000 : 100)
        expect(shown).toHaveLength(slow ? 1 : 0)
        expect(shown.map(box => box.signal?.aborted)).toEqual(slow ? [false] : [])

        answer()
        await launch
        await vi.advanceTimersByTimeAsync(10_000)
        const refusal = shown.pop()
        expect(refusal).toMatchObject({ buttons: ['Quit'] })
        expect(shown.map(box => [box.message, box.buttons, box.signal?.aborted])).toEqual(
          slow ? [['Checking your saved chats…', ['Hide'], true]] : []
        )
        expect(exit).toHaveBeenCalledWith(4)
      } finally {
        vi.useRealTimers()
        vi.unstubAllEnvs()
      }
    }
  )

  it.skipIf(process.platform === 'win32')(
    'opens no notice on macOS, where a box without a parent window cannot be closed again',
    async () => {
      const home = makeTempDir()
      const platform = Object.getOwnPropertyDescriptor(process, 'platform')!
      const exe = path.join(home, 'Downloads', 'Hermes.app', 'Contents', 'MacOS', 'Hermes')
      vi.stubEnv('HOME', home)

      for (const name of ['CI', 'GITHUB_ACTIONS', 'HERMES_DESKTOP_SKIP_QUIT_CONFIRM', 'HERMES_DESKTOP_USER_DATA_DIR']) {
        vi.stubEnv(name, undefined)
      }

      vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })

      try {
        Object.defineProperty(process, 'platform', { ...platform, value: 'darwin' })
        const shown: string[] = []
        const checkStateCompat = vi.fn(async () => {
          await vi.advanceTimersByTimeAsync(10_000)

          return {
            ok: false as const,
            stopClass: 'incompatible_saved_state' as const,
            status: 'incompatible_upgrade',
            reason: 'blocked',
            explanation: { message: 'Hermes kept your install', detail: 'detail' },
            blockedProfiles: []
          }
        })
        const { macGuardResult } = await runBundleLaunchGuards({
          app: {
            getPath: (name: string) => (name === 'exe' ? exe : home),
            getVersion: () => '0.25.0',
            isInApplicationsFolder: () => false,
            moveToApplicationsFolder: () => false,
            exit: () => undefined
          } as never,
          dialog: {
            showMessageBox: async (box: { message: string }) => {
              shown.push(box.message)

              return { response: 0, checkboxChecked: false }
            }
          } as never,
          appName: 'Hermes Agent',
          isPackaged: true,
          installStamp: STABLE_STAMP,
          hermesHome: path.join(home, '.hermes'),
          resourcesPath: path.join(home, 'resources'),
          checkStateCompat,
          log: () => undefined
        })

        expect(macGuardResult).toMatchObject({ action: 'exit', reason: 'state-compat-blocked' })
        expect(checkStateCompat).toHaveBeenCalledOnce()
        expect(shown).toEqual(['Hermes kept your install'])
      } finally {
        Object.defineProperty(process, 'platform', platform)
        vi.useRealTimers()
        vi.unstubAllEnvs()
      }
    }
  )
})
