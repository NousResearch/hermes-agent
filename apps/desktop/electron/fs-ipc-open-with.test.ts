/**
 * `hermes:fs:openWith` opens a local file with `open -a`, in an app macOS offers for it
 * (`hermes:fs:openWithApps`, Finder's Open With list) or one the user picks. macOS only,
 * main-frame only, regular files only.
 */
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterAll, afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const mocks = vi.hoisted(() => ({
  handlers: new Map<string, (...args: unknown[]) => unknown>(),
  owner: {} as object | null,
  showOpenDialog: vi.fn(),
  // What Launch Services answers for the file: the default app, test copies in caches included.
  offered: JSON.stringify({
    defaultApp: '/Applications/Aside.app',
    apps: [
      { name: 'Aside.app', path: '/Applications/Aside.app' },
      { name: 'Safari.app', path: '/System/Volumes/Preboot/Cryptexes/App/System/Applications/Safari.app' },
      { name: 'Google Chrome.app', path: '/Applications/Google Chrome.app' },
      { name: 'Google Chrome for Testing.app', path: '/Users/me/.cache/browsers/Google Chrome for Testing.app' },
      { name: 'Arc.app', path: '/Applications/Arc.app' }
    ]
  }),
  // promisify(execFile) passes options when given; the callback is always last.
  execFile: vi.fn((file: string, ...rest: unknown[]) => {
    const callback = rest.at(-1) as (error: Error | null, result: { stdout: string }) => void
    callback(null, { stdout: file === '/usr/bin/osascript' ? mocks.offered : '' })
  })
}))

vi.mock('node:child_process', () => ({ execFile: mocks.execFile }))

vi.mock('electron', () => ({
  app: { getPath: () => os.tmpdir() },
  BrowserWindow: { fromWebContents: () => mocks.owner },
  dialog: { showOpenDialog: mocks.showOpenDialog },
  ipcMain: {
    handle: (channel: string, handler: (...args: unknown[]) => unknown) => mocks.handlers.set(channel, handler)
  },
  shell: { showItemInFolder: vi.fn(), openPath: vi.fn(async () => '') }
}))

vi.mock('./desktop-plugin-install', () => ({ installDesktopPluginFromGit: vi.fn(), probePluginRepo: vi.fn() }))
vi.mock('./desktop-plugins-root', () => ({
  DESKTOP_PLUGINS_DIR: 'desktop-plugins',
  ensureDir: vi.fn(async (dir: string) => dir),
  migrateProfileScopedDesktopPlugins: vi.fn(),
  reconcileUnifiedDesktopHalves: vi.fn()
}))

import { registerFsIpc } from './fs-ipc'

const scratch = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-fs-open-with-'))
const file = path.join(scratch, 'notes.md')
fs.writeFileSync(file, 'x')

registerFsIpc({
  hermesHome: scratch,
  isLaunchedProfile: () => false,
  readActiveDesktopProfile: () => 'default',
  expandUserPath: value => value,
  resolveRequestedPathForIpc: value => value,
  directoryExists: value => fs.existsSync(value),
  resolveGitBinary: () => 'git'
})

const mainFrame = {}
const event = (senderFrame: object = mainFrame) => ({ sender: { mainFrame }, senderFrame })
const openWith = (target: string, senderFrame?: object, application?: string) =>
  mocks.handlers.get('hermes:fs:openWith')!(event(senderFrame), target, 'Open With…', application)
const offeredApps = (target: string) => mocks.handlers.get('hermes:fs:openWithApps')!(event(), target)
const opened = () => mocks.execFile.mock.calls.filter(([file]) => file === '/usr/bin/open').map(([, args]) => args)

const platform = Object.getOwnPropertyDescriptor(process, 'platform')!
const setPlatform = (value: NodeJS.Platform) => Object.defineProperty(process, 'platform', { ...platform, value })

beforeEach(() => {
  setPlatform('darwin')
  mocks.owner = {}
  mocks.showOpenDialog.mockResolvedValue({ canceled: false, filePaths: ['/Applications/TextEdit.app'] })
})

afterEach(() => {
  Object.defineProperty(process, 'platform', platform)
  mocks.showOpenDialog.mockReset()
  mocks.execFile.mockClear()
})

afterAll(() => fs.rmSync(scratch, { force: true, recursive: true }))

describe('hermes:fs:openWith', () => {
  it('opens the file with the chosen application', async () => {
    await openWith(file)

    expect(mocks.showOpenDialog).toHaveBeenCalledWith(
      mocks.owner,
      expect.objectContaining({ defaultPath: '/Applications', title: 'Open With…' })
    )
    expect(opened()).toEqual([['-a', '/Applications/TextEdit.app', file]])
  })

  it('lists the apps macOS offers, default first, installed copies only, by name', async () => {
    expect(await offeredApps(file)).toEqual([
      { isDefault: true, name: 'Aside', path: '/Applications/Aside.app' },
      { isDefault: false, name: 'Arc', path: '/Applications/Arc.app' },
      { isDefault: false, name: 'Google Chrome', path: '/Applications/Google Chrome.app' },
      {
        isDefault: false,
        name: 'Safari',
        path: '/System/Volumes/Preboot/Cryptexes/App/System/Applications/Safari.app'
      }
    ])
    expect(mocks.execFile).toHaveBeenCalledWith(
      '/usr/bin/osascript',
      ['-l', 'JavaScript', '-e', expect.stringContaining('URLsForApplicationsToOpenURL'), file],
      expect.objectContaining({ timeout: 5000 }),
      expect.any(Function)
    )
  })

  it('opens the file in a suggested app without the picker, and only in one macOS offers for it', async () => {
    await openWith(file, undefined, '/Applications/Google Chrome.app')

    expect(mocks.showOpenDialog).not.toHaveBeenCalled()
    expect(opened()).toEqual([['-a', '/Applications/Google Chrome.app', file]])

    await expect(openWith(file, undefined, '/Applications/Utilities/Terminal.app')).rejects.toThrow('not offered')
    expect(opened()).toHaveLength(1)
  })

  it('does nothing when the picker is cancelled or returns something other than an app', async () => {
    mocks.showOpenDialog.mockResolvedValueOnce({ canceled: true, filePaths: [] })
    await openWith(file)
    mocks.showOpenDialog.mockResolvedValueOnce({ canceled: false, filePaths: ['/usr/bin/vim'] })
    await openWith(file)

    expect(opened()).toEqual([])
  })

  it('refuses a directory before showing the picker', async () => {
    await expect(openWith(scratch)).rejects.toThrow('regular file')
    expect(mocks.showOpenDialog).not.toHaveBeenCalled()
  })

  it('is a no-op off macOS, without a window, or from a subframe', async () => {
    setPlatform('linux')
    await openWith(file)
    setPlatform('darwin')
    mocks.owner = null
    await openWith(file)
    mocks.owner = {}
    await openWith(file, {})
    setPlatform('linux')
    const offOnLinux = await offeredApps(file)

    expect(offOnLinux).toEqual([])
    expect(mocks.showOpenDialog).not.toHaveBeenCalled()
    expect(mocks.execFile).not.toHaveBeenCalled()
  })
})
