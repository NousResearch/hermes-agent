/**
 * `hermes:fs:openWith` lets the user pick an application for a local file and
 * hands both to `open -a`. macOS only, main-frame only, regular files only.
 */
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterAll, afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const mocks = vi.hoisted(() => ({
  handlers: new Map<string, (...args: unknown[]) => unknown>(),
  owner: {} as object | null,
  showOpenDialog: vi.fn(),
  execFile: vi.fn((_file: string, _args: string[], callback: (error: Error | null, stdout: string) => void) =>
    callback(null, '')
  )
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
const openWith = (target: string, senderFrame?: object) =>
  mocks.handlers.get('hermes:fs:openWith')!(event(senderFrame), target, 'Open With…')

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
    expect(mocks.execFile).toHaveBeenCalledWith(
      '/usr/bin/open',
      ['-a', '/Applications/TextEdit.app', file],
      expect.any(Function)
    )
  })

  it('does nothing when the picker is cancelled or returns something other than an app', async () => {
    mocks.showOpenDialog.mockResolvedValueOnce({ canceled: true, filePaths: [] })
    await openWith(file)
    mocks.showOpenDialog.mockResolvedValueOnce({ canceled: false, filePaths: ['/usr/bin/vim'] })
    await openWith(file)

    expect(mocks.execFile).not.toHaveBeenCalled()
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

    expect(mocks.showOpenDialog).not.toHaveBeenCalled()
    expect(mocks.execFile).not.toHaveBeenCalled()
  })
})
