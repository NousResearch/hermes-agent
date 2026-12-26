import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'

import { afterEach, expect, it, vi } from 'vitest'

const host = vi.hoisted(() => ({
  expose: vi.fn(),
  invoke: vi.fn(),
  handle: vi.fn(),
  userData: '',
  light: false
}))

vi.mock('electron', () => ({
  app: { getName: () => 'Hermes Light', getPath: () => host.userData },
  BrowserWindow: { fromWebContents: (webContents: unknown) => ({ webContents }) },
  contextBridge: { exposeInMainWorld: host.expose },
  ipcMain: { handle: host.handle },
  ipcRenderer: {
    invoke: host.invoke,
    on: vi.fn(),
    sendSync: (channel: string) => (channel === 'hermes:boot-facts' ? { featureFlags: { remoteOnlyBackend: host.light } } : {})
  },
  webFrame: {},
  webUtils: {}
}))

afterEach(() => {
  if (host.userData) {
    rmSync(host.userData, { recursive: true, force: true })
    host.userData = ''
  }
  vi.unstubAllGlobals()
  vi.resetModules()
  vi.clearAllMocks()
})

it.each([false, true])(
  'only exposes the downloads on Light (light=%s) and never installs on launch',
  async light => {
    host.light = light
    await import('./preload')
    const device = host.expose.mock.calls.find(([key]) => key === 'hermesDesktop')![1].userDevice
    expect(host.invoke).not.toHaveBeenCalled()
    if (!light) {
      expect(device.ripgrep).toBeUndefined()
      expect(device.tools).toBeUndefined()
      return
    }
    expect(device.ripgrep).toBeTypeOf('function')
    await device.ripgrep('install')
    expect(host.invoke).toHaveBeenCalledExactlyOnceWith('hermes:light-ripgrep', 'install')
    await device.tools('state')
    expect(host.invoke).toHaveBeenLastCalledWith('hermes:light-tools', 'state')
  }
)

it.each(['bundled', 'bootstrap', 'light'])('only admits app-frame actions on Light (%s)', async payload => {
  const network = vi.fn()
  vi.stubGlobal('fetch', network)
  vi.stubGlobal('__HERMES_INSTALL_STAMP__', { payload })
  host.userData = mkdtempSync(path.join(tmpdir(), 'light-ipc-'))
  const { registerLightRipgrepIpc } = await import('./light-ripgrep-ipc')
  registerLightRipgrepIpc()
  if (payload !== 'light') {
    expect(host.handle).not.toHaveBeenCalled()
    return
  }
  const [channel, run] = host.handle.mock.calls[0]
  const sender = { mainFrame: {} }
  const event = { sender, senderFrame: sender.mainFrame }
  expect(channel).toBe('hermes:light-ripgrep')
  await run(event, 'state')
  expect(() => run({ sender, senderFrame: {} }, 'install')).toThrow()
  expect(() => run(event, { action: 'install', url: 'https://example.invalid' })).toThrow()
  expect(network).not.toHaveBeenCalled()
})
