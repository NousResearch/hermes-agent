import { expect, it, vi } from 'vitest'

// The boot facts travel as ONE blocking round-trip. Five separate sendSync
// channels meant five renderer→main→renderer handshakes before every window's
// first paint; a missing value here would silently blank a launch flag, the
// local skin or the pre-hydrated preferences for every window.
//
// The payload lives inside `vi.hoisted` because preload reads it at module init,
// before this file's own bindings exist; the dynamic import below is the module
// loading boundary under test (electron must be mocked before preload loads).
const host = vi.hoisted(() => ({
  exposeInMainWorld: vi.fn(),
  facts: {
    featureFlags: {
      assumeFreshInstall: true,
      launchId: 'launch-1',
      localModels: true,
      localProfile: 'default',
      remoteLaunch: null,
      remoteOnlyBackend: false
    },
    hud: { clientPlacement: true, controlDrag: false, nativeDrag: false, solid: false, workspaceTransfer: false },
    localSkin: { profile: 'default', skin: { name: 'neon' } },
    translucency: { glass: true, translucency: false },
    uiPreferences: { exists: true, generation: 'gen-1', revision: 2, values: { 'hermes.desktop.mode': 'dark' } }
  },
  on: vi.fn(),
  send: vi.fn(),
  sendSync: vi.fn<(channel: string) => unknown>(channel => (channel === 'hermes:boot-facts' ? host.facts : undefined))
}))

vi.mock('electron', () => ({
  contextBridge: { exposeInMainWorld: host.exposeInMainWorld },
  ipcRenderer: { on: host.on, send: host.send, sendSync: host.sendSync },
  webFrame: {},
  webUtils: {}
}))

it('reads every pre-paint fact in a single synchronous round-trip', async (): Promise<void> => {
  await import('./preload')

  expect(host.sendSync).toHaveBeenCalledTimes(1)
  expect(host.sendSync).toHaveBeenCalledWith('hermes:boot-facts')

  const entry = host.exposeInMainWorld.mock.calls.find(([name]) => name === 'hermesDesktop')
  const bridge = entry?.[1] as Record<string, unknown>

  expect(bridge).toMatchObject({
    assumeFreshInstall: true,
    glassSupported: true,
    launchId: 'launch-1',
    localModelsEnabled: true,
    localProfile: 'default',
    localSkin: { profile: 'default', skin: { name: 'neon' } },
    translucencySupported: false,
    uiPreferences: {
      snapshot: { generation: 'gen-1', revision: 2, values: { 'hermes.desktop.mode': 'dark' } }
    }
  })
})
