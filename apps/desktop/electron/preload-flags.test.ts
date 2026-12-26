import { expect, it, vi } from 'vitest'

const host = vi.hoisted(() => ({
  on: vi.fn(),
  exposeInMainWorld: vi.fn(),
  send: vi.fn<(channel: string, line: string) => void>(),
  sendSync: vi.fn((channel: string): unknown =>
    channel === 'hermes:boot-facts' ? { featureFlags: { localModels: true, assumeFreshInstall: true } } : {}
  )
}))

vi.mock('electron', () => ({
  contextBridge: { exposeInMainWorld: host.exposeInMainWorld },
  ipcRenderer: { on: host.on, send: host.send, sendSync: host.sendSync },
  webFrame: {},
  webUtils: {}
}))

it('publishes the feature flags answered by main before the renderer starts', async (): Promise<void> => {
  await import('./preload')
  const registration = host.exposeInMainWorld.mock.calls.find(([name]): boolean => name === 'hermesDesktop')

  expect(registration).toBeDefined()
  expect(registration![1]).toMatchObject({ localModelsEnabled: true, assumeFreshInstall: true })
  expect(host.sendSync).toHaveBeenCalledTimes(1)
  expect(host.sendSync).toHaveBeenCalledWith('hermes:boot-facts')
})

it('forwards full renderer error lines through the exposed bridge', async (): Promise<void> => {
  await import('./preload')
  const registration = host.exposeInMainWorld.mock.calls.find(([name]): boolean => name === 'hermesDesktop')
  const bridge = registration?.[1] as { logLine?: (line: string) => void } | undefined
  const line: string = '[renderer error:main] Prompt failed: database is locked\n    at saveSession (session.ts:12)'

  expect(bridge?.logLine).toBeTypeOf('function')
  bridge?.logLine?.(line)
  expect(host.send).toHaveBeenCalledExactlyOnceWith('hermes:logs:renderer-line', line)
})

it('delivers a window sign-out that preceded renderer startup', async () => {
  await import('./preload')
  const listener = host.on.mock.calls.find(([channel]) => channel === 'hermes:remote-logout')![1]
  const bridge = host.exposeInMainWorld.mock.calls.find(([name]) => name === 'hermesDesktop')![1]
  const observe = vi.fn()

  listener({}, 'one')
  const stop = bridge.onRemoteLogout(observe)
  expect(observe).toHaveBeenCalledWith('one')
  stop()
  listener({}, 'two')
  expect(observe).toHaveBeenCalledTimes(1)
})
