import assert from 'node:assert/strict'

import { test, vi } from 'vitest'

const electron = vi.hoisted(() => ({
  contextBridge: { exposeInMainWorld: vi.fn() },
  ipcRenderer: {
    invoke: vi.fn(async () => ({ ok: true })),
    on: vi.fn(),
    removeListener: vi.fn(),
    send: vi.fn(),
    sendSync: vi.fn(() => ({}))
  },
  webFrame: {},
  webUtils: {}
}))

vi.mock('electron', () => electron)

test('the native preload relays F12 and default-preference events and unsubscribes the same listener', async () => {
  await import('./preload')
  const [name, bridge] = electron.contextBridge.exposeInMainWorld.mock.calls[0]
  assert.equal(name, 'hermesDesktop')
  const route = { connectionId: 'remote-work', profile: 'work' }

  const shortcutInputs: unknown[] = []
  const stopShortcut = bridge.onF12Shortcut((input: unknown) => shortcutInputs.push(input))
  const [shortcutChannel, shortcutListener] = electron.ipcRenderer.on.mock.lastCall!
  assert.equal(shortcutChannel, 'hermes:f12-shortcut')
  shortcutListener({}, { key: 'F12', repeat: true })
  assert.deepEqual(shortcutInputs, [{ key: 'F12', repeat: true }])
  stopShortcut()
  assert.deepEqual(electron.ipcRenderer.removeListener.mock.lastCall, [shortcutChannel, shortcutListener])

  const changes: unknown[] = []
  const unsubscribe = bridge.profile.onDefaultChanged((value: unknown, change?: string) =>
    changes.push([value, change])
  )
  const [channel, listener] = electron.ipcRenderer.on.mock.lastCall!
  assert.equal(channel, 'hermes:profile:default:changed')
  listener({}, route, 'renamed')
  listener({}, null, 'removed')
  assert.deepEqual(changes, [
    [route, 'renamed'],
    [null, 'removed']
  ])
  unsubscribe()
  assert.deepEqual(electron.ipcRenderer.removeListener.mock.lastCall, [channel, listener])
})
