import assert from 'node:assert/strict'

import { test, vi } from 'vitest'

import { registerWindowShortcutOwnership } from './window-shortcut-ownership'

type IpcListener = (event: { sender: { id: number } }, active: unknown) => void
type CreatedListener = (
  event: unknown,
  contents: { id: number; once(event: 'destroyed', listener: () => void): void }
) => void

/** Stand-ins for the Electron surfaces the bridge subscribes to. */
function wiring() {
  const ipcListeners = new Map<string, IpcListener>()
  const createdListeners: CreatedListener[] = []

  return {
    app: {
      on: (_event: 'web-contents-created', listener: CreatedListener) => void createdListeners.push(listener)
    },
    ipcMain: { on: (channel: string, listener: IpcListener) => void ipcListeners.set(channel, listener) },
    send: (channel: string, id: number, active: unknown) => ipcListeners.get(channel)?.({ sender: { id } }, active),
    /** A webContents that records its destroy listeners so a test can fire them. */
    createContents: (id: number) => {
      const destroyListeners: (() => void)[] = []
      const contents = { id, once: (_event: 'destroyed', listener: () => void) => void destroyListeners.push(listener) }

      return {
        contents,
        destroy: () => {
          destroyListeners.forEach(listener => listener())
          createdListeners.forEach(listener => listener(undefined, contents))
        }
      }
    },
    emitCreated: (contents: { id: number; once(event: 'destroyed', listener: () => void): void }) =>
      createdListeners.forEach(listener => listener(undefined, contents))
  }
}

test('claims the key only for the window whose renderer sent the signal', () => {
  const owned = new Set<number>()
  const { app, ipcMain, send } = wiring()

  registerWindowShortcutOwnership(ipcMain, app, owned, 'hermes:f11ShortcutActive')

  send('hermes:f11ShortcutActive', 7, true)
  assert.deepEqual([...owned], [7])

  send('hermes:f11ShortcutActive', 7, false)
  assert.deepEqual([...owned], [])

  // A falsy payload releases; it never claims.
  send('hermes:f11ShortcutActive', 9, 0)
  assert.deepEqual([...owned], [])

  send('hermes:f11ShortcutActive', 9, true)
  send('hermes:f11ShortcutActive', 11, true)
  assert.deepEqual([...owned], [9, 11])
})

test('drops ownership when the window contents are destroyed', () => {
  const owned = new Set<number>()
  const { app, createContents, emitCreated, ipcMain, send } = wiring()
  const { contents, destroy } = createContents(7)

  registerWindowShortcutOwnership(ipcMain, app, owned, 'hermes:f12ShortcutActive')
  emitCreated(contents)

  send('hermes:f12ShortcutActive', 7, true)
  assert.deepEqual([...owned], [7])

  destroy()
  assert.deepEqual([...owned], [])
})

test('ignores channels it did not register', () => {
  const owned = new Set<number>()
  const { app, ipcMain, send } = wiring()

  registerWindowShortcutOwnership(ipcMain, app, owned, 'hermes:f11ShortcutActive')
  send('hermes:f12ShortcutActive', 7, true)

  assert.deepEqual([...owned], [])
})

test('subscribes to the channel it was given, once', () => {
  const on = vi.fn<(channel: string, listener: IpcListener) => void>()

  registerWindowShortcutOwnership({ on }, { on: vi.fn() }, new Set<number>(), 'hermes:f11ShortcutActive')

  assert.equal(on.mock.calls.length, 1)
  assert.equal(on.mock.calls[0]?.[0], 'hermes:f11ShortcutActive')
})
