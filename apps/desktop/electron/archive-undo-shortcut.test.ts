// M2: the bundle startup test imports the main chunk with minimal Electron
// stubs and stops at the single-instance gate, where `app.on` does not exist.
// Subscribing at module evaluation therefore crashed startup before the gate;
// the shortcut now registers explicitly from main after it.
import { EventEmitter } from 'node:events'

import { afterEach, describe, expect, type Mock, test, vi } from 'vitest'

const electron = vi.hoisted(() => ({
  appListeners: new Map<string, (...args: unknown[]) => void>(),
  claimHandlers: new Map<string, (event: { sender: { id: number } }, active: boolean) => void>(),
  focused: null as null | { isDestroyed: () => boolean; webContents: FakeContents }
}))

vi.mock('electron', () => ({
  app: {
    on: (name: string, listener: (...args: unknown[]) => void) => electron.appListeners.set(name, listener)
  },
  BrowserWindow: { getFocusedWindow: () => electron.focused },
  ipcMain: {
    on: (channel: string, handler: (event: { sender: { id: number } }, active: boolean) => void) =>
      electron.claimHandlers.set(channel, handler)
  }
}))

import { registerArchiveUndoShortcut, requestUndo } from './archive-undo-shortcut'

interface FakeContents {
  emit: (event: string, ...args: unknown[]) => boolean
  id: number
  isDestroyed: () => boolean
  send: Mock
  undo: Mock
}

function contents(id = 1): FakeContents {
  const fake = new EventEmitter() as unknown as FakeContents
  fake.id = id
  fake.isDestroyed = () => false
  fake.send = vi.fn()
  fake.undo = vi.fn()

  return fake
}

function onDarwin<T>(run: () => T): T {
  const platform = process.platform
  Object.defineProperty(process, 'platform', { configurable: true, value: 'darwin' })

  try {
    return run()
  } finally {
    Object.defineProperty(process, 'platform', { configurable: true, value: platform })
  }
}

afterEach(() => {
  electron.focused = null
  electron.appListeners.clear()
  electron.claimHandlers.clear()
})

describe('archive undo shortcut registration', () => {
  test('importing the module subscribes to nothing', async () => {
    // Deliberate module-boundary probe: a fresh evaluation is what the bundle
    // startup test performs, so the import cannot be static here.
    vi.resetModules()
    await import('./archive-undo-shortcut')

    expect(electron.appListeners.size).toBe(0)
    expect(electron.claimHandlers.size).toBe(0)
  })

  test('registration installs one claim channel and the per-window listener', () => {
    registerArchiveUndoShortcut()

    expect([...electron.claimHandlers.keys()]).toEqual(['hermes:archiveUndoShortcutActive'])
    expect([...electron.appListeners.keys()]).toEqual(['web-contents-created'])
  })
})

describe('archive undo shortcut routing', () => {
  test('claims ⌘Z for a window only while the renderer opts in', () => {
    registerArchiveUndoShortcut()

    const claim = electron.claimHandlers.get('hermes:archiveUndoShortcutActive')!
    const created = electron.appListeners.get('web-contents-created')!
    const fake = contents(7)

    created({}, fake)
    claim({ sender: { id: 7 } }, true)
    electron.focused = { isDestroyed: () => false, webContents: fake }

    onDarwin(() => {
      const event = { preventDefault: vi.fn() }

      fake.emit('before-input-event', event, {
        alt: false,
        control: false,
        key: 'z',
        meta: true,
        shift: false,
        type: 'keyDown'
      })

      expect(event.preventDefault).toHaveBeenCalledTimes(1)
    })

    expect(fake.send).toHaveBeenCalledWith('hermes:undo-shortcut')

    requestUndo()
    expect(fake.send).toHaveBeenCalledTimes(2)
    expect(fake.send).toHaveBeenLastCalledWith('hermes:undo-shortcut', 'menu')
    expect(fake.undo).not.toHaveBeenCalled()

    claim({ sender: { id: 7 } }, false)
    fake.send.mockClear()

    onDarwin(() => {
      const event = { preventDefault: vi.fn() }

      fake.emit('before-input-event', event, {
        alt: false,
        control: false,
        key: 'z',
        meta: true,
        shift: false,
        type: 'keyDown'
      })

      expect(event.preventDefault).not.toHaveBeenCalled()
    })

    expect(fake.send).not.toHaveBeenCalled()

    requestUndo()
    expect(fake.undo).toHaveBeenCalledTimes(1)
  })

  test('drops the claim with the window that owned it', () => {
    registerArchiveUndoShortcut()

    const claim = electron.claimHandlers.get('hermes:archiveUndoShortcutActive')!
    const created = electron.appListeners.get('web-contents-created')!
    const fake = contents(9)

    created({}, fake)
    claim({ sender: { id: 9 } }, true)
    fake.emit('destroyed')

    electron.focused = { isDestroyed: () => false, webContents: fake }
    requestUndo()

    expect(fake.send).not.toHaveBeenCalled()
    expect(fake.undo).toHaveBeenCalledTimes(1)
  })
})
