import { EventEmitter } from 'node:events'

import { afterEach, describe, expect, type Mock, test, vi } from 'vitest'

const electron = vi.hoisted(() => ({
  appListeners: new Map<string, (...args: unknown[]) => void>(),
  claimHandlers: new Map<string, (event: { sender: { id: number } }, active: boolean) => void>(),
  focusedContents: null as unknown,
  focusedWindow: null as unknown
}))

vi.mock('electron', () => ({
  app: {
    on: (name: string, listener: (...args: unknown[]) => void) => electron.appListeners.set(name, listener)
  },
  BrowserWindow: { getFocusedWindow: () => electron.focusedWindow },
  ipcMain: {
    on: (channel: string, handler: (event: { sender: { id: number } }, active: boolean) => void) =>
      electron.claimHandlers.set(channel, handler)
  },
  webContents: { getFocusedWebContents: () => electron.focusedContents }
}))

import { editMenuTemplate, registerEditMenuShortcuts } from './edit-menu'
import { registerPreviewSelectAll, requestSelectAll } from './select-all-shortcut'

interface FakeContents {
  emit: (event: string, ...args: unknown[]) => boolean
  id: number
  isDestroyed: () => boolean
  selectAll: Mock
  send: Mock
}

function contents(id: number): FakeContents {
  const fake = new EventEmitter() as unknown as FakeContents
  fake.id = id
  fake.isDestroyed = () => false
  fake.selectAll = vi.fn()
  fake.send = vi.fn()

  return fake
}

function setup(id: number) {
  registerPreviewSelectAll()
  const fake = contents(id)
  electron.appListeners.get('web-contents-created')!({}, fake)
  electron.focusedContents = fake

  return { claim: electron.claimHandlers.get('hermes:previewSelectAllActive')!, fake }
}

afterEach(() => {
  electron.focusedContents = null
  electron.focusedWindow = null
  electron.appListeners.clear()
  electron.claimHandlers.clear()
})

describe('Edit → Select All routing', () => {
  test('importing the module subscribes to nothing', async () => {
    // Deliberate module-boundary probe: the bundle startup test evaluates main
    // with minimal Electron stubs before the single-instance gate.
    vi.resetModules()
    await import('./select-all-shortcut')

    expect(electron.appListeners.size).toBe(0)
    expect(electron.claimHandlers.size).toBe(0)
  })

  test('the menu item routes ⌘A / Ctrl+A through requestSelectAll instead of the native role', () => {
    const item = editMenuTemplate(true).find(entry => entry.label === 'Select All')!

    expect(item.role).toBeUndefined()
    expect(item.accelerator).toBe('CmdOrCtrl+A')
    expect(item.click).toBe(requestSelectAll)
    expect(editMenuTemplate(true).some(entry => entry.role === 'selectAll')).toBe(false)
  })

  test('registers the claim with the other Edit menu bridges', () => {
    registerEditMenuShortcuts()

    expect(electron.claimHandlers.has('hermes:previewSelectAllActive')).toBe(true)
    expect(electron.claimHandlers.has('hermes:archiveUndoShortcutActive')).toBe(true)
  })

  test('sends the command to a renderer only while its focused preview claims it', () => {
    const { claim, fake } = setup(7)

    claim({ sender: { id: 7 } }, true)
    requestSelectAll()
    expect(fake.send).toHaveBeenCalledWith('hermes:preview-select-all')
    expect(fake.selectAll).not.toHaveBeenCalled()

    claim({ sender: { id: 7 } }, false)
    fake.send.mockClear()
    requestSelectAll()
    expect(fake.send).not.toHaveBeenCalled()
    expect(fake.selectAll).toHaveBeenCalledTimes(1)
  })

  test("one window's claim does not change a focused guest or other window", () => {
    const { claim } = setup(7)
    const guest = contents(8)

    claim({ sender: { id: 7 } }, true)
    electron.focusedContents = guest
    requestSelectAll()

    expect(guest.send).not.toHaveBeenCalled()
    expect(guest.selectAll).toHaveBeenCalledTimes(1)
  })

  test('falls back to the focused window and drops the claim with its contents', () => {
    const { claim, fake } = setup(9)

    claim({ sender: { id: 9 } }, true)
    fake.emit('destroyed')
    electron.focusedContents = null
    electron.focusedWindow = { webContents: fake }
    requestSelectAll()

    expect(fake.send).not.toHaveBeenCalled()
    expect(fake.selectAll).toHaveBeenCalledTimes(1)
  })
})
