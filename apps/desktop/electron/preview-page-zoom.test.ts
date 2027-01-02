import { EventEmitter } from 'node:events'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import type { Session } from 'electron'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

const electron = vi.hoisted(() => ({ created: null as ((event: unknown, contents: unknown) => void) | null }))

vi.mock('electron', () => ({
  app: { on: (_name: string, listener: typeof electron.created) => (electron.created = listener) },
  ipcMain: { handle: vi.fn(), on: vi.fn() },
  webContents: { fromId: () => null }
}))

import { APP_QUESTION_REPLY_CHANNEL, createAppPrompts } from './app-question'
import { GUEST_FIND_CHANNEL, GUEST_FIND_READY_CHANNEL } from './preview-guest-find'
import { GUEST_KEY_CHANNEL } from './preview-guest-keys'
import { applyPreviewGuestAttachPrefs, PREVIEW_GUEST_PARTITION } from './preview-guest-throttle'
import { installPreviewPageZoom, reassertPageZooms } from './preview-page-zoom'
import { percentToZoomLevel, zoomLevelToPercent } from './zoom'

let storagePath: string

function jar(): Session {
  const session = {
    getUserAgent: () => '',
    setPermissionCheckHandler: vi.fn(),
    setPermissionRequestHandler: vi.fn(),
    storagePath
  }

  applyPreviewGuestAttachPrefs({}, PREVIEW_GUEST_PARTITION, '/preload.js', () => session as never)

  return session as never
}

/** A guest whose level is whatever was written last, as Chromium's is. */
class Guest extends EventEmitter {
  hostWebContents = { isDestroyed: () => false, send: vi.fn() }
  id = 7
  ipc = new EventEmitter()
  level = 0
  mainFrame = { frameToken: 'top', origin: 'https://a.example', parent: null }
  focusedFrame: { frameToken: string; origin: string; parent: unknown } = this.mainFrame
  url = ''

  constructor(readonly session: Session) {
    super()
    electron.created?.({}, this)
  }

  getType = () => 'webview'
  getURL = () => this.url
  getZoomLevel = () => this.level
  isDestroyed = () => false
  setIgnoreMenuShortcuts = vi.fn()
  percent = () => zoomLevelToPercent(this.level)
  setZoomLevel = (level: number) => void (this.level = level)

  /** The window's 125% UI scale lands on the page, then the page commits. */
  load(url: string) {
    this.url = url
    this.level = percentToZoomLevel(125)
    this.emit('did-navigate')

    return this
  }

  press(key: string) {
    const preventDefault = vi.fn()

    this.emit(
      'before-input-event',
      { preventDefault },
      {
        control: process.platform !== 'darwin',
        key,
        meta: process.platform === 'darwin',
        type: 'keyDown'
      }
    )

    return preventDefault
  }
}

beforeEach(() => {
  storagePath = fs.mkdtempSync(path.join(os.tmpdir(), 'page-zoom-'))
  installPreviewPageZoom()
})

afterEach(() => fs.rmSync(storagePath, { force: true, recursive: true }))

it('starts a page at 100% and holds it there when the app is scaled', () => {
  const guest = new Guest(jar()).load('https://a.example/')

  expect(guest.percent()).toBe(100)

  guest.level = percentToZoomLevel(125)
  reassertPageZooms()

  expect(guest.percent()).toBe(100)
})

it('zooms the page the keys were typed in and remembers it per site', () => {
  const session = jar()
  const guest = new Guest(session).load('https://a.example/one')
  const sibling = new Guest(session).load('https://a.example/two')

  expect(guest.press('=')).toHaveBeenCalledOnce()
  expect([guest.percent(), sibling.percent()]).toEqual([110, 110])
  expect(guest.load('https://b.example/').percent()).toBe(100)
  expect(guest.load('https://a.example/three').percent()).toBe(110)

  // A relaunch reads the same jar's file; another agent's jar has its own.
  expect(new Guest(jar()).load('https://a.example/').percent()).toBe(110)

  guest.press('0')
  expect(guest.percent()).toBe(100)
  expect(new Guest(jar()).load('https://a.example/').percent()).toBe(100)
})

it('leaves ⌘F / Ctrl+F to the page and opens the find bar when its preload says so', () => {
  const guest = new Guest(jar()).load('https://a.example/')

  expect(guest.press('f')).not.toHaveBeenCalled()
  expect(guest.hostWebContents.send).not.toHaveBeenCalledWith('hermes:open-find-bar')

  guest.ipc.emit(GUEST_FIND_CHANNEL)
  expect(guest.hostWebContents.send).toHaveBeenCalledWith('hermes:open-find-bar')
})

it('claims the find chord only for a frame nothing listens in', () => {
  const guest = new Guest(jar()).load('https://a.example/')

  guest.focusedFrame = { frameToken: 'same', origin: 'https://a.example', parent: guest.mainFrame }
  expect(guest.press('f')).not.toHaveBeenCalled()

  guest.focusedFrame = { frameToken: 'embed', origin: 'https://embed.example', parent: guest.mainFrame }
  expect(guest.press('f')).toHaveBeenCalledOnce()
  expect(guest.hostWebContents.send).toHaveBeenCalledWith('hermes:open-find-bar')

  // Its own preload is there, so that frame's page answers first too.
  guest.ipc.emit(GUEST_FIND_READY_CHANNEL, { senderFrame: guest.focusedFrame })
  expect(guest.press('f')).not.toHaveBeenCalled()
})

it('lets the page answer Cmd+Shift+R on macOS and keeps the menu item quiet', () => {
  const { platform } = process
  Object.defineProperty(process, 'platform', { value: 'darwin' })

  try {
    const guest = new Guest(jar()).load('https://a.example/')
    const preventDefault = vi.fn()
    const key = { alt: false, code: 'KeyR', control: false, key: 'r', meta: true, shift: true, type: 'keyDown' }
    const forwarded = () =>
      guest.hostWebContents.send.mock.calls.filter(([channel]) => channel === 'hermes:preview-page-key')

    guest.emit('before-input-event', { preventDefault }, key)
    expect(preventDefault).not.toHaveBeenCalled()
    expect(guest.setIgnoreMenuShortcuts).toHaveBeenLastCalledWith(true)
    // The page handled it: its preload says nothing.
    expect(forwarded()).toEqual([])

    guest.ipc.emit(
      GUEST_KEY_CHANNEL,
      {},
      { altKey: false, code: 'KeyR', ctrlKey: false, key: 'r', metaKey: true, shiftKey: true }
    )
    expect(forwarded()).toHaveLength(1)

    guest.emit('before-input-event', { preventDefault }, { ...key, code: 'KeyC', key: 'c', shift: false })
    expect(guest.setIgnoreMenuShortcuts).toHaveBeenLastCalledWith(false)
  } finally {
    Object.defineProperty(process, 'platform', { value: platform })
  }
})

it('drops a key that a busy page hands over once the window around it asks whether to quit', async () => {
  const guest = new Guest(jar()).load('https://a.example/')
  const host = Object.assign(new EventEmitter(), { isDestroyed: () => false, mainFrame: {}, send: vi.fn() })
  const ipc = new EventEmitter()
  const prompts = createAppPrompts({ dialog: {} as never, ipc: ipc as never, isLeaving: () => false })
  const win = Object.assign(new EventEmitter(), {
    focus: vi.fn(),
    isDestroyed: () => false,
    isMinimized: () => false,
    isVisible: () => true,
    webContents: host
  }) as never
  const key = { altKey: false, code: 'KeyR', ctrlKey: false, key: 'r', metaKey: true, shiftKey: true }

  const handOver = () => {
    host.send.mockClear()
    guest.ipc.emit(GUEST_FIND_CHANNEL)
    guest.ipc.emit(GUEST_KEY_CHANNEL, {}, key)

    return host.send.mock.calls.map(([channel]) => channel)
  }

  guest.hostWebContents = host
  prompts.addWindow(win)
  const answer = prompts.askInApp(win, { buttons: ['Cancel', 'Quit'], detail: '', message: '' }, vi.fn())
  const [, { id }] = host.send.mock.calls[0]
  expect(handOver()).toEqual([])

  ipc.emit(APP_QUESTION_REPLY_CHANNEL, { sender: host, senderFrame: host.mainFrame }, id, 'keep')
  await answer
  expect(handOver()).toEqual(['hermes:open-find-bar', 'hermes:preview-page-key'])
})
