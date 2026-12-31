import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { registerBuiltinActionRunner } from '@/lib/keybinds/plugin-actions'
import { noteAgentTouch, noteUserTouch } from '@/lib/preview-touch'
import { $browserPageIcons } from '@/store/browser-pages'
import { resetAllBindings, setBinding } from '@/store/keybinds'
import { $notifications, clearNotifications } from '@/store/notifications'

import type { PageKeyEvent } from '../../../../electron/preview-guest-keys'

import { usePreviewPageCommands } from './preview-page-commands'

const download = vi.hoisted(() => vi.fn())
const notePrint = vi.fn()
const startPrint = vi.fn(async (_webContentsId: number, _by: string) => true)
vi.mock('@/lib/download', () => ({ downloadBlob: download }))

const desktopWindow = window as unknown as { hermesDesktop?: unknown }
const initial = desktopWindow.hermesDesktop
let sendKey!: (event: PageKeyEvent) => void
let sendIcon!: (event: { icon: null | string; webContentsId: number }) => void
let tab = 0

const chord = (code: string, key: string, held: Partial<PageKeyEvent> = {}): PageKeyEvent => ({
  altKey: false,
  code,
  ctrlKey: true,
  key,
  metaKey: false,
  shiftKey: false,
  webContentsId: 7,
  ...held
})

function mount() {
  const tabId = `browser:keys-${++tab}`

  const webview = Object.assign(window.document.createElement('div'), {
    getTitle: () => 'Trip: 1/2',
    getURL: () => 'https://a.example/trip',
    getWebContentsId: () => 7,
    printToPDF: vi.fn(async () => new Uint8Array([1]))
  })

  const run = { goBack: vi.fn(), goForward: vi.fn(), onClose: vi.fn(), reload: vi.fn(), reloadCached: vi.fn() }
  const { result } = renderHook(() => usePreviewPageCommands({ ...run, tabId, webviewRef: { current: webview } }))
  result.current.watch(webview)
  noteUserTouch(tabId)

  const print = (isPart: boolean) =>
    act(async () => {
      webview.dispatchEvent(Object.assign(new Event('ipc-message'), { args: [isPart, 'self'], channel: 'preview-page-print' }))
    })

  return { ...run, onAddressKey: result.current.onAddressKey, print, tabId, webview }
}

beforeEach(() => {
  desktopWindow.hermesDesktop = {
    notePreviewPrint: notePrint,
    startPreviewPrint: startPrint,
    onPreviewPageIcon: (callback: typeof sendIcon) => ((sendIcon = callback), () => undefined),
    onPreviewPageKey: (callback: typeof sendKey) => ((sendKey = callback), () => undefined)
  }
})

afterEach(() => {
  cleanup()
  resetAllBindings()
  clearNotifications()
  download.mockClear()
  notePrint.mockClear()
  startPrint.mockClear()
  desktopWindow.hermesDesktop = initial
})

it('runs the browser key pressed in its own page, and never one the agent typed', () => {
  const page = mount()

  sendKey(chord('KeyR', 'r'))
  sendKey(chord('F5', 'F5', { ctrlKey: false }))
  expect(page.reloadCached).toHaveBeenCalledTimes(2)
  sendKey(chord('KeyR', 'R', { shiftKey: true }))
  expect(page.reload).toHaveBeenCalledOnce()
  sendKey(chord('ArrowLeft', 'ArrowLeft', { altKey: true, ctrlKey: false }))
  expect(page.goBack).toHaveBeenCalledOnce()

  sendKey(chord('KeyR', 'r', { webContentsId: 8 }))
  noteAgentTouch(page.tabId)
  sendKey(chord('KeyR', 'r'))
  expect(page.reloadCached).toHaveBeenCalledTimes(2)
})

it("follows the user's own shortcuts, and runs the action they gave a browser key to", () => {
  const page = mount()
  const run = vi.fn(() => true)
  const stop = registerBuiltinActionRunner(run)

  setBinding('view.closeTab', ['mod+q'])
  setBinding('view.toggleSidebar', ['mod+shift+r'])
  sendKey(chord('KeyQ', 'q'))
  expect(page.onClose).toHaveBeenCalledOnce()

  sendKey(chord('KeyR', 'R', { shiftKey: true }))
  expect(run).toHaveBeenCalledExactlyOnceWith('view.toggleSidebar')
  expect(page.reload).not.toHaveBeenCalled()
  // In the address field the app's own dispatcher has the key.
  expect(page.onAddressKey(chord('KeyR', 'R', { shiftKey: true }))).toBe(false)
  stop?.()
})

it('ignores a message-box shortcut on the same key, in the page and in the address field', () => {
  const page = mount()
  const run = vi.fn((id: string) => !id.startsWith('composer.'))
  const stop = registerBuiltinActionRunner(run)

  setBinding('composer.steer', ['alt+left', 'mod+shift+r'])
  sendKey(chord('ArrowLeft', 'ArrowLeft', { altKey: true, ctrlKey: false }))
  expect(page.goBack).toHaveBeenCalledOnce()
  expect(page.onAddressKey(chord('KeyR', 'R', { shiftKey: true }))).toBe(true)
  expect(page.reload).toHaveBeenCalledOnce()

  setBinding('view.toggleSidebar', ['mod+shift+r'])
  sendKey(chord('KeyR', 'R', { shiftKey: true }))
  expect(run).toHaveBeenCalledExactlyOnceWith('view.toggleSidebar')
  stop?.()
})

it('starts no second print of a page whose dialog is still open', async () => {
  const page = mount()

  startPrint.mockResolvedValueOnce(false)
  await page.print(false)

  expect(startPrint).toHaveBeenCalledExactlyOnceWith(7, 'self')
  expect(page.webview.printToPDF).not.toHaveBeenCalled()
})

it('saves the page as a PDF for its Print button, says so to main, and offers the browser for a part of it', async () => {
  const page = mount()

  await page.print(false)
  expect(download).toHaveBeenCalledExactlyOnceWith(expect.any(Blob), 'Trip 1 2.pdf', expect.any(Function))
  download.mock.calls[0][2]('blob:pdf')
  expect(notePrint.mock.calls).toEqual([
    [7, { url: 'blob:pdf' }]
  ])

  await page.print(true)
  expect(download).toHaveBeenCalledOnce()
  expect($notifications.get()[0].action?.label).toBe('Open in external browser')
})

it('acts on the page for reload and Back keys in the address field, and for no other key there', () => {
  const page = mount()

  expect(page.onAddressKey(chord('F5', 'F5', { ctrlKey: false }))).toBe(true)
  expect(page.onAddressKey(chord('KeyR', 'R', { shiftKey: true }))).toBe(true)
  expect(page.onAddressKey(chord('ArrowLeft', 'ArrowLeft', { altKey: true, ctrlKey: false }))).toBe(true)
  expect(page.onAddressKey(chord('KeyT', 't'))).toBe(false)
  expect(page.onAddressKey(chord('KeyA', 'a', { ctrlKey: false }))).toBe(false)
  expect([page.reloadCached, page.reload, page.goBack].map(run => run.mock.calls.length)).toEqual([1, 1, 1])
})

it('does not print what the agent asked for', async () => {
  const page = mount()

  noteAgentTouch(page.tabId)
  await page.print(false)

  expect(page.webview.printToPDF).not.toHaveBeenCalled()
})

it("keeps the page's own icon for its tab", () => {
  const { tabId } = mount()

  sendIcon({ icon: 'data:image/png;base64,AA', webContentsId: 7 })
  expect($browserPageIcons.get()[tabId]).toBe('data:image/png;base64,AA')
  sendIcon({ icon: null, webContentsId: 7 })
  expect($browserPageIcons.get()[tabId]).toBeUndefined()
})
