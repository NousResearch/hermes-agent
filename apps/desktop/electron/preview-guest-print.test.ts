import { EventEmitter } from 'node:events'

import { beforeEach, expect, it, vi } from 'vitest'

import { GUEST_PRESS_CHANNEL, watchPreviewGesture } from './preview-guest-gesture'
import {
  allowPrintNotice,
  GUEST_PRINT_PRESS_CHANNEL,
  notePreviewPrint,
  startPreviewPrint,
  watchPreviewGuestPrint,
  watchPreviewPrintDialogs
} from './preview-guest-print'

beforeEach(() => {
  vi.useFakeTimers()
  vi.setSystemTime(1_000_000)
})

function openPage() {
  const frame = { frameTreeNodeId: 1, origin: 'https://a.example', parent: null, processId: 4 }
  const host = {}

  const guest = Object.assign(new EventEmitter(), {
    hostWebContents: host,
    ipc: new EventEmitter(),
    mainFrame: { ...frame, framesInSubtree: [frame] }
  })

  const downloads = new EventEmitter()
  watchPreviewGuestPrint(guest as never, watchPreviewGesture(guest as never))
  watchPreviewPrintDialogs(downloads as never)

  /** The page calls `window.print()`; what it may do. */
  const print = (isHandler = false, isPart = false) => {
    const event = { returnValue: undefined as unknown, senderFrame: frame }
    guest.ipc.emit(GUEST_PRINT_PRESS_CHANNEL, event, isHandler, isPart)

    return event.returnValue
  }

  const report = (kind: string, isTyping: boolean, link?: string) =>
    guest.ipc.emit(GUEST_PRESS_CHANNEL, { senderFrame: frame }, kind, Date.now(), link, isTyping)

  const click = (isTyping = false, link?: string) => {
    vi.advanceTimersByTime(3_000)
    guest.emit('before-mouse-event', {}, { button: 'left', type: 'mouseDown' })
    report('mouse', isTyping, link)
  }

  const key = (input: object, isTyping = false) => {
    vi.advanceTimersByTime(3_000)
    guest.emit('before-input-event', {}, { type: 'keyDown', ...input })
    report('key', isTyping)
  }

  const start = (by: 'page' | 'self' | 'user') => startPreviewPrint(host as never, guest as never, by)

  /** The window shows the save dialog, and the user answers it. */
  const dialog = (by: 'page' | 'self' | 'user') => {
    expect(start(by)).toBe(true)
    notePreviewPrint(host as never, guest as never, { url: 'blob:pdf' })
    const item = Object.assign(new EventEmitter(), { getURL: () => 'blob:pdf' })
    downloads.emit('will-download', {}, item)

    return { cancel: () => item.emit('done', {}, 'cancelled'), save: () => item.emit('done', {}, 'completed') }
  }

  return { click, dialog, guest, key, print, start }
}

it('lets a page on a timer print for no press, a click into a field or typing', () => {
  const page = openPage()

  expect(page.print()).toBeNull()
  page.click(true)
  expect(page.print()).toBeNull()
  page.key({ code: 'KeyA', key: 'a' }, true)
  expect(page.print()).toBeNull()
  page.key({ code: 'Enter', key: 'Enter' }, true)
  expect(page.print()).toBeNull()
})

it('gives one print per press, just after it', () => {
  const page = openPage()

  page.click()
  expect(page.print(true)).toBe('page')
  expect(page.print(true)).toBeNull()

  page.click()
  vi.advanceTimersByTime(1_100)
  expect(page.print()).toBeNull()

  page.key({ code: 'Space', key: ' ' })
  expect(page.print(true)).toBe('page')
  page.key({ code: 'KeyP', control: true, key: 'p' }, true)
  expect(page.print()).toBe('page')
  page.click(false, 'javascript:print()')
  expect(page.print()).toBe('page')
})

it('asks for nothing while a dialog is open, and no more after one it opened by itself was cancelled', () => {
  const page = openPage()

  page.click()
  expect(page.print()).toBe('self')
  const dialog = page.dialog('self')
  page.click()
  expect(page.print(true)).toBeNull()

  dialog.cancel()
  page.click()
  expect(page.print(true)).toBeNull()

  page.dialog('user').cancel()
  page.click()
  expect(page.print()).toBe('self')

  page.dialog('self').cancel()
  page.guest.emit('did-navigate')
  page.click()
  expect(page.print(true)).toBe('page')

  page.dialog('page').cancel()
  page.click()
  expect(page.print(true)).toBe('page')
})

it('has one print of a page at a time, and a cancel counts for that one', () => {
  const page = openPage()

  page.click()
  expect(page.print()).toBe('self')
  const dialog = page.dialog('self')
  expect(page.start('user')).toBe(false)

  dialog.cancel()
  page.click()
  expect(page.print()).toBeNull()
  expect(page.start('user')).toBe(true)
})

it('brings one notice for a press no frame reported, and one for a window the page opened', () => {
  const page = openPage()

  vi.advanceTimersByTime(3_000)
  page.guest.emit('before-mouse-event', {}, { button: 'left', type: 'mouseDown' })
  expect(page.print(false, false)).toBeNull()
  expect(page.print(false, true)).toBe('self')
  expect(page.print(false, true)).toBeNull()

  allowPrintNotice(page.guest as never)
  expect(page.print(false, true)).toBe('page')
  expect(page.print(false, true)).toBeNull()
})
