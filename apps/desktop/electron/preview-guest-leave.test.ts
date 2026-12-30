import { EventEmitter } from 'node:events'

import type { WebContents } from 'electron'
import { expect, it, vi } from 'vitest'

import { GUEST_PRESS_CHANNEL } from './preview-guest-gesture'
import { allowPreviewLeave, noteGuestCommand, PREVIEW_LEAVE_CHANNEL, watchPreviewGuestLeave } from './preview-guest-leave'

function openTab() {
  const owner = { isDestroyed: () => false, send: vi.fn() }

  const guest = Object.assign(new EventEmitter(), {
    hostWebContents: owner,
    id: 7,
    ipc: new EventEmitter()
  }) as unknown as EventEmitter & WebContents

  watchPreviewGuestLeave(guest)

  /** The page objects to being left; returns whether it was left all the same. */
  const object = () => {
    const preventDefault = vi.fn()
    guest.emit('will-prevent-unload', { preventDefault })

    return preventDefault.mock.calls.length === 1
  }

  return { guest, object, sender: owner as unknown as WebContents, told: () => owner.send.mock.lastCall }
}

it('keeps a page that asks to stay, and says what would have left it', () => {
  const { guest, object, told } = openTab()

  noteGuestCommand(guest, 'back')
  expect(object()).toBe(false)
  expect(told()).toEqual([PREVIEW_LEAVE_CHANNEL, { command: 'back', link: undefined, webContentsId: 7 }])

  guest.ipc.emit(GUEST_PRESS_CHANNEL, {}, 'mouse', 0, 'https://docs.example/next')
  expect(object()).toBe(false)
  expect(told()?.[1]).toMatchObject({ command: undefined, link: 'https://docs.example/next' })
  // A Back that only moved within the page is over.
  noteGuestCommand(guest, 'back')
  guest.emit('did-start-navigation', { isMainFrame: true, isSameDocument: true })
  object()
  expect(told()?.[1]).toMatchObject({ command: undefined })
  // Neither is left over for the next time.
  object()
  expect(told()?.[1]).toEqual({ command: undefined, link: undefined, webContentsId: 7 })
})

it('lets the page go once after Leave, and only for the window that shows it', () => {
  const { guest, object, sender } = openTab()

  expect(allowPreviewLeave(openTab().sender, guest)).toBe(false)
  expect(object()).toBe(false)

  allowPreviewLeave(sender, guest)
  expect(object()).toBe(true)
  expect(object()).toBe(false)

  // The page went without objecting: the next one is asked about again.
  allowPreviewLeave(sender, guest)
  guest.emit('did-start-navigation', { isMainFrame: true, isSameDocument: false })
  expect(object()).toBe(false)
})
