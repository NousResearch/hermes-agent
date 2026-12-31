import { EventEmitter } from 'node:events'

import type { BrowserWindow, WebContents } from 'electron'
import { expect, it, vi } from 'vitest'

import { announcePreviewNavigation, PREVIEW_LEAVE_CHANNEL, watchPreviewGuestLeave } from './preview-guest-leave-question'
import { createQuitPages, guardBrowserWindowClose, INSIST_MS, UNSAVED_ANSWER_MS } from './preview-guest-unsaved'

vi.mock('electron', () => ({ webContents: { getAllWebContents: () => [] } }))
vi.mock('./preview-guest-throttle', () => ({ isPreviewGuestSession: () => true }))

/** A page whose frames answer as given. */
function page(title: string, ...frames: (() => Promise<unknown>)[]) {
  const owner = { isDestroyed: () => false, send: vi.fn() }

  const guest = Object.assign(new EventEmitter(), {
    getTitle: () => title,
    getURL: () => 'https://docs.example/',
    hostWebContents: owner,
    id: 7,
    ipc: new EventEmitter(),
    isCrashed: () => false,
    isDestroyed: () => false,
    mainFrame: { framesInSubtree: frames.map(executeJavaScript => ({ executeJavaScript })) },
    navigationHistory: { getActiveIndex: () => 0, getEntryAtIndex: () => undefined }
  }) as unknown as WebContents

  watchPreviewGuestLeave(guest)

  return { guest, owner }
}

const yes = async () => true
const no = async () => false
const gone = async () => Promise.reject(new Error('frame is gone'))

it('asks all pages of a quit once and names those with something unsaved, also in a frame', async () => {
  const pages = [page('Plain', no), page('Report', no, gone, yes), page('Form', yes)].map(({ guest }) => guest)
  const quit = createQuitPages(() => pages)
  const again = vi.fn()

  expect(quit.hold(again)).toBe(true)
  expect(quit.hold(again)).toBe(true)
  await vi.waitFor(() => expect(again).toHaveBeenCalledOnce())
  expect(quit.hold(again)).toBe(false)
  expect(quit.take()).toEqual(['Report', 'Form'])
  // The next quit asks them again.
  expect(quit.hold(again)).toBe(true)
})

it('lets a page that never answers go, and a second quit through while the question is open', async () => {
  vi.useFakeTimers()

  try {
    const again = vi.fn()
    const hung = createQuitPages(() => [page('Hung', () => new Promise(() => undefined)).guest])
    hung.hold(again)
    await vi.advanceTimersByTimeAsync(UNSAVED_ANSWER_MS)
    expect(again).toHaveBeenCalledOnce()
    expect(hung.take()).toEqual([])
    expect(hung.insists()).toBe(false)

    const quit = createQuitPages(() => [page('Form', yes).guest])
    quit.hold(again)
    await vi.advanceTimersByTimeAsync(0)
    quit.take()
    // The same key press, still held.
    expect(quit.insists()).toBe(false)
    vi.advanceTimersByTime(INSIST_MS)
    expect(quit.insists()).toBe(true)
  } finally {
    vi.useRealTimers()
  }
})

function browserWindow(answer: () => Promise<unknown>) {
  const { guest, owner } = page('Form', answer)
  let closed = false

  const win = Object.assign(new EventEmitter(), {
    close: () => {
      const event = { defaultPrevented: false, preventDefault: () => (event.defaultPrevented = true) }
      win.emit('close', event)
      closed ||= !event.defaultPrevented
    },
    isDestroyed: () => closed,
    webContents: owner
  })

  const leaving = { app: false }
  guardBrowserWindowClose(win as unknown as BrowserWindow, () => leaving.app, () => [guest])

  return { guest, isClosed: () => closed, leaving, owner, win }
}

it('holds the close of a popped-out window for unsaved text until the user says Leave', async () => {
  const { guest, isClosed, owner, win } = browserWindow(yes)

  win.close()
  await vi.waitFor(() => expect(owner.send).toHaveBeenCalledOnce())
  const [channel, { command, question }] = owner.send.mock.lastCall!
  expect([channel, command]).toEqual([PREVIEW_LEAVE_CHANNEL, 'move'])
  expect(isClosed()).toBe(false)

  announcePreviewNavigation(owner as unknown as WebContents, guest, { kind: 'move', question })
  win.close()
  expect(isClosed()).toBe(true)
})

it('closes it without a word when nothing is unsaved, or when the whole app goes', async () => {
  const quiet = browserWindow(no)
  quiet.win.close()
  await vi.waitFor(() => expect(quiet.isClosed()).toBe(true))
  expect(quiet.owner.send).not.toHaveBeenCalled()

  const { isClosed, leaving, win } = browserWindow(yes)
  leaving.app = true
  win.close()
  expect(isClosed()).toBe(true)
})
