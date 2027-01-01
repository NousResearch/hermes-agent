import { EventEmitter } from 'node:events'

import type { BrowserWindow, WebContents } from 'electron'
import { expect, it, vi } from 'vitest'

import {
  announcePreviewNavigation,
  PREVIEW_LEAVE_CHANNEL,
  watchPreviewGuestLeave
} from './preview-guest-leave-question'
import { guardBrowserWindowClose, guardDockedPages, UNSAVED_ANSWER_MS, unsavedAmong } from './preview-guest-unsaved'
import { installUnsavedEditsUnloadGuard } from './unsaved-edits-guard'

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

it('names the pages with something unsaved, also in a frame, and lets one go that does not answer', async () => {
  vi.useFakeTimers()

  try {
    const hung = page('Hung', () => new Promise(() => undefined))
    const pages = [page('Plain', no), page('Report', no, gone, yes), hung, page('Form', yes)].map(({ guest }) => guest)
    const unsaved = unsavedAmong(pages)
    await vi.advanceTimersByTimeAsync(UNSAVED_ANSWER_MS)
    expect((await unsaved).map(guest => guest.getTitle())).toEqual(['Report', 'Form'])
  } finally {
    vi.useRealTimers()
  }
})

it('keeps a page that reported unsaved text even if a sibling frame times out', async () => {
  vi.useFakeTimers()

  try {
    const slow = () => new Promise<never>(() => undefined)
    const form = page('Form', yes, slow).guest
    const plain = page('Plain', no, slow).guest
    const unsaved = unsavedAmong([form, plain])
    await vi.advanceTimersByTimeAsync(UNSAVED_ANSWER_MS)
    expect((await unsaved).map(guest => guest.getTitle())).toEqual(['Form'])
  } finally {
    vi.useRealTimers()
  }
})

function browserWindow(answer: () => Promise<unknown>) {
  const { guest, owner } = page('Form', answer)
  let closed = false
  let minimized = true

  const win = Object.assign(new EventEmitter(), {
    close: () => {
      const event = { defaultPrevented: false, preventDefault: () => (event.defaultPrevented = true) }
      win.emit('close', event)
      closed ||= !event.defaultPrevented
    },
    isDestroyed: () => closed,
    isMinimized: () => minimized,
    isVisible: () => true,
    restore: () => (minimized = false),
    show: () => undefined,
    webContents: owner
  })

  const leaving = { app: false }
  guardBrowserWindowClose(
    win as unknown as BrowserWindow,
    () => leaving.app,
    () => [guest]
  )

  /** The window's part: the user answered, or the question went away. */
  const reply = async (kind: 'move' | 'none') => {
    const { question } = owner.send.mock.lastCall![1]
    announcePreviewNavigation(owner as unknown as WebContents, guest, { kind, question })
    await new Promise(resolve => setTimeout(resolve))
  }

  return { isClosed: () => closed, isMinimized: () => minimized, leaving, owner, reply, win }
}

it('holds the close of a popped-out window for unsaved text, on screen, until the user says Leave', async () => {
  const { isClosed, isMinimized, owner, reply, win } = browserWindow(yes)

  for (const kind of ['none', 'move'] as const) {
    owner.send.mockClear()
    win.close()
    await vi.waitFor(() => expect(owner.send).toHaveBeenCalledOnce())
    expect(owner.send.mock.lastCall).toMatchObject([PREVIEW_LEAVE_CHANNEL, { command: 'move', webContentsId: 7 }])
    expect(isMinimized()).toBe(false)
    expect(isClosed()).toBe(false)
    await reply(kind)
    expect(isClosed()).toBe(kind === 'move')
  }
})

it('closes on a second request, not on the other half of a double click', async () => {
  vi.useFakeTimers()

  try {
    const { isClosed, owner, win } = browserWindow(yes)
    win.close()
    win.close()
    await vi.advanceTimersByTimeAsync(0)
    expect(owner.send).toHaveBeenCalledOnce()

    for (const [wait, closes] of [
      [100, false],
      [350, false],
      [150, true]
    ] as const) {
      await vi.advanceTimersByTimeAsync(wait)
      win.close()
      expect(isClosed()).toBe(closes)
    }

    expect(owner.send).toHaveBeenCalledOnce()
  } finally {
    vi.useRealTimers()
  }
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

it.each([
  ['Stay', 0, false],
  ['Leave', 1, true]
])(
  'asks once about every unsaved page docked in a chat window, and does as told: %s',
  async (_name, response, closes) => {
    const guests = [page('Report', yes), page('Plain', no), page('Form', yes)].map(({ guest }) => guest)
    const showMessageBox = vi.fn(async (..._args: unknown[]) => ({ response }))
    let closed = false

    const win = Object.assign(new EventEmitter(), {
      close: () => {
        const event = { defaultPrevented: false, preventDefault: () => (event.defaultPrevented = true) }
        win.emit('close', event)
        closed ||= !event.defaultPrevented
      },
      isDestroyed: () => closed,
      isMinimized: () => false,
      isVisible: () => true,
      webContents: {}
    })

    guardDockedPages(
      win as unknown as BrowserWindow,
      () => false,
      { showMessageBox } as never,
      () => guests
    )
    win.close()
    expect(closed).toBe(false)
    await new Promise(resolve => setTimeout(resolve))
    expect(showMessageBox).toHaveBeenCalledOnce()
    expect(showMessageBox.mock.lastCall?.[1]).toMatchObject({
      buttons: ['Stay', 'Leave'],
      detail: 'Closing this window can lose what you entered on these pages: Report, Form'
    })
    expect(closed).toBe(closes)
  }
)

it('keeps a docked form open for Stay when another frame times out', async () => {
  vi.useFakeTimers()

  try {
    const form = page('Form', yes, () => new Promise<never>(() => undefined)).guest
    const showMessageBox = vi.fn(async () => ({ response: 0 }))
    let closed = false
    const win = Object.assign(new EventEmitter(), {
      close: () => {
        const event = { defaultPrevented: false, preventDefault: () => (event.defaultPrevented = true) }
        win.emit('close', event)
        closed ||= !event.defaultPrevented
      },
      isDestroyed: () => closed,
      isMinimized: () => false,
      isVisible: () => true,
      webContents: {}
    })

    guardDockedPages(
      win as unknown as BrowserWindow,
      () => false,
      { showMessageBox } as never,
      () => [form]
    )
    win.close()
    await vi.advanceTimersByTimeAsync(UNSAVED_ANSWER_MS)
    expect([closed, showMessageBox.mock.calls.length]).toEqual([false, 1])
  } finally {
    vi.useRealTimers()
  }
})

it('asks about the pages again after the user kept the window for its unsaved files', async () => {
  const guests = [page('Report', yes).guest]
  const asked: string[] = []
  const answers = [1, 0, 0]
  const webContents = new EventEmitter()

  const win = Object.assign(new EventEmitter(), {
    // Like Electron: the page's own beforeunload, about the files, comes after every close listener.
    close: () => {
      const event = { defaultPrevented: false, preventDefault: () => (event.defaultPrevented = true) }
      win.emit('close', event)

      if (!event.defaultPrevented) {
        webContents.emit('will-prevent-unload', { preventDefault: () => undefined })
      }
    },
    isDestroyed: () => false,
    isMinimized: () => false,
    isVisible: () => true,
    webContents
  })

  const host = {
    askInApp: async (_win: unknown, prompt: { message: string }) => {
      asked.push(prompt.message)

      return answers.shift() === 1
    }
  }

  guardDockedPages(
    win as unknown as BrowserWindow,
    () => false,
    host as never,
    () => guests
  )
  installUnsavedEditsUnloadGuard(win as unknown as BrowserWindow, {
    allowUnload: () => false,
    host: host as never,
    unsavedFiles: () => ['notes.md']
  })

  win.close()
  await new Promise(resolve => setTimeout(resolve))
  expect(asked).toHaveLength(2)
  expect(asked[0]).toBe('Leave this page?')

  win.close()
  await new Promise(resolve => setTimeout(resolve))
  expect(asked.slice(2)).toEqual(['Leave this page?'])
})
