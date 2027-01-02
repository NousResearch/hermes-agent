import { EventEmitter } from 'node:events'

import type { BrowserWindow, WebContents } from 'electron'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { APP_QUESTION_CHANNEL, APP_QUESTION_REPLY_CHANNEL, createAppPrompts, SHOWN_MS } from './app-question'
import { forceReload, installBrowserNavGestures, notePreviewNavClaim } from './browser-nav-gestures'
import { installFindShortcut } from './find-in-page'
import { trackGuestFullscreen } from './preview-guest-escape'
import { commandFocusedGuest } from './preview-guest-offscreen'
import { confirmQuit } from './unsaved-edits-guard'

beforeEach(() => void vi.useFakeTimers())
afterEach(() => {
  vi.useRealTimers()
  vi.restoreAllMocks()
})

const PROMPT = { buttons: ['Cancel', 'Quit Without Saving'], detail: '• notes.md', message: 'Unsaved' } as const

function ask({ hasVideo = false, isChat = true, isLeaving = false, isVisible = true } = {}) {
  const ipc = new EventEmitter()
  const mainFrame = {}
  const webContents = Object.assign(new EventEmitter(), { isDestroyed: () => false, mainFrame, send: vi.fn() })

  const win = Object.assign(new EventEmitter(), {
    focus: vi.fn(),
    isDestroyed: () => false,
    isFullScreen: () => hasVideo,
    isMinimized: () => false,
    isVisible: () => isVisible,
    webContents
  })

  if (hasVideo) {
    const page = new EventEmitter()
    trackGuestFullscreen(page as never, win as never)
    page.emit('enter-html-full-screen')
  }

  const showMessageBox = vi.fn(async () => ({ response: 0 }))
  const noteShown = vi.fn()

  const prompts = createAppPrompts({
    dialog: { showMessageBox, showMessageBoxSync: vi.fn() } as never,
    ipc: ipc as never,
    isLeaving: () => isLeaving
  })

  if (isChat) {
    prompts.addWindow(win as unknown as BrowserWindow)
  }

  const answer = confirmQuit(PROMPT, win as unknown as BrowserWindow, prompts, true, noteShown)
  const sent = webContents.send.mock.calls as [string, { id: number; prompt?: unknown }][]

  return {
    answer,
    askAgain: () => confirmQuit(PROMPT, win as unknown as BrowserWindow, prompts, true),
    ipc,
    noteShown,
    reply: (reply: string, from: object = { sender: webContents, senderFrame: mainFrame }, id = sent[0]?.[1].id) =>
      ipc.emit(APP_QUESTION_REPLY_CHANNEL, from, id, reply),
    sent,
    showMessageBox,
    webContents,
    win
  }
}

it.each([
  ['confirm', true],
  ['keep', false]
])('takes the answer given in the app: %s', async (reply, leaves) => {
  const one = ask()
  expect(one.sent).toEqual([[APP_QUESTION_CHANNEL, { id: expect.any(Number), prompt: PROMPT }]])
  expect(one.noteShown).not.toHaveBeenCalled()

  one.reply('shown')
  expect(one.noteShown).toHaveBeenCalledExactlyOnceWith(true)
  await vi.advanceTimersByTimeAsync(SHOWN_MS * 100)
  one.reply(reply)

  expect(await one.answer).toBe(leaves)
  expect(one.showMessageBox).not.toHaveBeenCalled()
  expect(one.ipc.listenerCount(APP_QUESTION_REPLY_CHANNEL)).toBe(0)
})

it.each([{ isChat: false }, { isVisible: false }, { hasVideo: true }])(
  'goes straight to the native box: %o',
  async options => {
    const one = ask(options)
    await one.answer
    expect(one.sent).toEqual([])
    expect(one.showMessageBox).toHaveBeenCalledOnce()
  }
)

it('takes the question back and uses the native box when the window never shows it', async () => {
  const one = ask()
  await vi.advanceTimersByTimeAsync(SHOWN_MS)
  await one.answer
  expect(one.sent.at(-1)).toEqual([APP_QUESTION_CHANNEL, { id: one.sent[0][1].id }])
  expect(one.showMessageBox).toHaveBeenCalledOnce()
})

it.each<[string, (one: ReturnType<typeof ask>) => void]>([
  [
    'hangs',
    one => {
      one.win.emit('unresponsive')
      vi.advanceTimersByTime(SHOWN_MS)
    }
  ],
  ['loses its shell', one => void one.reply('gone')],
  ['crashes', one => one.webContents.emit('render-process-gone')],
  ['reloads', one => one.webContents.emit('did-start-navigation', { isMainFrame: true, isSameDocument: false })]
])('uses the native box when the window %s with the question open', async (_name, fail) => {
  const one = ask()
  one.reply('shown')
  one.webContents.emit('did-start-navigation', { isMainFrame: true, isSameDocument: true })
  one.webContents.emit('did-start-navigation', { isMainFrame: false, isSameDocument: false })
  await vi.advanceTimersByTimeAsync(0)
  expect(one.showMessageBox).not.toHaveBeenCalled()

  fail(one)
  await one.answer
  expect(one.showMessageBox).toHaveBeenCalledOnce()
})

it('asks nothing more once the window or the app is going', async () => {
  const closed = ask()
  closed.reply('shown')
  closed.win.emit('closed')
  expect(await closed.answer).toBe(false)

  const leaving = ask({ isLeaving: true })
  leaving.reply('shown')
  leaving.webContents.emit('render-process-gone')
  expect(await leaving.answer).toBe(false)

  expect(closed.showMessageBox).not.toHaveBeenCalled()
  expect(leaving.showMessageBox).not.toHaveBeenCalled()
})

it('stays in the app when the user takes longer over a close than Electron waits for one', async () => {
  const one = ask()
  one.reply('shown')
  one.win.emit('unresponsive')
  expect(one.sent.at(-1)).toEqual([APP_QUESTION_CHANNEL, { id: one.sent[0][1].id, prompt: PROMPT }])
  one.reply('shown')
  await vi.advanceTimersByTimeAsync(60_000)
  expect(one.showMessageBox).not.toHaveBeenCalled()

  one.reply('confirm')
  expect(await one.answer).toBe(true)
})

it.each(['hide', 'minimize'])('takes %s for staying, and the next request asks again', async event => {
  const one = ask()
  one.reply('shown')
  one.win.emit(event)
  expect(await one.answer).toBe(false)
  expect(one.sent.at(-1)).toEqual([APP_QUESTION_CHANNEL, { id: one.sent[0][1].id }])

  void one.askAgain()
  expect(one.sent.at(-1)?.[1].prompt).toEqual(PROMPT)
  expect(one.showMessageBox).not.toHaveBeenCalled()
})

it('answers no to a question that a later one replaces', async () => {
  const one = ask()
  one.reply('shown')
  const later = one.askAgain()
  expect(await one.answer).toBe(false)

  one.reply('confirm', undefined, one.sent[1][1].id)
  expect(await later).toBe(true)
  expect(one.showMessageBox).not.toHaveBeenCalled()
})

it('holds back what main does by itself while a window asks: history gestures and Find', async () => {
  const one = ask()
  const window = one.win as unknown as BrowserWindow
  const guest = {
    getType: () => 'webview',
    hostWebContents: one.webContents,
    isDestroyed: () => false,
    navigationHistory: {},
    reload: vi.fn()
  } as unknown as WebContents
  installBrowserNavGestures(window, { focusedWebContents: () => guest })
  installFindShortcut(window, () => false)
  const preventDefault = vi.fn()

  const press = () => {
    one.win.emit('app-command', { preventDefault }, 'browser-backward')
    one.webContents.emit('before-input-event', { preventDefault }, { control: true, key: 'f', type: 'keyDown' })
  }

  press()
  one.win.emit('swipe', {}, 'left')
  expect(preventDefault).toHaveBeenCalledTimes(2)
  expect(one.sent).toHaveLength(1)
  // The View menu aims at the main window, so the page's own window counts too.
  expect(commandFocusedGuest('reload', guest)).toBe(true)
  expect(guest.reload).not.toHaveBeenCalled()

  one.reply('keep')
  await one.answer
  one.webContents.emit('before-input-event', { preventDefault }, { control: true, key: 'f', type: 'keyDown' })
  expect(one.sent.at(-1)?.[0]).toBe('hermes:open-find-bar')
})

it.each(['window', 'page', 'devTools'] as const)('holds Force Reload back with the focus in its: %s', async focus => {
  const one = ask()
  const reloadIgnoringCache = vi.fn()
  const devTools = {}
  Object.assign(one.webContents, { devToolsWebContents: devTools, reloadIgnoringCache })
  const focused = {
    devTools,
    page: { hostWebContents: one.webContents, reloadIgnoringCache },
    window: one.webContents
  }[focus]

  const click = () =>
    forceReload({
      getAllWebContents: () => [one.webContents as unknown as WebContents],
      getFocusedWebContents: () => focused as unknown as WebContents
    })

  click()
  expect(reloadIgnoringCache).not.toHaveBeenCalled()

  one.reply('keep')
  await one.answer
  click()
  expect(reloadIgnoringCache).toHaveBeenCalledOnce()
})

it('drops a Cmd+Shift+R that the window has not answered yet when the question comes', async () => {
  vi.spyOn(process, 'platform', 'get').mockReturnValue('darwin')
  const one = ask()
  one.reply('keep')
  await one.answer
  const reloadIgnoringCache = vi.fn()
  Object.assign(one.webContents, { id: 1, reloadIgnoringCache })
  installBrowserNavGestures(one.win as unknown as BrowserWindow, { focusedWebContents: () => null })
  const chord = { alt: false, code: 'KeyR', control: false, key: 'r', meta: true, shift: true, type: 'keyDown' }
  one.webContents.emit('before-input-event', { preventDefault: vi.fn() }, chord)
  const [, , request] = one.sent.at(-1) as unknown as [string, string, number]

  void one.askAgain()
  notePreviewNavClaim(one.webContents as unknown as WebContents, request, false)
  expect(reloadIgnoringCache).not.toHaveBeenCalled()
})

it('ignores a reply from another window, from a frame, or to an earlier question', async () => {
  const one = ask()
  one.reply('shown')
  one.reply('confirm', { sender: {}, senderFrame: one.webContents.mainFrame })
  one.reply('confirm', { sender: one.webContents, senderFrame: {} })
  one.reply('confirm', undefined, one.sent[0][1].id - 1)
  one.reply('keep')
  expect(await one.answer).toBe(false)
})
