import { EventEmitter } from 'node:events'

import type { BrowserWindow } from 'electron'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { APP_QUESTION_CHANNEL, APP_QUESTION_REPLY_CHANNEL, createAppPrompts, SHOWN_MS } from './app-question'
import { confirmQuit } from './unsaved-edits-guard'

beforeEach(() => void vi.useFakeTimers())
afterEach(() => void vi.useRealTimers())

const PROMPT = { buttons: ['Cancel', 'Quit Without Saving'], detail: '• notes.md', message: 'Unsaved' } as const

function ask({ isChat = true, isLeaving = false, isVisible = true } = {}) {
  const ipc = new EventEmitter()
  const mainFrame = {}
  const webContents = Object.assign(new EventEmitter(), { isDestroyed: () => false, mainFrame, send: vi.fn() })

  const win = Object.assign(new EventEmitter(), {
    focus: vi.fn(),
    isDestroyed: () => false,
    isMinimized: () => false,
    isVisible: () => isVisible,
    webContents
  })

  const showMessageBox = vi.fn(async () => ({ response: 0 }))
  const noteShown = vi.fn()

  const prompts = createAppPrompts({
    dialog: { showMessageBox, showMessageBoxSync: vi.fn() } as never,
    ipc: ipc as never,
    isLeaving: () => isLeaving,
    showsQuestions: () => isChat
  })

  const answer = confirmQuit(PROMPT, win as unknown as BrowserWindow, prompts, true, noteShown)
  const sent = webContents.send.mock.calls as [string, { id: number; prompt?: unknown }][]

  return {
    answer,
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

it.each([{ isChat: false }, { isVisible: false }])('goes straight to the native box: %o', async options => {
  const one = ask(options)
  await one.answer
  expect(one.sent).toEqual([])
  expect(one.showMessageBox).toHaveBeenCalledOnce()
})

it('takes the question back and uses the native box when the window never shows it', async () => {
  const one = ask()
  await vi.advanceTimersByTimeAsync(SHOWN_MS)
  await one.answer
  expect(one.sent.at(-1)).toEqual([APP_QUESTION_CHANNEL, { id: one.sent[0][1].id }])
  expect(one.showMessageBox).toHaveBeenCalledOnce()
})

it.each<[string, (one: ReturnType<typeof ask>) => void]>([
  ['hangs', one => one.win.emit('unresponsive')],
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

it('ignores a reply from another window, from a frame, or to an earlier question', async () => {
  const one = ask()
  one.reply('shown')
  one.reply('confirm', { sender: {}, senderFrame: one.webContents.mainFrame })
  one.reply('confirm', { sender: one.webContents, senderFrame: {} })
  one.reply('confirm', undefined, one.sent[0][1].id - 1)
  one.reply('keep')
  expect(await one.answer).toBe(false)
})
