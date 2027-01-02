import assert from 'node:assert/strict'
import { EventEmitter } from 'node:events'

import type { BrowserWindow } from 'electron'
import { test } from 'vitest'

import { type ActiveWork, unsavedEditsPrompt } from './quit-guard'
import {
  confirmQuit,
  confirmUpdateDiscardsUnsaved,
  installUnsavedEditsUnloadGuard,
  revealUnsavedWindow,
  UNSAVED_EDITS_ERROR
} from './unsaved-edits-guard'

function fakeWindow() {
  return Object.assign(new EventEmitter(), {
    isDestroyed: () => false,
    webContents: new EventEmitter()
  }) as unknown as BrowserWindow & { webContents: EventEmitter }
}

function unload(win: BrowserWindow & { webContents: EventEmitter }): boolean {
  let allowed = false

  win.webContents.emit('will-prevent-unload', { preventDefault: () => (allowed = true) })

  return allowed
}

test('leaving or updating with unsaved edits asks first; a confirmed quit lets the window go', async () => {
  const asked: string[] = []
  let answer = 0
  let quitting = false

  const host = {
    showMessageBox: async (_parent: unknown, options: { message?: string } = {}) => {
      asked.push(options.message ?? '')

      return { response: answer }
    },
    showMessageBoxSync: (_parent: BrowserWindow, options: { message?: string }) => {
      asked.push(options.message ?? '')

      return answer
    }
  }

  const win = fakeWindow()

  installUnsavedEditsUnloadGuard(win, { allowUnload: () => quitting, host, unsavedFiles: () => ['notes.md'] })

  assert.equal(unload(win), false, 'Keep Editing keeps the window and its draft')
  answer = 1
  assert.equal(unload(win), true, 'Discard Changes closes or reloads')
  assert.deepEqual(asked, ['You have unsaved changes in 1 file.', 'You have unsaved changes in 1 file.'])

  quitting = true
  assert.equal(unload(win), true)
  assert.equal(asked.length, 2, 'the quit prompt already asked; the unload must not ask again')

  answer = 0
  assert.equal(
    (await confirmUpdateDiscardsUnsaved([{ count: 0, titles: [], unsavedFiles: ['notes.md'] }], win, host))?.error,
    UNSAVED_EDITS_ERROR
  )
  answer = 1
  assert.equal(
    await confirmUpdateDiscardsUnsaved([{ count: 0, titles: [], unsavedFiles: ['notes.md'] }], win, host),
    null
  )
  assert.equal(await confirmUpdateDiscardsUnsaved([{ count: 1, titles: ['Fix login'] }], win, host), null)
  assert.equal(asked.length, 4, 'no unsaved files: the update never asks')
})

test('no window on screen, or a dialog that fails, never counts as consent to lose edits', async () => {
  const dirty = { count: 0, titles: [], unsavedFiles: ['notes.md'] }
  const calls: string[] = []

  const windowWith = (id: number, minimized: boolean) =>
    ({
      isDestroyed: () => false,
      isMinimized: () => minimized,
      restore: () => calls.push(`restore ${id}`),
      show: () => calls.push(`show ${id}`),
      webContents: { id }
    }) as unknown as BrowserWindow

  const clean = windowWith(1, true)
  const editing = windowWith(2, true)
  const reports = new Map<number, ActiveWork>([
    [1, { count: 1, titles: ['Fix login'] }],
    [2, dirty]
  ])

  assert.equal(revealUnsavedWindow([clean, editing], reports), editing)
  assert.deepEqual(calls, ['restore 2', 'show 2'], 'only the window with the edit comes back')
  assert.equal(revealUnsavedWindow([clean], reports), undefined)

  const broken = {
    showMessageBox: async () => Promise.reject(new Error('no display')),
    showMessageBoxSync: () => 0
  }

  const prompt = unsavedEditsPrompt(['notes.md'], 'leave')

  assert.equal(await confirmQuit(prompt, editing, broken, true), false)
  assert.equal(
    await confirmQuit(prompt, editing, broken),
    true,
    'without edits a broken dialog must not block quitting'
  )
  assert.equal((await confirmUpdateDiscardsUnsaved([dirty], editing, broken))?.error, UNSAVED_EDITS_ERROR)
  assert.equal((await confirmUpdateDiscardsUnsaved([dirty], undefined, broken))?.error, UNSAVED_EDITS_ERROR)
  assert.equal(await confirmUpdateDiscardsUnsaved([], undefined, broken), null)
})

/** As Electron runs a close: the `close` event, then the page's say, then the window goes. */
function closable(askInApp: () => null | Promise<boolean | null>, native = 0) {
  const win = fakeWindow()
  const state = { closed: false, native: 0, stays: 0 }

  win.close = () => {
    const event = { defaultPrevented: false, preventDefault: () => (event.defaultPrevented = true) }
    win.emit('close', event as never)

    if (!event.defaultPrevented) {
      state.closed = unload(win)
    }
  }

  const box = () => {
    state.native++

    return native
  }

  installUnsavedEditsUnloadGuard(win, {
    allowUnload: () => false,
    host: { askInApp, showMessageBox: async () => ({ response: box() }), showMessageBoxSync: box },
    onStay: () => void state.stays++,
    unsavedFiles: () => ['notes.md']
  })

  return { state, win }
}

const answered = () => new Promise(resolve => setImmediate(resolve))

test('closing a window asks in the app, once, and closes only on Discard', async () => {
  const questions: ((leaves: boolean) => void)[] = []
  const { state, win } = closable(() => new Promise(resolve => questions.push(resolve)))

  win.close()
  win.close()
  assert.deepEqual([questions.length, state.closed, state.native], [1, false, 0])
  assert.equal(state.stays, 2, 'a window that waits for an answer is not on its way out')

  questions[0](false)
  await answered()
  assert.equal(state.closed, false)

  win.close()
  questions[1](true)
  await answered()
  assert.equal(state.closed, true)
  assert.deepEqual([questions.length, state.native], [2, 0])
})

test('discard applies only to its replay when another close guard cancels it', async () => {
  let questions = 0
  const { state, win } = closable(async () => ++questions === 1)

  win.close()
  // The peer closes while we answer. The last-window quit guard holds the replay.
  win.prependOnceListener('close', (event: Electron.Event) => event.preventDefault())
  await answered()
  assert.equal(state.closed, false)

  // Cancel quit, keep editing and open a peer again. This is a new close.
  win.close()
  await answered()
  assert.deepEqual([questions, state.closed], [2, false])
})

test('a window that cannot show the question still asks in the native box', async () => {
  for (const askInApp of [() => null, async () => null]) {
    for (const [native, closes] of [
      [0, false],
      [1, true]
    ] as const) {
      const { state, win } = closable(askInApp, native)
      win.close()
      await answered()
      assert.deepEqual([state.native, state.closed], [1, closes])
    }
  }
})

test('a reload, and one after a close that was called off, answers at once in the native box', () => {
  const { state, win } = closable(() => assert.fail('a reload cannot wait for the app'))

  assert.equal(unload(win), false)
  win.emit('close', { defaultPrevented: true } as never)
  assert.equal(unload(win), false)
  assert.equal(state.native, 2)
})
