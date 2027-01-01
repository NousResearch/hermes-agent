/**
 * Quit, close and update questions, asked in Hermes's own dialog (src/components/app-question-host.tsx).
 *
 * The window has to say that the dialog is up. One that is hidden, still starting, crashed or hung cannot, and
 * the caller then uses the native box: a question nobody can see would leave the app impossible to quit.
 */

import type { BrowserWindow, Dialog, Event, IpcMain, IpcMainEvent, MessageBoxSyncOptions, WebContents } from 'electron'

import { guestHoldsScreen } from './preview-guest-escape'
import type { QuitPrompt } from './quit-guard'
import { isOnScreen } from './unsaved-edits-guard'

export const APP_QUESTION_CHANNEL = 'hermes:app-question'
export const APP_QUESTION_REPLY_CHANNEL = 'hermes:app-question:reply'
/** How long a window has to put the question on screen. */
export const SHOWN_MS = 1_000

/** `prompt` is absent once the question was taken back. */
export interface AppQuestionEvent {
  id: number
  prompt?: QuitPrompt
}

/** `gone`: the dialog went without an answer, as when the shell crashed. */
export type AppQuestionReply = 'confirm' | 'gone' | 'keep' | 'shown'

interface AppPromptsOptions {
  dialog: Pick<Dialog, 'showMessageBox' | 'showMessageBoxSync'>
  /** The app is going away, so a window that disappears needs no second question. */
  isLeaving: () => boolean
  ipc: Pick<IpcMain, 'off' | 'on'>
}

let lastId = 0
const askingContents = new WeakSet<WebContents>()

/**
 * Whether `contents` is a window with a question up. Main takes some commands itself (reload, back, Close Tab,
 * Find), before the page could hold them back (src/store/app-question.ts), and they must not act behind it.
 */
export const isAskingIn = (contents: null | undefined | WebContents): boolean =>
  Boolean(contents && askingContents.has(contents))

export function createAppPrompts({ dialog, ipc, isLeaving }: AppPromptsOptions) {
  const hosts = new WeakSet<BrowserWindow>()
  const pending = new WeakMap<BrowserWindow, () => void>()

  /** Null: the window cannot show it. */
  const askInApp = (win: BrowserWindow, prompt: QuitPrompt, onShown: () => void): null | Promise<boolean | null> => {
    // A page in full screen covers the whole window, and the dialog with it.
    if (!hosts.has(win) || !isOnScreen(win) || guestHoldsScreen(win)) {
      return null
    }

    const { webContents } = win
    const id = ++lastId
    const { promise, resolve } = Promise.withResolvers<boolean | null>()

    const onReply = (event: IpcMainEvent, answered: unknown, reply: unknown) => {
      if (event.sender !== webContents || event.senderFrame !== webContents.mainFrame || answered !== id) {
        return
      }

      if (reply === 'shown') {
        clearTimeout(timer)
        onShown()
      } else if (reply === 'gone') {
        giveUp()
      } else {
        resolve(reply === 'confirm')
      }
    }

    const takeBack = (answer: false | null) => {
      if (!webContents.isDestroyed()) {
        webContents.send(APP_QUESTION_CHANNEL, { id } satisfies AppQuestionEvent)
      }

      resolve(answer)
    }

    const giveUp = () => takeBack(isLeaving() ? false : null)
    // Whoever puts the window away stays. The next request asks again, where it is seen.
    const onPutAway = () => takeBack(false)

    const onNavigation = ({
      isMainFrame,
      isSameDocument
    }: Event<{ isMainFrame: boolean; isSameDocument: boolean }>) => {
      if (isMainFrame && !isSameDocument) {
        giveUp()
      }
    }

    const onClosed = () => resolve(false)
    let timer: NodeJS.Timeout | undefined

    const send = () => {
      clearTimeout(timer)
      timer = setTimeout(giveUp, SHOWN_MS)
      webContents.send(APP_QUESTION_CHANNEL, { id, prompt } satisfies AppQuestionEvent)
    }

    // The window shows one question: the later one, as when a quit comes while an update asks.
    pending.get(win)?.()
    pending.set(win, onClosed)
    askingContents.add(webContents)

    ipc.on(APP_QUESTION_REPLY_CHANNEL, onReply)
    // Electron says so of any window that has not closed 5 s after it was told to, also while it waits for the
    // user here. One that really hangs does not say "shown" again.
    win.on('unresponsive', send)
    win.on('closed', onClosed)
    win.on('hide', onPutAway)
    win.on('minimize', onPutAway)
    webContents.on('render-process-gone', giveUp)
    webContents.on('did-start-navigation', onNavigation)
    win.focus()
    send()

    return promise.finally(() => {
      clearTimeout(timer)
      ipc.off(APP_QUESTION_REPLY_CHANNEL, onReply)

      if (pending.get(win) === onClosed) {
        pending.delete(win)
        askingContents.delete(webContents)
      }

      if (!win.isDestroyed()) {
        win.off('unresponsive', send)
        win.off('closed', onClosed)
        win.off('hide', onPutAway)
        win.off('minimize', onPutAway)
        webContents.off('render-process-gone', giveUp)
        webContents.off('did-start-navigation', onNavigation)
      }
    })
  }

  return {
    /** Windows that mount the dialog. The HUD and other small ones have no room for it. */
    addWindow: (win: BrowserWindow) => void hosts.add(win),
    askInApp,
    showMessageBox: (...args: unknown[]) => Reflect.apply(dialog.showMessageBox, dialog, args),
    showMessageBoxSync: (parent: BrowserWindow, options: MessageBoxSyncOptions) =>
      dialog.showMessageBoxSync(parent, options)
  }
}
