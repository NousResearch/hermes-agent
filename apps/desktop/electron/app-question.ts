/**
 * Quit, close and update questions, asked in Hermes's own dialog (src/components/app-question-host.tsx).
 *
 * The window has to say that the dialog is up. One that is hidden, still starting, crashed or hung cannot, and
 * the caller then uses the native box: a question nobody can see would leave the app impossible to quit.
 */

import type { BrowserWindow, Dialog, Event, IpcMain, IpcMainEvent } from 'electron'

import type { QuitPrompt } from './quit-guard'
import { isOnScreen, type PromptHost } from './unsaved-edits-guard'

export const APP_QUESTION_CHANNEL = 'hermes:app-question'
export const APP_QUESTION_REPLY_CHANNEL = 'hermes:app-question:reply'
/** How long a window has to put the question on screen. */
export const SHOWN_MS = 1_000

/** `prompt` is absent once the question was taken back. */
export interface AppQuestionEvent {
  id: number
  prompt?: QuitPrompt
}

export type AppQuestionReply = 'confirm' | 'keep' | 'shown'

interface AppPromptsOptions {
  dialog: Pick<Dialog, 'showMessageBox' | 'showMessageBoxSync'>
  /** The app is going away, so a window that disappears needs no second question. */
  isLeaving: () => boolean
  ipc: Pick<IpcMain, 'off' | 'on'>
  /** Whether this kind of window has the dialog at all. */
  showsQuestions: (win: BrowserWindow) => boolean
}

let lastId = 0

export function createAppPrompts({ dialog, ipc, isLeaving, showsQuestions }: AppPromptsOptions): PromptHost {
  /** Null: the window cannot show it. */
  const askInApp = (win: BrowserWindow, prompt: QuitPrompt, onShown: () => void): null | Promise<boolean | null> => {
    if (!showsQuestions(win) || !isOnScreen(win)) {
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
      } else {
        resolve(reply === 'confirm')
      }
    }

    const giveUp = () => {
      if (!webContents.isDestroyed()) {
        webContents.send(APP_QUESTION_CHANNEL, { id } satisfies AppQuestionEvent)
      }

      resolve(isLeaving() ? false : null)
    }

    const onNavigation = ({
      isMainFrame,
      isSameDocument
    }: Event<{ isMainFrame: boolean; isSameDocument: boolean }>) => {
      if (isMainFrame && !isSameDocument) {
        giveUp()
      }
    }

    const onClosed = () => resolve(false)
    const timer = setTimeout(giveUp, SHOWN_MS)

    ipc.on(APP_QUESTION_REPLY_CHANNEL, onReply)
    win.on('unresponsive', giveUp)
    win.on('closed', onClosed)
    webContents.on('render-process-gone', giveUp)
    webContents.on('did-start-navigation', onNavigation)
    win.focus()
    webContents.send(APP_QUESTION_CHANNEL, { id, prompt } satisfies AppQuestionEvent)

    return promise.finally(() => {
      clearTimeout(timer)
      ipc.off(APP_QUESTION_REPLY_CHANNEL, onReply)

      if (!win.isDestroyed()) {
        win.off('unresponsive', giveUp)
        win.off('closed', onClosed)
        webContents.off('render-process-gone', giveUp)
        webContents.off('did-start-navigation', onNavigation)
      }
    })
  }

  return {
    askInApp,
    showMessageBox: (...args: unknown[]) => Reflect.apply(dialog.showMessageBox, dialog, args),
    showMessageBoxSync: (parent, options) => dialog.showMessageBoxSync(parent, options)
  }
}
