// Unsaved Files-pane edits must not vanish without a warning.
//
// Inspired by Claude Cowork (desktop changelog v7.37095.0, 2026-11-24): "Fixed
// unsaved work, such as an edit in the Files pane, being lost without a warning
// when quitting while Claude works, relaunching to update, or reloading the
// window." Hermes had the same three holes: the preview editor's draft lives in
// the renderer only, and nothing between the renderer and the quit/update path
// knew it existed.
//
// The renderer reports dirty preview files on the active-work channel and
// cancels `beforeunload` while any are dirty. Three exits use that report:
//   - closing a window or reloading it: Electron fires `will-prevent-unload`;
//     `installUnsavedEditsUnloadGuard` asks here (Electron otherwise cancels
//     the close or reload silently).
//   - quitting: before-quit's quitPromptFor lists the files (quit-guard.ts),
//     and once the quit is going ahead `allowUnload` lets every window go.
//   - updating, restarting, repairing or uninstalling:
//     `confirmUpdateDiscardsUnsaved` asks BEFORE the script is spawned. A modal after that would strand the detached script.

import type { BrowserWindow, MessageBoxOptions, MessageBoxSyncOptions } from 'electron'

import {
  type ActiveWork,
  mergeActiveWork,
  type QuitPrompt,
  type UnsavedEditsAction,
  unsavedEditsPrompt
} from './quit-guard'

export const UNSAVED_EDITS_ERROR = 'unsaved-edits'

interface PromptHost {
  /** Hermes's own dialog (app-question.ts). Null, now or later: this window cannot show it. */
  askInApp?: (parent: BrowserWindow, prompt: QuitPrompt, onShown: () => void) => null | Promise<boolean | null>
  showMessageBox: {
    (options: MessageBoxOptions): Promise<{ response: number }>
    (parent: BrowserWindow, options: MessageBoxOptions): Promise<{ response: number }>
  }
  showMessageBoxSync: (parent: BrowserWindow, options: MessageBoxSyncOptions) => number
}

/** A QuitPrompt as message-box options: button 0 is always the safe choice. */
function promptDialogOptions(prompt: QuitPrompt, type: 'question' | 'warning' = 'warning'): MessageBoxSyncOptions {
  return {
    buttons: [...prompt.buttons],
    cancelId: 0,
    defaultId: 0,
    detail: prompt.detail,
    message: prompt.message,
    type
  }
}

/**
 * Ask the quit prompt. A dialog we can't show must not become a quit we can't
 * perform, unless that quit would throw away unsaved edits (`keepOnFailure`).
 */
export async function confirmQuit(
  prompt: QuitPrompt,
  parent: BrowserWindow | undefined,
  host: PromptHost,
  keepOnFailure = false,
  noteShown?: (isShown: boolean) => void
): Promise<boolean> {
  try {
    const inApp = parent && host.askInApp?.(parent, prompt, () => noteShown?.(true))
    const answered = inApp ? await inApp : null

    if (answered !== null) {
      return answered
    }

    const options = promptDialogOptions(prompt, 'question')
    const answer = parent ? host.showMessageBox(parent, options) : host.showMessageBox(options)
    noteShown?.(true)

    return (await answer).response === 1
  } catch {
    noteShown?.(false)

    return !keepOnFailure
  }
}

/** A minimized window counts as visible on Windows and Linux, and not on macOS. */
export const isOnScreen = (win: BrowserWindow): boolean => !win.isDestroyed() && !win.isMinimized() && win.isVisible()

export function revealWindow(win: BrowserWindow): void {
  if (win.isMinimized()) {
    win.restore()
  }

  win.show()
}

/**
 * Bring forward a window that holds unsaved edits, to ask in when no window is
 * on screen: a minimized macOS window counts as not visible.
 */
export function revealUnsavedWindow(
  windows: Iterable<BrowserWindow>,
  reports: ReadonlyMap<number, ActiveWork>
): BrowserWindow | undefined {
  for (const win of windows) {
    if (!win.isDestroyed() && reports.get(win.webContents.id)?.unsavedFiles?.length) {
      revealWindow(win)

      return win
    }
  }

  return undefined
}

export interface UnloadGuardOptions {
  /** True while the app itself is going away (confirmed quit, update hand-off, tests). */
  allowUnload: () => boolean
  host: PromptHost
  /** The user chose to keep the window. */
  onStay?: () => void
  /** This window's last reported unsaved files. */
  unsavedFiles: () => readonly string[]
}

const keptListeners = new WeakMap<BrowserWindow, (() => void)[]>()

/** Calls back when the user keeps `win` for its unsaved files, after anything else that was asked about the close. */
export const onEditsKept = (win: BrowserWindow, listener: () => void): void =>
  void keptListeners.set(win, [...(keptListeners.get(win) ?? []), listener])

/**
 * A close can wait for Hermes's own dialog, because it can be done again. A reload cannot: nothing says here
 * where the page was going, so it keeps the native box, which answers at once.
 */
export function installUnsavedEditsUnloadGuard(win: BrowserWindow, options: UnloadGuardOptions): void {
  let closing: Electron.Event | undefined
  let isAsking = false
  let answeredClose: Electron.Event | undefined

  win.on('close', event => {
    closing = event
  })

  const askToClose = async (prompt: QuitPrompt): Promise<void> => {
    isAsking = true
    const leaves = await confirmQuit(prompt, win, options.host, true)
    isAsking = false

    if (win.isDestroyed()) {
      return
    }

    if (leaves) {
      // A last-window quit or a tray hide can stop this replay before will-prevent-unload.
      win.once('close', event => {
        answeredClose = event
      })
      win.close()
    } else {
      keptListeners.get(win)?.forEach(listener => listener())
    }
  }

  win.webContents.on('will-prevent-unload', event => {
    const isClose = closing !== undefined && !closing.defaultPrevented
    const isAnswered = isClose && closing === answeredClose
    closing = undefined
    answeredClose = undefined

    // preventDefault() here means "ignore the page's beforeunload and unload".
    if (options.allowUnload() || win.isDestroyed() || isAnswered) {
      event.preventDefault()

      return
    }

    const prompt = unsavedEditsPrompt(options.unsavedFiles(), 'leave')

    if (isClose && options.host.askInApp) {
      options.onStay?.()

      if (!isAsking) {
        void askToClose(prompt)
      }

      return
    }

    if (options.host.showMessageBoxSync(win, promptDialogOptions(prompt)) === 1) {
      event.preventDefault()
    } else {
      options.onStay?.()
      keptListeners.get(win)?.forEach(listener => listener())
    }
  })
}

/**
 * Ask before an update, restart, repair or uninstall throws away unsaved edits.
 * Resolves to a wire result to return instead, or null to go ahead. With no
 * window to ask in, the edits stay.
 */
export async function confirmUpdateDiscardsUnsaved(
  reports: Iterable<ActiveWork>,
  parent: BrowserWindow | null | undefined,
  host: PromptHost,
  action: UnsavedEditsAction = 'update'
): Promise<null | { error: string; message: string; ok: false }> {
  const files = mergeActiveWork(reports).unsavedFiles ?? []

  if (files.length < 1) {
    return null
  }

  const confirmed =
    parent && !parent.isDestroyed() && (await confirmQuit(unsavedEditsPrompt(files, action), parent, host, true))

  // The renderer shows this on the action's usual error card, with Retry.
  return confirmed
    ? null
    : {
        error: UNSAVED_EDITS_ERROR,
        message: 'Cancelled so your unsaved changes are kept. Save them, then try again.',
        ok: false
      }
}
