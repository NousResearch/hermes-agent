/** Holds a quit while the user is asked about what it would end: running turns, unsaved files, Browser pages. */

import type { BrowserWindow, WebContents } from 'electron'

import { createAskOnce, type NoteShown } from './ask-once'
import { allPreviewGuests, unsavedAmong } from './preview-guest-unsaved'
import { type ActiveWork, quitPromptFor } from './quit-guard'
import { confirmQuit, isOnScreen, revealWindow } from './unsaved-edits-guard'

interface QuitHoldOptions {
  /** The chat window to bring up when no window is on screen. */
  hiddenWindow: () => BrowserWindow | undefined
  /** The quit goes ahead whatever anyone holds: an update, the teardown itself. */
  mustGo: () => boolean
  /** Whether quitting takes running turns down with it. */
  ownsBackend: () => boolean
  pages?: () => WebContents[]
  prompts: Parameters<typeof confirmQuit>[2]
  quit: () => void
  /** Opens the main window, or brings it back. */
  showMainWindow: () => void
  /** Ends what hides the app as a whole: the tray, or Cmd-H. */
  unhide: () => void
  /** Every window, the one in use first. */
  windows: () => BrowserWindow[]
  /** What every window reports it is running. */
  work: () => ActiveWork
}

export function createQuitHold({
  hiddenWindow,
  mustGo,
  ownsBackend,
  pages = allPreviewGuests,
  prompts,
  quit,
  showMainWindow,
  unhide,
  windows,
  work
}: QuitHoldOptions) {
  const promptFor = (unsavedPages: string[]) => quitPromptFor({ ...work(), unsavedPages }, false, ownsBackend())

  /** The window to ask in. Undefined: none can show the question, which then stands alone. */
  const parent = (): BrowserWindow | undefined => {
    unhide()
    const shown = windows().find(isOnScreen)
    const revealed = shown ?? hiddenWindow()

    if (revealed && !shown) {
      revealWindow(revealed)
    }

    return revealed && isOnScreen(revealed) ? revealed : undefined
  }

  const askUser = async (guests: WebContents[], noteShown: NoteShown): Promise<boolean> => {
    const titles = (await unsavedAmong(guests)).map(page => page.getTitle() || page.getURL())
    const prompt = promptFor(titles)
    const losesText = titles.length > 0 || Boolean(work().unsavedFiles)
    const leaves = !prompt || (await confirmQuit(prompt, parent(), prompts, losesText, noteShown))

    // The app must not go on running where nobody sees it.
    if (!leaves && !windows().some(isOnScreen)) {
      showMainWindow()
    }

    return leaves
  }

  const { hold, isSettled, settle } = createAskOnce({
    ask: noteShown => {
      const guests = pages()

      return guests.length > 0 || promptFor([]) ? askUser(guests, noteShown) : null
    },
    go: quit,
    mustGo
  })

  return {
    /** The session ends: nothing is asked any more. */
    confirm: settle,
    hasPages: () => pages().length > 0,
    /** True when the quit was stopped to ask; the confirm button quits again. */
    hold,
    isSettled
  }
}
