/** Holds a quit while the user is asked about what it would end: running turns, unsaved files, Browser pages. */

import type { BrowserWindow, WebContents } from 'electron'

import { createAskOnce, type NoteShown } from './ask-once'
import { unsavedAmong } from './preview-guest-unsaved'
import { type ActiveWork, quitPromptFor } from './quit-guard'
import { confirmQuit, isOnScreen, revealWindow } from './unsaved-edits-guard'

interface QuitHoldOptions {
  /** The chat window to bring up for a page when no window is on screen. */
  hiddenWindow: () => BrowserWindow | undefined
  /** The quit goes ahead whatever anyone holds: an update. */
  mustGo: () => boolean
  /** Whether quitting takes running turns down with it. */
  ownsBackend: () => boolean
  /** Every Browser page this quit would take. */
  pages: () => WebContents[]
  prompts: Parameters<typeof confirmQuit>[2]
  quit: () => void
  restoreFromTray: () => void
  /** Opens the main window, or brings it back. */
  showMainWindow: () => void
  /** Ends a Cmd-H. */
  unhide: () => void
  /** Every window, the one in use first. */
  windows: () => BrowserWindow[]
  /** What every window reports it is running. */
  work: () => ActiveWork
  /** The window to ask in about running turns and unsaved files; with none, the quit goes. */
  workWindow: () => BrowserWindow | undefined
}

export function createQuitHold(options: QuitHoldOptions) {
  const { mustGo, ownsBackend, pages, prompts, quit, windows, work } = options
  let wasAsked = false

  /** The window to ask about a page in. Undefined: none can show the question, which then stands alone. */
  const pageWindow = (): BrowserWindow | undefined => {
    options.restoreFromTray()
    options.unhide()
    const shown = windows().find(isOnScreen)
    const revealed = shown ?? options.hiddenWindow()

    if (revealed && !shown) {
      revealWindow(revealed)
    }

    return revealed && isOnScreen(revealed) ? revealed : undefined
  }

  /** Without a page to ask about. It says nothing of a second request, so that one is ignored while this is open. */
  const askAboutWork = (): null | Promise<boolean> => {
    const ending = work()
    const prompt = quitPromptFor(ending, false, ownsBackend())

    if (!prompt) {
      return null
    }

    options.restoreFromTray()
    const window = options.workWindow()
    wasAsked = Boolean(window && !window.isDestroyed())

    return wasAsked ? confirmQuit(prompt, window, prompts, Boolean(ending.unsavedFiles)) : null
  }

  const askPages = async (guests: WebContents[], noteShown: NoteShown): Promise<boolean> => {
    const unsavedPages = (await unsavedAmong(guests)).map(page => page.getTitle() || page.getURL())
    const prompt = unsavedPages.length > 0 && quitPromptFor({ ...work(), unsavedPages }, false, ownsBackend())

    if (!prompt) {
      return (await askAboutWork()) ?? true
    }

    wasAsked = true
    const askedIn = pageWindow()
    const leaves = await confirmQuit(prompt, askedIn, prompts, true, noteShown)

    // The app must not go on running where nobody sees it, unless the user has just put that window away.
    if (!leaves && !askedIn && !windows().some(isOnScreen)) {
      options.showMainWindow()
    }

    return leaves
  }

  const { hold, isSettled, release, settle } = createAskOnce({
    ask: noteShown => {
      wasAsked = false
      const guests = pages()

      return guests.length > 0 ? askPages(guests, noteShown) : askAboutWork()
    },
    go: () => {
      quit()

      // Only a yes of the user's covers what starts while the quit is still waiting for something.
      if (!wasAsked) {
        release()
      }
    },
    mustGo
  })

  return {
    /** The session ends: nothing is asked any more. */
    confirm: settle,
    hasPages: () => pages().length > 0,
    /** True when the quit was stopped to ask; the confirm button quits again. */
    hold,
    isSettled,
    /** A window stays after all, so the quit that was let go is off, and the next one asks again. */
    release: () => void (isSettled() && release())
  }
}
