/**
 * Whether Browser pages hold something the user would lose, found out without sending them anywhere.
 *
 * Closing a window or quitting destroys a page whatever it says, and a page that lets go when it is sent
 * to a blank one is gone even if the user then stays. So the page's own `beforeunload` is asked with an
 * event that nothing follows. Comments that were not added to the chat yet count too: their marks are in
 * the page (src/lib/preview-annotate/in-page.ts).
 */

import { type BrowserWindow, type WebContents, webContents } from 'electron'

import { createAskOnce, type NoteShown } from './ask-once'
import { askToMove } from './preview-guest-leave-question'
import { isPreviewGuestSession } from './preview-guest-throttle'
import { pagesClosePrompt } from './quit-guard'
import { confirmQuit, isOnScreen, onEditsKept, revealWindow } from './unsaved-edits-guard'

/** A page that does not answer is let go: it must not be able to hold a window or the app. */
export const UNSAVED_ANSWER_MS = 1_000

// A page the user never touched may not object, as in any browser.
const ASK_FRAME = `(() => {
  if (window.__hermesAnnotatePins && window.__hermesAnnotatePins.length > 0) return true
  if (!navigator.userActivation || !navigator.userActivation.hasBeenActive) return false
  const event = document.createEvent('BeforeUnloadEvent')
  event.initEvent('beforeunload', false, true)
  window.dispatchEvent(event)
  return event.defaultPrevented || !!event.returnValue
})()`

async function hasUnsaved(guest: WebContents): Promise<boolean> {
  const { promise: verdict, resolve } = Promise.withResolvers<boolean>()
  const timer = setTimeout(() => resolve(false), UNSAVED_ANSWER_MS)

  try {
    const frames = guest.isDestroyed() || guest.isCrashed() ? [] : guest.mainFrame.framesInSubtree
    // One frame can already have asked to stay while another never answers.
    const answers = frames.map(async frame => {
      if ((await frame.executeJavaScript(ASK_FRAME)) === true) {
        resolve(true)
      }
    })

    return await Promise.race([verdict, Promise.allSettled(answers).then(() => false)])
  } catch {
    return false
  } finally {
    clearTimeout(timer)
  }
}

export async function unsavedAmong(guests: readonly WebContents[]): Promise<WebContents[]> {
  const unsaved = await Promise.all(guests.map(hasUnsaved))

  return guests.filter((guest, index) => unsaved[index] && !guest.isDestroyed())
}

export const allPreviewGuests = (): WebContents[] =>
  webContents.getAllWebContents().filter(one => one.getType() === 'webview' && isPreviewGuestSession(one.session))

const guestsIn = (owner: WebContents) => allPreviewGuests().filter(guest => guest.hostWebContents === owner)

/** Holds the close of `win` while `ask` finds out about its unsaved pages. `isLeaving`: the whole app goes, which asked by itself. */
function holdClose(
  win: BrowserWindow,
  isLeaving: () => boolean,
  guestsOf: (owner: WebContents) => WebContents[],
  ask: (unsaved: WebContents[], noteShown: NoteShown) => Promise<boolean>
): void {
  const askPages = async (guests: WebContents[], noteShown: NoteShown): Promise<boolean> => {
    const unsaved = await unsavedAmong(guests)

    if (unsaved.length < 1 || win.isDestroyed()) {
      return true
    }

    if (!isOnScreen(win)) {
      revealWindow(win)
    }

    return ask(unsaved, noteShown)
  }

  const { hold, isSettled, release } = createAskOnce({
    ask: noteShown => {
      const guests = guestsOf(win.webContents)

      return guests.length > 0 ? askPages(guests, noteShown) : null
    },
    go: () => !win.isDestroyed() && win.close(),
    mustGo: isLeaving
  })

  win.on('close', event => {
    if (!event.defaultPrevented) {
      hold(event)
    } else if (isSettled()) {
      release()
    }
  })

  // A yes about the pages is for this close only. When the window stays after all, they are asked about again.
  onEditsKept(win, release)
}

/** Closing a popped-out Browser window asks its page first, in the page's own tab. */
export function guardBrowserWindowClose(win: BrowserWindow, isLeaving: () => boolean, guestsOf = guestsIn): void {
  holdClose(win, isLeaving, guestsOf, ([guest], noteShown) => {
    const answer = askToMove(guest)
    noteShown(isOnScreen(win))

    return answer
  })
}

/** Closing a chat window asks for all pages docked in it at once: a tab in the background shows no question. */
export function guardDockedPages(
  win: BrowserWindow,
  isLeaving: () => boolean,
  prompts: Parameters<typeof confirmQuit>[2],
  guestsOf = guestsIn
): void {
  holdClose(win, isLeaving, guestsOf, (unsaved, noteShown) =>
    confirmQuit(pagesClosePrompt(unsaved.map(page => page.getTitle() || page.getURL())), win, prompts, true, noteShown)
  )
}
