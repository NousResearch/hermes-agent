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
import { isOnScreen, revealWindow } from './unsaved-edits-guard'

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
  const { promise: late, resolve } = Promise.withResolvers<boolean>()
  const timer = setTimeout(() => resolve(false), UNSAVED_ANSWER_MS)

  try {
    const frames = guest.isDestroyed() || guest.isCrashed() ? [] : guest.mainFrame.framesInSubtree
    const answers = frames.map(async frame => (await frame.executeJavaScript(ASK_FRAME)) === true)
    const any = Promise.all(answers.map(answer => answer.catch(() => false))).then(all => all.includes(true))

    return await Promise.race([any, late])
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

/** Closing a popped-out Browser window asks its page first. `isLeaving`: the whole app goes, which asked by itself. */
export function guardBrowserWindowClose(
  win: BrowserWindow,
  isLeaving: () => boolean,
  guestsOf = (owner: WebContents) => allPreviewGuests().filter(guest => guest.hostWebContents === owner)
): void {
  const askPage = async (guests: WebContents[], noteShown: NoteShown): Promise<boolean> => {
    const [guest] = await unsavedAmong(guests)

    if (!guest || win.isDestroyed()) {
      return true
    }

    if (!isOnScreen(win)) {
      revealWindow(win)
    }

    const answer = askToMove(guest)
    noteShown(isOnScreen(win))

    return answer
  }

  const { hold } = createAskOnce({
    ask: noteShown => {
      const guests = guestsOf(win.webContents)

      return guests.length > 0 ? askPage(guests, noteShown) : null
    },
    go: () => !win.isDestroyed() && win.close(),
    mustGo: isLeaving
  })

  win.on('close', event => {
    if (!event.defaultPrevented) {
      hold(event)
    }
  })
}
