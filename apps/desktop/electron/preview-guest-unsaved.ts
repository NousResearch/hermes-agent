/**
 * Whether Browser pages hold something the user would lose, found out without sending them anywhere.
 *
 * Closing a window or quitting destroys a page whatever it says, and a page that lets go when it is sent
 * to a blank one is gone even if the user then stays. So the page's own `beforeunload` is asked with an
 * event that nothing follows. Comments that were not added to the chat yet count too: their marks are in
 * the page (src/lib/preview-annotate/in-page.ts).
 */

import { type BrowserWindow, type WebContents, webContents } from 'electron'

import { askToMove, mayMove } from './preview-guest-leave-question'
import { isPreviewGuestSession } from './preview-guest-throttle'

/** A page that does not answer is let go: it must not be able to hold a window or the app. */
export const UNSAVED_ANSWER_MS = 1_000
/** A second quit this long after the question came up is meant, and not the same key press again. */
export const INSIST_MS = 1_000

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
  let mayClose = false

  win.on('close', event => {
    const guests = event.defaultPrevented || mayClose || isLeaving() ? [] : guestsOf(win.webContents)

    if (!guests.length || guests.every(mayMove)) {
      return
    }

    event.preventDefault()
    void unsavedAmong(guests).then(([guest]) => {
      if (guest) {
        askToMove(guest)
      } else if (!win.isDestroyed()) {
        mayClose = true
        win.close()
      }
    })
  })
}

/**
 * The pages' part in a quit: asked once for all of them, before the quit's own question, which then names
 * them (quit-guard.ts). `guests` is every page there is.
 */
export function createQuitPages(guests: () => WebContents[] = allPreviewGuests) {
  let answer: null | string[] = null
  let asking = false
  let shownAt = 0

  return {
    any: (): boolean => guests().length > 0,

    /** True while the pages are being asked; `again` repeats the quit once they have answered. */
    hold(again: () => void): boolean {
      if (answer || asking) {
        return asking
      }

      const pages = guests()

      if (!pages.length) {
        return false
      }

      asking = true
      void unsavedAmong(pages).then(unsaved => {
        asking = false
        answer = unsaved.map(page => page.getTitle() || page.getURL())
        again()
      })

      return true
    },

    /** Titles of the pages with something unsaved. Good for one question: the next quit asks them again. */
    take(): string[] {
      const titles = answer ?? []
      answer = null
      shownAt = titles.length ? Date.now() : 0

      return titles
    },

    /** The user quits again while the question about pages is still open. */
    insists: (): boolean => shownAt > 0 && Date.now() - shownAt >= INSIST_MS
  }
}
