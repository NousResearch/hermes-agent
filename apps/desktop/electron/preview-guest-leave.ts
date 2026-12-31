/**
 * Ends the document of an in-app Browser page for certain, then brings the page back.
 *
 * Only a replaced document lets go of the camera, and a reload replaces it when the site's server says
 * so: a 204, a download or silence leaves the old one running. So a blank page takes its place first,
 * which no server is asked for, and only then the history goes back to the page, however long that takes.
 */

import type { Event, WebContents } from 'electron'

const BLANK = 'about:blank'

/** A page still there after this long is holding on in its own unload handlers. */
const HOLDING_ON_MS = 800

const leaving = new WeakSet<WebContents>()

/** Whether `guest`'s page is being ended for certain: it has no say, and nobody is asked. */
export const isBeingReplaced = (guest: WebContents): boolean => leaving.has(guest)

export function replaceAndReturn(guest: WebContents): void {
  if (leaving.has(guest)) {
    return
  }

  leaving.add(guest)

  const history = guest.navigationHistory
  const index = history.getActiveIndex()
  let userLeft = false

  // A page must not be able to stay by refusing to be left.
  const leaveAnyway = (event: Event) => event.preventDefault()

  const onStart = (details: { isMainFrame: boolean; isSameDocument: boolean; url: string }) => {
    userLeft ||= details.isMainFrame && !details.isSameDocument && details.url !== BLANK
  }

  const over = () => {
    clearTimeout(timer)
    leaving.delete(guest)
    guest.removeListener('will-prevent-unload', leaveAnyway)
    guest.removeListener('did-start-navigation', onStart)
    guest.removeListener('did-navigate', onReplaced)
    guest.removeListener('render-process-gone', onGone)
    guest.removeListener('destroyed', over)
  }

  const onReplaced = (_event: Event, url: string) => {
    over()

    // Not over a navigation the user began meanwhile; that one may also have come first and ended the page.
    if (url === BLANK && !userLeft) {
      guest.once('did-navigate', () => {
        if (history.getEntryAtIndex(index + 1)?.url === BLANK) {
          history.removeEntryAtIndex(index + 1)
        }
      })
      history.goToIndex(index)
    }
  }

  const onGone = () => {
    over()

    if (!userLeft) {
      setImmediate(() => !guest.isDestroyed() && guest.reload())
    }
  }

  // The last resort only: a popup of the page shares its process, and goes with it.
  const timer = setTimeout(() => guest.forcefullyCrashRenderer(), HOLDING_ON_MS)

  guest.on('will-prevent-unload', leaveAnyway)
  guest.on('did-start-navigation', onStart)
  guest.on('did-navigate', onReplaced)
  guest.on('render-process-gone', onGone)
  guest.once('destroyed', over)
  // Rejects as soon as the way back begins.
  guest.loadURL(BLANK).catch(() => undefined)
}
