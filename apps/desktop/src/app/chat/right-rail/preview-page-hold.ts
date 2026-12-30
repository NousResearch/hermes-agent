/**
 * Which hidden Browser pages must not be let go to save memory: one with
 * something typed into it, one playing sound, one an agent is acting on. A page
 * that is let go comes back from its address, so everything else in it is lost.
 */

import { previewGuestActive } from './preview-drive-channels'

export interface HoldableGuest extends HTMLElement {
  executeJavaScript?: (code: string) => Promise<unknown>
  isCurrentlyAudible?: () => boolean
}

/** A hidden page that has not answered by now may only be busy: it counts as in
 *  use until the next check. The held limit still lets a stuck one go. */
const ANSWER_MS = 2_000

/** Notes the fields a real key press or paste changed. A field's value is asked
 *  for only when the page may be let go, and never leaves the page. A click into
 *  a frame counts as typing: this script cannot see inside another site's frame. */
const WATCH_EDITS = `(() => {
  if (window.__hermesPageInUse) return;
  const edited = new Set(), frames = new Set();
  addEventListener('input', event => { if (event.isTrusted) edited.add(event.composedPath()[0]) }, true);
  addEventListener('blur', () => { const at = document.activeElement; if (at && at.tagName === 'IFRAME') frames.add(at) });
  const filled = field => field.isConnected &&
    (field.isContentEditable ? field.textContent.trim() !== '' : /^(checkbox|radio)$/.test(field.type) || Boolean(field.value));
  const sounds = media => !media.paused && !media.muted && media.volume > 0;
  Object.defineProperty(window, '__hermesPageInUse', { value: () =>
    [...edited].some(filled) || [...frames].some(frame => frame.isConnected) ||
    [...document.querySelectorAll('audio,video')].some(sounds) });
})()`

const guests = new Map<string, HoldableGuest>()

/** Watch a tab's guest from its creation; returns the stop for its removal. */
export function watchPreviewPageUse(guest: HoldableGuest, tabId: string | undefined): () => void {
  if (!tabId) {
    return () => undefined
  }

  // Every new document starts unwatched.
  const watch = () => void guest.executeJavaScript?.(WATCH_EDITS)?.catch(() => undefined)

  guest.addEventListener('dom-ready', watch)
  guests.set(tabId, guest)

  return () => {
    guest.removeEventListener('dom-ready', watch)

    if (guests.get(tabId) === guest) {
      guests.delete(tabId)
    }
  }
}

/** True while `tabId`'s page is in use, so it is kept past the hidden-page limit. */
export function previewPageHeld(tabId: string): boolean | Promise<boolean> {
  const guest = guests.get(tabId)

  return Boolean(guest) && (previewGuestActive(guest!) || pageInUse(guest!))
}

/** The same without the agent's own work on the page: something typed there, or sound. */
export function previewPageInUse(tabId: string): boolean | Promise<boolean> {
  const guest = guests.get(tabId)

  return guest ? pageInUse(guest) : false
}

async function pageInUse(guest: HoldableGuest): Promise<boolean> {
  try {
    if (guest.isCurrentlyAudible?.()) {
      return true
    }

    const answer = guest.executeJavaScript?.('Boolean(window.__hermesPageInUse?.())')
    const noAnswer = new Promise(resolve => setTimeout(resolve, ANSWER_MS, true))

    return (await Promise.race([answer, noAnswer])) === true
  } catch {
    // Not attached yet, or already gone.
    return false
  }
}
