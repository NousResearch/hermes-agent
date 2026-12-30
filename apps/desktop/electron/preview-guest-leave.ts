/**
 * A Browser page that asks to stay (`beforeunload`, unsaved text).
 *
 * Chromium wants its answer at once and Electron shows no question of its own, so the page stays, the
 * window that shows it is told, and it asks the user. On Leave the window lets the page go once and
 * repeats the one action the user asked for.
 */

import type { WebContents } from 'electron'

import { GUEST_PRESS_CHANNEL } from './preview-guest-gesture'

export const PREVIEW_LEAVE_CHANNEL = 'hermes:preview-leave'

/** How long a click on a link may take to start its navigation. */
const LINK_MS = 5_000

export type GuestCommand = 'back' | 'forward' | 'reload'

export interface PreviewLeaveEvent {
  /** A gesture main ran in the page itself; the window did not see it. */
  command?: GuestCommand
  /** The link the user pressed in the page. */
  link?: string
  webContentsId: number
}

interface Leaving {
  allowed: boolean
  command?: GuestCommand
  link?: { at: number; url: string }
}

const leavingByGuest = new WeakMap<WebContents, Leaving>()

export function watchPreviewGuestLeave(guest: WebContents): void {
  const { hostWebContents: owner, id } = guest
  let leaving: Leaving = { allowed: false }

  if (!owner) {
    return
  }

  const reset = () => {
    leaving = { allowed: false }
    leavingByGuest.set(guest, leaving)
  }

  reset()

  // Trusted presses only, reported by our own preload (preview-guest-gesture.ts).
  guest.ipc.on(GUEST_PRESS_CHANNEL, (_event, _kind: unknown, _at: unknown, link: unknown) => {
    leaving.link = typeof link === 'string' && /^https?:/i.test(link) ? { at: Date.now(), url: link } : undefined
  })

  guest.on('will-prevent-unload', event => {
    const { allowed, command, link } = leaving
    reset()

    if (allowed) {
      event.preventDefault()
    } else if (!owner.isDestroyed()) {
      owner.send(PREVIEW_LEAVE_CHANNEL, {
        command,
        link: link && Date.now() - link.at < LINK_MS ? link.url : undefined,
        webContentsId: id
      } satisfies PreviewLeaveEvent)
    }
  })

  // It left without asking: neither the leave nor the action is for the next page.
  guest.on('did-start-navigation', details => {
    if (details.isMainFrame && details.isSameDocument) {
      leaving.command = undefined
    } else if (details.isMainFrame) {
      reset()
    }
  })
}

export function noteGuestCommand(guest: WebContents, command: GuestCommand): void {
  const leaving = leavingByGuest.get(guest)

  if (leaving) {
    leaving.command = command
  }
}

/** The user pressed Leave in the window that shows `guest`: its next navigation is not asked about. */
export function allowPreviewLeave(sender: WebContents, guest: undefined | WebContents): boolean {
  const leaving = guest?.hostWebContents === sender ? leavingByGuest.get(guest) : undefined

  if (leaving) {
    leaving.allowed = true
  }

  return Boolean(leaving)
}
