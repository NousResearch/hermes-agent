/**
 * A Browser page that asks to stay (`beforeunload`, unsaved text).
 *
 * Chromium wants its answer at once and Electron shows no question of its own, so the page stays, the
 * window that shows it is told, and it asks the user. On Leave that one navigation is done again and let
 * through.
 *
 * A Leave is good for the navigation it was given for and nothing else. Whoever starts a navigation
 * announces it here first, and only the one that names the answered question passes. That ends with any
 * navigation of the page, with input in it, with another announcement, and after a short time.
 */

import type { NavigationEntry, WebContents } from 'electron'

import { GUEST_PRESS_CHANNEL } from './preview-guest-gesture'
import { isBeingReplaced } from './preview-guest-leave'

export const PREVIEW_LEAVE_CHANNEL = 'hermes:preview-leave'

/** How long a click on a link may take to start its navigation. */
const LINK_MS = 5_000
/** How long a page may take to be asked again once the user said Leave. */
export const LEAVE_MS = 2_000

export type GuestCommand = 'back' | 'forward' | 'reload'
/** `move`: into or out of a window of its own, where the page loads anew. */
export type LeaveKind = 'close' | 'move' | 'open' | GuestCommand

export interface PreviewLeaveEvent {
  /** What was announced: by the window, or by a gesture main ran in the page itself. */
  command?: LeaveKind
  /** The link the user pressed in the page. */
  link?: string
  /** Names this question when its answer comes back. */
  question: number
  webContentsId: number
}

export interface PreviewNavigationNotice {
  /** Nothing starts: it only ends a Leave that is still open. With a `question`: that one went away unanswered or with Stay. */
  kind: 'none' | LeaveKind
  /** The question the user answered with Leave. */
  question?: number
  url?: string
}

/** The history entry a Back or Forward was for. */
interface Step {
  active: number
  entry: NavigationEntry
  kind: 'back' | 'forward'
  length: number
}

interface Leaving {
  allowedUntil: number
  command?: LeaveKind
  /** Where `command` leads if that is only another place in this page. */
  inPage?: string
  link?: { at: number; url: string }
  /** Questions before this one were answered, or were about an earlier page. */
  oldest: number
  /** History positions that are this same page. */
  own: Set<number>
  step?: Step
  /** By question. */
  steps: Map<number, Step>
}

const leavingByGuest = new WeakMap<WebContents, Leaving>()
/** Closes on hold, by question. */
const moves = new Map<number, (leaves: boolean) => void>()
let nextQuestion = 0

export function watchPreviewGuestLeave(guest: WebContents): void {
  const { hostWebContents: owner, id } = guest

  if (!owner) {
    return
  }

  const leaving: Leaving = { allowedUntil: 0, oldest: 0, own: new Set(), steps: new Map() }
  leavingByGuest.set(guest, leaving)

  const revoke = () => {
    leaving.allowedUntil = 0
  }

  const forget = () => {
    leaving.command = undefined
    leaving.link = undefined
    leaving.step = undefined
  }

  // Trusted presses only, reported by our own preload (preview-guest-gesture.ts).
  guest.ipc.on(GUEST_PRESS_CHANNEL, (_event, _kind: unknown, _at: unknown, link: unknown) => {
    leaving.link = typeof link === 'string' && /^https?:/i.test(link) ? { at: Date.now(), url: link } : undefined
  })

  // The page may hold something new from here on, whoever typed it.
  guest.on('before-input-event', (_event, { type }) => type === 'keyDown' && revoke())
  guest.on('before-mouse-event', (_event, { type }) => type === 'mouseDown' && revoke())
  guest.on('input-event', (_event, { type }) => type === 'gestureTap' && revoke())

  guest.on('will-prevent-unload', event => {
    const { allowedUntil, command, link, step } = leaving
    revoke()
    forget()

    // Stop for the camera: a question would keep the page, and the camera with it.
    if (isBeingReplaced(guest)) {
      return
    }

    if (Date.now() < allowedUntil) {
      event.preventDefault()
    } else if (!owner.isDestroyed()) {
      const question = ++nextQuestion

      if (step) {
        leaving.steps.set(question, step)
      }

      owner.send(PREVIEW_LEAVE_CHANNEL, {
        command,
        link: link && Date.now() - link.at < LINK_MS ? link.url : undefined,
        question,
        webContentsId: id
      } satisfies PreviewLeaveEvent)
    }
  })

  guest.on('did-start-navigation', ({ isMainFrame, isSameDocument, url }) => {
    if (!isMainFrame) {
      return
    }

    revoke()

    // Changing its address does not mean that the page went where it was sent.
    if (!isSameDocument || url === leaving.inPage || url === leaving.link?.url) {
      forget()
    }
  })

  guest.on('did-navigate-in-page', (_event, _url, isMainFrame) => {
    if (isMainFrame) {
      leaving.own.add(guest.navigationHistory.getActiveIndex())
    }
  })

  // Another page: every question so far was about one that is gone.
  guest.on('did-navigate', () => {
    leaving.oldest = nextQuestion + 1
    leaving.steps.clear()
    leaving.own = new Set([guest.navigationHistory.getActiveIndex()])
  })
}

/** Where Back or Forward leads right now, past the places that are this same page. */
function stepFrom({ navigationHistory: history }: WebContents, own: Set<number>, kind: 'back' | 'forward') {
  const active = history.getActiveIndex()
  const length = history.length()
  const by = kind === 'back' ? -1 : 1
  let index = active + by

  while (own.has(index)) {
    index += by
  }

  const entry = index >= 0 && index < length ? history.getEntryAtIndex(index) : undefined

  return entry ? { active, entry, kind, length } : undefined
}

const isSameEntry = (a: NavigationEntry, b: NavigationEntry) => a.url === b.url && a.pageState === b.pageState

function announce(guest: WebContents, leaving: Leaving, { kind, question, url }: PreviewNavigationNotice): void {
  const isAnswer = question !== undefined && question >= leaving.oldest
  leaving.allowedUntil = 0

  // The agent did something in the page: the user can still answer the question that is on screen.
  if (kind === 'none') {
    return
  }

  // The page is sent somewhere else: no earlier question may send it away any more.
  leaving.oldest = nextQuestion + 1

  const history = guest.navigationHistory
  const isStep = kind === 'back' || kind === 'forward'
  leaving.step = isStep ? stepFrom(guest, leaving.own, kind) : undefined
  leaving.command = isStep && !leaving.step ? undefined : kind
  leaving.inPage = isStep ? history.getEntryAtIndex(history.getActiveIndex() + (kind === 'back' ? -1 : 1))?.url : url

  if (isAnswer) {
    leaving.allowedUntil = Date.now() + LEAVE_MS
  }
}

export function noteGuestCommand(guest: WebContents, command: GuestCommand): void {
  const leaving = leavingByGuest.get(guest)

  if (leaving) {
    announce(guest, leaving, { kind: command })
  }
}

const leavingFor = (sender: WebContents, guest: undefined | WebContents) =>
  guest?.hostWebContents === sender ? leavingByGuest.get(guest) : undefined

/** The window that shows `guest` is about to send it somewhere. */
export function announcePreviewNavigation(
  sender: WebContents,
  guest: undefined | WebContents,
  notice: PreviewNavigationNotice
): void {
  const leaving = leavingFor(sender, guest)

  const settle = leaving && moves.get(notice.question ?? 0)

  if (settle) {
    moves.delete(notice.question ?? 0)
    settle(notice.kind === 'move')
  } else if (guest && leaving) {
    announce(guest, leaving, notice)
  }
}

/** Asks in `guest`'s own window whether it may close. */
export function askToMove({ hostWebContents: owner, id: webContentsId }: WebContents): Promise<boolean> {
  const question = ++nextQuestion
  const { promise, resolve } = Promise.withResolvers<boolean>()
  moves.set(question, resolve)
  owner?.send(PREVIEW_LEAVE_CHANNEL, { command: 'move', question, webContentsId } satisfies PreviewLeaveEvent)

  return promise
}

/** Leave, on a Back or Forward: to the entry it was for, wherever the page has moved since. False when
 *  that entry is no longer in the history, and the page stays. */
export function repeatPreviewStep(sender: WebContents, guest: undefined | WebContents, question: number): boolean {
  const leaving = leavingFor(sender, guest)
  const step = leaving?.steps.get(question)

  if (!guest || !leaving || !step || question < leaving.oldest) {
    return true
  }

  const { active, entry, kind, length } = step
  const history = guest.navigationHistory
  const now = history.getActiveIndex()
  const index = history.getAllEntries().findIndex(candidate => isSameEntry(candidate, entry))

  if (index === -1 || index === now) {
    return false
  }

  const hasMoved = now !== active || history.length() !== length
  announce(guest, leaving, { kind, question })

  // Chromium passes over entries that a page made without the user; only its own step knows them.
  if (hasMoved || !isSameEntry(stepFrom(guest, leaving.own, kind)?.entry ?? entry, entry)) {
    history.goToIndex(index)
  } else if (kind === 'back') {
    history.goBack()
  } else {
    history.goForward()
  }

  return true
}
