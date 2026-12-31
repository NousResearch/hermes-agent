import { atom, computed } from 'nanostores'

import type { AppNotification } from './notifications'

/**
 * Errors and warnings that left the screen without the person closing them, for Notifications
 * (app/discovery/closed-error-card.tsx). Kept for as long as this page lives: the text can hold paths and
 * server answers, so it is never written to storage.
 */
export interface ClosedError {
  notification: AppNotification
  /** How often it came up. */
  count: number
  closedAt: number
  seen: boolean
}

const MAX_KEPT = 50

export const $closedErrors = atom<readonly ClosedError[]>([])

export const $closedErrorsUnseen = computed($closedErrors, errors => errors.filter(error => !error.seen).length)

/** The same error once more is one entry, back on top and unread. */
export function keepClosedError(notification: AppNotification): void {
  const errors = $closedErrors.get()
  const before = errors.find(error => error.notification.sameAs === notification.sameAs)
  const count = (before?.count ?? 0) + (notification.count ?? 1)

  $closedErrors.set(
    [{ notification, count, closedAt: Date.now(), seen: false }, ...errors.filter(error => error !== before)].slice(
      0,
      MAX_KEPT
    )
  )
}

export function markClosedErrorSeen(error: ClosedError): void {
  $closedErrors.set($closedErrors.get().map(kept => (kept === error ? { ...kept, seen: true } : kept)))
}

export function markAllClosedErrorsSeen(): void {
  $closedErrors.set($closedErrors.get().map(kept => (kept.seen ? kept : { ...kept, seen: true })))
}

/** Another gateway or account: these are not its errors, and Ask Hermes must not hand them to it. */
export function clearClosedErrors(): void {
  $closedErrors.set([])
}

export function removeClosedError(error: ClosedError): void {
  $closedErrors.set($closedErrors.get().filter(kept => kept !== error))
}

const LEAST_MS = 10_000
const MOST_MS = 60_000
const NOTICE_MS = 3_000
const MS_PER_CHARACTER = 60
// One of these carries about as much as two Latin letters.
const WIDE_RE = /[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]/g

/** Time to notice a message and read it at about 200 words a minute, never under ten seconds. */
export function readingTimeMs(text: string): number {
  const characters = text.length + (text.match(WIDE_RE)?.length ?? 0)

  return Math.min(MOST_MS, Math.max(LEAST_MS, NOTICE_MS + characters * MS_PER_CHARACTER))
}
