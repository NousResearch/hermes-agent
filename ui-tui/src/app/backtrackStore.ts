// Codex-style Esc backtrack, the two states that live outside the browse overlay:
//  - PRIME: the first Esc on an idle, empty composer. No time window: it lasts until the next key
//    that is not Esc, a click, a paste, a turn starting or a session switch. The second Esc opens
//    browse mode (`overlay.rewind`). `count` is the number of earlier prompts in the transcript on
//    screen; the hint shows only when there is at least one.
//  - PENDING EDIT: Enter in browse mode put the picked prompt into the main composer. Sending a
//    non-empty, non-slash message while it is armed rewinds the session to just before that prompt
//    and sends the edit (`rewindAndSend`); nothing is cut before that send.

import { isBangCommand } from '@hermes/shared/interpolation'
import { atom } from 'nanostores'

import { t } from '../i18n/runtime.js'

import type { ComposerToken, RewindTarget } from './interfaces.js'

export interface BacktrackPrime {
  count: number
  sid: string
}

/** An armed edit's submission, already expanded: `text` goes to the model, `display` is the
 *  composer text (paste chips folded), `attachments` the image tokens, `tokens` the composer's
 *  chips as they were, so a send that cuts nothing puts the draft back whole. */
export interface RewindSubmission {
  attachments?: Array<{ mime: string; path: string }>
  display: string
  text: string
  tokens?: readonly ComposerToken[]
}

export interface PendingRewind {
  send: (submission: RewindSubmission) => void
  sid: string
  target: RewindTarget
}

export const $backtrackPrime = atom<BacktrackPrime | null>(null)
export const $pendingRewind = atom<PendingRewind | null>(null)

export const primeBacktrack = (sid: string, count: number) => $backtrackPrime.set({ count, sid })

export const cancelBacktrackPrime = () => {
  if ($backtrackPrime.get()) {
    $backtrackPrime.set(null)
  }
}

export const armPendingRewind = (pending: PendingRewind) => $pendingRewind.set(pending)

// Bumped by every cancel, armed or not: an edit whose send is still in flight when the user starts
// over (Esc Esc, /rewind, a queue edit) must not be re-armed by that send's refusal.
let cancelGeneration = 0

export const rewindCancelGeneration = () => cancelGeneration

/** Drop the armed edit; nothing was cut. `sys` prints the cancel notice (explicit cancels only). */
export function cancelPendingRewind(sys?: (text: string) => void): boolean {
  cancelGeneration++

  if (!$pendingRewind.get()) {
    return false
  }

  $pendingRewind.set(null)
  sys?.(t('slashCmd.core.rewind.cancelled'))

  return true
}

/** Submit while an edit is armed: a non-empty, non-slash, non-shell message for the same session
 *  goes to `rewindAndSend`; anything else disarms it (and is handled normally by the caller).
 *  True when the text was consumed. */
export function sendPendingRewind(submission: RewindSubmission, sid: null | string): boolean {
  const pending = $pendingRewind.get()

  if (!pending) {
    return false
  }

  $pendingRewind.set(null)

  const typed = submission.display

  if (pending.sid !== sid || !typed.trim() || typed.trimStart().startsWith('/') || isBangCommand(typed)) {
    return false
  }

  pending.send(submission)

  return true
}
