import type { ComposerSendPrefs } from '@hermes/shared'

import { composerEnterPressOwner, isComposerDoubleTap } from './enter-gesture'
import { canSteerLiveDraft, type ComposerEnterKeyIntent, resolveComposerEnterKeyIntent } from './enter-key-mode'

/**
 * What one Enter press should do.
 *
 * `native` and `newline` differ on purpose: `native` leaves the key to the editor
 * (so Shift+Enter keeps the browser's own line break), while `newline` asks for the
 * same edit explicitly — the branch's `insertLineBreak` path — because the press
 * must be consumed before anything else can act on it.
 */
export type ComposerPressIntent = ComposerEnterKeyIntent | 'armSteer' | 'deferPause' | 'doubleTap' | 'nothing' | 'pause'

/** How long the second Shift+Enter of the steer chord has to land. Its own window,
 *  not the double-tap's — the chord is a deliberate repeat, not a fast tap. */
export const STEER_DOUBLE_MS = 700

export interface ComposerPressInput {
  /** A turn is running. */
  busy: boolean
  /** A live turn can take a steer for this draft: text-only, not a slash command. */
  canSteer: boolean
  /** The key event's `key`. */
  key: string
  /** Milliseconds, from the same clock the caller stamps presses with. */
  lastEnterAt: number
  modKey: boolean
  now: number
  shiftKey: boolean
  /** Something is in the composer (text or attachments): an empty press cannot send. */
  hasDraft: boolean
  /** Milliseconds since the last character key; `0` when nothing has been typed. */
  typedAt: number
  prefs: ComposerSendPrefs
  /** A send is waiting in the grace window. */
  graceHolding: boolean
}

/**
 * Resolve a press against the shipped Enter mode and the send preferences.
 *
 * The mode itself is not ours to decide: `resolveComposerEnterKeyIntent` owns what
 * Enter means, and this only answers the question that sits in front of it — does
 * this press commit, break the line, steer, or wait? With the gate off
 * (`enterSends: true`, the default) the branch's answer is returned untouched, so
 * nothing here can change the behaviour someone already has.
 */
export function resolveComposerPressIntent(input: ComposerPressInput): ComposerPressIntent {
  const { busy, canSteer, key, modKey, now, prefs, shiftKey } = input

  if (key !== 'Enter') {
    return 'native'
  }

  // Shift+Enter twice steers a live turn in multiline-first: the first press arms
  // the chord (and breaks the line, if the user kept the break on), the second
  // inside its own window sends the steer. One stray Shift+Enter stays a newline.
  if (!prefs.enterSends && prefs.steerOnDoubleEnter && shiftKey && canSteer) {
    return isComposerDoubleTap(now, input.lastEnterAt, STEER_DOUBLE_MS) ? 'steer' : 'armSteer'
  }

  if (prefs.enterSends) {
    return resolveComposerEnterKeyIntent({
      busy,
      // The chord above already claimed a steerable press; passing `false` here keeps
      // the branch's single-press steer from firing on the first of our pair.
      canSteer: false,
      enterSends: true,
      key,
      modKey,
      shiftKey
    })
  }

  // Multiline-first, with our gestures. Cmd/Ctrl+Enter is the submit chord.
  if (modKey && !shiftKey) {
    return busy ? 'queue' : 'submit'
  }

  if (shiftKey) {
    return 'newline'
  }

  // A press while a send is waiting commits it on the spot rather than restarting
  // its window; the waiting send already passed the user's own gesture.
  if (prefs.commitOnPress && input.graceHolding) {
    return 'submit'
  }

  const owner = pressSendOwner(input)

  // Named so the caller can put the send through the grace window the user
  // picked for that gesture (send_grace_for).
  if (owner === 'doubleTap' || owner === 'pause') {
    return owner
  }

  // The press can still become a hold, and a hold that is not configured to wait
  // would send at once — so the pause waits for the release instead of committing
  // a message the hold was about to send.
  if (owner === 'pauseOnRelease') {
    return 'deferPause'
  }

  return prefs.enterNewline ? 'newline' : 'nothing'
}


/** Which send gesture, if any, owns this press.
 *
 * A press that breaks the line is doing real work: two of them are two lines,
 * never an accidental send. Double tap only counts while a bare Enter would do
 * nothing at all (`enter_newline` off).
 */
function pressSendOwner(input: ComposerPressInput) {
  const { now, prefs } = input
  const doubleTapSends = prefs.sendOnDoubleTap && !prefs.enterNewline

  return composerEnterPressOwner({
    // An empty composer has nothing to send: in a busy turn an empty submit
    // is the Stop button, so a repeat press after a send must never be a send.
    doubleTap: doubleTapSends && input.hasDraft && isComposerDoubleTap(now, input.lastEnterAt, prefs.doubleEnterMs),
    pausedEnough: prefs.sendOnPause && input.hasDraft && input.typedAt > 0 && now - input.typedAt > prefs.typingIdleMs,
    sendOnDoubleTap: doubleTapSends,
    sendOnHold: prefs.sendOnHold,
    sendOnPause: prefs.sendOnPause
  })
}

export interface PressFacts {
  attachmentCount: number
  /** Compacting, a blocking prompt, a queued-turn edit, or no steer handler. */
  blocked: boolean
  busy: boolean
  text: string
}

/** Everything the policy reads about this press, from the event and the draft.
 *
 * The composer holds these facts already; assembling them here keeps the keydown
 * handler to one call, which is what its length budget allows.
 */
export function composerPressInput(
  event: { metaKey: boolean; ctrlKey: boolean; key: string; shiftKey: boolean },
  facts: PressFacts
): Omit<ComposerPressInput, 'graceHolding' | 'lastEnterAt' | 'now' | 'prefs' | 'typedAt'> {
  const text = facts.text.trim()

  return {
    busy: facts.busy,
    hasDraft: text.length > 0 || facts.attachmentCount > 0,
    canSteer: canSteerLiveDraft({
      attachmentCount: facts.attachmentCount,
      blocked: facts.blocked,
      busy: facts.busy,
      text: facts.text.trim()
    }),
    key: event.key,
    modKey: event.metaKey || event.ctrlKey,
    shiftKey: event.shiftKey
  }
}
