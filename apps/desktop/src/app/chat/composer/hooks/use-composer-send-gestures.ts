import { useStore } from '@nanostores/react'
import type { RefObject } from 'react'
import { type KeyboardEvent, useCallback, useEffect, useState } from 'react'

import { triggerHaptic } from '@/lib/haptics'
import { $composerSendPrefs } from '@/store/composer-prefs'

import { type ComposerPressIntent, resolveComposerPressIntent } from '../composer-send-policy'
import { composerSendDelays } from '../enter-gesture'
import { composerPlainText, renderComposerContents } from '../rich-editor'

import { useComposerSendGrace } from './use-composer-send-grace'

/** The press record: one per composer instance, mutated in place, never painted. */
export interface ComposerPressState {
  /** When the last Enter press landed, for the double-tap and steer windows. */
  lastEnterAt: number
  /** The hold timer a press in flight is waiting on, if any. */
  holdTimer: number | undefined
  /** The idle deadline, re-armed on every edit. */
  idleTimer: number | undefined
  /** A pause send the press deferred until the key comes up (see the policy). */
  pending: 'pause' | null
  /** When the last composition ended, for the IME timing guard. */
  compositionEndedAt: number
  /** When a character key last landed, for the pause rule. `0` = nothing typed. */
  typedAt: number
  /** Content arrived by paste or restore: it must be typed into before it can send itself. */
  typedSinceContent: boolean
}

const createPressState = (): ComposerPressState => ({
  lastEnterAt: 0,
  holdTimer: undefined,
  idleTimer: undefined,
  pending: null,
  compositionEndedAt: 0,
  typedAt: 0,
  typedSinceContent: false
})

export interface ResolvePressInput {
  busy: boolean
  /** A live turn can take a steer for this draft (text-only, not a slash command). */
  canSteer: boolean
  key: string
  modKey: boolean
  shiftKey: boolean
}

/** Drop the break the press just inserted, so a send carries no trailing newline.
 *  Nothing to drop when the press did not break the line in the first place. */
/** Does the live editor hold sendable text? Attachments are not read here: the
 *  press paths only commit a draft the user typed. */
function editorTextHasContent(editorRef: RefObject<HTMLDivElement | null>): boolean {
  const editor = editorRef.current

  return editor ? composerPlainText(editor).trim().length > 0 : false
}

export function dropTrailingBreak(editorRef: RefObject<HTMLDivElement | null>): void {
  const editor = editorRef.current

  if (!editor) {
    return
  }

  const inserted = composerPlainText(editor)

  if (inserted.endsWith('\n')) {
    renderComposerContents(editor, inserted.replace(/\n+$/, ''))
  }
}

interface Options {
  /** A turn is running: the idle send never arms while one does. */
  busy: boolean
  /** The live editor: the payload checks re-run against it when a timer fires. */
  editorRef: RefObject<HTMLDivElement | null>
  /** The keyboard's base key-up (the trigger refresh), run after ours. */
  keyUpBase: () => void
  /** The session a waiting send belongs to. A swap takes the window back. */
  ownerKey: null | string
  /** Commit the draft — the same submitDraft the keystroke path calls. */
  submitDraft: () => void
}

export interface ComposerSendGestures {
  /** Arm (or re-arm) the idle deadline from the live editor. */
  armIdleSend: () => void
  cancelEnterHold: () => void
  cancelIdleSend: () => void
  /** A press in flight is over (focus left the editor): no timer, no deferred send. */
  cancelPress: () => void
  /** The key came up after a press the pause rule deferred. */
  commitDeferredPause: () => void
  /** The hold fired: commit what the long press has been holding. */
  commitHeldEnter: () => void
  /** A gesture asked to send: true when the grace window took the commit. */
  commitGestureSend: (reason: 'doubleTap' | 'pause') => boolean
  /** A press while a send waits confirms it: commit once, and stop the timer. */
  confirmGraceSend: () => void
  /** A real character key landed: the idle send may count this draft as typed. */
  noteCharacterKey: () => void
  /** A composition ended just now (see the IME timing guard). */
  noteCompositionEnd: () => void
  /** The editor changed: stamp the typing pause, take back a held send, re-arm the idle deadline. */
  noteEditorInput: (empty: boolean) => void
  press: ComposerPressState
  /**
   * Resolve one Enter press and stamp it. Reads the prefs per press, so a settings
   * change mid-gesture cannot change what the repeat arriving a few ms later means.
   */
  resolvePress: (input: ResolvePressInput) => ComposerPressIntent
  sendGrace: ReturnType<typeof useComposerSendGrace>
  /** The composer's key-up handler: ours, then the editor's own. */
  handleEditorKeyUp: (event: KeyboardEvent<HTMLDivElement>) => void
}

/**
 * The composer's send gestures: the grace window, the press record, the hold
 * threshold and the idle deadline.
 *
 * One owner for state that must never paint: every timer here decides a send, and
 * a render on the way through would let a stale closure decide instead. The record
 * is per composer instance, so two composers (main + tile) never share a press.
 *
 * What a press MEANS is not decided here — `composer-send-policy.ts` answers that
 * against the shipped Enter mode; this owns only the clocks and the windows.
 */
export function useComposerSendGestures({ busy, editorRef, keyUpBase, ownerKey, submitDraft }: Options): ComposerSendGestures {
  // One record per composer instance, stable across renders and mutated in place:
  // the press is never a render concern, so nothing here may paint.
  const [press] = useState<ComposerPressState>(createPressState)

  // The send settings, mirrored from the gateway config: only the grace window's
  // length is a render concern here — every other read happens at press time.
  const sendPrefs = useStore($composerSendPrefs)

  // Holds an inferred send so Esc can take it back. The draft stays in the
  // composer for the whole hold — the commit is the same submitDraft the
  // keystroke would have called, just later. `ownerKey` is the session whose
  // draft a waiting send would commit, so a swap still waiting takes its window
  // back instead of sending the new one's.
  const sendGrace = useComposerSendGrace({
    graceMs: sendPrefs.sendGraceMs,
    onCommit: submitDraft,
    ownerKey
  })

  // Released before the timer fires = a tap, not a hold. Nothing to undo: the
  // break the press inserted is exactly what a tap was supposed to leave.
  const cancelEnterHold = useCallback(() => {
    if (press.holdTimer !== undefined) {
      window.clearTimeout(press.holdTimer)
      press.holdTimer = undefined
    }
  }, [press])

  /** Commit the draft a long press has been holding. Drops the break the press
   *  inserted, so a hold sends the same text a tap would have left in the box,
   *  and goes through the same grace window every other send uses — the hold is
   *  its own situation, so it is delayed only if the user asked for that one. */
  const commitHeldEnter = useCallback(() => {
    // The hold decided this press, so the release must not also run whatever
    // the press deferred.
    press.pending = null

    dropTrailingBreak(editorRef)

    // Nothing to send (the draft went out on a press just before): an empty
    // submit in a busy turn would read as Stop.
    if (!editorTextHasContent(editorRef)) {
      return
    }

    if (composerSendDelays('hold', $composerSendPrefs.get().sendGraceFor) && sendGrace.hold()) {
      triggerHaptic('submit')

      return
    }

    submitDraft()
  }, [editorRef, press, sendGrace, submitDraft])

  const cancelIdleSend = useCallback(() => {
    if (press.idleTimer !== undefined) {
      window.clearTimeout(press.idleTimer)
      press.idleTimer = undefined
    }
  }, [press])

  /** A press in flight belongs to the editor that started it (see the blur
   *  handler): end it outright, so no timer and no deferred send outlive focus. */
  const cancelPress = useCallback(() => {
    cancelEnterHold()
    press.pending = null
  }, [cancelEnterHold, press])

  /** The one send nobody asked for: it takes the grace window ALWAYS, whatever
   *  the per-situation checkboxes say. There is no press to point at, so the
   *  hold is the only thing between a pause for thought and a message the user
   *  never sent. */
  const commitIdleSend = useCallback(() => {
    press.idleTimer = undefined

    // The draft can be gone by now (sent by hand, cleared, session swapped).
    // Submitting an empty composer is not a no-op — it drains or steers — so the
    // payload is re-checked at the moment the timer fires.
    const editor = editorRef.current

    if (!editor || composerPlainText(editor).trim().length === 0) {
      return
    }

    if (sendGrace.hold()) {
      triggerHaptic('submit')

      return
    }

    submitDraft()
  }, [editorRef, press, sendGrace, submitDraft])

  /** Arm (or re-arm) the idle send from the current state. Called on every edit,
   *  so typing pushes the deadline out — a fresh window each time, rather than a
   *  fixed clock a momentary pause mid-thought could trip. */
  const armIdleSend = useCallback(() => {
    cancelIdleSend()

    const { enterSends, idleSendMs, sendOnIdle } = $composerSendPrefs.get()
    const editor = editorRef.current
    const hasPayload = Boolean(editor && composerPlainText(editor).trim().length > 0)

    // Never while a turn is running: queueing and steering are deliberate acts,
    // and the app guessing on top of them is not. Never for content that arrived
    // some other way either — a pasted blob or a restored draft has to be typed
    // into before it can send itself.
    if (!sendOnIdle || enterSends || busy || !hasPayload || !press.typedSinceContent) {
      return
    }

    press.idleTimer = window.setTimeout(commitIdleSend, idleSendMs)
  }, [busy, cancelIdleSend, commitIdleSend, editorRef, press])

  // A composer that unmounts mid-press must not fire a send into a dead tree —
  // and the idle deadline must not outlive the composer that armed it either.
  // A session swap keeps this composer mounted but replaces the send's owner (the
  // draft/queue it would submit), so the swap re-runs this cleanup too: a deadline
  // armed for the old session is cancelled rather than left to submit the new
  // one's draft.
  useEffect(
    () => () => {
      cancelEnterHold()
      cancelIdleSend()
    },
    [cancelEnterHold, cancelIdleSend, ownerKey]
  )

  /** Live typing: the signal `pause` mode reads, and the signal that takes a held
   *  send back — you touched it, so the guess was wrong. An empty composer has
   *  nothing to send itself, and the next content to arrive has to be typed into
   *  before the idle deadline counts again. */
  const noteEditorInput = useCallback(
    (empty: boolean) => {
      press.typedAt = Date.now()
      sendGrace.cancel()

      if (empty) {
        press.typedSinceContent = false
      }

      armIdleSend()
    },
    [armIdleSend, press, sendGrace]
  )

  /** A real character key. Modifiers, arrows and the like do not count: the idle
   *  send asks "did the user type this", not "did they touch the keyboard". */
  const noteCharacterKey = useCallback(() => {
    press.typedSinceContent = true
  }, [press])

  /** Stamp the moment a composition ended, for the IME timing guard. */
  const noteCompositionEnd = useCallback(() => {
    press.compositionEndedAt = Date.now()
  }, [press])

  /**
   * Resolve one Enter press.
   *
   * The windows are stamped here because only this module owns the clock: the
   * policy is pure and asks "was this inside the window of the previous press",
   * which cannot be answered without the press that came before it.
   */
  const resolvePress = useCallback(
    ({ busy: turnBusy, canSteer, key, modKey, shiftKey }: ResolvePressInput): ComposerPressIntent => {
      const prefs = $composerSendPrefs.get()
      const now = Date.now()

      const intent = resolveComposerPressIntent({
        busy: turnBusy,
        canSteer,
        graceHolding: sendGrace.holding,
        hasDraft: editorTextHasContent(editorRef),
        key,
        lastEnterAt: press.lastEnterAt,
        modKey,
        now,
        prefs,
        shiftKey,
        typedAt: press.typedAt
      })

      if (key !== 'Enter') {
        return intent
      }

      press.lastEnterAt = intent === 'steer' ? 0 : now

      // A press that can still become a hold must not have sent already: the hold
      // timer runs for a bare Enter whose gate is on, and the release cancels it.
      cancelEnterHold()

      if (prefs.sendOnHold && !prefs.enterSends && !modKey && !shiftKey) {
        press.holdTimer = window.setTimeout(() => {
          press.holdTimer = undefined
          commitHeldEnter()
        }, prefs.holdMs)
      }

      press.pending = intent === 'deferPause' ? 'pause' : null

      return intent
    },
    [cancelEnterHold, commitHeldEnter, editorRef, press, sendGrace]
  )

  /** The waiting send was confirmed on the spot: commit once and drop the timer,
   *  or it would fire 900 ms later on the now-empty composer (a Stop). */
  const confirmGraceSend = useCallback(() => {
    sendGrace.cancel()
    submitDraft()
  }, [sendGrace, submitDraft])

  /** A double tap or a pause send: waits when the user asked that gesture to wait. */
  const commitGestureSend = useCallback(
    (reason: 'doubleTap' | 'pause') => {
      if (composerSendDelays(reason, $composerSendPrefs.get().sendGraceFor) && sendGrace.hold()) {
        triggerHaptic('submit')

        return true
      }

      return false
    },
    [sendGrace]
  )

  /** The key came up. A press the pause rule deferred commits now: it can no
   *  longer become a hold, so nothing else was going to send it. */
  const commitDeferredPause = useCallback(() => {
    cancelEnterHold()

    if (press.pending !== 'pause') {
      return
    }

    press.pending = null

    if (!editorTextHasContent(editorRef)) {
      return
    }

    if (composerSendDelays('pause', $composerSendPrefs.get().sendGraceFor) && sendGrace.hold()) {
      triggerHaptic('submit')

      return
    }

    submitDraft()
  }, [cancelEnterHold, editorRef, press, sendGrace, submitDraft])

  /** A press the pause rule deferred commits when the key comes up: it can no
   *  longer become a hold, so nothing else was going to send it. */
  const handleEditorKeyUp = useCallback(
    (event: KeyboardEvent<HTMLDivElement>) => {
      if (event.key === 'Enter') {
        commitDeferredPause()
      }

      keyUpBase()
    },
    [commitDeferredPause, keyUpBase]
  )

  return {
    armIdleSend,
    commitGestureSend,
    confirmGraceSend,
    cancelEnterHold,
    cancelIdleSend,
    cancelPress,
    commitDeferredPause,
    commitHeldEnter,
    noteCharacterKey,
    noteCompositionEnd,
    handleEditorKeyUp,
    noteEditorInput,
    press,
    resolvePress,
    sendGrace
  }
}
