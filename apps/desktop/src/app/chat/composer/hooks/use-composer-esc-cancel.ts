import { useEffect, useRef } from 'react'

import { computerUseActingFromMessages } from '@/lib/copilot-orb-state'
import { isTopEscapeLayer } from '@/lib/escape-layers'
import { triggerHaptic } from '@/lib/haptics'
import { composerFocusBlockedBySurface } from '@/lib/keybinds/composer-focus-keys'
import { $liveCopilotEnabled, $liveCopilotPaused } from '@/store/live-copilot'
import { $messages } from '@/store/session'

import { type ComposerTarget, getActiveComposer } from '../focus'

interface UseComposerEscCancelOptions {
  awaitingInput: boolean
  busy: boolean
  /** A recording dictation owns Escape (its strip cancels); a running turn must not also stop. */
  dictating?: boolean
  onCancel: () => unknown
  /** Cancel this composer's pending quote instead of stopping the turn underneath. */
  onCancelReply?: () => unknown
  /** This composer holds a pending quote: Escape drops it before halting a running turn. */
  pendingReply?: boolean
  /** This composer's focus-bus key. With N composers mounted (main + tiles),
   *  only the active one's Esc cancels — otherwise every busy tile stops. */
  target: ComposerTarget
}

/**
 * Global Esc-to-cancel: stop the in-flight turn when the CHAT (not the composer
 * input, which has its own handler) has focus — clicking into the transcript and
 * hitting Esc stops the run, matching the Stop button. A pending quote in the
 * active composer is the nearer thing to cancel: Esc drops it first and never
 * also halts the turn it was about to quote. A latest-handler ref keeps the
 * window listener registered exactly once while still reading fresh state.
 */
export function useComposerEscCancel({
  awaitingInput,
  busy,
  dictating = false,
  onCancel,
  onCancelReply,
  pendingReply = false,
  target
}: UseComposerEscCancelOptions) {
  // Intentional only: we bail if (a) the composer/another field already handled
  // Esc (defaultPrevented), (b) focus is in any input/textarea/contenteditable
  // (you're typing, not stopping), or (c) a dialog/popover is open — Esc must
  // close that overlay, never double as canceling the stream behind it.
  const escCancelRef = useRef<(event: globalThis.KeyboardEvent) => void>(() => {})

  escCancelRef.current = (event: globalThis.KeyboardEvent) => {
    // `awaitingInput`: the turn is parked on a clarify / approval / sudo / secret
    // prompt, which owns Esc (or is meant to persist) — never cancel the stream
    // out from under it.
    if (event.key !== 'Escape' || event.defaultPrevented || awaitingInput || dictating) {
      return
    }

    // Only the focused composer cancels — otherwise every mounted busy tile
    // stops at once (and the winner would be mount-order arbitrary).
    if (getActiveComposer('escape') !== target) {
      return
    }

    const active = document.activeElement as HTMLElement | null

    if (active && (active.tagName === 'INPUT' || active.tagName === 'TEXTAREA' || active.isContentEditable)) {
      return
    }

    // An overlay covering the chat owns Esc (its escape layer closes it) —
    // the composer stays mounted beneath it, so stand down. Same surface
    // signal as type-to-focus; also covers Radix dialogs/popovers.
    if (composerFocusBlockedBySurface()) {
      return
    }

    // Any open app Escape layer (narrow overlay, layout edit, zone editor, sheet, popover,
    // drag) closes first: its own handler outranks the chat, so this one must not act through it.
    if (!isTopEscapeLayer(0)) {
      return
    }

    if (pendingReply) {
      event.preventDefault()
      triggerHaptic('cancel')
      void Promise.resolve(onCancelReply?.())

      return
    }

    // Live Copilot acting owns Esc: the emergency-stop hook pauses, haltRuns,
    // and preventDefaults so this cancel path does not also fire.
    if ($liveCopilotEnabled.get() && !$liveCopilotPaused.get() && computerUseActingFromMessages($messages.get())) {
      return
    }

    if (!busy) {
      return
    }

    event.preventDefault()
    triggerHaptic('cancel')
    void Promise.resolve(onCancel())
  }

  useEffect(() => {
    const onKeyDown = (event: globalThis.KeyboardEvent) => escCancelRef.current(event)
    window.addEventListener('keydown', onKeyDown)

    return () => window.removeEventListener('keydown', onKeyDown)
  }, [])
}
