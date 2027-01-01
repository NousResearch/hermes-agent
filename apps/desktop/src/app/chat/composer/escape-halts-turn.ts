import type { KeyboardEvent } from 'react'

import { triggerHaptic } from '@/lib/haptics'
import { clearReplyTarget } from '@/store/reply-target'

/**
 * Escape halts the running turn, and a dictation with it like the Stop button, unless the turn is
 * parked waiting on the user.
 */
export function escapeHaltsTurn(awaitingInput: boolean, busy: boolean): boolean {
  return busy && !awaitingInput
}

/** Escape in the composer: cancel the nearest thing first, then the turn. */
export function handleComposerEscape(event: KeyboardEvent<HTMLDivElement>, state: {
  awaitingInput: boolean
  busy: boolean
  exitQueuedEdit: (action: 'cancel' | 'save') => boolean
  haltRun: () => unknown
  pendingReply: boolean
  queueEdit: boolean
  replySessionKey: null | string | undefined
  sessionLoading: boolean
  takeBackSend: () => boolean
}): void {
  // Editing a queued turn → Esc cancels the edit, restoring the prior draft.
  if (state.queueEdit) {
    event.preventDefault()
    state.exitQueuedEdit('cancel')

    return
  }

  // A pending quote is the nearest thing Escape can cancel: drop it instead of stopping the
  // running turn it was about to quote. The global chat handler covers focus outside the editor.
  if (state.pendingReply) {
    event.preventDefault()
    clearReplyTarget(state.replySessionKey)

    return
  }

  // Otherwise Esc interrupts the running turn (Stop-button parity) — unless the turn is parked
  // waiting on the user, where Esc must not discard the pending prompt. An explicit halt parks
  // the queue too.
  if (!state.sessionLoading && escapeHaltsTurn(state.awaitingInput, state.busy)) {
    event.preventDefault()
    triggerHaptic('cancel')
    void Promise.resolve(state.haltRun())
  } else if (state.takeBackSend()) {
    event.preventDefault()
    triggerHaptic('cancel')
  }
}
