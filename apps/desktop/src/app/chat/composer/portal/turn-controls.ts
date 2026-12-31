import type { ComposerBusyAction } from '../busy-submit-state'

/** `send`: a click neither queues, steers nor redirects (a slash command runs, a queue edit is saved). */
export type PortalBusyAction = ComposerBusyAction | 'send'

interface PortalTurnInputs {
  busyAction: ComposerBusyAction
  canSteer: boolean
  cardWaiting: boolean
  /** The box holds a queued message being edited: Send saves it, so nothing may send it a second time. */
  editingQueued: boolean
  /** A reply paused for its automatic continuation: messages wait in the queue, never steer into it. */
  replyPaused: boolean
  hasText: boolean
  /** Text that is not a slash command. */
  isSteerableText: boolean
}

/** What the round button says and offers, kept in step with what `submitDraft` does with this draft. */
export function portalTurnControls(input: PortalTurnInputs) {
  const { editingQueued, replyPaused } = input
  const slashCommand = input.hasText && !input.isSteerableText

  const busyAction: PortalBusyAction =
    editingQueued || slashCommand ? 'send' : replyPaused ? 'queue' : input.busyAction

  return {
    busyAction,
    canSteer: input.canSteer && !editingQueued && !replyPaused,
    cardWaiting: input.cardWaiting || editingQueued
  }
}
