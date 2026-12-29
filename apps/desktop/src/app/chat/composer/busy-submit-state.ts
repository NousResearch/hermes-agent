import type { BusyInputMode } from '@/store/busy-input-mode'

export type ComposerBusyAction = 'interrupt' | 'steer' | 'queue' | 'stop'

export interface BusySubmitInputs {
  attachmentCount: number
  /** Every attachment is one a steer carries (store/composer-queue.ts::steerCarries). */
  attachmentsSteerable: boolean
  blockingPrompt: boolean
  busy: boolean
  busyInputMode: BusyInputMode | null
  compacting: boolean
  hasComposerPayload: boolean
  /** A pending quote reply for this composer: the redirect wire carries no reply metadata. */
  hasReplyTarget: boolean
  hasSteerHandler: boolean
  hasText: boolean
  isSteerableText: boolean
}

export interface BusySubmitState {
  busyAction: ComposerBusyAction
  canSteer: boolean
  canSubmit: boolean
}

// A redirect (interrupt mode) can only carry text, so there an attachment instead
// ends the turn and goes through the normal upload path on settlement.
export function interruptAttachment(mode: BusyInputMode | null, count: number, blocked: boolean, compacting: boolean) {
  return mode === 'interrupt' && count > 0 && !blocked && !compacting
}

/** The Send button's gate plus the busy-turn routing (steer / queue / stop). */
export function deriveBusySubmitState({
  attachmentCount,
  attachmentsSteerable,
  blockingPrompt,
  busy,
  busyInputMode,
  compacting,
  hasComposerPayload,
  hasReplyTarget,
  hasSteerHandler,
  hasText,
  isSteerableText
}: BusySubmitInputs): BusySubmitState {
  // Also while the busy policy is unread: the submit engine holds that press until it is.
  const canSubmit = busy || hasComposerPayload

  // Steer only makes sense mid-turn, for words and images (session.steer takes
  // staged images; other files queue) and never for a slash command (those
  // execute inline).
  // A blocking prompt (approval/sudo/secret) also rules it out: the tool batch
  // is parked on the user, so a steer can't reach the model — text queues.
  // Compaction does not: the gateway holds the correction until it finishes.
  // A quote reply cannot either: the redirect carries no reply target, so it queues as the next turn.
  const steerablePayload = attachmentCount
    ? attachmentsSteerable && (isSteerableText || !hasText)
    : isSteerableText

  const canSteer = busy && !blockingPrompt && !hasReplyTarget && hasSteerHandler && steerablePayload

  if (busy && interruptAttachment(busyInputMode, attachmentCount, blockingPrompt, compacting)) {
    return { busyAction: 'interrupt', canSteer, canSubmit }
  }

  // Send itself takes files into the running turn in steer mode only; elsewhere the Steer button does.
  const sendSteers = canSteer && (!attachmentCount || busyInputMode === 'steer')

  const busyAction: ComposerBusyAction = sendSteers
    ? (busyInputMode ?? 'interrupt')
    : compacting || hasComposerPayload
      ? 'queue'
      : 'stop'

  return { busyAction, canSteer, canSubmit }
}
