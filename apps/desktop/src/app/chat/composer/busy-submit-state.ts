import type { BusyInputMode } from '@/store/busy-input-mode'

export type ComposerBusyAction = 'interrupt' | 'steer' | 'queue' | 'stop'

export interface BusySubmitInputs {
  attachmentCount: number
  blockingPrompt: boolean
  busy: boolean
  busyInputMode: BusyInputMode | null
  compacting: boolean
  hasComposerPayload: boolean
  /** A pending quote reply for this composer: the redirect wire carries no reply metadata. */
  hasReplyTarget: boolean
  hasSteerHandler: boolean
  isSteerableText: boolean
}

export interface BusySubmitState {
  busyAction: ComposerBusyAction
  canSteer: boolean
  canSubmit: boolean
}

// A redirect can only carry text. In interrupt mode an attachment instead
// ends the turn and goes through the normal upload path on settlement.
export function interruptAttachment(mode: BusyInputMode | null, count: number, blocked: boolean, compacting: boolean) {
  return mode === 'interrupt' && count > 0 && !blocked && !compacting
}

/** The Send button's gate plus the busy-turn routing (steer / queue / stop). */
export function deriveBusySubmitState({
  attachmentCount,
  blockingPrompt,
  busy,
  busyInputMode,
  compacting,
  hasComposerPayload,
  hasReplyTarget,
  hasSteerHandler,
  isSteerableText
}: BusySubmitInputs): BusySubmitState {
  // Also while the busy policy is unread: the submit engine holds that press until it is.
  const canSubmit = busy || hasComposerPayload

  // Steer only makes sense mid-turn, text-only (the gateway can't carry images
  // into a tool result) and never for a slash command (those execute inline).
  // A blocking prompt (approval/sudo/secret) also rules it out: the tool batch
  // is parked on the user, so a steer can't reach the model — text queues.
  // Compaction does not: the gateway holds the correction until it finishes.
  // A quote reply cannot either: the redirect carries no reply target, so it queues as the next turn.
  const canSteer =
    busy && !blockingPrompt && !hasReplyTarget && hasSteerHandler && attachmentCount === 0 && isSteerableText

  if (busy && interruptAttachment(busyInputMode, attachmentCount, blockingPrompt, compacting)) {
    return { busyAction: 'interrupt', canSteer, canSubmit }
  }

  const busyAction: ComposerBusyAction = canSteer
    ? (busyInputMode ?? 'interrupt')
    : compacting || hasComposerPayload
      ? 'queue'
      : 'stop'

  return { busyAction, canSteer, canSubmit }
}

/** What a click on Send (or Enter) does to the running turn, in words. */
export function composerSendLabel(
  busy: boolean,
  busyAction: ComposerBusyAction,
  c: { redirect: string; queueMessage: string; send: string; steer: string; stop: string }
): string {
  return busy ? { interrupt: c.redirect, queue: c.queueMessage, steer: c.steer, stop: c.stop }[busyAction] : c.send
}
