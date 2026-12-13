import type { BusyInputMode } from '@/store/busy-input-mode'

export type ComposerBusyAction = 'interrupt' | 'steer' | 'queue' | 'stop'

export interface BusySubmitInputs {
  attachmentCount: number
  blockingPrompt: boolean
  busy: boolean
  busyInputMode: BusyInputMode | null
  compacting: boolean
  hasComposerPayload: boolean
  hasSteerHandler: boolean
  isSlash: boolean
  replyPaused: boolean
  queueKey: string | null
}

export interface BusySubmitState {
  busyAction: ComposerBusyAction
  canSteer: boolean
  canSubmit: boolean
  enter: BusyInputMode | null
  canQueue: boolean
  canAsk: boolean
}

/** The Send button's gate plus the busy-turn routing (steer / queue / stop). */
export function deriveBusySubmitState({
  attachmentCount,
  blockingPrompt,
  busy,
  busyInputMode,
  compacting,
  hasComposerPayload,
  hasSteerHandler,
  isSlash,
  replyPaused,
  queueKey
}: BusySubmitInputs): BusySubmitState {
  const isSteerableText = hasComposerPayload && !isSlash && !attachmentCount
  const enter = replyPaused || blockingPrompt || attachmentCount ? 'queue' : busyInputMode
  const canSubmit = busy ? !isSteerableText || !!enter : hasComposerPayload

  // Steer only makes sense mid-turn, text-only (the gateway can't carry images
  // into a tool result) and never for a slash command (those execute inline).
  // A blocking prompt (approval/sudo/secret) also rules it out: the tool batch
  // is parked on the user, so a steer can't reach the model — text queues.
  // Compaction does not: the gateway holds the correction until it finishes.
  const canSteer = busy && !blockingPrompt && !replyPaused && hasSteerHandler && isSteerableText

  // Ordinary busy Send follows backend policy; attachments queue and empty stops.
  const busyAction: ComposerBusyAction = canSteer
    ? (busyInputMode ?? 'interrupt')
    : compacting || hasComposerPayload
      ? 'queue'
      : 'stop'

  const canQueue = !!queueKey && hasComposerPayload && !isSlash

  return { busyAction, canSteer, canSubmit, canQueue, canAsk: isSteerableText, enter }
}
