import { atom } from 'nanostores'

import type { CopilotVoiceStatus } from '@/lib/copilot-orb-state'

/** Renderer-owned Live Copilot switch. Voice + computer_use stay on their existing seams. */
export const $liveCopilotEnabled = atom(false)

/** Human takeover after Esc or pointer-move while computer_use was acting. */
export const $liveCopilotPaused = atom(false)

/** Mic loudness published by the active voice conversation, 0..1. */
export const $copilotMicLevel = atom(0)

export interface CopilotVoiceSnapshot {
  active: boolean
  muted: boolean
  status: CopilotVoiceStatus
}

export const $copilotVoice = atom<CopilotVoiceSnapshot>({
  active: false,
  muted: false,
  status: 'idle'
})

/** Bumped on emergency stop so any queued renderer-side computer_use input is stale. */
export const $computerUseInputGeneration = atom(0)

type HaltHandler = () => unknown

let haltHandler: HaltHandler | null = null

export function setLiveCopilotEnabled(enabled: boolean): void {
  $liveCopilotEnabled.set(enabled)

  if (!enabled) {
    $liveCopilotPaused.set(false)
  }
}

export function setLiveCopilotPaused(paused: boolean): void {
  $liveCopilotPaused.set(paused)
}

export function publishCopilotVoice(next: CopilotVoiceSnapshot): void {
  const current = $copilotVoice.get()

  if (current.active === next.active && current.muted === next.muted && current.status === next.status) {
    return
  }

  $copilotVoice.set(next)
}

export function publishCopilotMicLevel(level: number): void {
  const next = Number.isFinite(level) ? Math.min(1, Math.max(0, level)) : 0

  if ($copilotMicLevel.get() === next) {
    return
  }

  $copilotMicLevel.set(next)
}

export function invalidateComputerUseInput(): number {
  const next = $computerUseInputGeneration.get() + 1
  $computerUseInputGeneration.set(next)

  return next
}

export function registerCopilotHalt(handler: HaltHandler): () => void {
  haltHandler = handler

  return () => {
    if (haltHandler === handler) {
      haltHandler = null
    }
  }
}

export function requestCopilotHalt(): unknown {
  return haltHandler?.()
}

export function resetLiveCopilotForTests(): void {
  $liveCopilotEnabled.set(false)
  $liveCopilotPaused.set(false)
  $copilotMicLevel.set(0)
  $copilotVoice.set({ active: false, muted: false, status: 'idle' })
  $computerUseInputGeneration.set(0)
  haltHandler = null
}
