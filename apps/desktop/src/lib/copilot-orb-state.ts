/** Unified Live Copilot orb states. Priority is paused → acting → speaking → thinking → listening → idle. */
export type CopilotOrbState = 'acting' | 'idle' | 'listening' | 'paused' | 'speaking' | 'thinking'

export type CopilotVoiceStatus = 'idle' | 'listening' | 'speaking' | 'thinking' | 'transcribing'

export interface CopilotOrbSignals {
  computerUseActing: boolean
  liveCopilotEnabled: boolean
  paused: boolean
  playbackSpeaking: boolean
  voiceActive: boolean
  voiceStatus: CopilotVoiceStatus
}

/**
 * Map live signals onto the six orb states. Pure so Overview, the voice strip,
 * and tests share one transition table.
 */
export function deriveCopilotOrbState(signals: CopilotOrbSignals): CopilotOrbState {
  if (signals.paused) {
    return 'paused'
  }

  if (signals.computerUseActing) {
    return 'acting'
  }

  if (signals.playbackSpeaking || signals.voiceStatus === 'speaking') {
    return 'speaking'
  }

  if (signals.voiceStatus === 'thinking' || signals.voiceStatus === 'transcribing') {
    return 'thinking'
  }

  if (signals.voiceActive && (signals.voiceStatus === 'listening' || signals.voiceStatus === 'idle')) {
    return 'listening'
  }

  if (signals.liveCopilotEnabled) {
    return 'listening'
  }

  return 'idle'
}

export function isComputerUseToolName(name: null | string | undefined): boolean {
  if (!name) {
    return false
  }

  const normalized = name.trim().toLowerCase()

  return normalized === 'computer_use' || normalized.startsWith('computer_use.') || normalized.startsWith('computer_use_')
}

interface ToolCallLike {
  result?: unknown
  toolName?: string
  type?: string
}

interface MessageLike {
  hidden?: boolean
  parts?: readonly ToolCallLike[]
  role?: string
}

/** True while the latest assistant turn still has an unfinished computer_use call. */
export function computerUseActingFromMessages(messages: readonly MessageLike[]): boolean {
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    const message = messages[index]

    if (!message || message.role !== 'assistant' || message.hidden) {
      continue
    }

    return Boolean(
      message.parts?.some(
        part => part.type === 'tool-call' && isComputerUseToolName(part.toolName) && part.result === undefined
      )
    )
  }

  return false
}

export const COPILOT_ORB_STATE_LABEL: Record<CopilotOrbState, string> = {
  acting: 'Acting',
  idle: 'Idle',
  listening: 'Listening',
  paused: 'Paused — Esc or move mouse to pause',
  speaking: 'Speaking',
  thinking: 'Thinking'
}
