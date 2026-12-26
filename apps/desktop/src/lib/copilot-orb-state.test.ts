import { describe, expect, it } from 'vitest'

import {
  computerUseActingFromMessages,
  type CopilotOrbSignals,
  deriveCopilotOrbState
} from './copilot-orb-state'

const base: CopilotOrbSignals = {
  computerUseActing: false,
  liveCopilotEnabled: false,
  paused: false,
  playbackSpeaking: false,
  voiceActive: false,
  voiceStatus: 'idle'
}

describe('deriveCopilotOrbState', () => {
  it('is idle when nothing is live', () => {
    expect(deriveCopilotOrbState(base)).toBe('idle')
  })

  it('is listening while a voice conversation is open', () => {
    expect(deriveCopilotOrbState({ ...base, voiceActive: true, voiceStatus: 'listening' })).toBe('listening')
  })

  it('is listening as soon as Live Copilot is enabled', () => {
    expect(deriveCopilotOrbState({ ...base, liveCopilotEnabled: true })).toBe('listening')
  })

  it('is thinking while the model works or transcribes', () => {
    expect(deriveCopilotOrbState({ ...base, voiceActive: true, voiceStatus: 'thinking' })).toBe('thinking')
    expect(deriveCopilotOrbState({ ...base, voiceActive: true, voiceStatus: 'transcribing' })).toBe('thinking')
  })

  it('is speaking while TTS plays', () => {
    expect(deriveCopilotOrbState({ ...base, voiceActive: true, voiceStatus: 'speaking' })).toBe('speaking')
    expect(deriveCopilotOrbState({ ...base, playbackSpeaking: true, voiceActive: true })).toBe('speaking')
  })

  it('is acting while computer_use is executing', () => {
    expect(deriveCopilotOrbState({ ...base, computerUseActing: true, voiceActive: true, voiceStatus: 'thinking' })).toBe(
      'acting'
    )
  })

  it('is paused above every other live state', () => {
    expect(
      deriveCopilotOrbState({
        ...base,
        computerUseActing: true,
        paused: true,
        playbackSpeaking: true,
        voiceActive: true,
        voiceStatus: 'speaking'
      })
    ).toBe('paused')
  })
})

describe('computerUseActingFromMessages', () => {
  it('reads an unfinished computer_use tool call on the latest assistant turn', () => {
    expect(
      computerUseActingFromMessages([
        {
          parts: [{ toolName: 'computer_use', type: 'tool-call' }],
          role: 'assistant'
        }
      ])
    ).toBe(true)
  })

  it('is false once the computer_use call has a result', () => {
    expect(
      computerUseActingFromMessages([
        {
          parts: [{ result: { ok: true }, toolName: 'computer_use', type: 'tool-call' }],
          role: 'assistant'
        }
      ])
    ).toBe(false)
  })
})
