import { describe, expect, it } from 'vitest'

import type { HermesConfigRecord } from '@/types/hermes'

import { voiceFieldVisible } from './helpers'

const cfg = (over: Record<string, unknown> = {}): HermesConfigRecord =>
  ({
    tts: { provider: 'edge', edge: {}, openai: {} },
    stt: { enabled: true, provider: 'local', local: {}, groq: {} },
    ...over
  }) as unknown as HermesConfigRecord

describe('voiceFieldVisible', () => {
  it('always shows top-level + non-provider keys', () => {
    const config = cfg()

    for (const key of ['tts.provider', 'stt.enabled', 'stt.provider', 'voice.auto_tts']) {
      expect(voiceFieldVisible(key, config)).toBe(true)
    }
  })

  it('shows only the selected TTS provider sub-fields', () => {
    const config = cfg()
    expect(voiceFieldVisible('tts.edge.voice', config)).toBe(true)
    expect(voiceFieldVisible('tts.openai.voice', config)).toBe(false)
    expect(voiceFieldVisible('tts.elevenlabs.voice_id', config)).toBe(false)
  })

  it('shows only the selected STT provider sub-fields', () => {
    const config = cfg()
    expect(voiceFieldVisible('stt.local.model', config)).toBe(true)
    expect(voiceFieldVisible('stt.groq.model', config)).toBe(false)
  })

  it('falls back to backend defaults when provider is unset so model fields stay visible', () => {
    const unset = { tts: {}, stt: { enabled: true } } as unknown as HermesConfigRecord
    expect(voiceFieldVisible('tts.edge.voice', unset)).toBe(true)
    expect(voiceFieldVisible('tts.openai.voice', unset)).toBe(false)
    expect(voiceFieldVisible('stt.local.model', unset)).toBe(true)
    expect(voiceFieldVisible('stt.openai.model', unset)).toBe(false)
  })

  it('gives an explicit STT pick precedence over autodetect and keeps shared fields', () => {
    const config = cfg({ stt: { enabled: true, provider: ' Gemini ' } })
    expect(voiceFieldVisible('stt.gemini.mode', config, { sttAuto: 'xai' })).toBe(true)
    expect(voiceFieldVisible('stt.xai.model', config, { sttAuto: 'xai' })).toBe(false)
    expect(voiceFieldVisible('stt.language', config, { sttAuto: 'xai' })).toBe(true)
  })

  it('keeps only local setup available when automatic detection finds no ready engine', () => {
    const config = cfg({ stt: { enabled: true } })
    expect(voiceFieldVisible('stt.local.model', config, { sttAuto: 'none' })).toBe(true)
    expect(voiceFieldVisible('stt.xai.model', config, { sttAuto: 'none' })).toBe(false)
    expect(voiceFieldVisible('stt.local.model', cfg({ stt: { enabled: false } }), { sttAuto: 'disabled' })).toBe(false)
  })

  it('hides live engine fields in chained mode and while Auto has no resolved engine', () => {
    const auto = cfg({ voice: { voice_chat_mode: 'auto' } })
    const chained = cfg({ voice: { voice_chat_mode: 'chained' } })
    expect(voiceFieldVisible('voice.gemini_live.voice', auto)).toBe(false)
    expect(voiceFieldVisible('voice.gemini_live.voice', chained, { live: 'gemini-live' })).toBe(false)
    expect(voiceFieldVisible('voice.greeting', chained)).toBe(true)
  })

  it('hides every STT provider sub-field when STT is disabled', () => {
    const config = cfg({ stt: { enabled: false, provider: 'local', local: {} } })
    expect(voiceFieldVisible('stt.local.model', config)).toBe(false)
    // ...but the enable/provider toggles themselves stay visible.
    expect(voiceFieldVisible('stt.enabled', config)).toBe(true)
    expect(voiceFieldVisible('stt.provider', config)).toBe(true)
  })

  it('keeps every speech-to-text option that takes effect', () => {
    const local = cfg({ stt: { enabled: true, provider: 'local_command' } })
    expect(voiceFieldVisible('stt.local.model', local)).toBe(true)

    // Unset: the local model decides whether local can run, and Nous serves it when it cannot.
    const unset = cfg({ stt: { enabled: true } })
    expect(voiceFieldVisible('stt.local.model', unset, { sttAuto: 'nous' })).toBe(true)
    expect(voiceFieldVisible('stt.openai.model', unset, { sttAuto: 'nous' })).toBe(true)
    expect(voiceFieldVisible('stt.openai.streaming_model', unset, { sttAuto: 'nous' })).toBe(false)
    expect(voiceFieldVisible('stt.openai.model', unset, { sttAuto: 'none' })).toBe(false)
    expect(voiceFieldVisible('stt.local.model', unset, { sttAuto: 'none' })).toBe(true)

    // A pick is never overridden by what autodetect would run, and shared options stay.
    const groq = cfg({ stt: { enabled: true, provider: 'groq' } })
    expect(voiceFieldVisible('stt.openai.model', groq, { sttAuto: 'nous' })).toBe(false)
    expect(voiceFieldVisible('stt.language', groq)).toBe(true)
  })
})
