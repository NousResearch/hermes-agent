import { describe, expect, it } from 'vitest'

import type { HermesConfigRecord } from '@/types/hermes'

import { geminiLiveThinkingOptions, geminiLiveThinkingRejected } from './constants'
import { disabledOptionsFor, fieldEnumOptions } from './voice-live-field-options'

describe('Gemini Live thinking levels by model', () => {
  it('offers every level on gemini-4-live, including the default when no model is saved', () => {
    expect(geminiLiveThinkingOptions('gemini-4-live', 'auto')).toEqual(['auto', 'minimal', 'low', 'medium', 'high'])
    expect(geminiLiveThinkingOptions('', 'high')).toContain('high')
    expect(geminiLiveThinkingOptions('models/gemini-4-live', 'low')).toContain('medium')
  })

  it.each(['gemini-3.8-live', 'gemini-3.1-flash-live-preview', 'gemini-4-live-custom'])(
    'offers only auto on %s',
    model => {
      expect(geminiLiveThinkingOptions(model, 'auto')).toEqual(['auto'])
    }
  )

  it('keeps an invalid saved level visible and flags it so the user can pick auto', () => {
    expect(geminiLiveThinkingOptions('gemini-3.8-live', 'high')).toEqual(['auto', 'high'])
    expect(geminiLiveThinkingRejected('gemini-3.8-live', 'high')).toEqual(['high'])
    expect(geminiLiveThinkingRejected('gemini-4-live', 'high')).toEqual([])
    expect(geminiLiveThinkingRejected('gemini-3.8-live', 'auto')).toEqual([])
  })
})

describe('voice row options by backend support', () => {
  const config = (mode: string): HermesConfigRecord => ({ voice: { voice_chat_mode: mode } }) as HermesConfigRecord

  it('disables a saved gemini-live mode but keeps it listed when the backend does not offer it', () => {
    expect(disabledOptionsFor('voice.voice_chat_mode', config('gemini-live'), false)).toEqual(['gemini-live'])
    expect(fieldEnumOptions('voice.voice_chat_mode', config('gemini-live'), false)).toContain('gemini-live')
  })

  it('hides gemini-live when unsaved and unsupported, offers it when supported', () => {
    expect(fieldEnumOptions('voice.voice_chat_mode', config('chained'), false)).not.toContain('gemini-live')
    expect(fieldEnumOptions('voice.voice_chat_mode', config('chained'), true)).toContain('gemini-live')
    expect(disabledOptionsFor('voice.voice_chat_mode', config('gemini-live'), true)).toEqual([])
  })

  it('leaves unrelated rows alone', () => {
    expect(disabledOptionsFor('tts.provider', config('chained'), false)).toBeUndefined()
  })
})
