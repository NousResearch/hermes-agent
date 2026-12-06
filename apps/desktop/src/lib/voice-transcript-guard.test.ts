import { describe, expect, it } from 'vitest'

import { isRepetitiveTranscriptHallucination } from './voice-transcript-guard'

describe('isRepetitiveTranscriptHallucination', () => {
  it('flags transcripts dominated by a repeated phrase loop', () => {
    expect(isRepetitiveTranscriptHallucination('Thank you for watching. '.repeat(5))).toBe(true)
    expect(isRepetitiveTranscriptHallucination("I'll be right back. ".repeat(24))).toBe(true)
    expect(isRepetitiveTranscriptHallucination('Please subscribe to the channel, '.repeat(4))).toBe(true)
    expect(
      isRepetitiveTranscriptHallucination(
        'Oh wait. Subscribe now. Subscribe now. Subscribe now. Subscribe now. Subscribe now. Subscribe now.'
      )
    ).toBe(true)
    expect(
      isRepetitiveTranscriptHallucination(
        'Subscribe now. Subscribe now. Uh. Subscribe now. Subscribe now. Subscribe now.'
      )
    ).toBe(true)
    expect(isRepetitiveTranscriptHallucination('yeah yeah yeah yeah yeah yeah')).toBe(true)
    expect(isRepetitiveTranscriptHallucination('ご視聴ありがとうございました。'.repeat(4))).toBe(true)
    expect(isRepetitiveTranscriptHallucination('شكرا جزيلا. '.repeat(4))).toBe(true)
  })

  it('keeps genuine human speech and short emphatic repetitions', () => {
    expect(isRepetitiveTranscriptHallucination('')).toBe(false)
    expect(isRepetitiveTranscriptHallucination('OK, do it')).toBe(false)
    expect(isRepetitiveTranscriptHallucination('thank. you')).toBe(false)
    expect(isRepetitiveTranscriptHallucination('Than-k you. thank! you')).toBe(false)
    expect(isRepetitiveTranscriptHallucination('no no no')).toBe(false)
    expect(isRepetitiveTranscriptHallucination('wait wait wait')).toBe(false)
    expect(isRepetitiveTranscriptHallucination('Wait. Wait. Wait. Wait.')).toBe(false)
    expect(isRepetitiveTranscriptHallucination('Hello, how are you?')).toBe(false)
    expect(
      isRepetitiveTranscriptHallucination('Check file one. Check file two. Check file three. Check file four.')
    ).toBe(false)
    expect(
      isRepetitiveTranscriptHallucination(
        'Please check why the log prints hello world hello world hello world hello world at startup'
      )
    ).toBe(false)
  })
})
