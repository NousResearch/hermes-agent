// @vitest-environment jsdom
// Voice Chat's spoken lines are display-only captions: kept per voice turn in renderer storage,
// bounded, back after a reload, and never mistaken for the answer the chat already shows.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import {
  $voiceSpokenLines,
  createLiveSpokenLineBuffer,
  echoesShownText,
  recordVoiceSpokenLine,
  VOICE_SPOKEN_LINES_STORAGE_KEY,
  voiceSpokenLineAnchor,
  voiceSpokenLinesFor,
  voiceTurnId
} from './voice-spoken-lines'

beforeEach(() => {
  window.localStorage.clear()
  $voiceSpokenLines.set({})
})

afterEach(() => {
  vi.useRealTimers()
})

describe('voice spoken lines store', () => {
  it('keeps each line under its turn, in order, and brings them back after a reload', async () => {
    recordVoiceSpokenLine('turn-a', 'One moment.', 'work', 1)
    recordVoiceSpokenLine('turn-a', '  Still researching,\n looking through sources now. ', 'work', 2)
    recordVoiceSpokenLine('turn-b', 'Got it, adding that.', 'work', 3)

    expect(voiceSpokenLinesFor($voiceSpokenLines.get(), 'turn-a').map(line => line.text)).toEqual([
      'One moment.',
      'Still researching, looking through sources now.'
    ])

    // A reload: a fresh module instance reads the same storage.
    vi.resetModules()
    const reloaded = await import('./voice-spoken-lines')
    const off = reloaded.$voiceSpokenLines.listen(() => undefined)

    expect(reloaded.voiceSpokenLinesFor(reloaded.$voiceSpokenLines.get(), 'turn-b')).toEqual([
      { at: 3, placement: 'work', text: 'Got it, adding that.' }
    ])
    off()
  })

  it('is bounded: the oldest turns fall out, and a turn keeps only its newest lines', () => {
    for (let index = 0; index < 230; index += 1) {
      recordVoiceSpokenLine(`turn-${index}`, `line ${index}`, 'work', index)
    }

    const turns = JSON.parse(window.localStorage.getItem(VOICE_SPOKEN_LINES_STORAGE_KEY) ?? '{}')

    expect(Object.keys(turns)).toHaveLength(200)
    expect(turns['turn-0']).toBeUndefined()
    expect(turns['turn-229']).toBeDefined()

    for (let index = 0; index < 30; index += 1) {
      recordVoiceSpokenLine('long-turn', `progress ${index}`, 'work', 1_000 + index)
    }

    const lines = voiceSpokenLinesFor($voiceSpokenLines.get(), 'long-turn')

    expect(lines).toHaveLength(24)
    expect(lines.at(-1)?.text).toBe('progress 29')
  })

  it('anchors a line on the prompt row identity that survives the live → stored re-key', () => {
    expect(voiceTurnId('user-1f2e', undefined)).toBe('1f2e')
    expect(voiceTurnId('1765000000-4-user', '1f2e')).toBe('1f2e')

    const working = [
      { id: 'user-old', role: 'user', text: 'earlier question' },
      { id: 'a0', role: 'assistant', text: 'earlier answer' },
      { id: 'user-1f2e', role: 'user', text: 'compare the forecasts' },
      { hidden: true, id: 'aside', role: 'user', text: 'how is it going' },
      { id: 'a1', role: 'assistant', text: '' }
    ]

    expect(voiceSpokenLineAnchor(working)).toEqual({ placement: 'work', turnId: '1f2e' })
    expect(voiceSpokenLineAnchor([...working, { id: 'a2', role: 'assistant', text: 'Lisbon is warmer.' }])).toEqual({
      placement: 'after',
      turnId: '1f2e'
    })
    expect(voiceSpokenLineAnchor([{ id: 'a', role: 'assistant', text: 'Hi' }])).toBeNull()
  })
})

describe('a live voice line that repeats what the chat shows', () => {
  const answer = 'Rome is the warmest today at 24 degrees. Lisbon is close behind at 22.'

  it('is the answer it was handed (whole, a part, reworded slightly), not its own words', () => {
    expect(echoesShownText('Rome is the warmest today at 24 degrees.', [answer])).toBe(true)
    expect(echoesShownText('Rome is the warmest today, at 24 degrees, and Lisbon is close behind.', [answer])).toBe(true)
    expect(echoesShownText('On it, I will compare them now.', [answer])).toBe(false)
    expect(echoesShownText('Okay, cancelled.', [answer])).toBe(false)
    expect(echoesShownText('On it.', [answer])).toBe(false)
  })

  it('compares CJK text by character', () => {
    expect(echoesShownText('ローマが一番暖かいです', ['今日はローマが一番暖かいです。'])).toBe(true)
    expect(echoesShownText('少々お待ちください', ['今日はローマが一番暖かいです。'])).toBe(false)
  })
})

describe('live spoken line buffer', () => {
  it('joins deltas into one line once the voice has been quiet, and hands it on early when asked', () => {
    vi.useFakeTimers()
    const lines: string[] = []
    let speaking = true
    const buffer = createLiveSpokenLineBuffer({ isSpeaking: () => speaking, onLine: line => lines.push(line) })

    buffer.push('On it, ')
    buffer.push("I'll compare them.")
    vi.advanceTimersByTime(2_000)
    expect(lines).toEqual([])

    speaking = false
    vi.advanceTimersByTime(1_300)
    expect(lines).toEqual(["On it, I'll compare them."])

    buffer.push('Still checking.')
    buffer.flush()
    expect(lines).toEqual(["On it, I'll compare them.", 'Still checking.'])
  })
})
