import { beforeEach, describe, expect, it } from 'vitest'

import {
  $voiceAcks,
  type VoiceAckLocalizedCopy,
  voiceAckCopy,
  voiceAckLines,
  voiceAckTiming,
  voiceAcksEnabled,
  voiceProgressCopy,
  voiceSteerCopy
} from './voice-acks'

const copy: VoiceAckLocalizedCopy = {
  ackCode: 'Working on it.',
  ackDefault: 'One moment.',
  ackSteer: 'Got it, adding that.',
  ackWeb: 'Checking that now.',
  progressCode: 'Still on it, working through the details now.',
  progressCodeLater: 'Still working, putting it all together.',
  progressDefault: 'Still working on it.',
  progressDefaultLater: 'Still on it, this one takes a little while.',
  progressRead: 'Still researching, reading through the details now.',
  progressReadLater: 'Still reading, pulling out what matters.',
  progressSearch: 'Still researching, looking through sources now.',
  progressSearchLater: 'Still researching, comparing what I found.'
}

beforeEach(() => {
  $voiceAcks.set(undefined)
})

describe('voice.acks settings', () => {
  it('keeps the localized copy and the built-in cadence when no config arrived', () => {
    expect(voiceAckCopy(copy)).toEqual({
      code: 'Working on it.',
      default: 'One moment.',
      web: 'Checking that now.'
    })
    expect(voiceProgressCopy(copy).code).toEqual([
      'Still on it, working through the details now.',
      'Still working, putting it all together.'
    ])
    expect(voiceSteerCopy(copy)).toBe('Got it, adding that.')
    expect(voiceAckTiming()).toEqual({
      ackDelayMs: 700,
      progressEveryMs: 10_000,
      progressQuietMs: 12_000,
      progressToolMs: 4_000
    })
    expect(voiceAcksEnabled()).toBe(true)
  })

  it('replaces only the slots named in voice.acks', () => {
    const acks = {
      lines: {
        ack: ['Right, sir.'],
        progress_code: ['Compiling now.', 'Nearly compiled.'],
        progress_search: ['Digging through the web.']
      }
    }

    expect(voiceAckCopy(copy, acks)).toEqual({
      code: 'Working on it.',
      default: 'Right, sir.',
      web: 'Checking that now.'
    })
    // Two lines alternate; one line repeats so the same words never surprise the listener mid-pair.
    expect(voiceProgressCopy(copy, acks).code).toEqual(['Compiling now.', 'Nearly compiled.'])
    expect(voiceProgressCopy(copy, acks).search).toEqual(['Digging through the web.', 'Digging through the web.'])
    expect(voiceProgressCopy(copy, acks).read).toEqual([
      'Still researching, reading through the details now.',
      'Still reading, pulling out what matters.'
    ])
    expect(voiceSteerCopy(copy, acks)).toBe('Got it, adding that.')
  })

  it('ignores empty and non-string entries, and trims the ones it keeps', () => {
    const acks = { lines: { ack: ['  ', '  Hold on. ', 7 as unknown as string], ack_web: [null as unknown as string] } }

    expect(voiceAckCopy(copy, acks).default).toBe('Hold on.')
    expect(voiceAckCopy(copy, acks).web).toBe('Checking that now.')
  })

  it('applies the configured cadence and falls back per field on junk values', () => {
    expect(
      voiceAckTiming({ delay_ms: 1_200, progress_every_ms: 15_000, progress_quiet_ms: -1, progress_tool_ms: 'x' as unknown as number })
    ).toEqual({
      ackDelayMs: 1_200,
      progressEveryMs: 15_000,
      progressQuietMs: 12_000,
      progressToolMs: 4_000
    })
  })

  it('disabled only when explicitly false', () => {
    expect(voiceAcksEnabled({ enabled: false })).toBe(false)
    expect(voiceAcksEnabled({ enabled: true })).toBe(true)
    expect(voiceAcksEnabled({})).toBe(true)
  })

  it('lists every line the call may speak once, for the pre-synthesis warm-up', () => {
    const acks = { lines: { ack: ['One moment.'], steer: ['Right, on it.'] } }
    const lines = voiceAckLines(copy, acks)

    expect(lines).toContain('One moment.')
    expect(lines).toContain('Right, on it.')
    expect(lines).toContain('Working on it.')
    expect(lines).not.toContain('Got it, adding that.')
    expect(new Set(lines).size).toBe(lines.length)
  })
})
