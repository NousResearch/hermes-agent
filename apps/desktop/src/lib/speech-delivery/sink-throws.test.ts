/** Playback that throws (a voice provider error) is a failed attempt: retried, bounded, passed. */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { createSpeechLedger } from '../../../electron/speech-ledger'

import { createDeliveryCore } from './core'
import { clearHeldTurnForTests, createVoicePlaybackSink, type VoiceSinkOptions } from './sink'

type Play = NonNullable<VoiceSinkOptions['play']>

const sinkOf = (play: (text: string) => Promise<boolean>) =>
  createVoicePlaybackSink({
    playback: () => ({ source: 'read-aloud' }),
    play: play as unknown as Play,
    prefetch: () => undefined
  })

describe('a sink whose playback throws', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    clearHeldTurnForTests()
  })
  afterEach(() => void vi.useRealTimers())

  it('retries the clip, commits it failed and alerts once', async () => {
    const attempts: string[] = []
    const alerts: number[] = []
    const ledger = createSpeechLedger({ readText: () => '', appendLine: () => {}, writeText: () => {}, pruneDays: 0 })

    const core = createDeliveryCore({
      ledger,
      alert: ({ attempts: tried }) => void alerts.push(tried),
      sink: sinkOf(async text => {
        attempts.push(text)
        throw new Error('voice provider refused')
      })
    })

    const outcome = await core.sync({
      sessionId: 's',
      messages: [
        { id: 'u', role: 'user', rowId: 7 },
        { id: 'a', role: 'assistant' }
      ],
      assistantId: 'a',
      currentText: 'A reply whose voice provider is down.',
      pending: false
    })

    expect(attempts).toHaveLength(3)
    expect(outcome.failedSpans).toBe(1)
    expect(alerts).toEqual([3])
  })

  it('does not start a clip again that failed after it was heard', async () => {
    const attempt = await createVoicePlaybackSink({
      playback: () => ({ source: 'read-aloud' }),
      play: (async (_text, options) => {
        options?.onFirstAudio?.()
        throw new Error('Playback stalled')
      }) as Play
    }).playSpan({ turnId: 'turn:A', seq: 0, text: 'A', charRange: { start: 0, end: 0 } })

    expect(attempt).toEqual({ outcome: 'failed', started: true })
  })

  it('does not keep the speaker from another chat', async () => {
    const played: string[] = []

    const broken = sinkOf(async () => {
      throw new Error('voice provider refused')
    })

    const other = sinkOf(async text => {
      played.push(text)

      return true
    })

    const clip = { seq: 0, charRange: { start: 0, end: 0 } }

    await broken.playSpan({ ...clip, turnId: 'turn:A', text: 'A' }).catch(() => undefined)
    void other.playSpan({ ...clip, turnId: 'turn:B', text: 'B' })
    await vi.advanceTimersByTimeAsync(10_000)

    expect(played).toEqual(['B'])
  })
})
