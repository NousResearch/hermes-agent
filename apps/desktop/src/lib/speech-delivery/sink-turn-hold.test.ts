import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { clearPlaybackPause, pauseVoicePlayback, resumeVoicePlayback } from '@/lib/voice-playback-output'

import { clearHeldTurnForTests, createVoicePlaybackSink, type VoiceSinkOptions } from './sink'
import type { SinkSpan } from './types'

const span = (turnId: string, seq: number): SinkSpan => ({
  turnId,
  seq,
  text: `${turnId} clip ${seq}`,
  charRange: { start: 0, end: 0 }
})

describe('sink turn hold', () => {
  const played: string[] = []

  const pane = () =>
    createVoicePlaybackSink({
      playback: () => ({ source: 'read-aloud' }),
      play: (async (text: string) => {
        played.push(text)

        return true
      }) as unknown as NonNullable<VoiceSinkOptions['play']>
    })

  beforeEach(() => {
    vi.useFakeTimers()
    played.length = 0
    clearHeldTurnForTests()
  })

  afterEach(() => {
    vi.useRealTimers()
  })

  it("a second chat's turn waits while the first turn is still speaking", async () => {
    const a = pane()
    const b = pane()

    await a.playSpan(span('turn:A', 0))

    const bFirst = b.playSpan(span('turn:B', 0))
    await vi.advanceTimersByTimeAsync(1_000)
    await a.playSpan(span('turn:A', 1))

    expect(played).toEqual(['turn:A clip 0', 'turn:A clip 1'])

    // A has no next clip: once its hold lapses, B speaks.
    await vi.advanceTimersByTimeAsync(7_000)
    await bFirst

    expect(played).toEqual(['turn:A clip 0', 'turn:A clip 1', 'turn:B clip 0'])
  })

  it('a turn that changes id is not held up by its own hold', async () => {
    const a = pane()

    await a.playSpan(span('turn:live-x', 9))
    a.rebindTurn?.('turn:live-x', 'turn:uid-x')

    const next = a.playSpan(span('turn:uid-x', 10))
    await vi.advanceTimersByTimeAsync(10)
    await next

    expect(played).toEqual(['turn:live-x clip 9', 'turn:uid-x clip 10'])
  })

  it('a new clip waits while playback is paused and plays on Resume', async () => {
    const a = pane()

    pauseVoicePlayback()
    const clip = a.playSpan(span('turn:A', 0))
    await vi.advanceTimersByTimeAsync(5_000)

    expect(played).toEqual([])

    resumeVoicePlayback()
    await vi.advanceTimersByTimeAsync(250)
    await clip

    expect(played).toEqual(['turn:A clip 0'])
    clearPlaybackPause()
  })

  it("a turn's last clip of a finished reply hands the speaker over at once", async () => {
    const a = pane()
    const b = pane()

    await a.playSpan({ ...span('turn:A', 0), last: true })

    const next = b.playSpan(span('turn:B', 0))
    await vi.advanceTimersByTimeAsync(300)

    expect(played).toEqual(['turn:A clip 0', 'turn:B clip 0'])
    await next
  })

  it('the same turn is never held up by its own hold', async () => {
    const a = pane()

    await a.playSpan(span('turn:A', 0))
    await a.playSpan(span('turn:A', 1))

    expect(played).toEqual(['turn:A clip 0', 'turn:A clip 1'])
  })
})
