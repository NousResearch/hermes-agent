import { describe, expect, it, vi } from 'vitest'

import { stopVoicePlayback } from '@/lib/voice-playback'
import { describeUtterance } from '@/lib/voice-playback-trace'

import { createVoicePlaybackSink, type VoiceSinkOptions } from './sink'

describe('sink', () => {
  const TURN_ID = 'turn:session-abc:42'

  type PlayArgs = [string, { messageId?: null | string; source?: null | string; utterance?: null | string }]

  function makeSink(impl: () => Promise<boolean>) {
    const play = vi.fn(impl)

    const sink = createVoicePlaybackSink({
      playback: () => ({ source: 'read-aloud' }),
      play: play as unknown as NonNullable<VoiceSinkOptions['play']>
    })

    return { play, sink }
  }

  describe('createVoicePlaybackSink', () => {
    it('forwards the SinkSpan TurnId so the audio event is attributable', async () => {
      const { play, sink } = makeSink(async () => true)

      const attempt = await sink.playSpan({
        charRange: { end: 15, start: 0 },
        seq: 0,
        text: 'the reply text',
        turnId: TURN_ID
      })

      expect(attempt).toEqual({ outcome: 'ended', started: true })
      expect(play).toHaveBeenCalledTimes(1)

      const [text, options] = play.mock.calls[0] as unknown as PlayArgs

      expect(text).toBe('the reply text')
      expect(describeUtterance(options)).toBe(`read-aloud/-/u=${TURN_ID}`)
      expect(describeUtterance(options)).not.toContain('u=-')
    })

    it('reports a refused/blocked play as a clean no-start miss', async () => {
      const { sink } = makeSink(async () => false)

      const attempt = await sink.playSpan({ charRange: { end: 1, start: 0 }, seq: 0, text: 'x', turnId: TURN_ID })

      expect(attempt).toEqual({ outcome: 'failed', started: false })
    })

    it('reads the playback owner at PLAY time, so a session switch speaks with the new profile', async () => {
      const owner = { connectionId: 'local', profile: 'default' }
      const play = vi.fn(async () => true)

      const sink = createVoicePlaybackSink({
        playback: () => ({ ...owner, source: 'read-aloud' }),
        play: play as unknown as NonNullable<VoiceSinkOptions['play']>
      })

      owner.profile = 'coding-specialist' // the main pane switched to a Bot's session
      await sink.playSpan({ charRange: { end: 1, start: 0 }, seq: 0, text: 'x', turnId: TURN_ID })

      expect((play.mock.calls[0] as unknown as [string, { profile?: string }])[1].profile).toBe('coding-specialist')
    })

    it('reports a clip stopped from outside the turn as INTERRUPTED, not a synthesis miss', async () => {
      // Another lane stops playback before the clip emitted any PCM.
      const { sink } = makeSink(async () => {
        stopVoicePlayback('test:other-lane')

        return false
      })

      const attempt = await sink.playSpan({ charRange: { end: 1, start: 0 }, seq: 0, text: 'x', turnId: TURN_ID })

      expect(attempt).toEqual({ outcome: 'interrupted', started: false })
    })

    it('a clip cut short from outside is INTERRUPTED even though it had started', async () => {
      const { sink } = makeSink(async () => {
        stopVoicePlayback('test:other-lane')

        return true // playSpeechText reports a barged, started clip as played
      })

      const attempt = await sink.playSpan({ charRange: { end: 1, start: 0 }, seq: 0, text: 'x', turnId: TURN_ID })

      expect(attempt).toEqual({ outcome: 'interrupted', started: true })
    })
  })
})
