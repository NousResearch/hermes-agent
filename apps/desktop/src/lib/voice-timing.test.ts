import { afterEach, expect, it, vi } from 'vitest'

import {
  beginVoiceTurnTiming,
  createVoiceTurnClock,
  finishVoiceTurnTiming,
  markVoiceTiming,
  recentVoiceTurnTimings
} from './voice-timing'

afterEach(() => {
  vi.restoreAllMocks()
})

it('keeps each stage at its first mark and logs one line per turn, timed from the end of speech', () => {
  const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined)
  const clock = createVoiceTurnClock()
  const timing = beginVoiceTurnTiming()
  timing.holdMs = 600
  timing.stt = 'stream'

  markVoiceTiming(timing, 'speech_start', 100)
  markVoiceTiming(timing, 'speech_end', 1_000)
  markVoiceTiming(timing, 'endpoint', 1_600)
  markVoiceTiming(timing, 'stt_final', 1_900)
  clock.begin(timing)
  vi.spyOn(performance, 'now').mockReturnValue(1_901)
  clock.mark('submit')
  vi.spyOn(performance, 'now').mockReturnValue(2_500)
  clock.mark('first_text_delta')
  vi.spyOn(performance, 'now').mockReturnValue(2_900)
  clock.mark('first_audio_play')
  vi.spyOn(performance, 'now').mockReturnValue(5_000)
  clock.mark('first_audio_play')
  clock.mark('playback_end')
  clock.finish()
  clock.finish()

  expect(warn.mock.calls).toEqual([
    [
      `[voice-timing] turn=${timing.turn} stt=stream hold=600ms speech_end→submit=901ms speech_end→first_audio=1900ms ` +
        'speech_start=-900ms speech_end=0ms endpoint=600ms stt_final=900ms submit=901ms first_text_delta=1500ms ' +
        'first_audio_play=1900ms playback_end=4000ms'
    ]
  ])
})

it('logs the previous turn when the next one opens, and drops takes that never ended on speech', () => {
  const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined)
  const clock = createVoiceTurnClock()
  const idle = beginVoiceTurnTiming()

  finishVoiceTurnTiming(idle)

  const first = clock.begin()
  clock.mark('speech_end')
  clock.begin()

  expect(warn).toHaveBeenCalledTimes(1)
  expect(recentVoiceTurnTimings()).toContain(first)
  expect(recentVoiceTurnTimings()).not.toContain(idle)
})

it('keeps only the most recent turns', () => {
  vi.spyOn(console, 'warn').mockImplementation(() => undefined)

  for (let index = 0; index < 50; index += 1) {
    const timing = beginVoiceTurnTiming()
    markVoiceTiming(timing, 'speech_end')
    finishVoiceTurnTiming(timing)
  }

  expect(recentVoiceTurnTimings()).toHaveLength(32)
})
