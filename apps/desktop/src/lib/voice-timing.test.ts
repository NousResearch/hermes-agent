import { afterEach, expect, it, vi } from 'vitest'

import { markVoiceTiming, voiceTimingRecords } from './voice-timing'

afterEach(() => {
  vi.restoreAllMocks()
})

it('keeps each stage at its first mark and logs one line per turn when playback ends', () => {
  const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined)
  const now = vi.spyOn(performance, 'now')

  now.mockReturnValue(1_000)
  markVoiceTiming('turn-a', 'speech_end')
  now.mockReturnValue(1_900)
  markVoiceTiming('turn-a', 'first_audio_play')
  now.mockReturnValue(5_000)
  markVoiceTiming('turn-a', 'first_audio_play')
  markVoiceTiming('turn-a', 'playback_end')
  markVoiceTiming('turn-a', 'playback_end')

  expect(warn.mock.calls).toEqual([
    ['[voice-timing] turn=turn-a speech_end=0ms first_audio_play=900ms playback_end=4000ms']
  ])
})

it('keeps only the most recent turns', () => {
  for (let index = 0; index < 50; index += 1) {
    markVoiceTiming(`ring-${index}`, 'submit')
  }

  const turns = voiceTimingRecords().map(record => record.turnId)

  expect(turns).toHaveLength(20)
  expect(turns.at(-1)).toBe('ring-49')
})
