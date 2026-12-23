import { afterEach, expect, it, vi } from 'vitest'

import { audioTrace, setVoiceAudioDebug } from './voice-playback-trace'

afterEach(() => {
  setVoiceAudioDebug(false)
  vi.restoreAllMocks()
})

it('writes nothing until the trace is switched on', () => {
  const error = vi.spyOn(console, 'error').mockImplementation(() => {})

  audioTrace('audio:play', 'hash=1')
  expect(error).not.toHaveBeenCalled()

  setVoiceAudioDebug(true)
  audioTrace('audio:play', 'hash=1')
  expect(error).toHaveBeenCalledTimes(1)
})
