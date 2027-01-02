// @vitest-environment jsdom
// In a browser every clip plays through the one context a tap unlocked: ending a clip or pausing must
// neither close it nor let the next clip start it again.
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import {
  clearPlaybackPause,
  closePlaybackContext,
  createPcmScheduler,
  openPlaybackContext,
  pauseVoicePlayback,
  playbackInput,
  resumeVoicePlayback
} from './voice-playback-output'
import { forgetUnlockedSoundForTests, sharedSpeechContext } from './voice-sound-gate'

vi.mock('@/lib/platform', async original => ({ ...(await original<object>()), isBrowserHostedDesktop: () => true }))

class PageContext {
  currentTime = 0
  destination = {}
  sampleRate = 48_000
  state = 'running'
  close = vi.fn(async () => undefined)
  resume = vi.fn(async () => void (this.state = 'running'))
  suspend = vi.fn(async () => void (this.state = 'suspended'))
}

beforeEach(() => {
  forgetUnlockedSoundForTests()
  vi.stubGlobal('AudioContext', PageContext)
})

afterEach(() => {
  clearPlaybackPause()
  vi.unstubAllGlobals()
})

it('every clip shares one context, which outlives them all', () => {
  const first = openPlaybackContext(24_000)!
  createPcmScheduler(first, 24_000).close()
  closePlaybackContext(first)

  expect(openPlaybackContext(16_000)).toBe(first)
  expect(first.close).not.toHaveBeenCalled()
})

it('a clip that starts while paused waits for Resume in the shared context', async () => {
  const context = openPlaybackContext(24_000)!
  pauseVoicePlayback()
  await vi.waitFor(() => expect(context.state).toBe('suspended'))

  // Asking for the shared context resumes it; joining the output layer pauses it again.
  playbackInput(sharedSpeechContext())
  openPlaybackContext(24_000)
  await new Promise(resolve => setTimeout(resolve))
  expect(context.state).toBe('suspended')

  resumeVoicePlayback()
  await vi.waitFor(() => expect(context.state).toBe('running'))
})
