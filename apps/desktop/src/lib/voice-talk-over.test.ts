// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'

import { openTalkOverTap } from './voice-talk-over'

afterEach(() => {
  vi.unstubAllGlobals()
  Reflect.deleteProperty(window.navigator, 'mediaDevices')
})

it('a talk-over tap whose audio setup fails releases its twin and reports no tap', async () => {
  const twinTrack = { getSettings: () => ({ echoCancellation: false }), stop: vi.fn() }
  const closed = vi.fn(() => Promise.resolve())
  Object.defineProperty(window.navigator, 'mediaDevices', {
    configurable: true,
    value: { getUserMedia: async () => ({ getAudioTracks: () => [twinTrack], getTracks: () => [twinTrack] }) }
  })
  vi.stubGlobal(
    'AudioContext',
    class {
      readonly sampleRate = 16_000
      close = closed
      createChannelMerger() {
        throw new Error('device gone')
      }
    }
  )

  const io = { muted: () => false, onTalkOver: () => undefined, voiceAudible: () => true }
  const tap = await openTalkOverTap({} as MediaStream, io)

  expect(tap).toBeNull()
  expect(twinTrack.stop).toHaveBeenCalled()
  expect(closed).toHaveBeenCalled()
})
