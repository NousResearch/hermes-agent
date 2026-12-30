// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'

import { openTalkOverTap, openUncancelled } from './voice-talk-over'

const originalUserAgent = Object.getOwnPropertyDescriptor(window.navigator, 'userAgent')
const originalMaxTouchPoints = Object.getOwnPropertyDescriptor(window.navigator, 'maxTouchPoints')

afterEach(() => {
  vi.unstubAllGlobals()
  Reflect.deleteProperty(window.navigator, 'mediaDevices')
  if (originalUserAgent) {
    Object.defineProperty(window.navigator, 'userAgent', originalUserAgent)
  } else {
    Reflect.deleteProperty(window.navigator, 'userAgent')
  }
  if (originalMaxTouchPoints) {
    Object.defineProperty(window.navigator, 'maxTouchPoints', originalMaxTouchPoints)
  } else {
    Reflect.deleteProperty(window.navigator, 'maxTouchPoints')
  }
})

it.each([
  ['iPadOS desktop Safari', 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Safari/605.1.15', 5],
  ['iOS Safari', 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Mobile/15E148 Safari/604.1', 5],
  ['macOS Safari', 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Safari/605.1.15', 0]
])('skips the second getUserMedia capture on %s so WebKit does not mute the active mic', async (_label, ua, touchPoints) => {
  const getUserMedia = vi.fn()
  Object.defineProperty(window.navigator, 'userAgent', { configurable: true, value: ua })
  Object.defineProperty(window.navigator, 'maxTouchPoints', { configurable: true, value: touchPoints })
  Object.defineProperty(window.navigator, 'mediaDevices', { configurable: true, value: { getUserMedia } })

  expect(await openUncancelled()).toBeNull()
  expect(getUserMedia).not.toHaveBeenCalled()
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
