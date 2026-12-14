// @vitest-environment jsdom
// The call strip's waveform is optional: a graph that cannot be built never fails the call, and the
// context it opened is closed.
import { afterEach, describe, expect, it, vi } from 'vitest'

import { openMicLevelTap } from './voice-mic-level-tap'

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('mic level tap', () => {
  it('returns null and closes its context when the graph setup throws', () => {
    const close = vi.fn(async () => undefined)

    class BrokenContext {
      state = 'running'
      close = close
      createMediaStreamSource() {
        throw new DOMException('no audio track', 'InvalidStateError')
      }
    }

    vi.stubGlobal('AudioContext', BrokenContext)

    expect(openMicLevelTap({} as MediaStream, () => undefined)).toBeNull()
    expect(close).toHaveBeenCalledTimes(1)
  })
})
