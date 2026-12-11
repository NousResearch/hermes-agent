// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'

import { startUtteranceStream } from './voice-utterance-stream'

afterEach(() => {
  vi.useRealTimers()
})

it('gives up on a final transcript that does not arrive in time, so the clip can be transcribed', async () => {
  vi.useFakeTimers()
  const session = { cancel: vi.fn(), pushAudio: vi.fn(), stop: () => new Promise<string>(() => undefined) }
  const stream = startUtteranceStream({
    open: async () => session,
    owner: { connectionId: null, profile: null },
    sampleRate: 48_000
  })

  const result = stream.finish(1_500)
  await vi.advanceTimersByTimeAsync(1_499)
  let settled = false
  void result.then(() => {
    settled = true
  })
  await Promise.resolve()
  expect(settled).toBe(false)
  await vi.advanceTimersByTimeAsync(1)

  expect(await result).toBeNull()
  expect(session.cancel).toHaveBeenCalledOnce()
})
