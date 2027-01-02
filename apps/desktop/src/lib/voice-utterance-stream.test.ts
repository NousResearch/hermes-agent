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

it('a preview stream shows words but never supplies the transcript: the clip is transcribed', async () => {
  const partials: string[] = []
  const session = { cancel: vi.fn(), preview: true, pushAudio: vi.fn(), stop: vi.fn(async () => 'never used') }
  const open = vi.fn(
    async (_owner, _rate, onPartial?: (text: string) => void, _purpose?: string, _preview?: boolean) => {
      onPartial?.('hello there')

      return session
    }
  )

  const stream = startUtteranceStream({
    onPartial: text => partials.push(text),
    open,
    owner: { connectionId: null, profile: null },
    preview: true,
    sampleRate: 48_000
  })
  await Promise.resolve()

  expect(open.mock.calls[0]?.[4]).toBe(true)
  expect(stream.partial()).toBe('hello there')
  expect(await stream.finish()).toBeNull()
  expect(session.stop).not.toHaveBeenCalled()
  expect(partials).toEqual(['hello there'])
})

it('tells the host when the user ended the turn by hand', async () => {
  const session = { cancel: vi.fn(), pushAudio: vi.fn(), stop: vi.fn(async () => 'send my notes') }
  const stream = startUtteranceStream({
    open: async () => session,
    owner: { connectionId: null, profile: null },
    sampleRate: 48_000
  })

  expect(await stream.finish(undefined, true)).toBe('send my notes')
  expect(session.stop).toHaveBeenCalledWith(true)
})
