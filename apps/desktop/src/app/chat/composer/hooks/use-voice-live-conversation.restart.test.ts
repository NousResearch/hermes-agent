// @vitest-environment jsdom
import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import type { LiveHistoryMessage, VoiceLiveHandlers } from '@/lib/voice-live'

import { useVoiceLiveConversation } from './use-voice-live-conversation'

interface FakeSession {
  close: ReturnType<typeof vi.fn>
  handlers: VoiceLiveHandlers
  seed: LiveHistoryMessage[]
  started: PromiseWithResolvers<void>
}

const transport = vi.hoisted(() => ({ sessions: [] as FakeSession[] }))

vi.mock('@/lib/voice-live', async importOriginal => ({
  ...((await importOriginal()) as Record<string, unknown>),
  VoiceLiveSession: class {
    activeDelegationId: null | string = null
    close = vi.fn()
    connected = true
    instruct = vi.fn()
    progress = vi.fn()
    seed: LiveHistoryMessage[] = []
    sessionId: null | string = null
    setMuted = vi.fn()
    speak = vi.fn()
    started = Promise.withResolvers<void>()
    think = vi.fn()
    wrapUp = vi.fn()

    contextWindow = () => []

    constructor(readonly handlers: VoiceLiveHandlers) {
      transport.sessions.push(this)
    }

    start(seed: LiveHistoryMessage[]): Promise<void> {
      this.seed = seed

      return this.started.promise
    }
  }
}))

afterEach(() => {
  cleanup()
  transport.sessions.length = 0
})

it('a start still in flight when the chat switches closes, and the next call binds only to the new chat', async () => {
  const chat = (text: string) => ({
    onSubmit: vi.fn(),
    seed: [{ content: [{ text, type: 'input_text' }], role: 'user', type: 'message' }] satisfies LiveHistoryMessage[]
  })

  const a = chat('from chat A')
  const b = chat('from chat B')

  const hook = renderHook(
    ({ current }) =>
      useVoiceLiveConversation({
        busy: false,
        consumePendingResponse: vi.fn(),
        enabled: true,
        onSubmit: current.onSubmit,
        pendingResponse: () => null,
        seedHistory: () => current.seed
      }),
    { initialProps: { current: a } }
  )

  let startA: Promise<void> | undefined
  let startB: Promise<void> | undefined
  await act(async () => {
    startA = hook.result.current.start() as Promise<void>
  })
  await act(async () => {
    await hook.result.current.end()
  })
  hook.rerender({ current: b })
  await act(async () => {
    startB = hook.result.current.start() as Promise<void>
  })

  const [first, second] = transport.sessions
  expect(transport.sessions).toHaveLength(2)

  // The old connection lands last, after the new call is already up.
  await act(async () => {
    second.started.resolve()
    await startB
    first.started.resolve()
    await startA
  })

  expect(first.close).toHaveBeenCalled()
  expect(second.close).not.toHaveBeenCalled()
  expect(second.seed).toEqual(b.seed)

  const said = (text: string) => [{ endMs: 1, speaker: 'user' as const, startMs: 0, text }]
  act(() => void first.handlers.onDelegation('old', said('late words from the old call')))
  expect(a.onSubmit).not.toHaveBeenCalled()
  expect(b.onSubmit).not.toHaveBeenCalled()

  act(() => void second.handlers.onDelegation('new', said('check the weather')))
  expect(a.onSubmit).not.toHaveBeenCalled()
  expect(b.onSubmit).toHaveBeenCalledTimes(1)
})
