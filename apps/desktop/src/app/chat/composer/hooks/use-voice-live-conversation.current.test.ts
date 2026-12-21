// @vitest-environment jsdom
import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { VoiceLiveHandlers } from '@/lib/voice-live'
import { $notifications, clearNotifications } from '@/store/notifications'
import type { VoicePrompt, VoicePrompts } from '@/store/voice-prompts'

import { useVoiceLiveConversation } from './use-voice-live-conversation'

// A call the user hung up (or replaced with a newer call) can still deliver transcript and error
// callbacks while its data channel winds down: none of them may reach the conversation.

const transport = vi.hoisted(() => ({ handlers: [] as VoiceLiveHandlers[] }))

vi.mock('@/lib/voice-live', async importOriginal => {
  const actual = (await importOriginal()) as Record<string, unknown>

  return {
    ...actual,
    VoiceLiveSession: class {
      activeDelegationId: null | string = null
      close = vi.fn()
      connected = true
      instruct = vi.fn()
      progress = vi.fn()
      sessionId: null | string = null
      setMuted = vi.fn()
      speak = vi.fn()
      think = vi.fn()
      wrapUp = vi.fn()

      contextWindow = () => []

      constructor(handlers: VoiceLiveHandlers) {
        transport.handlers.push(handlers)
      }

      async start(): Promise<void> {}
    }
  }
})

function mountLive(onSubmit = vi.fn(), voicePrompts?: VoicePrompts) {
  return renderHook(() =>
    useVoiceLiveConversation({
      busy: false,
      consumePendingResponse: vi.fn(),
      enabled: true,
      onSubmit,
      pendingResponse: () => null,
      seedHistory: () => [],
      voicePrompts
    })
  )
}

function resetToasts() {
  clearNotifications()
  transport.handlers.length = 0
}

describe('Callbacks from a call that is no longer current', () => {
  beforeEach(resetToasts)
  afterEach(() => {
    cleanup()
    vi.useRealTimers()
  })

  const late = { endMs: 900, speaker: 'user' as const, startMs: 100, text: 'book a table', utterance: 1 }

  it('drops a late transcript and error after hang-up: no toast, no utterance timer', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
    const hook = mountLive()

    await act(async () => {
      await hook.result.current.start()
    })

    const handlers = transport.handlers.at(-1) as VoiceLiveHandlers

    await act(async () => {
      await hook.result.current.end()
    })

    const timers = vi.getTimerCount()

    act(() => {
      handlers.onTranscript?.(late)
      handlers.onError('stale vendor error', false)
    })

    expect(vi.getTimerCount()).toBe(timers)
    expect($notifications.get()).toEqual([])
  })

  it('drops the old call\'s callbacks once a replacement call has started, and keeps the new call\'s', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
    const hook = mountLive()

    await act(async () => {
      await hook.result.current.start()
    })

    const old = transport.handlers.at(-1) as VoiceLiveHandlers

    await act(async () => {
      await hook.result.current.end()
      await hook.result.current.start()
    })

    const current = transport.handlers.at(-1) as VoiceLiveHandlers
    expect(current).not.toBe(old)
    const timers = vi.getTimerCount()

    act(() => {
      old.onTranscript?.(late)
      old.onError('stale vendor error', false)
    })

    expect(vi.getTimerCount()).toBe(timers)
    expect($notifications.get()).toEqual([])

    act(() => {
      current.onTranscript?.(late)
      current.onError('fresh vendor error', false)
    })

    expect(vi.getTimerCount()).toBeGreaterThan(timers)
    expect($notifications.get().map(n => n.message)).toEqual(['fresh vendor error'])
  })

  it("never submits a spoken card answer that failed after its call ended into the next call", async () => {
    vi.useFakeTimers()
    const card: VoicePrompt = {
      choices: [],
      key: 'approval:req',
      kind: 'approval',
      question: 'Check the calendar?',
      sessionId: 'session'
    }
    const answering = Promise.withResolvers<boolean>()
    const onSubmit = vi.fn()
    const hook = mountLive(onSubmit, { answer: () => answering.promise, pending: () => card, speech: p => p.question })
    const ask = (handlers: VoiceLiveHandlers, utterance: number, text: string) =>
      handlers.onDelegation(`d${utterance}`, [{ endMs: 900, speaker: 'user', startMs: 100, text }], {
        action: 'ask',
        request: text,
        utterance
      })

    await act(async () => {
      await hook.result.current.start()
    })

    const callA = transport.handlers.at(-1) as VoiceLiveHandlers
    await act(async () => ask(callA, 1, 'Please check the calendar'))
    // The running turn blocks on the card: call A reads it aloud, and the user's "Yes" answers it.
    await act(async () => vi.advanceTimersByTimeAsync(3500))
    let pending: unknown
    act(() => {
      pending = ask(callA, 2, 'Yes')
    })

    await act(async () => {
      await hook.result.current.end()
      await hook.result.current.start()
    })
    await act(async () => {
      answering.resolve(false)
      await pending
    })

    expect(onSubmit.mock.calls.map(([prompt]) => prompt)).toEqual(['Please check the calendar'])
  })
})
