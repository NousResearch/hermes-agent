// @vitest-environment jsdom
import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { VoiceLiveHandlers } from '@/lib/voice-live'
import { $notifications, clearNotifications } from '@/store/notifications'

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

function mountLive() {
  return renderHook(() =>
    useVoiceLiveConversation({
      busy: false,
      consumePendingResponse: vi.fn(),
      enabled: true,
      onSubmit: vi.fn(),
      pendingResponse: () => null,
      seedHistory: () => []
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
})
