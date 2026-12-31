// @vitest-environment jsdom
import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { VoiceLiveHandlers } from '@/lib/voice-live'

import { useVoiceLiveConversation } from './use-voice-live-conversation'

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

// Recorded live (v1.0.4 sign-off, gpt-live barge2): at call start GPT-Live voiced a monologue of
// its own ("Hey there. I sent a friend request to somebody on Facebook… What could have happened to
// that friend request?") and opened a delegation for it before the user said a word. The hand-off
// had no user words, so the turn fell back to the transcript tail and Hermes answered a user row
// reading "Voice assistant: Hey there. I sent a friend request…".
describe('GPT-Live hand-off with no user words', () => {
  beforeEach(() => {
    transport.handlers.length = 0
  })
  afterEach(cleanup)

  it("files only the user's own words: a hand-off for the voice's own monologue never becomes a turn", async () => {
    const onSubmit = vi.fn()
    const hook = renderHook(() =>
      useVoiceLiveConversation({
        busy: false,
        consumePendingResponse: vi.fn(),
        enabled: true,
        mode: 'gpt-live',
        onSubmit,
        pendingResponse: () => null,
        seedHistory: () => []
      })
    )

    await act(async () => {
      await hook.result.current.start()
    })

    const handlers = transport.handlers.at(-1) as VoiceLiveHandlers
    const monologue = {
      endMs: 7_000,
      speaker: 'assistant' as const,
      startMs: 0,
      text: 'Hey there. I sent a friend request to somebody on Facebook. What could have happened to that friend request?'
    }

    await act(async () => {
      handlers.onDelegation('item_own', [monologue])
    })

    expect(onSubmit).not.toHaveBeenCalled()

    const asked = {
      endMs: 9_000,
      speaker: 'user' as const,
      startMs: 7_500,
      text: "What's the weather like in Tokyo right now?"
    }

    await act(async () => {
      handlers.onDelegation('item_user', [monologue, asked])
    })

    expect(onSubmit).toHaveBeenCalledOnce()
    expect(onSubmit.mock.calls[0][0]).toBe("What's the weather like in Tokyo right now?")
  })
})
