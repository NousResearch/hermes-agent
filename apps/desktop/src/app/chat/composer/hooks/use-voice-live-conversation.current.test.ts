// @vitest-environment jsdom
import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { VoiceLiveHandlers } from '@/lib/voice-live'
import { $notifications, clearNotifications } from '@/store/notifications'
import type { VoicePrompt, VoicePrompts } from '@/store/voice-prompts'

import { useVoiceLiveConversation } from './use-voice-live-conversation'

// A call the user hung up (or replaced with a newer call) can still deliver transcript and error
// callbacks while its data channel winds down: none of them may reach the conversation.

const transport = vi.hoisted(() => ({ handlers: [] as VoiceLiveHandlers[], spoken: [] as string[] }))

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
      speak = vi.fn((_delegationId: string, text: string) => {
        transport.spoken.push(text)
      })
      think = vi.fn()
      wrapUp = vi.fn()

      contextWindow = () => []
      // GPT-Live times fragments by when they were spoken: the call's clock is past every word heard.
      spokenClockNow = () => 1_000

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
  transport.spoken.length = 0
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
    // The old call's request fails only after the replacement call is up; the new call's own
    // request fails after the voice repeated its hand-off.
    const failing = Promise.withResolvers<void>()
    const failingNew = Promise.withResolvers<void>()
    const onSubmit = vi.fn().mockReturnValueOnce(failing.promise).mockReturnValueOnce(failingNew.promise)
    const hook = mountLive(onSubmit)

    await act(async () => {
      await hook.result.current.start()
    })

    const old = transport.handlers.at(-1) as VoiceLiveHandlers
    await act(async () => old.onDelegation('d1', [late], { action: 'ask', request: late.text, utterance: 1 }))

    await act(async () => {
      await hook.result.current.end()
      await hook.result.current.start()
    })

    const status = hook.result.current.status
    await act(async () => failing.reject(new Error('old agent unavailable')))
    // The new call's state is untouched. The failure itself is still reported (the request never
    // reached Hermes, even though its call has ended), so clear that toast before the checks below.
    expect(hook.result.current.status).toBe(status)
    clearNotifications()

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

    // The repeated hand-off of the request already sent is dropped (it sends nothing), so the
    // original send's failure is still the call's: its apology is spoken into the call.
    const ask = { action: 'ask' as const, request: 'check the calendar' }
    const asked = { ...late, text: 'check the calendar', utterance: 2 }
    await act(async () => current.onDelegation('d2', [asked], { ...ask, utterance: 2 }))
    await act(async () => current.onDelegation('d2-again', [asked, { ...asked, utterance: 3 }], { ...ask, utterance: 3 }))
    expect(onSubmit).toHaveBeenCalledTimes(2)
    await act(async () => failingNew.reject(new Error('new agent unavailable')))
    expect($notifications.get().map(n => n.message)).toEqual(['new agent unavailable', 'fresh vendor error'])
    expect(transport.spoken).toEqual(['Sorry, I could not reach Hermes for that request.'])
  })

  // Answered or not, the old call's "Yes" is never the next call's request, and the next call's
  // utterance numbers start fresh: the old call's pending answer cannot swallow them.
  it.each([false, true])("never submits a spoken card answer settling (answered: %s) after its call ended into the next call", async answered => {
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
    const hook = mountLive(onSubmit, {
      answer: () => answering.promise,
      pending: () => (transport.handlers.length === 1 ? card : null),
      speech: p => p.question
    })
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
      answering.resolve(answered)
      await pending
    })

    expect(onSubmit.mock.calls.map(([prompt]) => prompt)).toEqual(['Please check the calendar'])

    const callB = transport.handlers.at(-1) as VoiceLiveHandlers
    await act(async () => ask(callB, 1, 'Order coffee'))
    await act(async () => ask(callB, 2, 'Book a train'))
    expect(onSubmit.mock.calls.map(([prompt]) => prompt)).toEqual([
      'Please check the calendar',
      'Order coffee',
      'Book a train'
    ])
  })
})
