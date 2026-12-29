// @vitest-environment jsdom
import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { VoiceLiveHandlers } from '@/lib/voice-live'

import { useVoiceLiveConversation } from './use-voice-live-conversation'

// A live call with a quiet limit (one the wake phrase started) hangs up once nobody has spoken for
// that long: it is a paid vendor session with an open microphone. A call without one (the call
// button) stays up (#159337).

const QUIET_LIMIT_MS = 30_000

const transport = vi.hoisted(() => ({
  closes: [] as ReturnType<typeof vi.fn>[],
  // How long the vendor session takes to come up.
  connectMs: 0,
  handlers: [] as VoiceLiveHandlers[]
}))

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
        transport.closes.push(this.close)
      }

      async start(): Promise<void> {
        if (transport.connectMs) {
          await new Promise(resolve => setTimeout(resolve, transport.connectMs))
        }
      }
    }
  }
})

vi.mock('@/store/notifications', () => ({ notify: vi.fn(), notifyError: vi.fn() }))

async function openCall(
  quietLimitMs: null | number,
  onSubmit: () => Promise<void> | void = () => undefined,
  connected = true
) {
  const onQuietEnd = vi.fn()

  const hook = renderHook(
    ({ busy }) =>
      useVoiceLiveConversation({
        busy,
        consumePendingResponse: vi.fn(),
        enabled: true,
        onQuietEnd,
        onSubmit,
        pendingResponse: () => null,
        quietLimitMs,
        seedHistory: () => []
      }),
    { initialProps: { busy: false } }
  )

  await act(async () => {
    const started = hook.result.current.start()

    if (connected) {
      await started
    }
  })

  return {
    handlers: transport.handlers.at(-1) as VoiceLiveHandlers,
    hook,
    hungUp: () => (transport.closes.at(-1)?.mock.calls.length ?? 0) > 0,
    onQuietEnd
  }
}

const pass = (ms: number) => act(() => void vi.advanceTimersByTime(ms))

/** Like `pass` for a call with work in flight: second by second, so each status change is rendered
 *  when it happens. */
async function advance(ms: number) {
  for (let passed = 0; passed < ms; passed += 1_000) {
    await act(async () => void (await vi.advanceTimersByTimeAsync(1_000)))
  }
}

describe('useVoiceLiveConversation quiet limit', () => {
  beforeEach(() => {
    vi.useFakeTimers()
  })

  afterEach(() => {
    cleanup()
    vi.useRealTimers()
    transport.handlers.length = 0
    transport.closes.length = 0
    transport.connectMs = 0
  })

  it('hangs up once nobody has spoken for the limit', async () => {
    const call = await openCall(QUIET_LIMIT_MS)

    expect(call.hook.result.current.status).toBe('listening')
    pass(29_000)
    expect(call.onQuietEnd).not.toHaveBeenCalled()
    expect(call.hungUp()).toBe(false)

    pass(2_000)

    expect(call.onQuietEnd).toHaveBeenCalledTimes(1)
    expect(call.hungUp()).toBe(true)
    expect(call.hook.result.current.status).toBe('idle')
  })

  it('never hangs up a call without a limit on silence', async () => {
    const call = await openCall(null)

    pass(600_000)

    expect(call.onQuietEnd).not.toHaveBeenCalled()
    expect(call.hungUp()).toBe(false)
  })

  it("starts the count over at the user's words", async () => {
    const call = await openCall(QUIET_LIMIT_MS)

    pass(20_000)
    act(() => call.handlers.onTranscript?.({ endMs: 20_500, speaker: 'user', startMs: 20_000, text: 'hello there' }))
    pass(29_000)
    expect(call.onQuietEnd).not.toHaveBeenCalled()

    pass(2_000)

    expect(call.onQuietEnd).toHaveBeenCalledTimes(1)
  })

  it('does not hang up while the user is talking', async () => {
    const call = await openCall(QUIET_LIMIT_MS)

    pass(20_000)
    act(() => call.handlers.onUserSpeaking?.(true))
    pass(45_000)
    expect(call.onQuietEnd).not.toHaveBeenCalled()

    act(() => call.handlers.onUserSpeaking?.(false))
    pass(29_000)
    expect(call.onQuietEnd).not.toHaveBeenCalled()
    pass(2_000)

    expect(call.onQuietEnd).toHaveBeenCalledTimes(1)
  })

  it('does not count the time the voice talks', async () => {
    const call = await openCall(QUIET_LIMIT_MS)

    pass(20_000)
    act(() => call.handlers.onSpeakingChange?.(true))
    pass(90_000)
    expect(call.onQuietEnd).not.toHaveBeenCalled()

    act(() => call.handlers.onSpeakingChange?.(false))
    pass(29_000)
    expect(call.onQuietEnd).not.toHaveBeenCalled()
    pass(2_000)

    expect(call.onQuietEnd).toHaveBeenCalledTimes(1)
  })

  it('does not count the time Hermes works', async () => {
    const call = await openCall(QUIET_LIMIT_MS)

    pass(20_000)
    call.hook.rerender({ busy: true })
    pass(90_000)
    expect(call.onQuietEnd).not.toHaveBeenCalled()

    call.hook.rerender({ busy: false })
    pass(29_000)
    expect(call.onQuietEnd).not.toHaveBeenCalled()
    pass(2_000)

    expect(call.onQuietEnd).toHaveBeenCalledTimes(1)
  })

  it('does not count the time a request waits for Hermes to take it', async () => {
    const call = await openCall(QUIET_LIMIT_MS, () => new Promise<void>(() => {}))

    pass(20_000)
    act(() => {
      void call.handlers.onDelegation('d1', [
        { endMs: 20_500, speaker: 'user', startMs: 20_000, text: 'Check the build.' }
      ])
    })
    await advance(5_000)
    expect(call.hook.result.current.status).toBe('thinking')

    // Hermes never took it: the call is the user's again after the wait, and counts from there.
    await advance(26_000)
    expect(call.hook.result.current.status).toBe('listening')
    expect(call.onQuietEnd).not.toHaveBeenCalled()

    await advance(20_000)

    expect(call.onQuietEnd).toHaveBeenCalledTimes(1)
  })

  it('does not count the time the call takes to come up', async () => {
    transport.connectMs = 40_000
    const call = await openCall(QUIET_LIMIT_MS, undefined, false)

    await advance(35_000)
    expect(call.hook.result.current.status).toBe('thinking')
    expect(call.onQuietEnd).not.toHaveBeenCalled()

    await advance(5_000)
    expect(call.hook.result.current.status).toBe('listening')
    await advance(29_000)
    expect(call.onQuietEnd).not.toHaveBeenCalled()
    await advance(2_000)

    expect(call.onQuietEnd).toHaveBeenCalledTimes(1)
  })

  it('does not count the time the call is muted', async () => {
    const call = await openCall(QUIET_LIMIT_MS)

    pass(20_000)
    act(() => call.hook.result.current.toggleMute())
    pass(90_000)

    expect(call.onQuietEnd).not.toHaveBeenCalled()
  })
})
