// @vitest-environment jsdom
import { act, cleanup, renderHook } from '@testing-library/react'
import { createElement, type ReactNode, StrictMode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { VoiceLiveHandlers } from '@/lib/voice-live'
import { $notifications, clearNotifications } from '@/store/notifications'

import { useVoiceLiveConversation } from './use-voice-live-conversation'

const transport = vi.hoisted(() => ({
  handlers: [] as VoiceLiveHandlers[],
  rejectStart: null as ((error: unknown) => void) | null,
  sessions: [] as {
    setMuted: ReturnType<typeof vi.fn>
    stopTurn: ReturnType<typeof vi.fn>
  }[],
  startGate: false
}))

vi.mock('@/lib/voice-live', async importOriginal => {
  const actual = (await importOriginal()) as Record<string, unknown>

  return {
    ...actual,
    VoiceLiveSession: class {
      close = vi.fn()
      instruct = vi.fn()
      setMuted = vi.fn()
      speak = vi.fn()
      stopTurn = vi.fn()
      think = vi.fn()

      constructor(handlers: VoiceLiveHandlers) {
        transport.handlers.push(handlers)
        transport.sessions.push(this)
      }

      async start(): Promise<void> {
        if (transport.startGate) {
          await new Promise<void>((_, reject) => {
            transport.rejectStart = reject
          })
        }
      }
    }
  }
})

function mountLive(onFatalError = vi.fn(), wrapper?: ({ children }: { children: ReactNode }) => ReactNode) {
  return renderHook(
    () =>
      useVoiceLiveConversation({
        busy: false,
        consumePendingResponse: vi.fn(),
        enabled: true,
        engine: 'gpt-live',
        onFatalError,
        onSubmit: vi.fn(),
        pendingResponse: () => null,
        seedHistory: () => []
      }),
    { wrapper }
  )
}

async function openSession(onFatalError = vi.fn(), wrapper?: ({ children }: { children: ReactNode }) => ReactNode) {
  const hook = mountLive(onFatalError, wrapper)

  await act(async () => {
    await hook.result.current.start()
  })

  return { handlers: transport.handlers.at(-1) as VoiceLiveHandlers, hook, session: transport.sessions.at(-1)! }
}

beforeEach(() => {
  clearNotifications()
  transport.handlers.length = 0
  transport.sessions.length = 0
  transport.rejectStart = null
  transport.startGate = false
})

afterEach(cleanup)

describe('Voice-live terminal notifications', () => {
  it('shows one toast and one onFatalError for a fatal error followed by its close', async () => {
    const onFatalError = vi.fn()
    const { handlers } = await openSession(onFatalError)

    act(() => {
      handlers.onError('boom', true)
      handlers.onClosed('error', 3)
    })

    expect($notifications.get()).toHaveLength(1)
    expect($notifications.get()[0].kind).toBe('error')
    expect(onFatalError).toHaveBeenCalledTimes(1)
  })

  it('shows one warning toast and one onFatalError for a close alone', async () => {
    const onFatalError = vi.fn()
    const { handlers } = await openSession(onFatalError)

    act(() => {
      handlers.onClosed('connection_lost', 3)
    })

    expect($notifications.get()).toHaveLength(1)
    expect($notifications.get()[0].kind).toBe('warning')
    expect(onFatalError).toHaveBeenCalledTimes(1)
  })

  it('does not add a second toast or onFatalError when the pending start rejects after the close', async () => {
    transport.startGate = true
    const onFatalError = vi.fn()
    const hook = mountLive(onFatalError)
    let pending!: Promise<void>

    await act(async () => {
      pending = hook.result.current.start()
      await Promise.resolve()
    })

    const handlers = transport.handlers.at(-1) as VoiceLiveHandlers

    await act(async () => {
      handlers.onClosed('connection_lost', 1)
      transport.rejectStart?.(new Error('socket gone'))
      await pending
    })

    expect($notifications.get()).toHaveLength(1)
    expect(onFatalError).toHaveBeenCalledTimes(1)
  })

  it('shows one toast and one onFatalError when the pending start rejects with no close', async () => {
    transport.startGate = true
    const onFatalError = vi.fn()
    const hook = mountLive(onFatalError)
    let pending!: Promise<void>

    await act(async () => {
      pending = hook.result.current.start()
      await Promise.resolve()
    })

    await act(async () => {
      transport.rejectStart?.(new Error('socket gone'))
      await pending
    })

    expect($notifications.get()).toHaveLength(1)
    expect(onFatalError).toHaveBeenCalledTimes(1)
  })
})

describe('Voice-live mute and stop-turn transport calls', () => {
  const strict = ({ children }: { children: ReactNode }) => createElement(StrictMode, null, children)

  it('calls the transport setMuted once per toggle under StrictMode', async () => {
    const { hook, session } = await openSession(vi.fn(), strict)

    act(() => {
      hook.result.current.toggleMute()
    })

    expect(session.setMuted).toHaveBeenCalledTimes(1)
    expect(session.setMuted).toHaveBeenLastCalledWith(true)
    expect(hook.result.current.muted).toBe(true)

    act(() => {
      hook.result.current.toggleMute()
    })

    expect(session.setMuted).toHaveBeenCalledTimes(2)
    expect(session.setMuted).toHaveBeenLastCalledWith(false)
    expect(hook.result.current.muted).toBe(false)
  })

  it('contains a throwing transport setMuted', async () => {
    const { hook, session } = await openSession()
    session.setMuted.mockImplementation(() => {
      throw new Error('socket closed')
    })

    expect(() =>
      act(() => {
        hook.result.current.toggleMute()
      })
    ).not.toThrow()
    expect(hook.result.current.muted).toBe(true)
  })

  it('contains a throwing transport stopTurn', async () => {
    const { hook, session } = await openSession()
    session.stopTurn.mockImplementation(() => {
      throw new Error('socket closed')
    })

    expect(() =>
      act(() => {
        hook.result.current.stopTurn()
      })
    ).not.toThrow()
    expect(session.stopTurn).toHaveBeenCalledTimes(1)
  })
})
