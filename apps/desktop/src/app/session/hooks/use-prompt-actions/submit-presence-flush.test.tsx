import { act, cleanup } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { createClientSessionState } from '@/lib/chat-runtime'
import { $gateway } from '@/store/gateway'
import { startPresenceReporter } from '@/store/presence'
import { $activeSessionId, $selectedStoredSessionId } from '@/store/session'
import { $sessionStates, clearAllSessionStates } from '@/store/session-states'

import { actRender, Harness, type HarnessHandle, RUNTIME_SESSION_ID } from './index-test-utils'

describe('useSubmitPrompt pre-submit presence flush', () => {
  let stop: (() => void) | null = null

  afterEach(() => {
    stop?.()
    stop = null
    cleanup()
    clearAllSessionStates()
    $gateway.set(null)
    $activeSessionId.set(null)
    $selectedStoredSessionId.set(null)
    // Update the hash with replaceState so jsdom does not queue async hashchange timers
    // that leak across tests and race the real-timer retry assertions.
    window.history.replaceState(null, '', '/')
    delete (window as { hermesDesktop?: unknown }).hermesDesktop
    vi.restoreAllMocks()
  })

  it('emits client.activity synchronously before prompt.submit while bypassing async system.get IPC', async () => {
    const order: string[] = []
    vi.spyOn(window.document, 'hasFocus').mockReturnValue(true)
    const channel = {
      clientActivity: true,
      clientActivityConnection: true,
      connectionState: 'open',
      request: vi.fn(async (method: string, params: Record<string, unknown>) => {
        order.push(`${method}:${JSON.stringify(params.sessions)}:${String(params.idle_seconds)}`)

        return {}
      })
    }
    // Never-resolving system.get simulates a slow/in-flight IPC that must not block the pre-submit flush.
    window.hermesDesktop = {
      presence: {
        get: vi.fn(() => new Promise(() => undefined)),
        onChange: () => () => undefined
      }
    } as never
    $gateway.set(channel as never)
    window.history.replaceState(null, '', `/#/${RUNTIME_SESSION_ID}`)
    $selectedStoredSessionId.set(RUNTIME_SESSION_ID)
    $activeSessionId.set(RUNTIME_SESSION_ID)
    $sessionStates.set({ [RUNTIME_SESSION_ID]: createClientSessionState(RUNTIME_SESSION_ID) })
    stop = startPresenceReporter()

    const requestGateway = async <T,>(method: string, params?: Record<string, unknown>): Promise<T> => {
      order.push(method)

      return (
        method === 'prompt.submit'
          ? { session_id: RUNTIME_SESSION_ID, status: 'started', submission_id: params?.submission_id }
          : {}
      ) as T
    }

    let handle: HarnessHandle | null = null
    await actRender(
      <Harness onReady={h => (handle = h)} refreshSessions={async () => undefined} requestGateway={requestGateway} />
    )

    await act(async () => {
      await handle!.submitTextRaw('ping')
    })

    expect(order[0]).toBe(`client.activity:["${RUNTIME_SESSION_ID}"]:0`)
    expect(order[1]).toBe('prompt.submit')
  })

  it('does not flush presence for background queue drains (fromQueue)', async () => {
    const channel = {
      clientActivity: true,
      clientActivityConnection: true,
      connectionState: 'open',
      request: vi.fn(async () => ({}))
    }
    vi.spyOn(window.document, 'hasFocus').mockReturnValue(true)
    $gateway.set(channel as never)
    window.history.replaceState(null, '', `/#/${RUNTIME_SESSION_ID}`)
    $selectedStoredSessionId.set(RUNTIME_SESSION_ID)
    $activeSessionId.set(RUNTIME_SESSION_ID)
    $sessionStates.set({ [RUNTIME_SESSION_ID]: createClientSessionState(RUNTIME_SESSION_ID) })
    stop = startPresenceReporter()

    const requestGateway = async <T,>(method: string, params?: Record<string, unknown>): Promise<T> => {
      return (
        method === 'prompt.submit'
          ? { session_id: RUNTIME_SESSION_ID, status: 'started', submission_id: params?.submission_id }
          : {}
      ) as T
    }

    let handle: HarnessHandle | null = null
    await actRender(
      <Harness onReady={h => (handle = h)} refreshSessions={async () => undefined} requestGateway={requestGateway} />
    )

    await act(async () => {
      await handle!.submitTextRaw('queued', { fromQueue: true })
    })

    expect(channel.request).not.toHaveBeenCalled()
  })

  it('flushes presence only once across withSessionBusyRetry attempts', async () => {
    const channel = {
      clientActivity: true,
      clientActivityConnection: true,
      connectionState: 'open',
      request: vi.fn(async () => ({}))
    }
    const systemGet = vi.fn(() => new Promise(() => undefined))
    vi.spyOn(window.document, 'hasFocus').mockReturnValue(true)
    window.hermesDesktop = {
      presence: {
        get: systemGet,
        onChange: () => () => undefined
      }
    } as never
    $gateway.set(channel as never)
    window.history.replaceState(null, '', `/#/${RUNTIME_SESSION_ID}`)
    $selectedStoredSessionId.set(RUNTIME_SESSION_ID)
    $activeSessionId.set(RUNTIME_SESSION_ID)
    $sessionStates.set({ [RUNTIME_SESSION_ID]: createClientSessionState(RUNTIME_SESSION_ID) })
    stop = startPresenceReporter()

    let submitAttempts = 0
    const requestGateway = async <T,>(method: string, params?: Record<string, unknown>): Promise<T> => {
      if (method === 'prompt.submit') {
        submitAttempts += 1

        if (submitAttempts < 3) {
          throw new Error('session_busy')
        }

        return { session_id: RUNTIME_SESSION_ID, status: 'started', submission_id: params?.submission_id } as T
      }

      return {} as T
    }

    let handle: HarnessHandle | null = null
    await actRender(
      <Harness onReady={h => (handle = h)} refreshSessions={async () => undefined} requestGateway={requestGateway} />
    )

    const { windowPresenceReporter } = await import('@/store/presence')
    const flushSpy = vi.spyOn(windowPresenceReporter()!, 'flush')
    const getsBeforeSubmit = systemGet.mock.calls.length

    await act(async () => {
      await handle!.submitTextRaw('retry me')
    })

    expect(submitAttempts).toBe(3)
    expect(flushSpy).toHaveBeenCalledTimes(1)
    expect(channel.request).toHaveBeenCalledTimes(1)
    expect(systemGet.mock.calls.length).toBe(getsBeforeSubmit + 1)
  })
})
