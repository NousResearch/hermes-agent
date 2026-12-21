// @vitest-environment jsdom
import { act, cleanup, render, renderHook } from '@testing-library/react'
import type { MutableRefObject } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { useChatConnectionStatus } from '@/app/chat/connection-status'
import { $resumeExhaustedSessionId, setGatewayState } from '@/store/session'

import { singleFlightSessionResume } from './use-prompt-actions/single-flight-resume'
import { MAX_RESUME_STALL_ATTEMPTS, resumeStallDelayMs } from './use-resume-reattach'
import { useRouteResume } from './use-route-resume'

const reconnectGateway = vi.hoisted(() => vi.fn(async () => undefined))

vi.mock('@/store/gateway-reconnect', () => ({ reconnectGateway }))
vi.mock('@/store/session-states', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  markSelectionRestore: vi.fn()
}))

type Props = Parameters<typeof useRouteResume>[0]

function Harness(props: Props) {
  useRouteResume(props)

  return null
}

beforeEach(() => setGatewayState('open'))

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  reconnectGateway.mockClear()
  $resumeExhaustedSessionId.set(null)
  setGatewayState('open')
})

/**
 * A painted chat whose resume never answers while its socket stays healthy
 * (another chat on the same machine keeps working) used to sit on "Updates
 * and sending paused" until the 120 s request timeout, and its Retry reset the
 * whole window's socket.
 */
describe('a chat whose resume stalls on a healthy socket', () => {
  it('Retry re-attaches only this chat while the machine is open, and reconnects only a dead one', () => {
    const onRetryResume = vi.fn()

    const args = {
      connectionId: null,
      hasPaintedTranscript: true,
      isPrimary: true,
      onRetryResume,
      ownerConnectionId: null,
      profile: null,
      resumeError: undefined,
      resumeId: 'stored-1',
      resumePending: true
    }

    const { result } = renderHook(() => useChatConnectionStatus(args))
    act(() => {
      result.current.retry()
    })

    expect(onRetryResume).toHaveBeenCalledWith('stored-1')
    expect(reconnectGateway).not.toHaveBeenCalled()

    act(() => {
      setGatewayState('closed')
    })
    act(() => {
      result.current.retry()
    })

    expect(reconnectGateway).toHaveBeenCalledTimes(1)
  })

  it('re-attaches this chat on a fresh flight after a stall, never sends, and ends in a reportable state', () => {
    vi.useFakeTimers()
    const resumeSession = vi.fn(async () => undefined)
    const activeSessionIdRef: MutableRefObject<null | string> = { current: null }

    const props: Props = {
      activeSessionId: null,
      activeSessionIdRef,
      creatingSessionRef: { current: false },
      currentView: 'chat',
      freshDraftReady: false,
      gatewayState: 'open',
      locationPathname: '/session-1',
      resumeSession,
      resumeFailedSessionId: null,
      resumeExhaustedSessionId: null,
      sessionResumeRequest: null,
      routedSessionId: 'session-1',
      runtimeIdByStoredSessionIdRef: { current: new Map<string, string>() },
      selectedStoredSessionId: 'session-1',
      selectedStoredSessionIdRef: { current: 'session-1' },
      startFreshSessionDraft: vi.fn()
    }

    render(<Harness {...props} />)
    resumeSession.mockClear() // the mount resume is the one that hangs

    act(() => {
      vi.advanceTimersByTime(resumeStallDelayMs(0) - 1)
    })
    expect(resumeSession).not.toHaveBeenCalled()

    for (let attempt = 0; attempt < MAX_RESUME_STALL_ATTEMPTS; attempt += 1) {
      act(() => {
        vi.advanceTimersByTime(resumeStallDelayMs(attempt) + 1)
      })
    }

    expect(resumeSession).toHaveBeenCalledTimes(MAX_RESUME_STALL_ATTEMPTS)

    for (const call of resumeSession.mock.calls as unknown as unknown[][]) {
      expect(call[0]).toBe('session-1')
      expect(call[3]).toEqual({ fresh: true, reattach: true })
    }

    expect($resumeExhaustedSessionId.get()).toBeNull()
    act(() => {
      vi.advanceTimersByTime(resumeStallDelayMs(MAX_RESUME_STALL_ATTEMPTS) + 1)
    })
    expect($resumeExhaustedSessionId.get()).toBe('session-1')
    expect(reconnectGateway).not.toHaveBeenCalled()
  })

  it('a fresh resume does not wait behind the hung flight it replaces', async () => {
    const hung = singleFlightSessionResume('stored-hung', () => new Promise<never>(() => undefined))
    const joined = singleFlightSessionResume('stored-hung', async () => ({ session_id: 'never' }))

    expect(joined).toBe(hung)

    await expect(
      singleFlightSessionResume('stored-hung', async () => ({ session_id: 'runtime-2' }), { fresh: true })
    ).resolves.toEqual({ session_id: 'runtime-2' })
  })
})
