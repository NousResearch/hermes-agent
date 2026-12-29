// @vitest-environment jsdom
import { act, cleanup, render, renderHook } from '@testing-library/react'
import type { MutableRefObject } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { useChatConnectionStatus } from '@/app/chat/connection-status'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import {
  $resumeExhaustedSessionId,
  $sessionResumeRequest,
  requestSessionResume,
  setGatewayState,
  setResumeExhaustedSessionId,
  setResumeReattachSessionId
} from '@/store/session'
import { $resumeVisit } from '@/store/session-resume-visit'

import { _supersedeSignalCountForTests, singleFlightSessionResume } from './use-prompt-actions/single-flight-resume'
import { MAX_RESUME_STALL_ATTEMPTS, resumeStallDelayMs } from './use-resume-reattach'
import { retryManualRouteResume, useRouteResume } from './use-route-resume'
import { MAX_RESUME_RETRIES, resumeRetryDelayMs } from './use-session-actions/resume-latches'
import { $historySignIn, offerHistorySignIn } from './use-session-actions/transcript-reauth'

const reconnectGateway = vi.hoisted(() => vi.fn(async () => undefined))
const machineOverride = vi.hoisted(() => new Map<string, string>())

vi.mock('@/store/gateway-reconnect', () => ({ reconnectGateway }))
vi.mock('@/store/session-states', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  markSelectionRestore: vi.fn()
}))
vi.mock('@/store/machine-status', async importOriginal => {
  const real = await importOriginal<Record<string, unknown>>()
  const useRealMachineState = real.useMachineState as (id: null | string) => string

  return {
    ...real,
    useMachineState: (id: null | string) => {
      const state = useRealMachineState(id)

      return (id && machineOverride.get(id)) || state
    }
  }
})

type Props = Parameters<typeof useRouteResume>[0]

function Harness(props: Props) {
  useRouteResume(props)

  return null
}

function strandedProps(resumeSession: Props['resumeSession'], overrides: Partial<Props> = {}): Props {
  return {
    activeSessionId: null,
    activeSessionIdRef: { current: null } as MutableRefObject<null | string>,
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
    startFreshSessionDraft: vi.fn(),
    ...overrides
  }
}

function advance(ms: number) {
  act(() => {
    vi.advanceTimersByTime(ms)
  })
}

function runStallCycle() {
  for (let attempt = 0; attempt <= MAX_RESUME_STALL_ATTEMPTS; attempt += 1) {
    advance(resumeStallDelayMs(attempt) + 1)
  }
}

beforeEach(() => setGatewayState('open'))

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  reconnectGateway.mockClear()
  machineOverride.clear()
  $resumeExhaustedSessionId.set(null)
  setResumeReattachSessionId(null)
  setGatewayState('open')
})

/**
 * A painted chat whose resume never answers while its machine stays connected
 * (other chats on it keep working) sat on "Updates and sending paused" with no
 * progress, and its Retry reset the whole window's connection.
 */
describe('a chat whose resume stalls on a healthy connection', () => {
  it('Retry re-attaches only this chat on an open machine, and reconnects a dead one or one with nothing to resume', () => {
    const onRetryResume = vi.fn()

    const args = {
      connectionId: null,
      hasPaintedTranscript: true,
      isPrimary: true,
      onRetryResume,
      ownerConnectionId: null,
      profile: null,
      resumeError: undefined,
      resumeId: 'stored-1' as null | string,
      resumePending: true
    }

    const { rerender, result } = renderHook(props => useChatConnectionStatus(props), { initialProps: args })

    act(() => {
      result.current.retry()
    })
    expect(onRetryResume).toHaveBeenCalledWith('stored-1')
    expect(reconnectGateway).not.toHaveBeenCalled()

    rerender({ ...args, resumeId: null })
    act(() => {
      result.current.retry()
    })
    expect(reconnectGateway).toHaveBeenCalledTimes(1)

    rerender(args)
    act(() => {
      setGatewayState('closed')
    })
    act(() => {
      result.current.retry()
    })
    expect(reconnectGateway).toHaveBeenCalledTimes(2)
  })

  it('re-attaches on fresh requests, reports after the cycle, restarts from a manual Retry and clears the report once bound', () => {
    vi.useFakeTimers()
    const resumeSession = vi.fn(async () => undefined)
    const props = strandedProps(resumeSession)
    const { rerender } = render(<Harness {...props} />)
    resumeSession.mockClear() // the mount resume is the one that hangs

    advance(resumeStallDelayMs(0) - 1)
    expect(resumeSession).not.toHaveBeenCalled()

    runStallCycle()
    expect(resumeSession).toHaveBeenCalledTimes(MAX_RESUME_STALL_ATTEMPTS)

    for (const call of resumeSession.mock.calls as unknown as unknown[][]) {
      expect(call[0]).toBe('session-1')
      expect(call[3]).toEqual({ fresh: true, reattach: true })
    }

    expect($resumeExhaustedSessionId.get()).toBe('session-1')
    expect(reconnectGateway).not.toHaveBeenCalled()

    // Manual Retry (resumeSession clears the latch at entry) 1 ms before an
    // old timer would have fired: the schedule restarts from the click, so no
    // automatic request lands on top of it, then the full cycle runs again.
    rerender(<Harness {...props} resumeExhaustedSessionId="session-1" />)
    resumeSession.mockClear()
    act(() => {
      setResumeExhaustedSessionId(null)
      retryManualRouteResume(resumeSession, 'session-1')
    })
    rerender(<Harness {...props} resumeExhaustedSessionId={null} />)
    expect(resumeSession).toHaveBeenCalledTimes(1) // the click itself
    advance(resumeStallDelayMs(0) - 1)
    expect(resumeSession).toHaveBeenCalledTimes(1)
    advance(2)
    expect(resumeSession).toHaveBeenCalledTimes(2)

    // The slow request finally answers and binds this chat after it was
    // reported: the report and its send hold go away.
    act(() => {
      setResumeExhaustedSessionId('session-1')
    })
    rerender(<Harness {...props} activeSessionId="runtime-1" activeSessionIdRef={{ current: 'runtime-1' }} />)
    expect($resumeExhaustedSessionId.get()).toBeNull()
  })

  it('keeps the selected pop-out profile across retries but not a later visit to the same URL', () => {
    vi.useFakeTimers()
    const previous = window.location.href
    const dataset = window.document.documentElement.dataset
    const host = dataset.hermesDesktopHost
    const pin = { connectionId: 'mini', profile: 'dev' }
    const owner = { ...pin, profile: 'research' }
    const search = '?connection=mini&profile=research'
    const resumeSession = vi.fn<Props['resumeSession']>(async () => undefined)
    machineOverride.set('mini', 'open')
    try {
      dataset.hermesDesktopHost = 'browser'
      window.history.replaceState(null, '', `/?win=secondary&connectionId=mini&profile=dev#/session-1${search}`)
      requestSessionResume('session-1', owner)
      const props = strandedProps(resumeSession, {
        locationSearch: search,
        sessionResumeRequest: $sessionResumeRequest.get()
      })
      const { rerender } = render(<Harness {...props} />)
      expect(resumeSession).toHaveBeenCalledWith('session-1', true, owner)
      act(() => requestSessionResume('other-tile', pin))
      props.sessionResumeRequest = $sessionResumeRequest.get()
      rerender(<Harness {...props} />)
      advance(resumeStallDelayMs(0))
      act(() => retryManualRouteResume(resumeSession, 'session-1'))
      act(() => setResumeReattachSessionId('session-1'))
      advance(resumeRetryDelayMs(0))
      act(() => setResumeReattachSessionId(null))
      rerender(<Harness {...props} resumeFailedSessionId="session-1" />)
      advance(resumeRetryDelayMs(0))
      rerender(<Harness {...props} gatewayState="closed" />)
      advance(resumeRetryDelayMs(1))
      expect(resumeSession).toHaveBeenCalledTimes(5)
      rerender(<Harness {...props} />)
      expect(resumeSession.mock.calls.map(call => call[2])).toEqual([owner, owner, owner, owner, owner, owner])

      // Leaving while disconnected must also retire the visit before the socket reopens.
      rerender(<Harness {...props} gatewayState="closed" locationPathname="/another" routedSessionId="another" />)
      rerender(<Harness {...props} gatewayState="closed" />)
      rerender(<Harness {...props} />)
      advance(resumeStallDelayMs(0))
      expect(resumeSession).toHaveBeenLastCalledWith('session-1', true, pin, { fresh: true, reattach: true })
    } finally {
      cleanup()
      $resumeVisit.set({ expiredSequence: 0 })
      $sessionResumeRequest.set(null)
      window.history.replaceState(null, '', previous)
      if (host === undefined) {
        delete dataset.hermesDesktopHost
      } else {
        dataset.hermesDesktopHost = host
      }
    }
  })

  it('resumes a pop-out on the profile its URL names after a reload (#168649)', () => {
    vi.useFakeTimers()
    const previous = window.location.href
    const pin = { connectionId: 'local', profile: 'alpha' }
    const owner = expect.objectContaining({ connectionId: 'local', profile: 'beta' })
    const resumeSession = vi.fn<Props['resumeSession']>(async () => undefined)
    try {
      // What a reload leaves: the window opened for alpha, its hash on a beta chat, and no request in memory.
      window.history.replaceState(null, '', '/?win=secondary&connectionId=local&profile=alpha#/session-1?profile=beta')
      const props = strandedProps(resumeSession, { locationSearch: '?profile=beta' })
      const { rerender } = render(<Harness {...props} />)
      rerender(<Harness {...props} resumeFailedSessionId="session-1" />)
      advance(resumeRetryDelayMs(0))
      rerender(<Harness {...props} gatewayState="closed" />)
      rerender(<Harness {...props} />)
      expect(resumeSession.mock.calls.map(call => call[2])).toEqual([owner, owner, owner])

      rerender(<Harness {...props} locationPathname="/another" locationSearch="" routedSessionId="another" />)
      expect(resumeSession).toHaveBeenLastCalledWith('another', true, pin)
    } finally {
      cleanup()
      $resumeVisit.set({ expiredSequence: 0 })
      window.history.replaceState(null, '', previous)
    }
  })

  it('resumes a pop-out on the profile its history entry names after Back, even while disconnected (#168649)', () => {
    vi.useFakeTimers()
    const previous = window.location.href
    const pin = { connectionId: 'local', profile: 'alpha' }
    const owner = expect.objectContaining({ connectionId: 'local', profile: 'beta' })
    const resumeSession = vi.fn<Props['resumeSession']>(async () => undefined)
    const other = { locationPathname: '/another', locationSearch: '', routedSessionId: 'another' }
    try {
      window.history.replaceState(null, '', '/?win=secondary&connectionId=local&profile=alpha#/another')
      const props = strandedProps(resumeSession, { locationSearch: '?profile=beta' })
      const { rerender } = render(<Harness {...props} {...other} />)
      expect(resumeSession).toHaveBeenLastCalledWith('another', true, pin)
      resumeSession.mockClear()

      rerender(<Harness {...props} historyTraversal />)
      rerender(<Harness {...props} historyTraversal resumeFailedSessionId="session-1" />)
      advance(resumeRetryDelayMs(0))
      expect(resumeSession.mock.calls.map(call => call[2])).toEqual([owner, owner])

      // The window's own chat names no agent, so it stays on the window's.
      rerender(<Harness {...props} {...other} historyTraversal />)
      expect(resumeSession).toHaveBeenLastCalledWith('another', true, pin)
      rerender(<Harness {...props} gatewayState="closed" historyTraversal />)
      rerender(<Harness {...props} historyTraversal />)
      expect(resumeSession).toHaveBeenLastCalledWith('session-1', true, owner)

      // Back while offline, then Settings opened and closed (a REPLACE, not a POP) before the chat binds.
      const settings = {
        currentView: 'settings',
        locationPathname: '/settings',
        locationSearch: '',
        routedSessionId: null
      }
      rerender(<Harness {...props} {...other} historyTraversal />)
      rerender(<Harness {...props} gatewayState="closed" historyTraversal />)
      rerender(<Harness {...props} {...settings} gatewayState="closed" />)
      resumeSession.mockClear()
      rerender(<Harness {...props} gatewayState="closed" />)
      rerender(<Harness {...props} />)
      rerender(<Harness {...props} resumeFailedSessionId="session-1" />)
      advance(resumeRetryDelayMs(0))
      expect(resumeSession.mock.calls.map(call => call[2])).toEqual([owner, owner])
    } finally {
      cleanup()
      $resumeVisit.set({ expiredSequence: 0 })
      window.history.replaceState(null, '', previous)
    }
  })

  it('leaves a chat that needs a sign-in alone, so a slow sign-in still reopens it', async () => {
    vi.useFakeTimers()
    const owner = { connectionId: 'studio', profile: 'default' }
    let finishSignIn: (result: { connected: boolean; ok: boolean }) => void = () => undefined
    const previousDesktop = window.hermesDesktop
    window.hermesDesktop = {
      oauthLoginConnectionConfig: () => new Promise(resolve => (finishSignIn = resolve))
    } as never
    $connectionsRegistry.set({
      connections: [
        { authMode: 'oauth', id: 'studio', kind: 'remote', label: 'Studio', url: 'https://studio.example' }
      ],
      primary: 'studio',
      version: 2
    } as never)
    machineOverride.set('studio', 'open')

    try {
      // Every resume withdraws the offer at entry, as resumeSession does.
      const resumeSession = vi.fn(async () => $historySignIn.set(null))
      render(<Harness {...strandedProps(resumeSession, { locationSearch: '?connection=studio&profile=default' })} />)
      resumeSession.mockClear()
      act(() => {
        offerHistorySignIn({
          error: new Error('401: {"error":"session_expired","reason":"invalid_or_expired_session"}'),
          isCurrent: () => true,
          owner,
          scope: owner,
          storedSessionId: 'session-1'
        })
      })
      act(() => {
        $historySignIn.get()!.signIn()
      })

      runStallCycle()
      expect(resumeSession).not.toHaveBeenCalled()
      expect($resumeExhaustedSessionId.get()).toBeNull()

      vi.useRealTimers()
      finishSignIn({ connected: true, ok: true })
      await vi.waitFor(
        () => expect($sessionResumeRequest.get()).toMatchObject({ ownerRoute: owner, sessionId: 'session-1' }),
        { timeout: 10_000 }
      )
    } finally {
      cleanup()
      window.hermesDesktop = previousDesktop
      $resumeVisit.set({ expiredSequence: 0 })
      $connectionsRegistry.set(null)
      $historySignIn.set(null)
      $sessionResumeRequest.set(null)
    }
  })

  it('follows the chat owner machine, not the window socket', () => {
    vi.useFakeTimers()
    const resumeSession = vi.fn(async () => undefined)
    const owner = { connectionId: 'studio', profile: 'default' }

    // Window socket open, the chat's own machine down: its reconnect owns it.
    machineOverride.set('studio', 'closed')
    const props = strandedProps(resumeSession, { locationSearch: '?connection=studio&profile=default' })
    const { rerender } = render(<Harness {...props} />)
    resumeSession.mockClear()
    runStallCycle()
    expect(resumeSession).not.toHaveBeenCalled()
    expect($resumeExhaustedSessionId.get()).toBeNull()

    // Window socket closed, the chat's machine open: it still recovers.
    machineOverride.set('studio', 'open')
    act(() => {
      setGatewayState('closed')
    })
    rerender(<Harness {...props} gatewayState="closed" />)
    advance(resumeStallDelayMs(0) + 1)
    expect(resumeSession.mock.calls).toEqual([['session-1', true, owner, { fresh: true, reattach: true }]])
  })

  it('re-attaches a detached chat on an open secondary machine while the window socket is closed', () => {
    vi.useFakeTimers()
    const resumeSession = vi.fn(async () => undefined)
    machineOverride.set('studio', 'open')
    act(() => {
      setGatewayState('closed')
    })
    const props = strandedProps(resumeSession, {
      gatewayState: 'closed',
      locationSearch: '?connection=studio&profile=default'
    })
    render(<Harness {...props} />)
    resumeSession.mockClear()
    act(() => {
      setResumeReattachSessionId('session-1')
    })
    advance(resumeRetryDelayMs(0) + 1)
    expect(resumeSession.mock.calls).toEqual([
      ['session-1', true, { connectionId: 'studio', profile: 'default' }, { reattach: true }]
    ])
  })

  it('reports a painted chat whose quiet re-attaches all time out instead of leaving it detached', () => {
    vi.useFakeTimers()
    const resumeSession = vi.fn(async () => undefined)
    const props = strandedProps(resumeSession)
    const { rerender } = render(<Harness {...props} />)
    resumeSession.mockClear()

    // Each attempt clears the detached latch at entry and re-arms it on its
    // request timeout (REST still painted the history).
    for (let attempt = 0; attempt < MAX_RESUME_RETRIES; attempt += 1) {
      act(() => {
        setResumeReattachSessionId('session-1')
      })
      rerender(<Harness {...props} />)
      advance(resumeRetryDelayMs(attempt) + 1)
      act(() => {
        setResumeReattachSessionId(null)
      })
    }

    act(() => {
      setResumeReattachSessionId('session-1')
    })
    rerender(<Harness {...props} />)

    expect(resumeSession).toHaveBeenCalledTimes(MAX_RESUME_RETRIES)
    expect($resumeExhaustedSessionId.get()).toBe('session-1')
  })
})

describe('a fresh resume next to a request in flight', () => {
  it('takes a slow-but-valid answer instead of discarding it, and still answers when the old request hangs', async () => {
    let answerSlow: (value: { session_id: string }) => void = () => undefined
    let answerFresh: (value: { session_id: string }) => void = () => undefined
    let freshSent = false

    const slow = singleFlightSessionResume(
      'stored-slow',
      () => new Promise<{ session_id: string }>(resolve => (answerSlow = resolve))
    )

    const fresh = singleFlightSessionResume(
      'stored-slow',
      () => {
        freshSent = true

        return new Promise<{ session_id: string }>(resolve => (answerFresh = resolve))
      },
      { fresh: true }
    )

    await Promise.resolve()
    expect(freshSent).toBe(true)
    answerSlow({ session_id: 'runtime-slow' })
    await expect(fresh).resolves.toEqual({ session_id: 'runtime-slow' })
    answerFresh({ session_id: 'runtime-late' })
    await expect(slow).resolves.toEqual({ session_id: 'runtime-slow' })

    // A hung request with a message-bearing follow-up queued behind it: the
    // fresh caller sends that follow-up now and joins it (one request, not a
    // second one beside it).
    let sent = 0
    void singleFlightSessionResume('stored-hung', () => new Promise<never>(() => undefined))

    const queued = singleFlightSessionResume(
      'stored-hung',
      async () => {
        sent += 1

        return { session_id: 'with-messages' }
      },
      { requiresMessages: true }
    )

    const replacement = singleFlightSessionResume(
      'stored-hung',
      async () => {
        sent += 1

        return { session_id: 'omitted' }
      },
      { fresh: true }
    )

    await expect(replacement).resolves.toEqual({ session_id: 'with-messages' })
    await expect(queued).resolves.toEqual({ session_id: 'with-messages' })
    expect(sent).toBe(1)
  })
  it('keeps the original answer when a queued history follow-up fails, and leaves no per-session state behind', async () => {
    let answerOriginal: (value: { session_id: string }) => void = () => undefined
    let sent = 0

    const original = singleFlightSessionResume(
      'stored-q',
      () => new Promise<{ session_id: string }>(resolve => (answerOriginal = resolve))
    )

    const queued = singleFlightSessionResume(
      'stored-q',
      async () => {
        sent += 1
        throw new Error('history read failed')
      },
      { requiresMessages: true }
    )

    queued.catch(() => undefined)

    const fresh = singleFlightSessionResume(
      'stored-q',
      async () => {
        sent += 1

        return { session_id: 'extra' }
      },
      { fresh: true }
    )

    await expect(queued).rejects.toThrow('history read failed')
    expect(sent).toBe(1) // the queued follow-up only, no extra request
    const second = singleFlightSessionResume(
      'stored-q',
      async () => {
        throw new Error('second retry failed')
      },
      { fresh: true }
    )
    answerOriginal({ session_id: 'runtime-original' })
    await expect(second).resolves.toEqual({ session_id: 'runtime-original' })
    await expect(fresh).resolves.toEqual({ session_id: 'runtime-original' })
    await expect(original).resolves.toEqual({ session_id: 'runtime-original' })
    // Many sessions with a queued follow-up each: nothing accumulates.
    for (let i = 0; i < 50; i += 1) {
      await singleFlightSessionResume(`stored-${i}`, async () => ({ session_id: 'a' }))
      const base = singleFlightSessionResume(`stored-${i}`, async () => ({ session_id: 'b' }))
      await singleFlightSessionResume(`stored-${i}`, async () => ({ session_id: 'c' }), { requiresMessages: true })
      await base
    }

    expect(_supersedeSignalCountForTests()).toBe(0)
  })
})
