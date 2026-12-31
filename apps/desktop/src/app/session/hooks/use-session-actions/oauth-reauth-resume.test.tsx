import { act, cleanup, render, waitFor } from '@testing-library/react'
import { useEffect, useRef } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { getLatestSessionMessages, getSession } from '@/hermes'
import { createClientSessionState } from '@/lib/chat-runtime'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { openGatewayForAgent, requestGatewayForAgent } from '@/store/gateway'
import { $showAllProfiles, ensureGatewayAgent } from '@/store/profile'
import {
  $activeSessionId,
  $messages,
  $resumeExhaustedSessionId,
  $resumeFailedSessionId,
  _resetSessionOwnerHintsForTests,
  setResumeExhaustedSessionId,
  setResumeFailedSessionId,
  setSessions
} from '@/store/session'
import { clearAllSessionStates, publishSessionState } from '@/store/session-states'
import type { SessionInfo } from '@/types/hermes'

import type { ClientSessionState } from '../../../types'

import { $historySignIn } from './transcript-reauth'

import { useSessionActions } from './index'

vi.mock('@/app/contrib/hooks/use-background-sync', () => ({ resetLiveRuntimeTracking: vi.fn() }))
vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  getLatestSessionMessages: vi.fn(),
  getSession: vi.fn()
}))
vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  openGatewayForAgent: vi.fn().mockResolvedValue(undefined),
  requestGatewayForAgent: vi.fn()
}))
vi.mock('@/store/profile', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  ensureGatewayAgent: vi.fn().mockResolvedValue(undefined)
}))

type Resume = ReturnType<typeof useSessionActions>['resumeSession']

function Harness({
  onReady,
  requestGateway
}: {
  onReady: (resume: Resume) => void
  requestGateway: <T>(method: string, params?: Record<string, unknown>) => Promise<T>
}) {
  const states = useRef(new Map<string, ClientSessionState>())
  const activeSessionIdRef = useRef<string | null>(null)
  const busyRef = useRef(false)
  const creatingSessionRef = useRef(false)
  const runtimeIdByStoredSessionIdRef = useRef(new Map<string, string>())
  const selectedStoredSessionIdRef = useRef<string | null>(null)

  const actions = useSessionActions({
    activeSessionId: null,
    activeSessionIdRef,
    busyRef,
    creatingSessionRef,
    ensureSessionState: () => createClientSessionState(null),
    getRouteToken: () => 'token',
    getRoutedStoredSessionId: () => null,
    navigate: vi.fn() as never,
    requestGateway,
    resetViewSync: vi.fn(),
    routedSessionId: null,
    runtimeIdByStoredSessionIdRef,
    selectedStoredSessionId: null,
    selectedStoredSessionIdRef,
    sessionStateByRuntimeIdRef: states,
    syncSessionStateToView: vi.fn(),
    updateSessionState: (id, updater, storedId) => {
      const next = updater(states.current.get(id) ?? createClientSessionState(storedId ?? null))
      states.current.set(id, next)
      publishSessionState(id, next)

      return next
    }
  })

  useEffect(() => {
    onReady(actions.resumeSession)
  }, [actions.resumeSession, onReady])

  return null
}

describe('remote OAuth session resume reauth latching (#178429)', () => {
  const connectionId = 'conn-remote-oauth-loop'
  const url = 'https://remote-oauth.example.test'
  const reauthError = Object.assign(new Error('The remote Hermes machine uses OAuth, but you are not signed in.'), {
    name: 'GatewayReauthRequiredError',
    needsOauthLogin: true
  })

  beforeEach(() => {
    clearAllSessionStates()
    _resetSessionOwnerHintsForTests({ storage: true })
    $historySignIn.set(null)
    setResumeFailedSessionId(null)
    setResumeExhaustedSessionId(null)
    setSessions([])
    $showAllProfiles.set(false)
    vi.stubGlobal('hermesDesktop', { oauthLoginConnectionConfig: vi.fn() })
    $connectionsRegistry.set({
      connections: [
        { id: 'local', kind: 'local', label: 'Local', tokenPreview: null, tokenSet: false },
        {
          authMode: 'oauth',
          id: connectionId,
          kind: 'remote',
          label: 'OAuth Rig',
          tokenPreview: null,
          tokenSet: false,
          url
        }
      ],
      primary: 'local',
      secureTokenStorage: true,
      version: 2
    })
    vi.mocked(getSession).mockReset()
    vi.mocked(getLatestSessionMessages).mockReset()
    vi.mocked(ensureGatewayAgent).mockReset().mockResolvedValue(undefined)
    vi.mocked(openGatewayForAgent).mockReset().mockResolvedValue(undefined)
    vi.mocked(requestGatewayForAgent).mockReset()
  })

  afterEach(() => {
    cleanup()
    vi.unstubAllGlobals()
    $connectionsRegistry.set(null)
    $historySignIn.set(null)
    setResumeFailedSessionId(null)
    setResumeExhaustedSessionId(null)
    setSessions([])
    $showAllProfiles.set(false)
  })

  it('latches $historySignIn in one pass when the chat reads and the dial are refused', async () => {
    const requestGateway = vi.fn(async () => ({}) as never)
    vi.mocked(getSession).mockRejectedValueOnce(reauthError)
    vi.mocked(getLatestSessionMessages).mockRejectedValue(reauthError)
    vi.mocked(ensureGatewayAgent).mockRejectedValue(reauthError)

    let resume: Resume | null = null
    render(<Harness onReady={fn => (resume = fn)} requestGateway={requestGateway} />)
    await waitFor(() => expect(resume).not.toBeNull())

    await act(async () => {
      await resume!('stored-remote-1', true, { connectionId, profile: 'default' })
    })

    expect(getSession).toHaveBeenCalledTimes(1)
    expect(getLatestSessionMessages).toHaveBeenCalledTimes(1)
    expect(ensureGatewayAgent).toHaveBeenCalledTimes(1)
    expect(openGatewayForAgent).not.toHaveBeenCalled()
    expect(requestGatewayForAgent).not.toHaveBeenCalled()
    expect(requestGateway).not.toHaveBeenCalled()
    expect($resumeFailedSessionId.get()).toBeNull()
    expect($resumeExhaustedSessionId.get()).toBeNull()
    expect($historySignIn.get()).toMatchObject({
      connectionId,
      storedSessionId: 'stored-remote-1'
    })
  })

  it('loads the chat without a prompt when the dial renews the sign-in its reads were refused for', async () => {
    let renewed = false
    vi.mocked(getSession).mockRejectedValue(reauthError)
    vi.mocked(getLatestSessionMessages).mockImplementation(async () => {
      if (!renewed) {
        throw reauthError
      }

      return {
        messages: [{ content: 'remember me', role: 'user', timestamp: 1 }],
        session_id: 'stored-remote-3'
      } as never
    })
    vi.mocked(ensureGatewayAgent).mockImplementation(async () => void (renewed = true))
    vi.mocked(requestGatewayForAgent).mockResolvedValue({
      info: {},
      message_count: 1,
      messages: [],
      resumed: 'stored-remote-3',
      session_id: 'runtime-3'
    } as never)

    let resume: Resume | null = null
    render(<Harness onReady={fn => (resume = fn)} requestGateway={vi.fn(async () => ({}) as never)} />)
    await waitFor(() => expect(resume).not.toBeNull())

    await act(async () => {
      await resume!('stored-remote-3', true, { connectionId, profile: 'default' })
    })

    expect($historySignIn.get()).toBeNull()
    expect($activeSessionId.get()).toBe('runtime-3')
    expect(JSON.stringify($messages.get())).toContain('remember me')
    expect(getLatestSessionMessages).toHaveBeenCalledTimes(2)
  })

  it('catches and latches $historySignIn when openResumeGateway throws OAuth reauth in All Profiles mode', async () => {
    const requestGateway = vi.fn(async () => ({}) as never)
    $showAllProfiles.set(true)
    setSessions([
      {
        connection_id: connectionId,
        id: 'stored-remote-2',
        last_active: 1,
        message_count: 2,
        model: 'm',
        profile: 'default',
        source: 'desktop',
        started_at: 1,
        title: 'Remote chat'
      } as SessionInfo
    ])
    vi.mocked(getLatestSessionMessages).mockRejectedValue(reauthError)
    vi.mocked(openGatewayForAgent).mockRejectedValueOnce(reauthError)

    let resume: Resume | null = null
    render(<Harness onReady={fn => (resume = fn)} requestGateway={requestGateway} />)
    await waitFor(() => expect(resume).not.toBeNull())

    await act(async () => {
      await resume!('stored-remote-2', true, { connectionId, profile: 'default' })
    })

    expect(getSession).not.toHaveBeenCalled()
    expect(openGatewayForAgent).toHaveBeenCalledTimes(1)
    expect(requestGatewayForAgent).not.toHaveBeenCalled()
    expect($resumeFailedSessionId.get()).toBeNull()
    expect($resumeExhaustedSessionId.get()).toBeNull()
    expect($historySignIn.get()).toMatchObject({
      connectionId,
      storedSessionId: 'stored-remote-2'
    })
  })
})
