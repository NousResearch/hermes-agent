import { JsonRpcGatewayError } from '@hermes/shared'
import { act, cleanup, render } from '@testing-library/react'
import type { MutableRefObject } from 'react'
import { useEffect } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $defaultProfileRoute } from '@/store/default-profile'
import {
  __resetTrackedDesktopChatSessionsForTests,
  dispatchNativeNotification,
  setNativeNotifyEnabled,
  setNativeNotifyKind
} from '@/store/native-notifications'
import { __resetNativeNotifyBaselineForTests } from '@/store/notify-baseline'
import { $newChatProfile, $newChatRoute } from '@/store/profile'
import { $projectScope, ALL_PROJECTS } from '@/store/project-scope'
import { $projectTree } from '@/store/projects'
import { $connection, $currentCwdExplicit, applyConfiguredDefaultProjectDir, getSessionOwnerHint, setSessions } from '@/store/session'

import type { ClientSessionState } from '../../types'

import { pinnedOwnerCount } from './session-context-drift'
import { useSessionActions } from './use-session-actions'

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  deleteSession: vi.fn(),
  getSession: vi.fn(),
  getAllSessionMessages: vi.fn(),
  getLatestSessionMessages: vi.fn(),
  listAllProfileSessions: vi.fn(),
  setApiRequestProfile: vi.fn(),
  setSessionArchived: vi.fn()
}))

vi.mock('@/store/profile', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  ensureGatewayAgent: vi.fn().mockResolvedValue(undefined),
  ensureGatewayProfile: vi.fn().mockResolvedValue(undefined)
}))

vi.mock('@/store/gateway', async importOriginal => {
  const original = await importOriginal<Record<string, unknown>>()

  return {
    ...original,
    activeGatewayConnectionId: vi.fn(original.activeGatewayConnectionId as () => null | string),
    requestGatewayForAgent: vi.fn(),
    requestGatewayForProfile: vi.fn(),
    retainGatewayForAgent: vi.fn(async () => () => undefined)
  }
})

vi.mock('@/components/pane-shell/tree/store', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  noteActiveTreeGroup: vi.fn(),
  revealTreePane: vi.fn()
}))

type SubmitTextToNewSession = ReturnType<typeof useSessionActions>['submitTextToNewSession']

function QuickEntryHarness({
  onReady,
  requestGateway
}: {
  onReady: (submit: SubmitTextToNewSession) => void
  requestGateway: <T>(method: string, params?: Record<string, unknown>) => Promise<T>
}) {
  const ref = <T,>(value: T): MutableRefObject<T> => ({ current: value })

  const actions = useSessionActions({
    activeSessionId: null,
    activeSessionIdRef: ref<null | string>(null),
    busyRef: ref(false),
    creatingSessionRef: ref(false),
    ensureSessionState: () => ({}) as ClientSessionState,
    getRouteToken: () => 'token',
    getRoutedStoredSessionId: () => null,
    navigate: vi.fn() as never,
    requestGateway,
    resetViewSync: vi.fn(),
    routedSessionId: null,
    runtimeIdByStoredSessionIdRef: ref(new Map<string, string>()),
    selectedStoredSessionId: null,
    selectedStoredSessionIdRef: ref<null | string>(null),
    sessionStateByRuntimeIdRef: ref(new Map<string, ClientSessionState>()),
    syncSessionStateToView: vi.fn(),
    updateSessionState: () => ({}) as ClientSessionState
  })

  useEffect(() => {
    onReady(actions.submitTextToNewSession)
  }, [actions, onReady])

  return null
}

describe('Quick Entry gateway compatibility', () => {
  afterEach(() => {
    cleanup()
    applyConfiguredDefaultProjectDir(null)
    $connectionsRegistry.set(null)
    $connection.set(null)
    $defaultProfileRoute.set(null)
    $newChatProfile.set(null)
    $newChatRoute.set(null)
    $projectScope.set(ALL_PROJECTS)
    $projectTree.set([])
    $currentCwdExplicit.set(false)
    setSessions([])
    vi.clearAllMocks()
  })

  it.each([true, false])('creates one Quick Entry session and submits once (older gateway: %s)', async older => {
    const cwd = '/work/project'
    $newChatProfile.set('docker')
    $newChatRoute.set(null)
    applyConfiguredDefaultProjectDir(cwd)
    // A deliberate pick in the main composer does not belong to Quick Entry.
    $currentCwdExplicit.set(true)

    const acceptedCreates: Record<string, unknown>[] = []

    const requestGateway = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      if (method === 'session.create') {
        // Older strict contracts reject at admission, before any session exists.
        if (older && params && 'cwd_explicit' in params) {
          throw new JsonRpcGatewayError(
            'invalid params for session.create: cwd_explicit: Extra inputs are not permitted',
            { code: 4000 }
          )
        }

        acceptedCreates.push(params ?? {})

        return { session_id: 'runtime-quick', stored_session_id: 'stored-quick' } as never
      }

      return {} as never
    })

    let submit: SubmitTextToNewSession | null = null
    render(<QuickEntryHarness onReady={value => (submit = value)} requestGateway={requestGateway} />)

    await act(async () => {
      await expect(submit!('quick entry text')).resolves.toEqual({
        runtimeSessionId: 'runtime-quick',
        sessionId: 'stored-quick'
      })
    })

    expect(acceptedCreates).toHaveLength(1)
    expect(acceptedCreates[0]).toMatchObject({ cwd, profile: 'docker' })
    const attempts = requestGateway.mock.calls.filter(([method]) => method === 'session.create')
    expect(attempts[0][1]).toMatchObject({ cwd_explicit: false })
    expect($currentCwdExplicit.get()).toBe(true)

    if (older) {
      const { cwd_explicit: _flag, ...compatible } = attempts[0][1]!
      expect(attempts.map(([, params]) => params)).toEqual([attempts[0][1], compatible])
    } else {
      expect(attempts).toHaveLength(1)
      expect(acceptedCreates[0]).toHaveProperty('cwd_explicit', false)
    }

    expect(requestGateway.mock.calls.filter(([method]) => method === 'prompt.submit')).toEqual([
      ['prompt.submit', { session_id: 'runtime-quick', text: 'quick entry text' }]
    ])
    expect(pinnedOwnerCount()).toBe(0)
  })

  it('tracks the created Quick Entry runtime so unfocused turnDone alerts before navigation binds it', async () => {
    __resetTrackedDesktopChatSessionsForTests()
    __resetNativeNotifyBaselineForTests()
    setNativeNotifyEnabled(true)
    setNativeNotifyKind('turnDone', true)
    const notify = vi.fn(async () => true)
    window.hermesDesktop = { notify, notifySupported: () => Promise.resolve(true) } as never
    vi.spyOn(globalThis.document, 'hasFocus').mockReturnValue(false)

    try {
      const requestGateway = vi.fn(async (method: string) =>
        method === 'session.create' ? ({ session_id: 'runtime-qe-new', stored_session_id: 'stored-qe-new' } as never) : ({} as never)
      )

      let submit: SubmitTextToNewSession | null = null
      render(<QuickEntryHarness onReady={value => (submit = value)} requestGateway={requestGateway} />)

      await act(async () => {
        await submit!('fast quick entry turn')
      })

      // Even before navigation binds the new chat into $activeSessionId, completion alerts on PC.
      expect(dispatchNativeNotification({ kind: 'turnDone', sessionId: 'runtime-qe-new', title: 'done' })).toBe(true)
      expect(notify).toHaveBeenCalledTimes(1)
    } finally {
      __resetTrackedDesktopChatSessionsForTests()
      delete (window as { hermesDesktop?: unknown }).hermesDesktop
      vi.restoreAllMocks()
    }
  })

  it('creates the new chat on the route captured before the create and stamps it on the row', async () => {
    const { requestGatewayForAgent } = await import('@/store/gateway')
    const route = { connectionId: 'ssh-homelab', profile: 'default' }
    $newChatRoute.set(route)
    vi.mocked(requestGatewayForAgent).mockImplementation((async (
      _connection: null | string,
      _profile: string,
      method: string
    ) =>
      method === 'session.create'
        ? { session_id: 'runtime-routed', stored_session_id: 'stored-routed' }
        : {}) as never)

    const requestGateway = vi.fn(async () => ({}) as never)
    let submit: SubmitTextToNewSession | null = null
    render(<QuickEntryHarness onReady={value => (submit = value)} requestGateway={requestGateway} />)

    await act(async () => {
      await expect(submit!('routed quick entry')).resolves.toEqual({
        runtimeSessionId: 'runtime-routed',
        sessionId: 'stored-routed'
      })
    })

    expect(requestGatewayForAgent).toHaveBeenCalledWith(
      'ssh-homelab',
      'default',
      'session.create',
      expect.objectContaining({ profile: 'default' }),
      undefined,
      undefined,
      { spawnPriority: 'foreground' }
    )
    expect(getSessionOwnerHint('stored-routed')).toEqual(route)
  })

  it('boots Quick Entry onto the saved default connection AND profile before a connection resolves', async () => {
    const { requestGatewayForAgent } = await import('@/store/gateway')
    $connectionsRegistry.set({
      connections: [
        { id: 'homelab', kind: 'remote', label: 'Homelab', tokenSet: true, tokenPreview: null },
        { id: 'office', kind: 'ssh', label: 'Office', tokenSet: true, tokenPreview: null }
      ],
      primary: 'homelab',
      secureTokenStorage: true,
      version: 2
    } as never)
    $defaultProfileRoute.set({ connectionId: 'office', profile: 'work' })
    $connection.set(null)
    $newChatProfile.set(null)
    $newChatRoute.set(null)
    vi.mocked(requestGatewayForAgent).mockImplementation((async (
      _connection: null | string,
      _profile: string,
      method: string
    ) =>
      method === 'session.create'
        ? { session_id: 'runtime-qe-default', stored_session_id: 'stored-qe-default' }
        : {}) as never)

    const requestGateway = vi.fn(async () => ({}) as never)
    let submit: SubmitTextToNewSession | null = null
    render(<QuickEntryHarness onReady={value => (submit = value)} requestGateway={requestGateway} />)

    await act(async () => {
      await expect(submit!('saved default quick entry')).resolves.toEqual({
        runtimeSessionId: 'runtime-qe-default',
        sessionId: 'stored-qe-default'
      })
    })

    expect(requestGatewayForAgent).toHaveBeenCalledWith(
      'office',
      'work',
      'session.create',
      expect.objectContaining({ profile: 'work' }),
      undefined,
      undefined,
      { spawnPriority: 'foreground' }
    )
    expect(getSessionOwnerHint('stored-qe-default')).toEqual({ connectionId: 'office', profile: 'work' })
  })

  it('flushes active window presence synchronously before Quick Entry sends prompt.submit', async () => {
    const { $gateway } = await import('@/store/gateway')
    const { startPresenceReporter } = await import('@/store/presence')
    const order: string[] = []
    vi.spyOn(globalThis.document, 'hasFocus').mockReturnValue(true)
    const channel = {
      clientActivity: true,
      clientActivityConnection: true,
      connectionState: 'open',
      request: vi.fn(async (method: string) => {
        order.push(method)

        return {}
      })
    }
    $gateway.set(channel as never)
    const stop = startPresenceReporter()

    try {
      const requestGateway = vi.fn(async (method: string) => {
        order.push(method)

        return method === 'session.create'
          ? ({ session_id: 'runtime-qe-flush', stored_session_id: 'stored-qe-flush' } as never)
          : ({} as never)
      })

      let submit: SubmitTextToNewSession | null = null
      render(<QuickEntryHarness onReady={value => (submit = value)} requestGateway={requestGateway} />)

      await act(async () => {
        await submit!('hello quick entry')
      })

      expect(order.indexOf('client.activity')).toBeGreaterThanOrEqual(0)
      expect(order.indexOf('client.activity')).toBeLessThan(order.indexOf('prompt.submit'))
    } finally {
      stop()
      $gateway.set(null)
      vi.restoreAllMocks()
    }
  })
})
