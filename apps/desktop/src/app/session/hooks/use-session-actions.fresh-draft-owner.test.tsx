import { act, cleanup, render, waitFor } from '@testing-library/react'
import type { MutableRefObject } from 'react'
import { useEffect } from 'react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $freshSessionServed } from '@/store/draft-url-sync'
import { requestGatewayForAgent, requestGatewayForProfile, retainGatewayForAgent } from '@/store/gateway'
import { $activeGatewayProfile, $freshSessionRequest, $newChatProfile, markFreshSessionServed } from '@/store/profile'
import { setCurrentCwd, setNewChatWorkspaceTarget } from '@/store/session'

import type { ClientSessionState } from '../../types'

import { useSessionActions } from './use-session-actions'

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  getSession: vi.fn(),
  setApiRequestProfile: vi.fn()
}))

vi.mock('@/store/profile', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  ensureGatewayAgent: vi.fn().mockResolvedValue(undefined),
  ensureGatewayProfile: vi.fn().mockResolvedValue(undefined)
}))

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  activeGatewayConnectionId: vi.fn(() => 'local'),
  requestGatewayForAgent: vi.fn(),
  requestGatewayForProfile: vi.fn(),
  retainGatewayForAgent: vi.fn(async () => () => undefined)
}))

vi.mock('@/components/pane-shell/tree/store', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  noteActiveTreeGroup: vi.fn(),
  revealTreePane: vi.fn()
}))

beforeEach(() => {
  $activeGatewayProfile.set('default')
  $newChatProfile.set('default')
  $freshSessionRequest.set(7)
  $freshSessionServed.set(7)
})

afterEach(() => {
  cleanup()
  $newChatProfile.set(null)
  setCurrentCwd('')
  setNewChatWorkspaceTarget(undefined)
  vi.restoreAllMocks()
})

// The real useSessionActions create; session.create is what must not happen on a moved owner.
async function mountCreate() {
  const ref = <T,>(value: T): MutableRefObject<T> => ({ current: value })
  const requestGateway = vi.fn(async (method: string) =>
    method === 'session.create' ? { session_id: 'rt-new', stored_session_id: 'stored-new' } : {}
  )
  const createdOnAgent = vi.fn(async (...args: unknown[]) =>
    args.includes('session.create') ? { session_id: 'rt-new', stored_session_id: 'stored-new' } : {}
  )
  vi.mocked(requestGatewayForAgent).mockImplementation(createdOnAgent as never)
  vi.mocked(requestGatewayForProfile).mockImplementation(createdOnAgent as never)
  let create: (() => Promise<null | string>) | null = null

  function Harness() {
    const actions = useSessionActions({
      activeSessionId: null,
      activeSessionIdRef: ref<null | string>(null),
      busyRef: ref(false),
      creatingSessionRef: ref(false),
      ensureSessionState: () => ({}) as ClientSessionState,
      getRouteToken: () => 'token',
      getRoutedStoredSessionId: () => null,
      navigate: vi.fn() as never,
      requestGateway: requestGateway as never,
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
      create = () => actions.createBackendSessionForSend('hello')
    }, [actions])

    return null
  }

  render(<Harness />)
  await waitFor(() => expect(create).not.toBeNull())

  return {
    create: () => create!(),
    creates: () =>
      [...requestGateway.mock.calls, ...createdOnAgent.mock.calls].filter(call => call.includes('session.create')).length
  }
}

it('mints nothing while a switch fresh draft is unserved', async () => {
  const { create, creates } = await mountCreate()

  $newChatProfile.set('omar')
  $freshSessionRequest.set(8) // served still 7

  let result: null | string = 'unset'
  await act(async () => {
    result = await create()
  })

  expect(result).toBeNull()
  expect(creates()).toBe(0)
})

it('mints nothing when the owner moves while the create waits for its gateway lease', async () => {
  const { create, creates } = await mountCreate()
  const release = vi.fn()

  vi.mocked(retainGatewayForAgent).mockImplementationOnce(async () => {
    $newChatProfile.set('omar') // the rail switch lands mid-await
    $freshSessionRequest.set(8)

    return release
  })

  let result: null | string = 'unset'
  await act(async () => {
    result = await create()
  })

  expect(result).toBeNull()
  expect(creates()).toBe(0)
  expect(release).toHaveBeenCalledTimes(1)
})

it('creates normally from a served fresh draft', async () => {
  const { create, creates } = await mountCreate()

  $newChatProfile.set('omar')
  $freshSessionRequest.set(8)
  markFreshSessionServed(8)

  let result: null | string = null
  await act(async () => {
    result = await create()
  })

  expect(result).toBe('rt-new')
  expect(creates()).toBe(1)
})
