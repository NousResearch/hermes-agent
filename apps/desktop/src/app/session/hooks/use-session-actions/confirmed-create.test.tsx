import { act, cleanup, render, waitFor } from '@testing-library/react'
import type { MutableRefObject } from 'react'
import { useEffect } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { checkDispatch } from '@/api/dispatch-signal'
import type { ComposerConfirmedResult, ConfirmedSubmitGuard } from '@/app/chat/composer/confirmed-submit'
import { requestGatewayForAgent } from '@/store/gateway'
import { $activeGatewayProfile, $newChatProfile, $newChatRoute } from '@/store/profile'

import type { ClientSessionState } from '../../../types'

import { confirmCreateRequest } from './confirmed-create'
import type { SessionCreateOverrides } from './create-overrides'

import { useSessionActions } from '.'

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
  requestGatewayForAgent: vi.fn(),
  retainGatewayForAgent: vi.fn(async () => () => undefined)
}))

vi.mock('@/components/pane-shell/tree/store', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  noteActiveTreeGroup: vi.fn(),
  revealTreePane: vi.fn()
}))

const ALICE = { connectionId: 'local', profile: 'alice' }

function guardFor(expect: { connectionId: string; model: string; profile: string }) {
  const settled: ComposerConfirmedResult[] = []
  const guard: ConfirmedSubmitGuard = { expect, settle: result => void settled.push(result), verify: () => null }

  return { guard, settled }
}

function Harness({
  navigate,
  onReady,
  ensureSessionState
}: {
  ensureSessionState: (...args: never[]) => ClientSessionState
  navigate: (...args: never[]) => unknown
  onReady: (create: (overrides?: SessionCreateOverrides) => Promise<string | null>) => void
}) {
  const ref = <T,>(value: T): MutableRefObject<T> => ({ current: value })

  const actions = useSessionActions({
    activeSessionId: null,
    activeSessionIdRef: ref<string | null>(null),
    busyRef: ref(false),
    creatingSessionRef: ref(false),
    ensureSessionState: ensureSessionState as never,
    getRouteToken: () => 'token',
    getRoutedStoredSessionId: () => null,
    navigate: navigate as never,
    requestGateway: async <T,>() => ({}) as T,
    resetViewSync: vi.fn(),
    routedSessionId: null,
    runtimeIdByStoredSessionIdRef: ref(new Map<string, string>()),
    selectedStoredSessionId: null,
    selectedStoredSessionIdRef: ref<string | null>(null),
    sessionStateByRuntimeIdRef: ref(new Map<string, ClientSessionState>()),
    syncSessionStateToView: vi.fn(),
    updateSessionState: () => ({}) as ClientSessionState
  })

  useEffect(() => {
    onReady(overrides => actions.createBackendSessionForSend('hi', overrides))
  }, [actions, onReady])

  return null
}

/** Ambient agent Bob, fresh draft pinned to Alice: the window has not moved off Bob. */
async function mountAliceDraftOverBob(createdModel: string | undefined, subscriptionId?: string) {
  $activeGatewayProfile.set('bob')
  $newChatProfile.set('alice')
  $newChatRoute.set(ALICE)

  vi.mocked(requestGatewayForAgent).mockImplementation(async (_c, _p, method) =>
    method === 'session.create'
      ? {
          info: createdModel === undefined ? {} : { model: createdModel },
          session_id: 'rt-1',
          stored_session_id: 's-1',
          ...(subscriptionId ? { subscription_id: subscriptionId } : {})
        }
      : {}
  )

  const navigate = vi.fn()
  const ensureSessionState = vi.fn(() => ({}) as ClientSessionState)
  let create: ((overrides?: SessionCreateOverrides) => Promise<string | null>) | null = null

  render(<Harness ensureSessionState={ensureSessionState} navigate={navigate} onReady={fn => (create = fn)} />)
  await waitFor(() => expect(create).not.toBeNull())

  const run = (overrides?: SessionCreateOverrides) => act(async () => create!(overrides)) as Promise<string | null>
  const methods = () => vi.mocked(requestGatewayForAgent).mock.calls.map(call => [call[1], call[2]])

  return { ensureSessionState, methods, navigate, run }
}

describe('confirmed submit create barrier', () => {
  beforeEach(() => localStorage.clear())

  afterEach(() => {
    cleanup()
    $newChatProfile.set(null)
    $newChatRoute.set(null)
    $activeGatewayProfile.set('default')
    vi.clearAllMocks()
  })

  it('creates a pinned Alice chat from an ambient Bob window when route and created model match', async () => {
    const { methods, navigate, run } = await mountAliceDraftOverBob('m-alice')
    const { guard, settled } = guardFor({ ...ALICE, model: 'm-alice' })

    await expect(run({ confirmed: guard })).resolves.toBe('rt-1')
    expect(settled).toEqual([])
    expect(methods()).toContainEqual(['alice', 'session.create'])
    expect(methods()).not.toContainEqual(['alice', 'session.close'])
    expect(navigate).toHaveBeenCalled()
  })

  it('refuses before session.create when the captured owner is not the expected agent', async () => {
    const { methods, run } = await mountAliceDraftOverBob('m-alice')
    const { guard, settled } = guardFor({ connectionId: 'local', model: 'm-alice', profile: 'bob' })

    await expect(run({ confirmed: guard })).resolves.toBeNull()
    expect(settled).toEqual([{ actual: ALICE, reason: 'route', status: 'mismatch' }])
    expect(methods()).toEqual([])
  })

  it.each([
    ['a different', 'm-other'],
    ['no', undefined]
  ])('closes a default-pick chat whose backend reports %s initial model, before activation', async (_, model) => {
    const { ensureSessionState, methods, navigate, run } = await mountAliceDraftOverBob(model)
    const { guard, settled } = guardFor({ ...ALICE, model: 'm-alice' })

    await expect(run({ confirmed: guard })).resolves.toBeNull()
    expect(settled).toEqual([{ actual: { model: model ?? '' }, reason: 'model', status: 'mismatch' }])
    expect(methods()).toEqual([
      ['alice', 'session.create'],
      ['alice', 'session.close']
    ])
    expect(ensureSessionState).not.toHaveBeenCalled()
    expect(navigate).not.toHaveBeenCalled()
  })

  it('closes a chat returned after timeout without publishing it or settling again', async () => {
    const { methods, navigate, run } = await mountAliceDraftOverBob('m-alice')
    const { guard, settled } = guardFor({ ...ALICE, model: 'm-alice' })
    guard.isSettled = () => methods().some(([, method]) => method === 'session.create')

    await expect(run({ confirmed: guard })).resolves.toBeNull()
    expect(methods()).toEqual([['alice', 'session.create'], ['alice', 'session.close']])
    expect(navigate).not.toHaveBeenCalled()
    expect(settled).toEqual([])
  })

  it('sends nothing when the guard settles after the socket lease but before session.create is on the wire', async () => {
    const { methods, navigate, run } = await mountAliceDraftOverBob('m-alice')
    const { guard, settled } = guardFor({ ...ALICE, model: 'm-alice' })
    let expired = false
    guard.isSettled = () => expired

    // The wire's own dispatch check (the routed transport honours the 4th request argument).
    vi.mocked(requestGatewayForAgent).mockImplementationOnce(async (_c, _p, _m, _params, _t, signal) => {
      expired = true
      checkDispatch(signal)

      return { info: { model: 'm-alice' }, session_id: 'rt-1', stored_session_id: 's-1' }
    })

    await expect(run({ confirmed: guard })).resolves.toBeNull()
    expect(methods()).toEqual([['alice', 'session.create']])
    expect(navigate).not.toHaveBeenCalled()
    expect(settled).toEqual([])
  })

  it.each([
    ['a model mismatch', (guard: ConfirmedSubmitGuard) => void guard],
    ['a timeout settled during create', (guard: ConfirmedSubmitGuard) => (guard.isSettled = () => true)]
  ])('spends the minted request id after %s, so the next ordinary create is a new chat', async (_, arm) => {
    const { run } = await mountAliceDraftOverBob('m-other')
    const { guard } = guardFor({ ...ALICE, model: 'm-alice' })
    const createIds = () =>
      vi
        .mocked(requestGatewayForAgent)
        .mock.calls.filter(call => call[2] === 'session.create')
        .map(call => (call[3] as { request_id?: string }).request_id)

    vi.mocked(requestGatewayForAgent).mockImplementationOnce(async () => {
      arm(guard)

      return { info: { model: 'm-other' }, session_id: 'rt-1', stored_session_id: 's-1' }
    })
    await expect(run({ confirmed: guard })).resolves.toBeNull()
    await expect(run()).resolves.toBe('rt-1')

    const [rejected, next] = createIds()
    expect(rejected).toBeTruthy()
    expect(next).toBeTruthy()
    expect(next).not.toBe(rejected)
  })

  it('releases a refused canonical chat by session.detach, never session.close or delete', async () => {
    const { methods, run } = await mountAliceDraftOverBob('m-other', 'sub-1')
    const { guard } = guardFor({ ...ALICE, model: 'm-alice' })

    await expect(run({ confirmed: guard })).resolves.toBeNull()
    expect(methods()).toEqual([
      ['alice', 'session.create'],
      ['alice', 'session.detach']
    ])
    expect(vi.mocked(requestGatewayForAgent).mock.calls[1][3]).toEqual({ session_id: 'rt-1', subscription_id: 'sub-1' })
  })

  it('leaves an ordinary send unchanged when the backend reports no model', async () => {
    const { methods, run } = await mountAliceDraftOverBob(undefined)

    await expect(run()).resolves.toBe('rt-1')
    expect(methods()).not.toContainEqual(['alice', 'session.close'])
  })

  it('refuses a manual model override that differs from the expected model, with nothing created', () => {
    const { guard, settled } = guardFor({ ...ALICE, model: 'm-alice' })

    expect(confirmCreateRequest(guard, ALICE, 'alice', { model: 'm-pinned' }, { pending: null } as never)).toBe(false)
    expect(settled).toEqual([{ actual: { model: 'm-pinned' }, reason: 'model', status: 'mismatch' }])
  })
})
