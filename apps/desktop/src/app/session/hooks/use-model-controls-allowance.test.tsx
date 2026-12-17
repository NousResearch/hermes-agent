import type { ModelOptionsResult } from '@hermes/shared'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, renderHook, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { useChatBarState } from '@/app/chat/use-chat-bar-state'
import { modelOptionsQueryKey } from '@/lib/model-options'
import { routeAllowance } from '@/lib/route-allowance'
import type { DeferredModelPick } from '@/store/composer-queued-pick'
import * as Gateway from '@/store/gateway'
import { notify } from '@/store/notifications'
import { startManualProviderOAuth } from '@/store/onboarding'
import { $activeGatewayProfile } from '@/store/profile'
import { $activeSessionId, forgetSessionOwnerHintsForSession, setSessionOwnerHint } from '@/store/session'
import { $sessionTiles } from '@/store/session-states'
import { deferred } from '@/test/deferred'

import { A, B, C, cleanupRevisionFenceState, resetRevisionFenceState } from './model-controls-revision-fence-harness'
import { handleDeferredPickEvent } from './use-message-stream/gateway-event/deferred-pick'
import { handleSessionInfoEvent, handleSessionUpdatedEvent } from './use-message-stream/gateway-event/session-info'
import type { GatewayEventContext } from './use-message-stream/gateway-event/types'
import { useModelControls } from './use-model-controls'

vi.mock('@/store/notifications', () => ({ dismissNotification: vi.fn(), notify: vi.fn(), notifyError: vi.fn() }))
vi.mock('@/store/onboarding', async original => ({
  ...(await original<object>()), startManualProviderOAuth: vi.fn()
}))
vi.mock('@/store/confirm', () => ({ confirm: vi.fn() }))

beforeEach(resetRevisionFenceState)
afterEach(cleanupRevisionFenceState)

function catalog(route: typeof A, percent: number): ModelOptionsResult {
  return {
    ...route,
    providers: [
      {
        models: [route.model],
        name: route.provider,
        slug: route.provider,
        usage: { windows: [{ label: 'Day', resets_at: null, used_percent: percent }] }
      }
    ]
  }
}

function setup(sid: string, setupProfile?: string, cacheProfile = 'beta') {
  $activeSessionId.set(sid)
  const client = new QueryClient({ defaultOptions: { queries: { retry: false, staleTime: Infinity } } })
  const key = modelOptionsQueryKey(cacheProfile, sid, 'source')
  const reads: Array<ReturnType<typeof deferred<ModelOptionsResult>>> = []
  const mutation = deferred<Record<string, unknown>>()
  const newer = deferred<Record<string, unknown>>()
  const requestGateway = async <T,>(method: string, params?: Record<string, unknown>): Promise<T> => {
    if (method === 'config.set') {
      return (String(params?.value).startsWith(`${C.model} `) ? newer : mutation).promise as Promise<T>
    }
    expect(method).toBe('model.options')
    if (params?.session_id === 'other') {
      return catalog(A, 51) as T
    }
    expect(params).toEqual({ explicit_only: true, session_id: sid })
    const read = deferred<ModelOptionsResult>()
    reads.push(read)
    return read.promise as Promise<T>
  }
  const { result, rerender, unmount } = renderHook(
    (active: string) => {
      const controls = useModelControls({
        cacheOwnerConnectionId: 'source',
        cacheProfile,
        setupProfile,
        queryClient: client,
        requestGateway
      })
      useChatBarState({
        activeGatewayProfile: cacheProfile,
        activeSessionId: active,
        contextSuggestions: [],
        currentModel: A.model,
        currentProvider: A.provider,
        gateway: null,
        gatewayOpen: true,
        modelOptionsOwnerConnectionId: 'source',
        requestModelOptionsForOwner: requestGateway
      })
      return controls
    },
    {
      initialProps: sid,
      wrapper: ({ children }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
    }
  )
  const current = () => client.getQueryData<ModelOptionsResult>(key)
  let pick!: Promise<boolean | DeferredModelPick>
  const start = (selection = B) => {
    act(() => {
      pick = result.current.selectModel(selection)
    })
  }
  const settle = async (accepted: boolean, queued = false, revision?: number) => {
    await act(async () => {
      if (accepted) {
        mutation.resolve({ deferred: queued, revision })
      } else {
        mutation.reject(new Error('rejected'))
      }
      if (queued) {
        expect(await pick).toMatchObject({ accepted: true })
      } else {
        expect(await pick).toBe(accepted)
      }
    })
  }
  const move = (session: string) => {
    act(() => $activeSessionId.set(session))
    rerender(session)
  }
  return { client, current, key, move, newer, pick: () => pick, reads, result, settle, start, unmount }
}

it('reads the restored session again after rejection, never restoring cached quota', async () => {
  const h = setup('rejected')
  await act(async () => h.reads[0].resolve(catalog(A, 92)))
  expect(routeAllowance(h.current())).toMatchObject({ state: 'live' })
  h.start()
  expect(routeAllowance(h.current())).toBeUndefined()
  await h.settle(false)
  expect(h.current()?.model).toBe(A.model)
  expect(routeAllowance(h.current())).toBeUndefined()
  expect(h.reads).toHaveLength(2)
  await act(async () => h.reads[1].resolve(catalog(A, 23)))
  expect(routeAllowance(h.current())).toMatchObject({ windows: [{ usedFraction: 0.23 }] })
})

it('discards an earlier session read during the switch and after confirmation', async () => {
  const h = setup('late')
  h.start()
  await act(async () => h.reads[0].resolve(catalog(A, 92)))
  expect(h.current()?.model).toBe(B.model)
  expect(routeAllowance(h.current())).toBeUndefined()
  await h.settle(true)
  await waitFor(() => expect(h.reads).toHaveLength(2))
  await act(async () => h.reads[1].resolve(catalog(B, 23)))
  expect(h.current()?.model).toBe(B.model)
  expect(routeAllowance(h.current())).toMatchObject({ windows: [{ usedFraction: 0.23 }] })
})

it('keeps a late response off the confirmed route and leaves a different active session alone', async () => {
  const h = setup('away')
  h.start()
  h.move('other')
  const other = modelOptionsQueryKey('beta', 'other', 'source')
  await waitFor(() =>
    expect(routeAllowance(h.client.getQueryData<ModelOptionsResult>(other))).toMatchObject({
      windows: [{ usedFraction: 0.51 }]
    })
  )
  const baseline = h.client.getQueryData(other)
  await h.settle(false)
  expect(h.reads).toHaveLength(1)
  expect(h.client.getQueryState(h.key)?.isInvalidated).toBe(true)
  expect(h.client.getQueryData(other)).toBe(baseline)
  h.move('away')
  await waitFor(() => expect(h.reads).toHaveLength(2))
  await act(async () => h.reads[1].resolve(catalog(A, 23)))
  await act(async () => h.reads[0].resolve(catalog(A, 92)))
  expect(routeAllowance(h.current())).toMatchObject({ windows: [{ usedFraction: 0.23 }] })
})

it('keeps a pricing refetch from publishing pre-switch usage while rejection is pending', async () => {
  const h = setup('poll')
  h.start()
  await act(async () => {
    const polling = h.client.invalidateQueries({ queryKey: h.key })
    h.reads[1]?.resolve(catalog(A, 92))
    await polling
  })
  expect(h.current()?.model).toBe(B.model)
  expect(routeAllowance(h.current())).toBeUndefined()
  await h.settle(false)
  await act(async () => h.reads.at(-1)?.resolve(catalog(A, 23)))
  expect(routeAllowance(h.current())).toMatchObject({ windows: [{ usedFraction: 0.23 }] })
})

function receipt(client: QueryClient, sid: string, payload: Record<string, unknown>, connectionId = 'source', profile = 'beta') {
  const dropped = payload.key === 'model_switch.dropped'
  const type = dropped ? 'notification.show' : payload.operation ? 'session.updated' : 'session.info'
  const ctx = {
    deps: {
      activeGatewayProfile: 'beta',
      activeSessionIdRef: { current: 'other' },
      queryClient: client,
      sessionInterrupted: () => false,
      sessionStateByRuntimeIdRef: { current: new Map([[sid, { ...B, modelRevision: 7, revision: 7 }]]) },
      updateSessionState: vi.fn(),
      scheduleSessionsRefresh: vi.fn()
    },
    event: { connectionId, profile, session_id: sid, type },
    explicitSid: sid,
    fromActiveSource: () => false,
    isActiveEvent: false,
    payload,
    sessionId: sid
  } as unknown as GatewayEventContext
  act(() => {
    if (dropped || payload.status === 'refused') {
      handleDeferredPickEvent(ctx)
    } else if (payload.operation) {
      handleSessionUpdatedEvent(ctx)
    } else {
      handleSessionInfoEvent(ctx)
    }
  })
}

it('keeps queued quota hidden through turn end and refetches on matching running info even without a route delta', async () => {
  const sid = 'queued'
  const h = setup(sid)
  await act(async () => h.reads[0].resolve(catalog(A, 61)))
  h.start()
  await h.settle(true, true)
  receipt(h.client, sid, { ...B, running: false })
  receipt(h.client, sid, { ...B, running: true }, 'other')
  receipt(h.client, sid, { ...B, running: true, revision: 6 })
  await act(async () => {
    const poll = h.client.invalidateQueries({ queryKey: h.key })
    h.reads[1]?.resolve(catalog(A, 61))
    await poll
  })
  expect(routeAllowance(h.current())).toBeUndefined()
  expect(h.reads).toHaveLength(1)
  receipt(h.client, sid, { ...B, running: true, revision: 8 })
  await waitFor(() => expect(h.reads).toHaveLength(2))
  await act(async () => h.reads[1].resolve(catalog(B, 33)))
  expect(routeAllowance(h.current())).toMatchObject({ windows: [{ usedFraction: 0.33 }] })
  receipt(h.client, sid, { ...B, running: true, revision: 8 })
  expect(h.reads).toHaveLength(2)
})

it('keeps the queued catalog when running info echoes a pending switch', async () => {
  const sid = 'pending-echo'
  const h = setup(sid)
  await act(async () => h.reads[0].resolve(catalog(A, 61)))
  h.start()
  await h.settle(true, true)
  receipt(h.client, sid, { ...B, running: true, model_switch_pending: true })
  await act(async () => h.reads[1]?.resolve(catalog(A, 61)))
  expect(h.reads).toHaveLength(1)
  expect(h.current()).toMatchObject(B)
  expect(routeAllowance(h.current())).toBeUndefined()
  receipt(h.client, sid, { ...B, running: true, model_switch_pending: false })
  await waitFor(() => expect(h.reads).toHaveLength(2))
  await act(async () => h.reads[1].resolve(catalog(B, 33)))
  expect(routeAllowance(h.current())).toMatchObject({ windows: [{ usedFraction: 0.33 }] })
})

it('releases the queued catalog on an explicit drop after unmount', async () => {
  const sid = 'dropped'
  const h = setup(sid)
  await act(async () => h.reads[0].resolve(catalog(A, 61)))
  h.start()
  await h.settle(true, true)
  h.unmount()
  receipt(h.client, sid, { key: 'model_switch.dropped', target_model: B.model, target_provider: B.provider })
  const refresh = h.client.refetchQueries({ queryKey: h.key, stale: true })
  expect(h.reads).toHaveLength(2)
  h.reads[1].resolve(catalog(A, 22))
  await refresh
  expect(h.current()).toMatchObject(A)
  expect(routeAllowance(h.current())).toMatchObject({ windows: [{ usedFraction: 0.22 }] })
})

const ownerRoute = { connectionId: 'source', profile: 'desktop-alias', targetProfile: 'beta' }

it.each([
  ['primary', 'beta'], ['primary', 'desktop-alias'], ['tile', 'beta'], ['tile', 'desktop-alias'], ['hinted tile', 'beta']
])('settles a remote OAuth refusal on the %s catalog from %s', async (pane, profile) => {
  const sid = `remote-${pane}-${profile}`
  if (pane === 'tile') {
    $sessionTiles.set([{ ownerRoute, storedSessionId: sid }])
  } else {
    setSessionOwnerHint(sid, ownerRoute)
    if (pane === 'hinted tile') {
      $sessionTiles.set([{ storedSessionId: sid }])
    }
  }
  const connection = vi.spyOn(Gateway, 'activeGatewayConnectionId')
  if (pane === 'primary' && profile === 'beta') {
    connection.mockReturnValue(ownerRoute.connectionId)
    $activeGatewayProfile.set(ownerRoute.profile)
  }
  const h = pane === 'primary' ? setup(sid, undefined, ownerRoute.profile) : setup(sid, ownerRoute.profile)
  try {
    await act(async () => h.reads[0].resolve(catalog(A, 61)))
    h.start()
    await h.settle(true, true)
    const answer = await h.pick()
    const settled = vi.fn()
    if (typeof answer === 'object') {
      void answer.committed?.then(settled)
    }
    const refusal = { ...A, operation: 'model', status: 'refused', target_model: B.model,
      target_provider: B.provider, reason: 'provider_reauth_required', field: 'nous' }
    receipt(h.client, sid, refusal, 'another', profile)
    receipt(h.client, sid, { ...refusal, target_provider: 'older' }, 'source', profile)
    await Promise.resolve()
    expect(settled).not.toHaveBeenCalled()
    expect(h.reads).toHaveLength(1)
    await act(async () => { receipt(h.client, sid, refusal, 'source', profile) })
    expect(settled).toHaveBeenCalledWith(null)
    expect(h.reads).toHaveLength(2)
    await act(async () => h.reads[1].resolve(catalog(A, 22)))
    expect(h.current()).toMatchObject(A)
    const toast = vi.mocked(notify).mock.lastCall?.[0]
    toast?.action?.onClick()
    expect(startManualProviderOAuth).toHaveBeenLastCalledWith('nous', { connectionId: 'source', profile: 'desktop-alias' })
  } finally {
    h.unmount()
    connection.mockRestore()
    $activeGatewayProfile.set('default')
    $sessionTiles.set([])
    forgetSessionOwnerHintsForSession(sid)
  }
})

it.each([
  ['explicit', { operation: 'model', revision: 8 }],
  ['explicit', { operation: 'model', revision: 7 }],
  ['explicit', { model_switch_pending: false }],
  ['explicit', { running: true, model_switch_pending: false }],
  ['explicit', { running: true, revision: 8 }],
  ['hinted', { operation: 'model', revision: 8 }]
] as const)('commits a remote tile pick with a %s route and releases its target catalog on an alias event %j', async (source, frame) => {
  const sid = 'tile-runtime'
  const tile = { runtimeId: sid, storedSessionId: 'tile-stored' }
  if (source === 'hinted') {
    setSessionOwnerHint(tile.storedSessionId, ownerRoute)
    $sessionTiles.set([tile])
  } else {
    $sessionTiles.set([{ ...tile, ownerRoute }])
  }
  const h = setup(sid, ownerRoute.profile)
  try {
    await act(async () => h.reads[0].resolve(catalog(A, 61)))
    h.start()
    await h.settle(true, true, 6)
    const answer = await h.pick()
    const settled = vi.fn()
    if (typeof answer === 'object') {
      void answer.committed?.then(settled)
    }
    await act(async () => {
      receipt(h.client, sid, { ...B, ...frame, session_id: sid }, 'source', ownerRoute.profile)
    })
    expect(settled).toHaveBeenCalledWith(B)
    expect(h.reads).toHaveLength(2)
    await act(async () => h.reads[1].resolve(catalog(B, 33)))
    expect(h.current()).toMatchObject(B)
  } finally {
    h.unmount()
    $sessionTiles.set([])
    forgetSessionOwnerHintsForSession(tile.storedSessionId)
  }
})

it('refetches the committed route after refusal of the queued pick', async () => {
  const sid = 'refusal'
  const h = setup(sid)
  await act(async () => h.reads[0].resolve(catalog(A, 61)))
  h.start()
  await h.settle(true, true)
  receipt(h.client, sid, { ...A, status: 'refused', operation: 'model', target_model: B.model })
  await waitFor(() => expect(h.reads).toHaveLength(2))
  expect(routeAllowance(h.current())).toBeUndefined()
  await act(async () => h.reads[1].resolve(catalog(A, 22)))
  expect(routeAllowance(h.current())).toMatchObject({ windows: [{ usedFraction: 0.22 }] })
})

it.each([7, 8])('releases the exact queued catalog on canonical model commit at revision %i', async revision => {
  const sid = `canonical-${revision}`
  const h = setup(sid)
  await act(async () => h.reads[0].resolve(catalog(A, 61)))
  h.start()
  await h.settle(true, true, 6)
  const frame = { ...B, execution_generation: 2, operation: 'model', revision, session_id: sid }
  // A model-only info may already have advanced modelRevision before the owner publishes the commit.
  receipt(h.client, sid, { ...B, revision: 7 })
  receipt(h.client, sid, { ...frame, revision: 6 })
  receipt(h.client, sid, { ...frame, session_id: 'another' })
  receipt(h.client, sid, { ...frame, status: 'deferred' })
  receipt(h.client, sid, { ...frame, ...A })
  receipt(h.client, sid, { ...frame, provider: A.provider })
  receipt(h.client, sid, frame, 'different')
  receipt(h.client, sid, frame, 'source', 'other')
  expect(h.reads).toHaveLength(1)
  expect(routeAllowance(h.current())).toBeUndefined()
  receipt(h.client, sid, frame)
  await waitFor(() => expect(h.reads).toHaveLength(2))
  await act(async () => h.reads[1].resolve(catalog(B, 33)))
  receipt(h.client, sid, frame)
  receipt(h.client, sid, { running: true, revision })
  expect(h.reads).toHaveLength(2)
  expect(routeAllowance(h.current())).toMatchObject({ windows: [{ usedFraction: 0.33 }] })
})

it('releases the queued catalog on a normalized deferred commit', async () => {
  const sid = 'normalized'
  const h = setup(sid)
  const selection = { model: 'claude-opus-5-5', provider: 'nous' }
  const applied = { model: 'anthropic/claude-opus-5.5', provider: 'nous' }
  await act(async () => h.reads[0].resolve(catalog(A, 61)))
  h.start(selection)
  await h.settle(true, true, 7)
  const frame = { ...applied, operation: 'model', revision: 8, session_id: sid }
  receipt(h.client, sid, { ...frame, target_model: 'another', target_provider: selection.provider })
  expect(h.reads).toHaveLength(1)
  receipt(h.client, sid, frame)
  await waitFor(() => expect(h.reads).toHaveLength(2))
  await act(async () => h.reads[1].resolve(catalog(applied, 33)))
  expect(h.current()?.model).toBe(applied.model)
  expect(routeAllowance(h.current())).toMatchObject({ windows: [{ usedFraction: 0.33 }] })
})

it('does not treat a replay at the deferred receipt revision as a new commit', async () => {
  const sid = 'replayed'
  const h = setup(sid)
  await act(async () => h.reads[0].resolve(catalog(A, 61)))
  h.start()
  await h.settle(true, true, 7)
  const frame = { ...B, operation: 'model', session_id: sid }
  receipt(h.client, sid, { ...frame, revision: 7 })
  expect(h.reads).toHaveLength(1)
  expect(routeAllowance(h.current())).toBeUndefined()
  receipt(h.client, sid, { ...frame, revision: 8 })
  await waitFor(() => expect(h.reads).toHaveLength(2))
  await act(async () => h.reads[1].resolve(catalog(B, 33)))
  expect(routeAllowance(h.current())).toMatchObject({ windows: [{ usedFraction: 0.33 }] })
})

it.each([false, true])('holds the confirmed route across overlapping picks (newer wins: %s)', async newerWins => {
  const sid = `overlap-${newerWins}`
  const h = setup(sid)
  await act(async () => h.reads[0].resolve(catalog(A, 61)))
  h.start()
  let next!: Promise<boolean | DeferredModelPick>
  act(() => {
    next = h.result.current.selectModel(C)
  })
  if (newerWins) {
    await act(async () => {
      h.newer.resolve({ deferred: true })
      expect(await next).toMatchObject({ accepted: true })
    })
  }
  await h.settle(true, true)
  if (!newerWins) {
    await act(async () => {
      h.newer.reject(new Error('rejected'))
      expect(await next).toBe(false)
    })
  }
  const target = newerWins ? C : B
  receipt(h.client, sid, { ...(newerWins ? B : C), operation: 'model', revision: 8, session_id: sid })
  expect(h.reads).toHaveLength(1)
  expect(routeAllowance(h.current())).toBeUndefined()
  receipt(h.client, sid, { ...target, operation: 'model', revision: 9, session_id: sid })
  await waitFor(() => expect(h.reads).toHaveLength(2))
  await act(async () => h.reads[1].resolve(catalog(target, 33)))
  expect(routeAllowance(h.current())).toMatchObject({ windows: [{ usedFraction: 0.33 }] })
})
