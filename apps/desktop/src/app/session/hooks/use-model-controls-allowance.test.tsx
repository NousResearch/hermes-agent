import type { ModelOptionsResult } from '@hermes/shared'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, renderHook, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { useChatBarState } from '@/app/chat/use-chat-bar-state'
import { modelOptionsQueryKey } from '@/lib/model-options'
import { routeAllowance } from '@/lib/route-allowance'
import { $activeSessionId } from '@/store/session'
import { deferred } from '@/test/deferred'

import { A, B, cleanupRevisionFenceState, resetRevisionFenceState } from './model-controls-revision-fence-harness'
import { useModelControls } from './use-model-controls'

vi.mock('@/store/notifications', () => ({ dismissNotification: vi.fn(), notify: vi.fn(), notifyError: vi.fn() }))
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

function setup(sid: string) {
  $activeSessionId.set(sid)
  const client = new QueryClient({ defaultOptions: { queries: { retry: false, staleTime: Infinity } } })
  const key = modelOptionsQueryKey('beta', sid, 'source')
  const reads: Array<ReturnType<typeof deferred<ModelOptionsResult>>> = []
  const mutation = deferred<Record<string, unknown>>()
  const requestGateway = async <T,>(method: string, params?: Record<string, unknown>): Promise<T> => {
    if (method === 'config.set') {
      return mutation.promise as Promise<T>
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
  const { result, rerender } = renderHook(
    (active: string) => {
      const controls = useModelControls({
        cacheOwnerConnectionId: 'source',
        cacheProfile: 'beta',
        queryClient: client,
        requestGateway
      })
      useChatBarState({
        activeGatewayProfile: 'beta',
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
  let pick!: Promise<boolean>
  const start = () => {
    act(() => {
      pick = result.current.selectModel(B)
    })
  }
  const settle = async (accepted: boolean) => {
    await act(async () => {
      if (accepted) {
        mutation.resolve({})
      } else {
        mutation.reject(new Error('rejected'))
      }
      expect(await pick).toBe(accepted)
    })
  }
  const move = (session: string) => {
    act(() => $activeSessionId.set(session))
    rerender(session)
  }
  return { client, current, key, move, reads, settle, start }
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
