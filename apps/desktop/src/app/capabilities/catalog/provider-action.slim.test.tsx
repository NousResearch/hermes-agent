import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, renderHook, waitFor } from '@testing-library/react'
import { createElement, type ReactNode } from 'react'
import { beforeEach, expect, it, vi } from 'vitest'

import { confirmProvider, reviewProvider } from '@/api/skill-catalog'
import { queryClient } from '@/lib/query-client'
import { $providerActions } from '@/store/provider-actions'

import type { CatalogEntry } from './catalog-data'
import { useProviderAction } from './provider-action'

vi.mock('./provider-catalog', () => ({ PROVIDER_CATALOG_KEY: 'skill-provider-catalog' }))
vi.mock('@/api/client', () => ({ capabilityScoped: (pin: unknown) => pin, profileScopeKey: (pin: unknown) => JSON.stringify(pin) }))
vi.mock('@/lib/query-client', () => ({ queryClient: { invalidateQueries: vi.fn() } }))
vi.mock('@/api/skill-catalog', () => ({ reviewProvider: vi.fn(), confirmProvider: vi.fn() }))
vi.mock('@/lib/slash-completion-cache', () => ({ invalidateSlashCompletions: vi.fn() }))

const entry = { identifier: 'plugin.fixture.team:item', version: '1' } as CatalogEntry
const review = { identifier: entry.identifier, action: 'install', review_token: 'token' }
const pending = { identifier: entry.identifier, action: 'install', state: 'pending', outcome: null, operation_id: 'same-operation' }

beforeEach(() => { $providerActions.set({}); vi.clearAllMocks(); vi.mocked(reviewProvider).mockResolvedValue(review as never) })

function setup() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const wrapper = ({ children }: { children: ReactNode }) => createElement(QueryClientProvider, { client }, children)

  return renderHook(() => useProviderAction({ profile: 'default', connectionId: 'fixture' }), { wrapper })
}

it('reviews pending confirmation again through the provider rather than polling or replaying blind', async () => {
  vi.mocked(confirmProvider).mockResolvedValue(pending as never)
  const hook = setup()
  await act(() => hook.result.current.begin(entry, 'install'))
  await act(() => hook.result.current.confirm([]))
  expect(hook.result.current.state?.operation?.state).toBe('pending')
  await act(() => hook.result.current.begin(entry, 'install'))
  expect(reviewProvider).toHaveBeenCalledTimes(2)
  expect(confirmProvider).toHaveBeenCalledTimes(1)
})

it('drops terminal state on close instead of retaining unbounded history', async () => {
  vi.mocked(confirmProvider).mockResolvedValue({ ...pending, state: 'completed', outcome: 'installed' } as never)
  const hook = setup()
  await act(() => hook.result.current.begin(entry, 'install'))
  await act(() => hook.result.current.confirm([]))
  act(() => hook.result.current.close())
  await waitFor(() => expect(Object.values($providerActions.get()).filter(Boolean)).toHaveLength(0))
})

it('resumes an unknown update by reviewing the same version again after refreshing inventory', async () => {
  vi.mocked(reviewProvider).mockResolvedValue({ ...review, action: 'update', version: '2' } as never)
  vi.mocked(confirmProvider).mockRejectedValue(new Error('outcome_unknown'))
  const hook = setup()
  await act(() => hook.result.current.begin({ ...entry, management: { latest_version: '2' } } as CatalogEntry, 'update'))
  await act(() => hook.result.current.confirm([]))
  expect(hook.result.current.state?.uncertain).toBe(true)
  expect(queryClient.invalidateQueries).toHaveBeenCalled()
  vi.mocked(queryClient.invalidateQueries).mockClear()
  await act(() => hook.result.current.resume())
  expect(queryClient.invalidateQueries).toHaveBeenCalled()
  expect(vi.mocked(reviewProvider).mock.calls.map(call => call.slice(2))).toEqual([['update', '2'], ['update', '2']])
  expect(confirmProvider).toHaveBeenCalledTimes(1)
})
