vi.mock('@/store/profile', async (): Promise<object> => {
  const { atom } = await import('nanostores')

  return { $activeGatewayProfile: atom<string>('default') }
})
vi.mock('@/store/session', async (): Promise<object> => {
  const { atom } = await import('nanostores')

  return { $connection: atom(null), $defaultReasoningEffort: atom<string>('') }
})

import { QueryObserver } from '@tanstack/react-query'
import { atom } from 'nanostores'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { invalidateProfileScopedQueries, queryClient } from '@/lib/query-client'
import type { LocalRuntimeJob } from '@/types/hermes'

import type { LocalModelsOwner } from './local-runtime-jobs'

const reads = vi.hoisted(() => [] as Array<string>)

vi.mock('@/hermes', () => ({
  getLocalModelsJobs: vi.fn(async (scope?: { profile?: string }): Promise<{ jobs: LocalRuntimeJob[] }> => {
    reads.push(scope?.profile ?? '?')

    return { jobs: [] }
  }),
  getLocalModelsStatus: vi.fn(async () => ({ enabled: true, update_available: false }))
}))

vi.mock('@/i18n', () => ({
  translateNow: (key: string, ...args: unknown[]) => (args.length ? `${key}:${args.join(',')}` : key)
}))

vi.mock('@/store/notifications', () => ({ notify: vi.fn(), notifyError: vi.fn() }))

const { followLocalRuntimeJobRoute, localModelsJobsOptions, localModelsKey } = await import('./local-runtime-jobs')

const CONNECTION = 'remote-gateway'
const owner = (profile: string): LocalModelsOwner => ({ connectionId: CONNECTION, profile })
const settle = () => new Promise(resolve => setTimeout(resolve, 20))

// Profiles the window visited earlier: each left behind a mounted jobs
// observer (Settings → Local models, the status pill) with an empty job list.
function attachIdleObservers(count: number): Array<() => void> {
  return Array.from({ length: count }, (_, index) => {
    const idle = owner(`idle-${index}`)
    queryClient.setQueryData(localModelsKey(idle, 'jobs'), [])
    const observer = new QueryObserver(queryClient, { ...localModelsJobsOptions(idle), refetchOnMount: false })

    return observer.subscribe(() => undefined)
  })
}

beforeEach(() => {
  queryClient.clear()
  queryClient.setDefaultOptions({ queries: { ...queryClient.getDefaultOptions().queries, retry: false } })
  reads.length = 0
  $apiRequestScope.set({ connectionId: CONNECTION, profile: 'start' })
})

afterEach(() => {
  queryClient.clear()
})

describe('profile switch with idle local-runtime job observers', () => {
  it.each([1, 5, 10, 20])('a switch reads only the incoming profile with %i idle observers attached', async count => {
    const teardown = attachIdleObservers(count)
    const swap = atom<string | null>(null)
    teardown.push(followLocalRuntimeJobRoute(() => true, queryClient, swap))

    try {
      await settle()
      reads.length = 0

      // What a rail pick does: mark the swap, invalidate profile-scoped
      // caches, publish the new request scope, then settle the swap.
      swap.set('next')
      invalidateProfileScopedQueries()
      $apiRequestScope.set({ connectionId: CONNECTION, profile: 'next' })
      swap.set(null)
      await settle()

      expect(reads).toEqual(['next'])
    } finally {
      teardown.forEach(off => off())
    }
  })

  it('does not discover while the swap target is still pending', async () => {
    const swap = atom<string | null>('next')
    const off = followLocalRuntimeJobRoute(() => true, queryClient, swap)

    try {
      // The primary's transient `default` scope publishes before the pick lands.
      $apiRequestScope.set({ connectionId: CONNECTION, profile: 'default' })
      await settle()
      expect(reads).toEqual([])

      $apiRequestScope.set({ connectionId: CONNECTION, profile: 'next' })
      swap.set(null)
      await settle()
      expect(reads).toEqual(['next'])
    } finally {
      off()
    }
  })

  it('invalidating profile-scoped caches leaves local-runtime job queries alone', async () => {
    const teardown = attachIdleObservers(3)

    try {
      await settle()
      reads.length = 0
      invalidateProfileScopedQueries()
      await settle()

      expect(reads).toEqual([])
      expect(queryClient.getQueryState(localModelsKey(owner('idle-0'), 'jobs'))?.isInvalidated).toBe(false)
    } finally {
      teardown.forEach(off => off())
    }
  })
})
