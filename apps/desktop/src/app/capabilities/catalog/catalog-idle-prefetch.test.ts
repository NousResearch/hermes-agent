// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

const { prefetchQuery } = vi.hoisted(() => ({ prefetchQuery: vi.fn() }))
vi.mock('@/lib/query-client', () => ({ queryClient: { prefetchQuery } }))

import { prefetchCatalogWhenIdle } from './catalog-data'

afterEach(() => {
  prefetchQuery.mockClear()
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

describe('prefetchCatalogWhenIdle', () => {
  it('prefetches using a cancellable timer when idle callbacks are unavailable', () => {
    vi.useFakeTimers()
    vi.stubGlobal('requestIdleCallback', undefined)
    vi.stubGlobal('cancelIdleCallback', undefined)

    prefetchCatalogWhenIdle('plugins')

    expect(prefetchQuery).not.toHaveBeenCalled()
    vi.runOnlyPendingTimers()
    expect(prefetchQuery).toHaveBeenCalledOnce()
  })

  it('cancels the fallback timer when the view unmounts', () => {
    vi.useFakeTimers()
    vi.stubGlobal('requestIdleCallback', undefined)

    const cleanup = prefetchCatalogWhenIdle('plugins')
    cleanup()
    vi.runOnlyPendingTimers()

    expect(prefetchQuery).not.toHaveBeenCalled()
  })
})
