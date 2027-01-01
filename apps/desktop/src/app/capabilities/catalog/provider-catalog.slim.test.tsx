import { QueryClientProvider } from '@tanstack/react-query'
import { renderHook, waitFor } from '@testing-library/react'
import { createElement, type ReactNode } from 'react'
import { afterEach, expect, it, vi } from 'vitest'

import { queryClient } from '@/lib/query-client'

import { useProviderCatalog } from './provider-catalog'
import official from './provider-fixtures/official-ready.json'
import search from './provider-fixtures/search-first-page.json'

const sources = official.provider_sources
const profile = { connectionId: 'local', profile: 'alice' }

afterEach(() => queryClient.clear())

it('keeps parsed provider entries identical across remounts over the same cached pages', async () => {
  window.hermesDesktop = { api: vi.fn().mockResolvedValue(search) } as unknown as typeof window.hermesDesktop
  const wrapper = ({ children }: { children: ReactNode }) =>
    createElement(QueryClientProvider, { client: queryClient }, children)
  const mount = () => renderHook(() => useProviderCatalog(sources as never, profile, ''), { wrapper })
  const hook = mount()
  await waitFor(() => expect(hook.result.current.entries).toHaveLength(search.results.length))
  const first = hook.result.current.entries
  hook.unmount()
  // A revisit reads the same cached pages. The installed feed memoizes on these entry objects
  // across mounts, so a fresh parse per visit would rebuild the whole merged catalog.
  expect(mount().result.current.entries).toBe(first)
  expect(window.hermesDesktop.api).toHaveBeenCalledTimes(1)
})
