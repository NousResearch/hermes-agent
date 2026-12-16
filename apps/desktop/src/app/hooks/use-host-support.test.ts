// @vitest-environment jsdom
import { focusManager, QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, renderHook, waitFor } from '@testing-library/react'
import { createElement, type ReactNode } from 'react'
import { describe, expect, it, vi } from 'vitest'

import type * as HermesApi from '@/hermes'
import { getStatus } from '@/hermes'
import type { StatusResponse } from '@/types/hermes'

import { hostSupportFromStatus, useHostSupport } from './use-host-support'

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<typeof HermesApi>()),
  getStatus: vi.fn()
}))

const statusWith = (fields: Partial<StatusResponse>) => fields as StatusResponse

describe('hostSupportFromStatus', () => {
  it('keeps every control for an older backend or a status that has not answered', () => {
    for (const status of [undefined, null, {}, { version: '0.1' }]) {
      // Except a removal: a backend that does not name `config_unset` keeps what it is asked to drop,
      // and response styles: one that does not name `response_style_traits` saves them unapplied.
      expect(hostSupportFromStatus(status)).toEqual({
        configFile: true,
        configUnset: [],
        realBrowserProfile: true,
        responseStyleTraits: []
      })
    }
  })

  it('turns off only what the backend says it cannot do', () => {
    expect(hostSupportFromStatus({ config_file_tooling: false, real_browser_profile: true })).toEqual({
      configFile: false,
      configUnset: [],
      realBrowserProfile: true,
      responseStyleTraits: []
    })
    expect(hostSupportFromStatus({ config_file_tooling: true, real_browser_profile: false })).toEqual({
      configFile: true,
      configUnset: [],
      realBrowserProfile: false,
      responseStyleTraits: []
    })
  })
})

describe('useHostSupport', () => {
  it('asks again when the user comes back to the window after fixing the machine', async () => {
    // The app's client never refetches on focus by default (lib/query-client).
    const client = new QueryClient({ defaultOptions: { queries: { refetchOnWindowFocus: false, retry: false } } })
    const wrapper = ({ children }: { children: ReactNode }) => createElement(QueryClientProvider, { client }, children)
    vi.mocked(getStatus).mockResolvedValueOnce(
      statusWith({ real_browser_profile: false, real_browser_profile_blocker: 'no_profile' })
    )

    const { result } = renderHook(() => useHostSupport(), { wrapper })
    await waitFor(() => expect(result.current.realBrowserProfile).toBe(false))

    // Opened the browser once (its profile now exists), then switched back to Hermes within a minute.
    vi.mocked(getStatus).mockResolvedValue(statusWith({ real_browser_profile: true }))
    act(() => {
      focusManager.setFocused(false)
      focusManager.setFocused(true)
    })

    await waitFor(() => expect(result.current.realBrowserProfile).toBe(true))
    client.clear()
  })

  it('says it is pending until the first status read settles, answered or failed', async () => {
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    const wrapper = ({ children }: { children: ReactNode }) => createElement(QueryClientProvider, { client }, children)
    const answer = Promise.withResolvers<StatusResponse>()
    vi.mocked(getStatus).mockReturnValueOnce(answer.promise)

    const { result } = renderHook(() => useHostSupport(), { wrapper })
    expect(result.current).toMatchObject({ configFile: true, pending: true })

    answer.reject(new Error('older backend'))
    // A failed read keeps every control, as an older backend that never answers the field does.
    await waitFor(() => expect(result.current).toMatchObject({ configFile: true, pending: false }))
    client.clear()
  })
})
