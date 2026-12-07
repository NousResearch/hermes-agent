// @vitest-environment jsdom
import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { searchSessions } from '@/hermes'
import type { SessionSearchResponse } from '@/types/hermes'

import { useServerSessionSearch } from './use-server-session-search'

vi.mock(import('@/hermes'), async importOriginal => ({ ...(await importOriginal()), searchSessions: vi.fn() }))

const search = vi.mocked(searchSessions)
const tick = () => act(async () => void (await vi.advanceTimersByTimeAsync(200)))
const hit = { session_id: 'old-hit', session_started: null, model: null, role: null, snippet: 'hit', source: null }

beforeEach(() => {
  vi.useFakeTimers()
  search.mockReset()
})

afterEach(() => {
  cleanup()
  vi.useRealTimers()
})

describe('useServerSessionSearch', () => {
  it('distinguishes failure from no matches and retries the same search', async () => {
    search.mockRejectedValueOnce(new Error('offline')).mockResolvedValueOnce({ results: [] })
    const { result } = renderHook(() => useServerSessionSearch('budget', 'default'))
    expect(result.current.searchPending).toBe(true)
    expect(search).not.toHaveBeenCalled()
    await tick()
    expect(result.current).toMatchObject({ searchPending: false, searchFailed: true, serverMatches: [] })

    act(() => result.current.retrySearch())
    expect(result.current).toMatchObject({ searchPending: true, searchFailed: false })
    await tick()
    expect(search.mock.calls).toEqual([
      ['budget', 'default'],
      ['budget', 'default']
    ])
    expect(result.current).toMatchObject({ searchPending: false, searchFailed: false, serverMatches: [] })
  })

  it('hides previous profile hits immediately and ignores a superseded response', async () => {
    let finishWork!: (response: SessionSearchResponse) => void
    search.mockResolvedValueOnce({ results: [hit] }).mockReturnValueOnce(new Promise(resolve => (finishWork = resolve)))

    const { result, rerender } = renderHook(({ query, profile }) => useServerSessionSearch(query, profile), {
      initialProps: { query: 'budget', profile: 'default' }
    })

    await tick()
    expect(result.current.serverMatches).toEqual([hit])

    rerender({ query: 'budget', profile: 'work' })
    expect(result.current).toMatchObject({ searchPending: true, serverMatches: [] })
    await tick()
    expect(search).toHaveBeenLastCalledWith('budget', 'work')

    rerender({ query: '', profile: 'work' })
    await act(async () => finishWork({ results: [hit] }))
    expect(result.current).toMatchObject({ searchPending: false, searchFailed: false, serverMatches: [] })
  })
})
