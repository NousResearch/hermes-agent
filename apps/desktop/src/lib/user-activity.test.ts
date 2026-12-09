// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { type BrowserBootstrap, browserFetch } from './browser-transport'
import { isUserRecentlyActive, USER_ACTIVE_HEADER } from './user-activity'

const T0 = Date.UTC(2026, 0, 6, 12, 0, 0)

const gatedBootstrap: BrowserBootstrap = {
  authRequired: true,
  basePath: '',
  privateSession: false,
  token: ''
}

function sentHeaders(fetchMock: ReturnType<typeof vi.fn>): Headers {
  const init = fetchMock.mock.calls.at(-1)?.[1] as RequestInit | undefined
  return init?.headers as Headers
}

describe('X-Hermes-User-Active', () => {
  const fetchMock = vi.fn(
    async () => new Response('{"ok":true}', { status: 200, headers: { 'Content-Type': 'application/json' } })
  )

  beforeEach(() => {
    vi.useFakeTimers({ now: T0 })
    localStorage.clear()
    fetchMock.mockClear()
    vi.stubGlobal('fetch', fetchMock)
  })

  afterEach(() => {
    vi.useRealTimers()
    vi.unstubAllGlobals()
  })

  it('rides only the requests that follow a real interaction', async () => {
    expect(isUserRecentlyActive()).toBe(false)
    await browserFetch(gatedBootstrap, { path: '/api/poll' })
    expect(sentHeaders(fetchMock).has(USER_ACTIVE_HEADER)).toBe(false)

    window.dispatchEvent(new KeyboardEvent('keydown'))
    await browserFetch(gatedBootstrap, { path: '/api/poll' })
    expect(sentHeaders(fetchMock).get(USER_ACTIVE_HEADER)).toBe('1')
  })

  it('is gone again once the interaction is older than the freshness window', async () => {
    window.dispatchEvent(new KeyboardEvent('keydown'))
    vi.setSystemTime(T0 + 61_000)
    await browserFetch(gatedBootstrap, { path: '/api/poll' })
    expect(sentHeaders(fetchMock).has(USER_ACTIVE_HEADER)).toBe(false)
  })
});
