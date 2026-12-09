// @vitest-environment jsdom
import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { setApiRequestConnection, setApiRequestProfile } from '@/api/client'
import type * as HermesModule from '@/hermes'
import { queryClient } from '@/lib/query-client'
import type { OAuthProvidersResponse } from '@/types/hermes'

import { disconnectProviderApp, useProviderApps } from './provider-apps'

const { DISCONNECT, LIST } = vi.hoisted(() => ({
  DISCONNECT: vi.fn(async (..._args: unknown[]) => ({ ok: true, provider: 'openai-codex' })),
  LIST: vi.fn<(scope: unknown) => Promise<OAuthProvidersResponse>>()
}))

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<typeof HermesModule>()),
  disconnectOAuthProvider: (...args: unknown[]) => DISCONNECT(...args),
  listOAuthProviders: (scope: unknown) => LIST(scope)
}))

const codex = (loggedIn: boolean, email: string): OAuthProvidersResponse =>
  ({
    providers: [
      {
        cli_command: 'hermes auth add openai-codex',
        docs_url: '',
        flow: 'device_code',
        id: 'openai-codex',
        name: 'ChatGPT or Codex Subscription',
        status: { email, logged_in: loggedIn }
      }
    ]
  }) as OAuthProvidersResponse

function deferred<T>() {
  let resolve!: (value: T) => void
  let reject!: (error: unknown) => void
  const promise = new Promise<T>((ok, fail) => {
    resolve = ok
    reject = fail
  })

  return { promise, reject, resolve }
}

beforeEach(() => {
  queryClient.clear()
  queryClient.setDefaultOptions({ queries: { retry: false, staleTime: 60_000 } })
  setApiRequestProfile(null)
  setApiRequestConnection('machine-a')
})

afterEach(() => {
  cleanup()
  queryClient.clear()
  setApiRequestConnection(null)
  vi.clearAllMocks()
})

describe('provider apps on the Connections page', () => {
  it("never shows one machine's login while acting on another", async () => {
    const machineB = deferred<OAuthProvidersResponse>()
    LIST.mockImplementation(scope =>
      (scope as { connectionId?: string }).connectionId === 'machine-a'
        ? Promise.resolve(codex(true, 'a@example.com'))
        : machineB.promise
    )

    const { result } = renderHook(() => useProviderApps('work', true))

    await waitFor(() => expect(result.current.cards[0]?.ways.hosted?.accountLabel).toBe('a@example.com'))
    expect(result.current.owner).toEqual({ connectionId: 'machine-a', profile: 'work' })

    // Switch machines while B's read is in flight: A's login must not stand in for B's.
    act(() => setApiRequestConnection('machine-b'))

    await waitFor(() => expect(result.current.owner).toEqual({ connectionId: 'machine-b', profile: 'work' }))
    expect(result.current.pending).toBe(true)
    expect(result.current.cards).toEqual([])

    // Disconnect acts on the same pinned owner the drawer shows.
    await act(async () => {
      machineB.resolve(codex(true, 'b@example.com'))
    })
    await waitFor(() => expect(result.current.cards[0]?.ways.hosted?.accountLabel).toBe('b@example.com'))
    await disconnectProviderApp(result.current.cards[0]!, result.current.owner)
    expect(DISCONNECT).toHaveBeenCalledWith('openai-codex', { connectionId: 'machine-b', profile: 'work' })
  })

  it('marks a failed refresh as unconfirmed and drops the warm model picker on Disconnect', async () => {
    LIST.mockResolvedValueOnce(codex(true, 'a@example.com'))
    const { result } = renderHook(() => useProviderApps('work', true))

    await waitFor(() => expect(result.current.cards[0]?.state).toBe('connected'))
    expect(result.current.failed).toBe(false)

    // The next read fails over the cached login: the state is no longer confirmed.
    LIST.mockRejectedValueOnce(new Error('offline'))
    await act(async () => {
      result.current.refetch()
    })
    await waitFor(() => expect(result.current.failed).toBe(true))

    // A warm model catalog must not keep offering the signed-out provider.
    queryClient.setQueryData(['model-options', 'work', 'global'], { providers: [{ slug: 'openai-codex' }] })
    await disconnectProviderApp(result.current.cards[0]!, result.current.owner)
    expect(queryClient.getQueryState(['model-options', 'work', 'global'])?.isInvalidated).toBe(true)
  })
})
