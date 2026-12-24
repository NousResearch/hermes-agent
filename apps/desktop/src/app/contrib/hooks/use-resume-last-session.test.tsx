// @vitest-environment jsdom
import { useStore } from '@nanostores/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import { batch } from 'nanostores'
import { createElement, type ReactNode } from 'react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { bindConfigReadOrigin, setApiRequestConnection, setApiRequestProfile } from '@/hermes'
import { $activeGatewayProfile } from '@/store/profile'
import { setConnection } from '@/store/session'

import { savedResumeLastSession, useResumeLastSession } from './use-resume-last-session'

const createWrapper = () => {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const wrapper = ({ children }: { children: ReactNode }) => createElement(QueryClientProvider, { client }, children)

  return { client, wrapper }
}

const selectScope = (
  profile: string,
  connection: { baseUrl?: string; connectionId?: string; mode: 'local' | 'remote' } | null = {
    connectionId: 'local',
    mode: 'local'
  }
) => {
  batch(() => {
    setConnection(connection ? ({ ...connection, profile } as never) : null)
    setApiRequestConnection(connection?.connectionId ?? null)
    $activeGatewayProfile.set(profile)
    setApiRequestProfile(profile)
  })
}

beforeEach(() => {
  window.localStorage.clear()
  selectScope('work')
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  window.localStorage.clear()
  setApiRequestConnection(null)
  setApiRequestProfile(null)
  setConnection(null)
})

it('keeps each agent’s last answer for the next launch, and only an answer', async () => {
  let resolveFirst!: (value: unknown) => void
  const api = vi
    .fn()
    .mockImplementationOnce(() => new Promise(resolve => (resolveFirst = resolve)))
    .mockRejectedValueOnce(new Error('offline'))
    .mockResolvedValueOnce({ display: { resume_last_session: false } })
    .mockResolvedValueOnce({})

  vi.stubGlobal('hermesDesktop', { api })

  const { wrapper } = createWrapper()
  const pending = renderHook(() => useResumeLastSession('work'), { wrapper })
  expect(pending.result.current).toBeUndefined()
  expect(savedResumeLastSession('work')).toBeUndefined()
  resolveFirst({})
  cleanup()

  // A read that fails falls back to the default (resume) and persists nothing.
  const failed = renderHook(() => useResumeLastSession('work'), { wrapper: createWrapper().wrapper })
  await waitFor(() => expect(failed.result.current).toBe(true))
  expect(savedResumeLastSession('work')).toBeUndefined()
  cleanup()

  const disabled = renderHook(() => useResumeLastSession('work'), { wrapper: createWrapper().wrapper })
  await waitFor(() => expect(disabled.result.current).toBe(false))
  expect(savedResumeLastSession('work')).toBe(false)
  expect(savedResumeLastSession('default')).toBeUndefined()
  cleanup()

  const enabled = renderHook(() => useResumeLastSession('work'), { wrapper: createWrapper().wrapper })
  await waitFor(() => expect(enabled.result.current).toBe(true))
  expect(savedResumeLastSession('work')).toBe(true)
})

it('keeps remote and local resume_last_session values isolated and skips writing without a connection', async () => {
  const remote = { baseUrl: 'https://remote.example', connectionId: 'remote-1', mode: 'remote' as const }
  let reply: unknown = { display: { resume_last_session: false } }
  vi.stubGlobal('hermesDesktop', { api: vi.fn(async () => reply) })

  selectScope('default', null)
  const detached = renderHook(() => useResumeLastSession('default'), { wrapper: createWrapper().wrapper })
  await waitFor(() => expect(detached.result.current).toBeUndefined())
  expect(savedResumeLastSession('default')).toBeUndefined()
  cleanup()

  selectScope('default', { mode: 'local' })
  const localHook = renderHook(() => useResumeLastSession('default'), { wrapper: createWrapper().wrapper })
  await waitFor(() => expect(localHook.result.current).toBe(false))
  expect(savedResumeLastSession('default')).toBe(false)
  cleanup()

  reply = { display: { resume_last_session: true } }
  selectScope('default', remote)
  const remoteHook = renderHook(() => useResumeLastSession('default'), { wrapper: createWrapper().wrapper })
  await waitFor(() => expect(remoteHook.result.current).toBe(true))
  expect(savedResumeLastSession('default')).toBe(false)
  expect(savedResumeLastSession('default', remote)).toBe(true)
  cleanup()

  // A cached record whose origin names another profile or connection must not overwrite local.
  const { client, wrapper } = createWrapper()
  const foreign = { display: { resume_last_session: true } }
  bindConfigReadOrigin(foreign, { connectionId: 'other', profile: 'default' })
  client.setQueryData(['hermes-config-record', 'local'], foreign)
  selectScope('default', { connectionId: 'local', mode: 'local' })
  vi.stubGlobal('hermesDesktop', { api: vi.fn(() => new Promise(() => undefined)) })
  renderHook(() => useResumeLastSession('default'), { wrapper })
  expect(savedResumeLastSession('default')).toBe(false)
  cleanup()

  // An unbound record (no ConfigReadOrigin) is never trusted for persistence.
  client.setQueryData(['hermes-config-record', 'local'], { display: { resume_last_session: true } })
  renderHook(() => useResumeLastSession('default'), { wrapper })
  expect(savedResumeLastSession('default')).toBe(false)
})

it('does not store the previous profile preference while a switched profile config is still loading', async () => {
  selectScope('alpha')
  window.localStorage.setItem('hermes-desktop-resume-last-session-v1:beta', '0')

  let releaseBeta!: (value: unknown) => void
  const betaPending = new Promise(resolve => (releaseBeta = resolve))
  const api = vi.fn(async (req: { profile?: string }) =>
    req.profile === 'alpha' ? { display: { resume_last_session: true } } : betaPending
  )
  vi.stubGlobal('hermesDesktop', { api })

  const { client, wrapper } = createWrapper()
  const { result } = renderHook(() => useResumeLastSession(useStore($activeGatewayProfile)), { wrapper })

  await waitFor(() => expect(savedResumeLastSession('alpha')).toBe(true))
  expect(savedResumeLastSession('beta')).toBe(false)

  // Switch to beta while its fetch is pending; alpha's cached record sits in the same slot.
  await act(async () => {
    selectScope('beta')
    void client.invalidateQueries({ queryKey: ['hermes-config-record'] })
  })
  expect(result.current).toBeUndefined()
  expect(savedResumeLastSession('beta')).toBe(false)

  // Even when beta returns a structurally identical record, the re-stamped origin persists and updates.
  await act(async () => {
    releaseBeta({ display: { resume_last_session: true } })
  })
  await waitFor(() => expect(savedResumeLastSession('beta')).toBe(true))
  expect(result.current).toBe(true)
})

it('refetches when a named remote profile is adopted during a pending default config read (#6)', async () => {
  let resolveDefault!: (value: unknown) => void
  const requests: string[] = []
  const envRemote = { baseUrl: 'https://env.example', mode: 'remote' as const }
  selectScope('default', envRemote)

  const api = vi.fn((req: { profile?: string }) => {
    const prof = req.profile ?? 'default'
    requests.push(prof)

    if (prof === 'default') {
      return new Promise(resolve => (resolveDefault = resolve))
    }

    return Promise.resolve({ display: { resume_last_session: true } })
  })
  vi.stubGlobal('hermesDesktop', { api })

  const { wrapper } = createWrapper()
  const { result } = renderHook(() => useResumeLastSession(useStore($activeGatewayProfile)), { wrapper })
  await waitFor(() => expect(requests).toEqual(['default']))

  // Boot adopts `work` while the `default` request is still in flight.
  act(() => {
    selectScope('work', envRemote)
  })
  expect(result.current).toBeUndefined()

  await act(async () => {
    resolveDefault({ display: { resume_last_session: true } })
  })

  await waitFor(() => expect(requests).toEqual(['default', 'work']))
  await waitFor(() => expect(result.current).toBe(true))
  expect(savedResumeLastSession('work', envRemote)).toBe(true)
})
