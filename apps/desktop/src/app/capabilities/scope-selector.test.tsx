import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import type { ReactNode } from 'react'
import { MemoryRouter, useNavigate } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import type * as HermesApi from '@/hermes'
import { getProfiles } from '@/hermes'
import type { ProfileInfo } from '@/types/hermes'

vi.mock('@/store/gateway', () => ({ $gateway: atom(null), activeGatewayConnectionId: () => null }))
vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<typeof HermesApi>()),
  getProfiles: vi.fn()
}))
vi.mock('@/lib/query-client', () => ({ invalidateProfileScopedQueries: vi.fn() }))
vi.mock('@/store/starmap', () => ({ reloadOpenStarmapGraph: vi.fn(), resetStarmapGraph: vi.fn() }))

const { $activeGatewayProfile } = await import('@/store/profile')
const { useCapabilityScope } = await import('./scope-selector')

const profile = (name: string, extra: Partial<ProfileInfo> = {}): ProfileInfo => ({
  name,
  is_default: name === 'default',
  path: '',
  has_env: false,
  model: null,
  provider: null,
  skill_count: 0,
  ...extra
})

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
})

it('shows rich single-connection agent names while capability scopes keep canonical profile keys (#146434)', async () => {
  $activeGatewayProfile.set('default')

  const profiles = [
    profile('default'),
    profile('u4e2d-u6587', { bot_title: '  中文研究助手  ' }),
    profile('writing-agent', { display_name: '  Writer  ' }),
    profile('legacy-agent', { bot_title: ' \t ', display_name: '  ' })
  ]

  vi.mocked(getProfiles).mockResolvedValue({ profiles })

  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

  const wrapper = ({ children }: { children: ReactNode }) => (
    <MemoryRouter>
      <QueryClientProvider client={client}>{children}</QueryClientProvider>
    </MemoryRouter>
  )

  try {
    const { result } = renderHook(() => useCapabilityScope({}), { wrapper })
    await waitFor(() => expect(result.current.options.length).toBe(profiles.length))

    expect(result.current.options).toEqual([
      { key: 'default', label: 'Hermes (default)', value: 'default' },
      { key: 'u4e2d-u6587', label: '中文研究助手', value: 'u4e2d-u6587' },
      { key: 'writing-agent', label: 'Writer', value: 'writing-agent' },
      { key: 'legacy-agent', label: 'legacy-agent', value: 'legacy-agent' }
    ])
    act(() => result.current.onChange('u4e2d-u6587'))
    expect(result.current.value).toBe('u4e2d-u6587')
    expect(result.current.profile).toBe('u4e2d-u6587')
    expect(result.current.key).toBe('u4e2d-u6587')
    expect(result.current.label).toBe('中文研究助手')
    expect(profiles[1].name).toBe('u4e2d-u6587')
  } finally {
    client.clear()
  }
})

it('names agents on every connected machine by title, keeping connection and profile as the value (#174558)', async () => {
  vi.mocked(getProfiles).mockResolvedValue({ profiles: [profile('default')] })
  vi.stubGlobal('hermesDesktop', {
    connections: { list: async () => ({ connections: [{ id: 'local' }, { id: 'beta' }] }) },
    getAgentRoster: async () => ({
      agents: [
        { connectionId: 'beta', connectionLabel: 'Beta', profile: 'u5c0f', profileMetadata: { title: '小' } },
        { connectionId: 'beta', connectionLabel: 'Beta', profile: 'ops' }
      ],
      sources: []
    })
  })
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

  const wrapper = ({ children }: { children: ReactNode }) => (
    <MemoryRouter>
      <QueryClientProvider client={client}>{children}</QueryClientProvider>
    </MemoryRouter>
  )

  const { result } = renderHook(() => useCapabilityScope({}), { wrapper })

  await waitFor(() =>
    expect(result.current.options).toEqual([
      { key: 'beta::u5c0f', label: '小 — Beta', value: 'beta::u5c0f' },
      { key: 'beta::ops', label: 'ops — Beta', value: 'beta::ops' }
    ])
  )
  client.clear()
  vi.unstubAllGlobals()
})

it('switches a mounted Connections page to default when a deep link adds agentProfile=default while another profile is active', async () => {
  $activeGatewayProfile.set('ops')
  vi.mocked(getProfiles).mockResolvedValue({ profiles: [profile('default'), profile('ops')] })

  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const wrapper = ({ children }: { children: ReactNode }) => (
    <MemoryRouter initialEntries={['/connections']}>
      <QueryClientProvider client={client}>{children}</QueryClientProvider>
    </MemoryRouter>
  )

  try {
    const { result } = renderHook(
      () => ({
        navigate: useNavigate(),
        scope: useCapabilityScope({})
      }),
      { wrapper }
    )

    expect(result.current.scope.profile).toBe('ops')

    act(() => {
      void result.current.navigate('/connections?tab=messaging&platform=homeassistant&agentProfile=default')
    })

    expect(result.current.scope.profile).toBe('default')
  } finally {
    $activeGatewayProfile.set('default')
    client.clear()
  }
})
