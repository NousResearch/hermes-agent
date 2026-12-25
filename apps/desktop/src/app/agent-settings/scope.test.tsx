import type * as ReactQuery from '@tanstack/react-query'
import { QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import type { ReactNode } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import type { MessagingPlatformsResponse } from '@/hermes'
import { queryClient } from '@/lib/query-client'
import { openRosterBot } from '@/plugins/hermes-bots/roster-actions'
import { $defaultProfileRoute } from '@/store/default-profile'
import { $fleetRoster } from '@/store/fleet-roster'
import { $activeGatewayProfile, $profiles } from '@/store/profile'
import { $settingsScopeOverride } from '@/store/settings-scope'
import type { ProfileInfo } from '@/types/hermes'

import { AgentSettingsView } from './index'

const { queryData } = vi.hoisted(() => ({
  queryData: {
    messaging: undefined as MessagingPlatformsResponse | undefined
  }
}))

vi.mock('@tanstack/react-query', async importOriginal => ({
  ...(await importOriginal<typeof ReactQuery>()),
  useQuery: ({ queryKey }: { queryKey: readonly unknown[] }) =>
    queryKey.includes('messaging') ? { data: queryData.messaging } : {}
}))
vi.mock('../hooks/use-config-record', () => ({ useHermesConfigRecord: () => ({}) }))
vi.mock('../capabilities/skills/skills-data', () => ({ useSkillsQuery: () => ({}) }))
vi.mock('../capabilities/toolsets/toolsets-data', () => ({ useToolsetsQuery: () => ({}) }))
vi.mock('@/plugins/hermes-bots/roster-actions', () => ({ openRosterBot: vi.fn(async () => true) }))

const wrapper = ({ children }: { children: ReactNode }) => (
  <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
)

afterEach(() => {
  cleanup()
  $apiRequestScope.set({ profile: null, connectionId: null })
  $activeGatewayProfile.set('default')
  $defaultProfileRoute.set(null)
  $fleetRoster.set(null)
  $profiles.set([])
  $settingsScopeOverride.set(null)
  queryData.messaging = undefined
  vi.clearAllMocks()
})

it('opens the canonical chat on its owner, lists no chats, and drops the page when the owner changes', async () => {
  $activeGatewayProfile.set('research')
  $apiRequestScope.set({ profile: 'research', connectionId: 'alpha' })
  $fleetRoster.set({
    sources: [],
    agents: [
      {
        profile: 'research',
        targetProfile: 'other',
        connectionId: 'beta',
        connectionKind: 'remote',
        connectionLabel: 'Beta',
        handle: 'research-beta'
      },
      {
        profile: 'research',
        targetProfile: 'default',
        connectionId: 'alpha',
        connectionKind: 'remote',
        connectionLabel: 'Alpha',
        handle: 'research-alpha'
      }
    ]
  })
  const onClose = vi.fn()
  render(
    <MemoryRouter initialEntries={['/settings?agentProfile=research&connection=alpha']}>
      <AgentSettingsView onClose={onClose} owner={{ connectionId: 'alpha', profile: 'research' }} />
    </MemoryRouter>,
    { wrapper }
  )
  await act(async () => fireEvent.click(screen.getByRole('button', { name: 'Chat with agent' })))
  expect(openRosterBot).toHaveBeenCalledWith(
    expect.objectContaining({
      name: 'research',
      targetProfile: 'default',
      connectionId: 'alpha',
      sourceScoped: true
    })
  )
  expect(onClose).toHaveBeenCalledOnce()
  // The agent's settings open on its settings: its chats live in the sidebar, not here.
  expect(screen.queryByRole('button', { name: 'Bot Chat' })).toBeNull()
  expect(screen.queryByRole('button', { name: 'Research notes' })).toBeNull()
  expect(screen.queryByRole('heading', { name: 'Chats' })).toBeNull()
  act(() => $apiRequestScope.setKey('connectionId', 'beta'))
  expect(screen.getByRole('button', { name: 'Open agent' })).toBeTruthy()
})

it.each(['fatal', 'startup_failed', 'retrying', 'gateway_stopped', 'stopped', 'disconnected', 'error', 'failed'])(
  'warns about an enabled configured channel in %s state in both overview surfaces',
  state => {
    $apiRequestScope.set({ profile: 'default', connectionId: 'local' })
    queryData.messaging = {
      platforms: [{ id: 'telegram', name: 'Telegram', configured: true, enabled: true, state }]
    } as MessagingPlatformsResponse
    render(
      <MemoryRouter initialEntries={['/settings?agentProfile=default&connection=local']}>
        <AgentSettingsView onClose={vi.fn()} owner={{ connectionId: 'local', profile: 'default' }} />
      </MemoryRouter>,
      { wrapper }
    )
    expect(screen.getByRole('alert').textContent).toContain('Telegram')
    expect(screen.getByRole('button', { name: /Chat apps/ }).textContent).toMatch(/Telegram|Not set up/)
  }
)

it.each([
  { state: 'connected', enabled: true, expected: 'Telegram' },
  { state: 'fatal', enabled: false, expected: 'Not set up' }
])('does not warn about $state channels when enabled=$enabled', ({ state, enabled, expected }) => {
  $apiRequestScope.set({ profile: 'default', connectionId: 'local' })
  queryData.messaging = {
    platforms: [{ id: 'telegram', name: 'Telegram', configured: true, enabled, state }]
  } as MessagingPlatformsResponse
  render(
    <MemoryRouter initialEntries={['/settings?agentProfile=default&connection=local']}>
      <AgentSettingsView onClose={vi.fn()} owner={{ connectionId: 'local', profile: 'default' }} />
    </MemoryRouter>,
    { wrapper }
  )
  expect(screen.queryByRole('alert')).toBeNull()
  expect(screen.getByRole('button', { name: /Chat apps/ }).textContent).toContain(expected)
})

it.each(['local', null] as const)(
  'shows the Default agent header role for the saved default agent instead of the root profile (connectionId=%s)',
  connectionId => {
    $apiRequestScope.set({ profile: 'analyst', connectionId: 'local' })
    $profiles.set([
      {
        name: 'default',
        path: '/t/default',
        has_env: false,
        is_default: true,
        model: null,
        provider: null,
        skill_count: 0
      },
      {
        name: 'analyst',
        path: '/t/analyst',
        has_env: false,
        is_default: false,
        model: null,
        provider: null,
        skill_count: 0
      }
    ] as ProfileInfo[])
    $defaultProfileRoute.set({ connectionId, profile: 'analyst' })

    const view = render(
      <MemoryRouter initialEntries={['/settings?agentProfile=analyst&connection=local']}>
        <AgentSettingsView onClose={vi.fn()} owner={{ connectionId: 'local', profile: 'analyst' }} />
      </MemoryRouter>,
      { wrapper }
    )

    expect(view.container.querySelector('.agent-management-role')?.textContent).toBe('Default agent')

    view.rerender(
      <MemoryRouter initialEntries={['/settings?agentProfile=default&connection=local']}>
        <AgentSettingsView onClose={vi.fn()} owner={{ connectionId: 'local', profile: 'default' }} />
      </MemoryRouter>
    )
    expect(view.container.querySelector('.agent-management-role')).toBeNull()
  }
)
