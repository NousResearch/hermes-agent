import { QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, type RenderOptions, screen, waitFor, within } from '@testing-library/react'
import type { ReactNode } from 'react'
import { MemoryRouter, useLocation } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { en } from '@/i18n/en'
import { queryClient } from '@/lib/query-client'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $defaultProfileRoute } from '@/store/default-profile'
import type * as FleetRosterStore from '@/store/fleet-roster'
import { refreshFleetRoster } from '@/store/fleet-roster'
import type * as ProfileStore from '@/store/profile'
import { $profiles, refreshProfiles } from '@/store/profile'

import type { SimplifiedAgent } from '../chat/sidebar/use-simplified-agents'

import { AgentDirectory, AgentNavigation } from './directory'
import { $lastViewedAgent } from './landing'

let narrow = false

vi.mock('@/hooks/use-media-query', () => ({ matchesQuery: () => false, useMediaQuery: () => narrow }))
vi.mock('../chat/sidebar/use-fleet-roster', () => ({ useFleetRoster: () => {} }))
const roster: { agents: SimplifiedAgent[]; owner: string | null } = { agents: [], owner: 'alpha' }

const twoAgents: SimplifiedAgent[] = [
  { id: 'a', label: 'Research', profile: 'research', connectionId: 'alpha', gateway: 'Laptop' },
  { id: 'b', label: 'Research', profile: 'research', connectionId: 'beta', gateway: 'Studio' }
]

vi.mock('../chat/sidebar/use-simplified-agents', () => ({
  useSimplifiedAgents: () => ({ owner: roster.owner, agents: roster.agents })
}))
vi.mock('@/store/profile', async importOriginal => ({
  ...(await importOriginal<typeof ProfileStore>()),
  refreshProfiles: vi.fn(async () => [])
}))
vi.mock('@/store/fleet-roster', async importOriginal => ({
  ...(await importOriginal<typeof FleetRosterStore>()),
  refreshFleetRoster: vi.fn(async () => undefined)
}))
beforeEach(() => {
  roster.agents = twoAgents
  roster.owner = 'alpha'
})
afterEach(() => {
  cleanup()
  queryClient.clear()
  vi.clearAllMocks()
  $profiles.set([])
  $defaultProfileRoute.set(null)
  $connectionsRegistry.set(null)
  $lastViewedAgent.set(null)
})

const withQueries: RenderOptions['wrapper'] = ({ children }: { children: ReactNode }) => (
  <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
)

function Route() {
  const location = useLocation()

  return (
    <output aria-label="route">
      {location.pathname}
      {location.search}
    </output>
  )
}

it('lands on the full-page Agents directory instead of auto-redirecting (HADESK-265)', () => {
  narrow = false
  render(
    <MemoryRouter>
      <AgentDirectory onClose={vi.fn()} />
      <Route />
    </MemoryRouter>,
    { wrapper: withQueries }
  )
  expect(screen.getByLabelText('route').textContent).toBe('/')
  expect(screen.getByRole('button', { name: 'Research · Studio' })).toBeTruthy()
  fireEvent.click(screen.getByRole('button', { name: 'Research · Studio' }))
  expect(screen.getByLabelText('route').textContent).toBe('/settings?agentProfile=research&connection=beta')
})

it('lists agents in a narrow window and opens the chosen gateway/profile identity', () => {
  narrow = true
  render(
    <MemoryRouter>
      <AgentDirectory onClose={vi.fn()} />
      <Route />
    </MemoryRouter>,
    { wrapper: withQueries }
  )
  // A two-agent roster is scanned, not searched.
  expect(screen.queryByRole('textbox')).toBeNull()
  fireEvent.click(screen.getByRole('button', { name: 'Research · Studio' }))
  expect(screen.getByLabelText('route').textContent).toBe('/settings?agentProfile=research&connection=beta')
})

it('opens agent creation from the narrow list without navigating', () => {
  narrow = true
  render(
    <MemoryRouter>
      <AgentDirectory onClose={vi.fn()} />
      <Route />
    </MemoryRouter>,
    { wrapper: withQueries }
  )
  fireEvent.click(screen.getByRole('button', { name: en.profiles.newProfile }))
  expect(screen.getByRole('dialog', { name: en.profiles.newProfile })).toBeTruthy()
  fireEvent.click(screen.getByRole('button', { name: en.common.cancel }))
  expect(screen.queryByRole('dialog')).toBeNull()
  expect(screen.getByLabelText('route').textContent).toBe('/')
})

it.each(['panel=settings&tab=agent:instructions&page=main', 'panel=history'])(
  'keeps the current tab (%s) when the sidebar opens another agent',
  current => {
    narrow = false
    roster.agents = [
      { id: 'a', label: 'Research', profile: 'research', connectionId: 'alpha', gateway: 'Laptop' },
      { id: 'b', label: 'Ops', profile: 'ops', connectionId: 'beta', gateway: 'Studio' }
    ]
    render(
      <MemoryRouter initialEntries={[`/settings?agentProfile=research&connection=alpha&${current}`]}>
        <AgentNavigation connectionId="alpha" profile="research" />
        <Route />
      </MemoryRouter>,
      { wrapper: withQueries }
    )

    fireEvent.click(screen.getByRole('button', { name: 'Ops · Studio' }))
    // The sidebar moves between agents; the tab (and its section) is the page's own business.
    const expected = new URLSearchParams(`agentProfile=research&connection=alpha&${current}`)
    expected.set('agentProfile', 'ops')
    expected.set('connection', 'beta')
    expect(screen.getByLabelText('route').textContent).toBe(`/settings?${expected}`)
  }
)

it.each([true, false])('keeps default identity attached to its machine (is_default=%s)', isDefault => {
  $profiles.set([
    {
      name: 'research',
      path: '/alpha/research',
      has_env: false,
      is_default: isDefault,
      model: null,
      provider: null,
      skill_count: 0
    }
  ])
  render(
    <MemoryRouter>
      <AgentNavigation connectionId="alpha" profile="research" />
    </MemoryRouter>,
    { wrapper: withQueries }
  )
  const local = screen.getByRole('button', { name: 'Research · Laptop' })
  const remote = screen.getByRole('button', { name: 'Research · Studio' })

  expect(Boolean(within(local).queryByText(en.profiles.defaultBadge))).toBe(isDefault)
  expect(within(remote).queryByText(en.profiles.defaultBadge)).toBeNull()
})

it.each(['directory', 'navigation'])(
  'ends an empty roster that failed to load in a Retry, not a loader (%s)',
  async at => {
    narrow = false
    roster.agents = []
    vi.mocked(refreshProfiles).mockRejectedValueOnce(new Error('gateway unreachable'))
    render(
      <MemoryRouter>
        {at === 'directory' ? (
          <AgentDirectory onClose={vi.fn()} />
        ) : (
          <AgentNavigation connectionId="alpha" profile="research" />
        )}
      </MemoryRouter>,
      { wrapper: withQueries }
    )

    expect(await screen.findByText('gateway unreachable')).toBeTruthy()
    expect(refreshFleetRoster).toHaveBeenCalledWith({ force: true })
    roster.agents = twoAgents
    fireEvent.click(screen.getByRole('button', { name: en.common.retry }))
    await waitFor(() => expect(screen.queryByText('gateway unreachable')).toBeNull())
    expect(refreshProfiles).toHaveBeenCalledTimes(2)
  }
)

it.each(['local', null] as const)(
  'moves the DEFAULT badge and Agents landing target to the saved default agent (connectionId=%s)',
  connectionId => {
    narrow = false
    roster.owner = 'local'
    roster.agents = [
      { id: 'def', label: 'default', profile: 'default', connectionId: 'local', gateway: 'This device' },
      { id: 'an', label: 'analyst', profile: 'analyst', connectionId: 'local', gateway: 'This device' }
    ]
    $profiles.set([
      {
        name: 'default',
        path: '/home/user/.hermes',
        has_env: false,
        is_default: true,
        model: null,
        provider: null,
        skill_count: 0
      },
      {
        name: 'analyst',
        path: '/home/user/.hermes/profiles/analyst',
        has_env: false,
        is_default: false,
        model: null,
        provider: null,
        skill_count: 0
      }
    ])
    $defaultProfileRoute.set({ connectionId, profile: 'analyst' })

    const nav = render(
      <MemoryRouter>
        <AgentNavigation connectionId="local" profile="analyst" />
      </MemoryRouter>,
      { wrapper: withQueries }
    )

    expect(
      within(screen.getByRole('button', { name: 'default · This device' })).queryByText(en.profiles.defaultBadge)
    ).toBeNull()
    expect(
      within(screen.getByRole('button', { name: 'analyst · This device' })).getByText(en.profiles.defaultBadge)
    ).toBeTruthy()
    nav.unmount()

    render(
      <MemoryRouter>
        <AgentDirectory onClose={vi.fn()} />
        <Route />
      </MemoryRouter>,
      { wrapper: withQueries }
    )
    expect(screen.getByLabelText('route').textContent).toBe('/')
    expect(
      within(screen.getByRole('button', { name: 'analyst · This device' })).getByText(
        new RegExp(`^${en.profiles.defaultBadge} · `)
      )
    ).toBeTruthy()
  }
)

it('moves the DEFAULT badge to a remote saved default agent and restores fallback when cleared', () => {
  $profiles.set([
    {
      name: 'research',
      path: '/alpha/research',
      has_env: false,
      is_default: true,
      model: null,
      provider: null,
      skill_count: 0
    }
  ])
  $defaultProfileRoute.set({ connectionId: 'beta', profile: 'research' })

  const view = render(
    <MemoryRouter>
      <AgentNavigation connectionId="alpha" profile="research" />
    </MemoryRouter>,
    { wrapper: withQueries }
  )

  const laptop = screen.getByRole('button', { name: 'Research · Laptop' })
  const studio = screen.getByRole('button', { name: 'Research · Studio' })

  expect(within(laptop).queryByText(en.profiles.defaultBadge)).toBeNull()
  expect(within(studio).getByText(en.profiles.defaultBadge)).toBeTruthy()

  $defaultProfileRoute.set(null)
  view.rerender(
    <MemoryRouter>
      <AgentNavigation connectionId="alpha" profile="research" />
    </MemoryRouter>
  )
  expect(within(laptop).getByText(en.profiles.defaultBadge)).toBeTruthy()
  expect(within(studio).queryByText(en.profiles.defaultBadge)).toBeNull()
})

it('keeps the fallback DEFAULT badge on the primary machine while viewing a secondary machine', () => {
  roster.owner = 'alpha'
  roster.agents = [
    { id: 'loc', label: 'default', profile: 'default', connectionId: 'local', gateway: 'This device' },
    { id: 'rem', label: 'default', profile: 'default', connectionId: 'alpha', gateway: 'Laptop' }
  ]
  $connectionsRegistry.set({
    connections: [
      { id: 'local', kind: 'local', label: 'This device' },
      { id: 'alpha', kind: 'remote', label: 'Laptop' }
    ],
    launchMode: 'primary',
    lastUsed: 'alpha',
    primary: 'local',
    version: 1
  } as never)
  $profiles.set([
    {
      name: 'default',
      path: '/alpha',
      has_env: false,
      is_default: true,
      model: null,
      provider: null,
      skill_count: 0
    }
  ])

  render(
    <MemoryRouter>
      <AgentNavigation connectionId="alpha" profile="default" />
    </MemoryRouter>,
    { wrapper: withQueries }
  )
  expect(
    within(screen.getByRole('button', { name: 'default · This device' })).getByText(en.profiles.defaultBadge)
  ).toBeTruthy()
  expect(
    within(screen.getByRole('button', { name: 'default · Laptop' })).queryByText(en.profiles.defaultBadge)
  ).toBeNull()
})
