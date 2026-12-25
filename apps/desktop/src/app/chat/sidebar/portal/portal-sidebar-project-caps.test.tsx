import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, render } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { StableNavigateProvider } from '@/app/stable-navigate'
import { SidebarProvider } from '@/components/ui/sidebar'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import type { SessionInfo } from '@/hermes'
import { agentSidebarKey } from '@/store/agent-sidebar-preferences'
import { $fleetRoster } from '@/store/fleet-roster'
import { $portalAgentProjects, $portalProjectExpanded } from '@/store/portal-projects'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection, $gatewayState, $sessions } from '@/store/session'
import { stubMenuDomApis } from '@/test/jsdom'

vi.mock('@/plugins/hermes-bots/roster-actions', () => ({ openRosterBot: vi.fn(async () => true) }))
vi.mock('@/plugins/hermes-bots/create-dialog', () => ({ CreateGroupChatDialog: () => null }))
vi.mock('@/plugins/hermes-bots/i18n', async original =>
  (await import('@/test/bots-screen-mocks')).botsI18nMock(original)
)

import { PortalSidebar } from './portal-sidebar'

const noop = () => undefined
const now = Date.now() / 1000
const PROFILES = ['default', 'coder']

const chat = (profile: string, i: number, cwd = '/loose') =>
  ({
    connection_id: 'm0',
    cwd,
    id: `${profile}-${cwd === '/loose' ? 'loose' : 'filed'}-${i}`,
    last_active: now - i * 60,
    message_count: 2,
    profile,
    source: 'desktop',
    started_at: now - i * 60 - 30,
    title: `${profile} ${i}`
  }) as unknown as SessionInfo

const SESSIONS = [
  ...PROFILES.flatMap(profile => Array.from({ length: 20 }, (_, i) => chat(profile, i))),
  ...Array.from({ length: 4 }, (_, i) => chat('default', i, '/work/atlas'))
]

const looseRows = (container: HTMLElement, profile: string) =>
  [...container.querySelectorAll<HTMLElement>('.portal-session-item')].filter(item =>
    item.dataset.sessionKey?.includes(`${profile}-loose-`)
  ).length

beforeEach(() => {
  stubMenuDomApis()
  // An odd number of spare rows, so which agent is active decides who gets the last one.
  vi.spyOn(HTMLElement.prototype, 'clientHeight', 'get').mockReturnValue(1_000)
  $gatewayState.set('connecting' as never)
  $connection.set({ connectionId: 'm0' } as never)
  $activeGatewayProfile.set('default')
  $fleetRoster.set({
    agents: PROFILES.map(profile => ({ connectionId: 'm0', profile })),
    sources: [{ connectionId: 'm0', kind: 'remote', label: 'm0', reachable: true }]
  } as never)
  $portalAgentProjects.set({
    [agentSidebarKey({ connectionId: 'm0', profile: 'default' })]: {
      projects: [{ createdAt: 1, folders: ['/work/atlas'], id: 'p_atlas', name: 'Atlas', path: '/work/atlas' }],
      sessionProject: {}
    }
  })
  $portalProjectExpanded.set({})
  $sessions.set(SESSIONS)
})

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  $fleetRoster.set(null)
  $portalAgentProjects.set({})
  $portalProjectExpanded.set({})
  $sessions.set([])
  $connection.set(null)
  $gatewayState.set('idle')
})

it('fits agent lists to the active agent and to what the expanded project shows', () => {
  const { container } = render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter>
        <StableNavigateProvider>
          <RootTooltipProvider>
            <SidebarProvider>
              <PortalSidebar
                currentView="chat"
                onArchiveSession={noop}
                onBranchSession={noop}
                onDeleteSession={noop}
                onLoadMoreSessions={noop}
                onManageCronJob={noop}
                onNavigate={noop}
                onNewSessionInWorkspace={noop}
                onNewSessionSplit={noop}
                onResumeSession={noop}
                onRetrySessions={noop}
                onTriggerCronJob={async () => undefined}
              />
            </SidebarProvider>
          </RootTooltipProvider>
        </StableNavigateProvider>
      </MemoryRouter>
    </QueryClientProvider>
  )

  const counts = () => PROFILES.map(profile => looseRows(container, profile))
  const [active, other] = counts()

  expect(active).toBe(other + 1)

  act(() => $activeGatewayProfile.set('coder'))
  expect(counts()).toEqual([other, active])

  // The project's four chats now take four rows of the same viewport.
  act(() => $portalProjectExpanded.set({ p_atlas: true }))
  expect(counts().reduce((sum, count) => sum + count)).toBe(active + other - 4)

  act(() => $portalProjectExpanded.set({ p_atlas: false }))
  expect(counts()).toEqual([other, active])
})
