import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { StableNavigateProvider } from '@/app/stable-navigate'
import { SidebarProvider } from '@/components/ui/sidebar'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { createClientSessionState } from '@/lib/chat-runtime'
import {
  $portalProjectChatExpansion,
  agentSidebarKey,
  migrateAgentSidebarPreferences
} from '@/store/agent-sidebar-preferences'
import {
  $portalAgentProjects,
  $portalProjectExpanded,
  $portalProjectSessions,
  mergeBackendPortalProjects,
  setPortalProjectSessionsFailed,
  setPortalProjectSessionsLoaded
} from '@/store/portal-projects'
import { $profiles } from '@/store/profile'
import { $gatewayState, $sessions, $sessionsLoading } from '@/store/session'
import { $sessionStates } from '@/store/session-states'
import { setPortalPreferred } from '@/store/shell-variant'
import { stubMenuDomApis } from '@/test/jsdom'
import { makeSessionInfo } from '@/test/session-info'

const gateway = vi.hoisted(() => ({ request: vi.fn() }))

vi.mock('@/store/gateway', async original => ({
  ...(await original<Record<string, unknown>>()),
  requestGatewayForAgent: gateway.request
}))
vi.mock('@/plugins/hermes-bots/i18n', async original =>
  (await import('@/test/bots-screen-mocks')).botsI18nMock(original)
)

import { PortalSidebar } from './portal-sidebar'

const noop = () => {}
const owner = { connectionId: null, profile: 'default' }
const now = Math.floor(Date.now() / 1000)

const chats = (prefix: string, count: number, project_id: string) =>
  Array.from({ length: count }, (_, i) =>
    makeSessionInfo({
      id: `${prefix}-${i}`,
      last_active: now - 60 * i,
      message_count: 2,
      profile: 'default',
      project_id,
      source: 'desktop',
      started_at: now - 60 * i,
      title: `${prefix} ${i}`
    })
  )

// The gateway says a chat runs in another client; this window holds no live state for it.
const filed = chats('filed', 25, 'p_work').map((row, i) => (i === 22 ? { ...row, is_running: true } : row))
const loose = chats('loose', 10, '')

function mount() {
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
                onTriggerCronJob={async () => {}}
              />
            </SidebarProvider>
          </RootTooltipProvider>
        </StableNavigateProvider>
      </MemoryRouter>
    </QueryClientProvider>
  )

  const folder = () => container.querySelector<HTMLElement>('.portal-project-chats')!
  const titles = () => [...folder().querySelectorAll('[data-slot="session-title"]')].map(el => el.textContent)
  const buttons = () => [...folder().querySelectorAll('.portal-session-more')].map(el => el.textContent)

  const focused = () => container.ownerDocument.activeElement?.textContent

  const press = (label: string) => {
    const button = [...folder().querySelectorAll<HTMLElement>('.portal-session-more')].find(el =>
      el.textContent?.startsWith(label)
    )!

    button.focus()
    fireEvent.click(button)
  }

  return { buttons, container, focused, folder, press, titles }
}

const names = (count: number) => filed.slice(0, count).map(row => row.title)

beforeEach(() => {
  stubMenuDomApis()
  gateway.request.mockReset().mockResolvedValue({})
  setPortalPreferred(true)
  $profiles.set([{ is_default: true, name: 'default' }] as typeof $profiles.value)
  $sessionsLoading.set(false)
  $sessions.set([...filed.slice(0, 5), ...loose])
  mergeBackendPortalProjects(owner, [{ id: 'p_work', name: 'Work', primary_path: '/work' }])
  $portalProjectExpanded.set({ p_work: true })
  setPortalProjectSessionsLoaded(
    owner,
    'p_work',
    filed,
    filed.map(row => row.id),
    400,
    { hasMore: true, nextCursor: 'older' } as never
  )
})

afterEach(() => {
  cleanup()
  setPortalPreferred(false)
  $gatewayState.set('idle')
  $sessions.set([])
  $sessionStates.set({})
  $portalAgentProjects.set({})
  $portalProjectExpanded.set({})
  $portalProjectSessions.set({})
  $portalProjectChatExpansion.set({})
})

it('folds an open project like the agent list: Show more steps, then Load older, and Show less back', () => {
  $sessionStates.set({ 'filed-20': { ...createClientSessionState('filed-20'), busy: true } })
  const { buttons, focused, press, titles } = mount()
  const running = ['filed 20', 'filed 22']

  expect(titles()).toEqual([...names(3), ...running])
  expect(buttons()).toEqual(['Show more (20+)'])

  press('Show more')
  expect(titles()).toEqual([...names(13), ...running])
  expect(buttons()).toEqual(['Show more (10+)', 'Show less'])

  press('Show more')
  expect(titles()).toEqual(names(25))
  expect(buttons()).toEqual(['Load older', 'Show less'])
  expect(focused()).toBe('Load older')

  press('Show less')
  expect(titles()).toEqual([...names(3), ...running])
  expect(focused()).toBe('Show more (20+)')
})

it('keeps the position over a restart and an agent rename', () => {
  const first = mount()
  first.press('Show more')
  cleanup()
  expect(mount().titles()).toEqual([...names(13), 'filed 22'])

  migrateAgentSidebarPreferences(owner, 'renamed')
  expect($portalProjectChatExpansion.get()).toEqual({
    [agentSidebarKey({ ...owner, profile: 'renamed' })]: { p_work: 10 }
  })
})

it('asks again for a project whose load failed when the user opens it again', async () => {
  $portalProjectSessions.set({})
  setPortalProjectSessionsFailed(owner, 'p_work')
  $gatewayState.set('open')
  const { container } = mount()
  const asked = () => gateway.request.mock.calls.filter(call => call[2] === 'projects.project_sessions').length
  expect(asked()).toBe(0)

  const header = container.querySelector<HTMLElement>('[data-slot="portal-project-row"]')!
  act(() => header.click())
  expect(asked()).toBe(0)
  act(() => header.click())
  await waitFor(() => expect(asked()).toBe(1))
})

it("opens the folder name's tip above the row, clear of its New chat and menu buttons", async () => {
  const { container } = mount()
  fireEvent.pointerMove(container.querySelector('.portal-project-name')!, { pointerType: 'mouse' })
  const tip = await screen.findByRole('tooltip')
  expect(tip.closest('[data-side]')?.getAttribute('data-side') ?? tip.dataset.side).toBe('top')
})
