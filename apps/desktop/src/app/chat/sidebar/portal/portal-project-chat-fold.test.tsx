import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { StableNavigateProvider } from '@/app/stable-navigate'
import { SidebarProvider } from '@/components/ui/sidebar'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import type { SessionInfo } from '@/hermes'
import { createClientSessionState } from '@/lib/chat-runtime'
import {
  $portalAgentChatExpansion,
  $portalProjectChatExpansion,
  agentSidebarKey,
  migrateAgentSidebarPreferences
} from '@/store/agent-sidebar-preferences'
import { $sidebarHideMessaging, setSidebarOrdering } from '@/store/layout'
import { patchPortalProjectSessionRow } from '@/store/portal-project-delta'
import {
  $portalAgentProjects,
  $portalProjectExpanded,
  $portalProjectSessions,
  appendPortalProjectSessionsPage,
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

/** One answer of the backend: the folder's newest page, and its running chats below that page. */
const load = (rows: SessionInfo[], shelfSessions: SessionInfo[] = []) =>
  setPortalProjectSessionsLoaded(
    owner,
    'p_work',
    rows,
    rows.map(row => row.id),
    400,
    { hasMore: true, nextCursor: 'older', shelfSessions }
  )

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
  load(filed)
})

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  setPortalPreferred(false)
  $gatewayState.set('idle')
  $sessions.set([])
  $sessionStates.set({})
  $portalAgentProjects.set({})
  $portalProjectExpanded.set({})
  $portalProjectSessions.set({})
  $portalProjectChatExpansion.set({})
  $portalAgentChatExpansion.set({})
  $sidebarHideMessaging.set(false)
  setSidebarOrdering('updated')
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

it('stays open to the same last chat when new ones arrive', () => {
  const { buttons, press, titles } = mount()
  let rows = filed
  const arrive = (from: number, count: number) => {
    rows = [...chats(`new ${from}`, count, 'p_work').map(row => ({ ...row, last_active: now + from })), ...rows]
    act(() => load(rows))
  }

  press('Show more')
  arrive(1, 2)
  expect(titles().slice(2)).toEqual([...names(13), 'filed 22'])
  expect(buttons()).toEqual(['Show more (11+)', 'Show less'])

  press('Show more')
  expect(buttons()).toEqual(['Load older', 'Show less'])
  arrive(5, 3)
  expect(titles().at(-1)).toBe('filed 24')
  expect(buttons()).toEqual(['Load older', 'Show less'])

  press('Show less')
  arrive(9, 1)
  expect(titles()).toHaveLength(4)
})

it('shows as many chats however often the sort changes, and still keeps the last one when a new chat arrives', () => {
  // By tokens the five oldest chats lead, so the last chat shown moves down five places.
  const rows = filed.map((row, i) => ({ ...row, input_tokens: i > 19 ? 200 - i : 100 - i, is_running: false }))
  $sessions.set(rows.slice(0, 5))
  load(rows)
  const { press, titles } = mount()
  press('Show more')
  expect(titles()).toEqual(names(13))

  for (let i = 0; i < 10; i += 1) {
    act(() => setSidebarOrdering('tokens'))
    expect(titles()).toHaveLength(13)
    act(() => setSidebarOrdering('updated'))
    expect(titles()).toEqual(names(13))
  }

  expect($portalProjectChatExpansion.get()).toEqual({ [agentSidebarKey(owner)]: { p_work: 10 } })

  act(() => setSidebarOrdering('tokens'))
  const shown = titles()
  const fresh = { ...chats('new', 1, 'p_work')[0]!, input_tokens: 500 }
  act(() => load([fresh, ...rows]))
  expect(titles()).toEqual(['new 0', ...shown])

  // It leaves and comes back: the list has held it before.
  act(() => load(rows))
  act(() => load([fresh, ...rows]))
  expect(titles()).toHaveLength(14)
})

it('does not open further when a cleared filter brings chats back', () => {
  const mixed = chats('mixed', 25, '').map((row, i) => (i % 4 === 1 ? { ...row, source: 'telegram' } : row))
  $sessions.set(mixed)
  $sidebarHideMessaging.set(true)
  const { container } = mount()
  const listed = () =>
    [...container.querySelectorAll('[data-slot="session-title"]')].filter(el => el.textContent?.startsWith('mixed')).length
  const more = [...container.querySelectorAll<HTMLElement>('.portal-session-more')].find(
    el => !el.closest('.portal-project-chats') && el.textContent?.startsWith('Show more')
  )!

  fireEvent.click(more)
  const before = listed()
  act(() => $sidebarHideMessaging.set(false))
  expect(listed()).toBe(before)
})

it('folds a chat away once the backend no longer calls it running', () => {
  const older = chats('older', 40, 'p_work').slice(25)
  $portalProjectSessions.set({})
  load(filed.map(row => ({ ...row, is_running: false })), [{ ...older[3]!, is_running: true }])
  const { titles } = mount()
  expect(titles()).toEqual([...names(3), 'older 28'])

  // Its idle copy comes with an older page.
  act(() => {
    appendPortalProjectSessionsPage(owner, 'p_work', older.map(row => ({ ...row, is_running: false })), {
      expectedCursor: 'older',
      hasMore: false,
      nextCursor: null,
      sessionCount: 40,
      sessionIds: []
    })
  })
  expect(titles()).toEqual(names(3))

  // Running again, then missing from the running chats of the next answer: only the kept old row says it runs.
  const idle = filed.map(row => ({ ...row, is_running: false }))
  act(() => load(idle, [{ ...older[3]!, is_running: true }]))
  expect(titles()).toEqual([...names(3), 'older 28'])
  act(() => load(idle, []))
  expect(titles()).toEqual(names(3))
  // A row the window got from a live update says the same, and does not count either.
  act(() => $sessions.set([...$sessions.get(), { ...older[5]!, is_running: true }]))
  expect(titles()).toEqual(names(3))
})

it('lists a chat at once when another client starts it, and one an older page calls running', () => {
  const { titles } = mount()
  act(() => void patchPortalProjectSessionRow(owner, { ...filed[15]!, is_running: true }))
  expect(titles()).toEqual([...names(3), 'filed 15', 'filed 22'])
  act(() => void patchPortalProjectSessionRow(owner, { ...filed[15]!, is_running: false }))
  expect(titles()).toEqual([...names(3), 'filed 22'])

  const older = chats('older', 40, 'p_work')
    .slice(25)
    .map((row, i) => ({ ...row, is_running: i === 3 }))

  act(() => {
    appendPortalProjectSessionsPage(owner, 'p_work', older, {
      expectedCursor: 'older',
      hasMore: false,
      nextCursor: null,
      sessionCount: 40,
      sessionIds: []
    })
  })
  expect(titles()).toEqual([...names(3), 'filed 22', 'older 28'])
})

it.each([
  ['machine', { connectionId: 'other', profile: 'default' }],
  ['profile', { connectionId: null, profile: 'second' }]
])('keeps an idle chat folded when the same id runs on another %s', (_, other) => {
  const twin = { ...filed[10]!, connection_id: other.connectionId ?? undefined, is_running: true, profile: other.profile }
  setPortalProjectSessionsLoaded(other, 'p_work', [twin], [twin.id], 1, { hasMore: false, nextCursor: null })
  expect(mount().titles()).toEqual([...names(3), 'filed 22'])
})

it('gives each folder its own share of the rows', () => {
  vi.spyOn(HTMLElement.prototype, 'clientHeight', 'get').mockReturnValue(1_080)
  mergeBackendPortalProjects(owner, [
    { id: 'p_work', name: 'Work', primary_path: '/work' },
    { id: 'p_five', name: 'Five', primary_path: '/five' },
    { id: 'p_more', name: 'More', primary_path: '/more' }
  ])
  $portalProjectExpanded.set({ p_five: true, p_more: true, p_work: true })
  load(filed.map(row => ({ ...row, is_running: false })))

  for (const [id, count] of [['p_five', 5], ['p_more', 25]] as const) {
    const rows = chats(id, count, id)
    setPortalProjectSessionsLoaded(owner, id, rows, rows.map(row => row.id), count, { hasMore: false, nextCursor: null })
  }

  const { container } = mount()
  const drawn = container.querySelectorAll('[data-slot="agent-group"] :is(.portal-session-item, .portal-session-more-row)')
  // The 1080px less card, machine and buffer hold 24 rows; three of them are the folders' own.
  expect(drawn.length).toBeLessThanOrEqual(21)
})

it.each([
  ['never loaded', false],
  ['kept its chats when a refresh failed', true]
])('asks again when the user opens a failed project again that %s', async (_, cached) => {
  if (!cached) {
    $portalProjectSessions.set({})
  }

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
