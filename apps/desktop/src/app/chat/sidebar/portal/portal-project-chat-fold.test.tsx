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
  $portalProjectChatExpansion,
  agentSidebarKey,
  migrateAgentSidebarPreferences
} from '@/store/agent-sidebar-preferences'
import { setSidebarOrdering } from '@/store/layout'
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
  const titles = () =>
    [...folder().querySelectorAll('[data-slot="session-title"]')].map((el): null | string => el.textContent)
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
  setSidebarOrdering('updated')
})

it('folds an open project like the agent list: Show more steps, then Load older, and Show less back', async () => {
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
  await waitFor(() => expect(focused()).toBe('Show more (20+)'))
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

it('keeps the number of chats through every sort and the last one through a burst, and saves neither', () => {
  // By tokens the five oldest chats lead, so the last chat shown moves down five places.
  const rows = filed.map((row, i) => ({ ...row, input_tokens: i > 19 ? 200 - i : 100 - i, is_running: false }))
  $sessions.set(rows.slice(0, 5))
  load(rows)
  const { press, titles } = mount()
  press('Show more')

  for (let i = 0; i < 10; i += 1) {
    act(() => setSidebarOrdering('tokens'))
    expect(titles()).toHaveLength(13)
    act(() => setSidebarOrdering('updated'))
    expect(titles()).toEqual(names(13))
  }

  const burst = chats('new', 11, 'p_work').map(row => ({ ...row, last_active: row.last_active + 3_600 }))
  act(() => load([...burst, ...rows]))
  expect(titles()).toEqual([...burst.map(row => row.title), ...names(13)])
  expect($portalProjectChatExpansion.get()).toEqual({ [agentSidebarKey(owner)]: { p_work: 10 } })

  press('Show less')
  expect(titles()).toHaveLength(3)
})

it('opens at most ten chats further when shown chats sink, however many do', () => {
  const rows = chats('row', 45, 'p_work').map((row, i) => ({ ...row, input_tokens: 1_000 - 10 * i }))
  setSidebarOrdering('tokens')
  $sessions.set([])
  $portalProjectSessions.set({})
  load(rows)
  const { press, titles } = mount()
  press('Show more')
  expect(titles()).toHaveLength(13)

  // One sinks past nine hidden chats, the other past nine more.
  act(() => load(rows.map((row, i) => (i < 2 ? { ...row, input_tokens: i ? 695 : 785 } : row))))
  expect(titles()).toHaveLength(21)
  expect(titles().at(-1)).toBe('row 0')
  act(() => load(rows.map((row, i) => (i < 2 ? { ...row, input_tokens: 0 } : row))))
  expect(titles()).toHaveLength(20)
})

it.each([1, 2, 3, 4, 5, 6, 7, 8, 9])(
  'never folds a shown chat away nor opens further without a click (run %i)',
  seed => {
    let state = seed
    const random = (below: number) => (state = (state * 48_271) % 2_147_483_647) % below
    let made = 0
    const make = (count: number, at: number) =>
      chats(`chat ${(made += 1)}`, count, 'p_work').map(row => ({
        ...row,
        input_tokens: random(1_000),
        last_active: row.last_active + at
      }))
    let rows: SessionInfo[] = make(45, 0)
    let loaded = rows
    const show = (next: SessionInfo[]) => {
      $portalProjectSessions.set({})
      load((loaded = next))
    }

    vi.spyOn(HTMLElement.prototype, 'clientHeight', 'get').mockReturnValue(760)
    const order = (['updated', 'tokens', 'status'] as const)[seed % 3]!
    setSidebarOrdering(order)
    $sessions.set(loose)
    show(rows)
    const { press, titles } = mount()
    press('Show more')

    let sunk: string[] = []
    let risen = 0
    /** Up to three of the chats titled so, or with none given of those not shown. */
    const move = (among: (null | string)[], to: Partial<SessionInfo>) => {
      const from = rows.filter(row => (among.length ? among.includes(row.title) : !titles().includes(row.title)))
      const ids = Array.from({ length: Math.min(3, from.length) }, () => from[random(from.length)]!.id)
      sunk = among.length ? ids : []
      risen = among.length ? 0 : ids.length

      return rows.map(row => (ids.includes(row.id) ? { ...row, ...to } : row))
    }

    const steps = [
      () => show((rows = rows.filter(() => random(5) > 0))),
      () => show((rows = [...make(1 + random(order === 'tokens' ? 5 : 14), 3_600 * made), ...rows])),
      () => show((rows = [...rows, ...make(5, -86_400 * made)])),
      // A cached or partial answer, then the full one.
      () => show(rows.filter(() => random(6) > 0)),
      () => show(rows),
      // The agent's own chats take room, or give it back.
      () => $sessions.set(random(2) ? loose : []),
      // Shown chats sink to the end, and hidden ones rise to the top.
      () => show((rows = move(titles(), { input_tokens: 0, last_active: now - 1e6 }))),
      () => show((rows = move([], { input_tokens: 2_000 + made, last_active: now + 1e6 }))),
      // Turns start and end, which the status order lists first.
      () => {
        sunk = Object.keys($sessionStates.get())
        const busy = rows.filter(() => random(12) === 0).map(row => row.id)
        risen = rows.filter(row => busy.includes(row.id) && !titles().includes(row.title)).length
        $sessionStates.set(Object.fromEntries(busy.map(id => [id, { ...createClientSessionState(id), busy: true }])))
      }
    ]

    for (let i = 0; i < 25; i += 1) {
      const shown = titles()
      const before = loaded
      const saved = $portalProjectChatExpansion.get()
      sunk = []
      risen = 0
      // Past 60 rows only those in view are drawn: thin the list out before.
      act(() => void steps[rows.length > 45 ? 0 : random(steps.length)]!())
      const still = loaded.filter(row => !sunk.includes(row.id)).map(row => row.title)
      const added = loaded.filter(row => !before.some(({ id }) => id === row.id)).length
      expect(titles().length).toBeLessThanOrEqual(shown.length + 10 + added + risen)
      // More than ten new chats under a shown one (a running chat leads the status order) end the list there: short wins.
      if (added <= 10) {
        expect(titles()).toEqual(expect.arrayContaining(shown.filter(title => still.includes(title))))
      }

      expect($portalProjectChatExpansion.get()).toBe(saved)
    }
  }
)

it('keeps the focus on Load older while it loads, and asks once', () => {
  const { container, focused, press } = mount()
  press('Show more')
  press('Show more')
  $gatewayState.set('open')
  gateway.request.mockReset().mockReturnValue(new Promise(() => {}))
  press('Load older')
  const button = container.ownerDocument.activeElement as HTMLButtonElement
  expect([focused(), button.disabled, button.getAttribute('aria-disabled')]).toEqual(['Loading…', false, 'true'])
  fireEvent.click(button)
  expect(gateway.request.mock.calls.filter(call => call[3]?.cursor)).toHaveLength(1)
})

it('lists a running chat past the unread ones, unless this window saw it end', () => {
  const rows = filed.map((row, i) => ({ ...row, unread: i > 18 }))
  $sessions.set(rows)
  load(rows)
  const { titles } = mount()
  expect(titles()).toEqual([...names(3), 'filed 19', 'filed 20', 'filed 22'])
  act(() => $sessionStates.set({ 'filed-22': createClientSessionState('filed-22') }))
  expect(titles()).toEqual([...names(3), 'filed 19', 'filed 20'])
})

it('folds a chat away once the backend no longer calls it running', () => {
  const older = chats('older', 40, 'p_work').slice(25)
  $portalProjectSessions.set({})
  load(
    filed.map(row => ({ ...row, is_running: false })),
    [{ ...older[3]!, is_running: true }]
  )
  const { titles } = mount()
  expect(titles()).toEqual([...names(3), 'older 28'])

  // Its idle copy comes with an older page.
  act(() => {
    appendPortalProjectSessionsPage(
      owner,
      'p_work',
      older.map(row => ({ ...row, is_running: false })),
      {
        expectedCursor: 'older',
        hasMore: false,
        nextCursor: null,
        sessionCount: 40,
        sessionIds: []
      }
    )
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
  const twin = {
    ...filed[10]!,
    connection_id: other.connectionId ?? undefined,
    is_running: true,
    profile: other.profile
  }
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

  for (const [id, count] of [
    ['p_five', 5],
    ['p_more', 25]
  ] as const) {
    const rows = chats(id, count, id)
    setPortalProjectSessionsLoaded(
      owner,
      id,
      rows,
      rows.map(row => row.id),
      count,
      { hasMore: false, nextCursor: null }
    )
  }

  const { container } = mount()
  const drawn = container.querySelectorAll(
    '[data-slot="agent-group"] :is(.portal-session-item, .portal-session-more-row)'
  )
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
