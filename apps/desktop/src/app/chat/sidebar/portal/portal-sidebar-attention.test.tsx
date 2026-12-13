// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { StableNavigateProvider } from '@/app/stable-navigate'
import { SidebarProvider } from '@/components/ui/sidebar'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { createClientSessionState } from '@/lib/chat-runtime'
import { DAY, SECOND } from '@/lib/time'
import { $portalAttentionSections, $portalOwnerFilter, agentSidebarKey } from '@/store/agent-sidebar-preferences'
import { $fleetRoster } from '@/store/fleet-roster'
import { $profiles } from '@/store/profile'
import { $sessions, $sessionsLoading, setSelectedStoredSessionId } from '@/store/session'
import { $sessionStates, clearAllSessionStates } from '@/store/session-states'
import { $hoveredSessionRow } from '@/store/sidebar-archive'
import { stubMenuDomApis } from '@/test/jsdom'
import { makeSessionInfo } from '@/test/session-info'

vi.mock('@/plugins/hermes-bots/roster-actions', () => ({ openRosterBot: vi.fn(async () => true) }))
vi.mock('@/plugins/hermes-bots/create-dialog', () => ({ CreateGroupChatDialog: () => null }))
vi.mock('@/plugins/hermes-bots/i18n', async original =>
  (await import('@/test/bots-screen-mocks')).botsI18nMock(original)
)

import { PortalSidebar } from './portal-sidebar'

const noop = () => undefined
const onArchiveSession = vi.fn()
const onResumeSession = vi.fn()

beforeEach(() => {
  vi.clearAllMocks()
  stubMenuDomApis()
  $profiles.set([{ is_default: true, name: 'default' }] as typeof $profiles.value)
  $sessions.set([
    // What the shared gateway stores for desktop chats.
    makeSessionInfo({ id: 'idle', last_active: Date.now() / 1000, source: 'local', title: 'Idle plan' }),
    makeSessionInfo({ id: 'asking', source: 'gui', title: 'Asking plan' }),
    makeSessionInfo({ id: 'busy', source: 'cli', title: 'Busy plan' }),
    makeSessionInfo({ id: 'pinned-busy', pinned: true, source: 'desktop', title: 'Pinned plan' }),
    makeSessionInfo({ id: 'board', source: 'kanban', title: 'Board task' })
  ])
  $sessionStates.set({
    a: { ...createClientSessionState('asking'), busy: true, needsInput: true },
    b: { ...createClientSessionState('busy'), busy: true },
    p: { ...createClientSessionState('pinned-busy'), busy: true }
  })
})

afterEach(() => {
  cleanup()
  clearAllSessionStates()
  setSelectedStoredSessionId(null)
  $fleetRoster.set(null)
  $sessions.set([])
  $sessionsLoading.set(true)
  $portalAttentionSections.set(false)
  $portalOwnerFilter.set([])
})

function renderSidebar() {
  render(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter>
        <StableNavigateProvider>
          <RootTooltipProvider>
            <SidebarProvider>
              <PortalSidebar
                currentView="chat"
                onArchiveSession={onArchiveSession}
                onBranchSession={noop}
                onDeleteSession={noop}
                onLoadMoreSessions={noop}
                onManageCronJob={noop}
                onNavigate={noop}
                onNewSessionInWorkspace={noop}
                onNewSessionSplit={noop}
                onResumeSession={onResumeSession}
                onRetrySessions={noop}
                onTriggerCronJob={async () => undefined}
              />
            </SidebarProvider>
          </RootTooltipProvider>
        </StableNavigateProvider>
      </MemoryRouter>
    </QueryClientProvider>
  )
}

const titlesIn = (name: string) =>
  [...screen.getByRole('region', { name }).querySelectorAll('[data-slot="session-title"]')].map(el => el.textContent)

it('stays off by default', () => {
  renderSidebar()

  expect(screen.queryByRole('region', { name: 'Your turn' })).toBeNull()
  expect(screen.queryByRole('region', { name: 'Working' })).toBeNull()
})

// A chat waiting on an answer needs you, so it is Your turn, never Working; a pinned one keeps its
// place while it runs; a chat you did not start yourself stays under its agent.
it('moves your chats to Your turn, or to Working while a turn runs, and out of their agent', () => {
  $portalAttentionSections.set(true)
  renderSidebar()

  expect(titlesIn('Your turn').sort()).toEqual(['Asking plan', 'Idle plan'])
  expect(titlesIn('Working')).toEqual(['Busy plan'])
  expect(titlesIn('Pinned')).toEqual(['Pinned plan'])

  for (const title of ['Idle plan', 'Busy plan', 'Board task']) {
    expect(screen.getAllByText(title)).toHaveLength(1)
  }

  expect(screen.getByText('Board task').closest('[data-slot="active-section"], [data-slot="working-section"]')).toBeNull()

  const busy = screen.getByText('Busy plan').closest<HTMLElement>('.portal-session-row')!
  fireEvent.mouseEnter(busy)
  expect($hoveredSessionRow.get()?.el).toBe(busy)
  act(() => {
    $sessionStates.set({
      ...$sessionStates.get(),
      b: { ...createClientSessionState('busy'), busy: true, needsInput: true }
    })
  })
  expect($hoveredSessionRow.get()).toBeNull()
  expect(titlesIn('Your turn')).toContain('Busy plan')
  expect(screen.queryByRole('region', { name: 'Working' })).toBeNull()
  expect(screen.getAllByText('Busy plan')).toHaveLength(1)
})

it('returns the focused chat to Your turn immediately despite recent activity', () => {
  $portalAttentionSections.set(true)
  const recent = { is_active: true, last_active: Date.now() / SECOND, message_count: 2 }
  $sessions.set($sessions.get().map(row => (row.id === 'busy' ? { ...row, ...recent } : row)))
  setSelectedStoredSessionId('busy')
  renderSidebar()
  expect(titlesIn('Working')).toEqual(['Busy plan'])

  act(() => {
    $sessionStates.set({ ...$sessionStates.get(), b: createClientSessionState('busy') })
  })
  expect(titlesIn('Your turn')).toContain('Busy plan')
  expect(screen.queryByRole('region', { name: 'Working' })).toBeNull()
})

it('folds older chats inside Your turn without burying requests for input', () => {
  $portalAttentionSections.set(true)
  const old = (Date.now() - 100 * DAY) / SECOND
  $sessions.set([
    ...$sessions.get().map(row => ({ ...row, started_at: old })),
    makeSessionInfo({ id: 'past', source: 'cli', last_active: old, title: 'Old task' })
  ])
  renderSidebar()
  expect(titlesIn('Your turn').sort()).toEqual(['Asking plan', 'Idle plan'])
  expect(titlesIn('Working')).toEqual(['Busy plan'])
  expect(screen.queryByText('Old task')).toBeNull()
  fireEvent.click(screen.getByRole('button', { name: 'Earlier', expanded: false }))
  expect(titlesIn('Your turn')).toContain('Old task')
  expect(screen.getAllByText('Old task')).toHaveLength(1)
})

it('filters by device, narrows to one agent and combines agents across devices', async () => {
  $portalAttentionSections.set(true)
  $fleetRoster.set({
    agents: [],
    sources: [
      { connectionId: 'local', kind: 'local', label: 'This device', reachable: true },
      { connectionId: 'beta', kind: 'remote', label: 'Beta', reachable: true }
    ]
  })
  const remote = { connection_id: 'beta', last_active: Date.now() / SECOND, source: 'cli' }
  $sessions.set([
    ...$sessions.get(),
    makeSessionInfo({ ...remote, id: 'other', title: 'Remote plan' }),
    makeSessionInfo({ ...remote, id: 'code', profile: 'coder', title: 'Coding plan' })
  ])
  renderSidebar()
  fireEvent.pointerDown(screen.getByRole('button', { name: 'Filters' }), { button: 0, ctrlKey: false })
  fireEvent.keyDown(await screen.findByRole('menuitem', { name: 'Devices and agents' }), { key: 'ArrowRight' })
  fireEvent.click(await screen.findByRole('menuitemcheckbox', { name: 'Beta' }))
  for (const title of ['Pinned plan', 'Busy plan', 'Idle plan', 'Board task']) {
    expect(screen.queryByText(title)).toBeNull()
  }
  expect(screen.getByText('Remote plan')).toBeTruthy()
  expect(screen.getByText('Coding plan')).toBeTruthy()
  fireEvent.click(screen.getByRole('menuitemcheckbox', { name: 'coder · Beta' }))
  expect(screen.queryByText('Coding plan')).toBeNull()
  expect(screen.getByText('Remote plan')).toBeTruthy()
  fireEvent.click(screen.getByRole('menuitemcheckbox', { name: 'Hermes · This device' }))
  expect(screen.getByText('Pinned plan')).toBeTruthy()
  expect(screen.getByText('Remote plan')).toBeTruthy()
  expect(screen.queryByText('Coding plan')).toBeNull()
  fireEvent.click(screen.getByRole('menuitemcheckbox', { name: 'All agents' }))
  expect(screen.getByText('Coding plan')).toBeTruthy()
})

it('keeps search scoped to the exact device and profile until the filter is reset', () => {
  $portalOwnerFilter.set([agentSidebarKey({ connectionId: 'beta', profile: 'default' })])
  $sessions.set([
    ...$sessions.get(),
    makeSessionInfo({ connection_id: 'beta', id: 'remote', source: 'cli', title: 'Remote plan' })
  ])
  renderSidebar()
  fireEvent.click(screen.getByRole('button', { name: 'Search sessions' }))
  fireEvent.change(screen.getByRole('textbox', { name: 'Search sessions' }), { target: { value: 'plan' } })
  expect(screen.getByText('Remote plan')).toBeTruthy()
  expect(screen.queryByText('Idle plan')).toBeNull()
  fireEvent.click(screen.getByRole('button', { name: 'Reset to defaults' }))
  expect(screen.getByText('Idle plan')).toBeTruthy()
  expect(screen.getByText('Remote plan')).toBeTruthy()
})

it('folds a quiet chat into Earlier when its three-day window expires without a refresh', () => {
  vi.useFakeTimers()
  try {
    $portalAttentionSections.set(true)
    const last_active = (Date.now() - 3 * DAY + SECOND) / SECOND
    $sessions.set([...$sessions.get(), makeSessionInfo({ id: 'aging', source: 'cli', last_active, title: 'Aging' })])
    renderSidebar()
    expect(titlesIn('Your turn')).toContain('Aging')
    act(() => {
      vi.advanceTimersByTime(SECOND)
    })
    expect(titlesIn('Your turn')).not.toContain('Aging')
    expect(screen.queryByText('Aging')).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Earlier' }))
    expect(titlesIn('Your turn')).toContain('Aging')
  } finally {
    vi.useRealTimers()
  }
})

it('resizes Pinned independently and removes the divider when either section folds', () => {
  $portalAttentionSections.set(true)
  renderSidebar()
  const divider = () => screen.queryByRole('separator', { name: 'Pinned / Your turn' })
  const start = Number(divider()!.getAttribute('aria-valuenow'))
  fireEvent.keyDown(divider()!, { key: 'ArrowDown' })
  fireEvent.click(screen.getByRole('button', { name: 'Your turn' }))
  expect(divider()).toBeNull()
  fireEvent.click(screen.getByRole('button', { name: 'Your turn' }))
  expect(Number(divider()!.getAttribute('aria-valuenow'))).toBeGreaterThan(start)
  fireEvent.doubleClick(divider()!)
  expect(Number(divider()!.getAttribute('aria-valuenow'))).toBe(start)
})

it('keeps one reachable copy in Your turn and neither copy under the agents', () => {
  $portalAttentionSections.set(true)
  const routes = ['direct', 'ssh']
  $fleetRoster.set({
    agents: [],
    sources: routes.map(connectionId => ({
      connectionId,
      installId: 'shared',
      kind: 'remote',
      label: connectionId,
      reachable: connectionId === 'ssh'
    }))
  })
  $sessions.set(
    routes.map(connection_id =>
      makeSessionInfo({
        connection_id,
        id: 'same-chat',
        started_at: connection_id === 'ssh' ? Date.now() / 1000 : 1,
        source: 'local',
        title: `Plan via ${connection_id}`
      })
    )
  )
  renderSidebar()

  expect(titlesIn('Your turn')).toEqual(['Plan via ssh'])
  expect(screen.getAllByText(/^Plan via /)).toHaveLength(1)
})

it('lets the Archive shortcut reach the hovered row without opening it', () => {
  $portalAttentionSections.set(true)
  renderSidebar()
  const row = within(screen.getByRole('region', { name: 'Your turn' }))
    .getByText('Idle plan')
    .closest<HTMLElement>('.portal-session-row')!

  fireEvent.mouseEnter(row)
  $hoveredSessionRow.get()?.archive()

  expect(onArchiveSession).toHaveBeenCalledWith('idle', expect.objectContaining({ id: 'idle' }))

  fireEvent.mouseLeave(row)

  expect($hoveredSessionRow.get()).toBeNull()
})

it('marks a waiting chat done without opening it or offering the checkmark on pinned or working rows', () => {
  $portalAttentionSections.set(true)
  renderSidebar()
  const done = screen.getByRole('button', { name: 'Mark done (archive): Idle plan' })
  expect(screen.getAllByRole('button', { name: /^Mark done/ })).toHaveLength(2)
  fireEvent.mouseEnter(done)
  expect($hoveredSessionRow.get()?.el).toBe(screen.getByText('Idle plan').closest('.portal-session-row'))
  fireEvent.click(done)
  expect(onArchiveSession).toHaveBeenCalledExactlyOnceWith('idle', expect.objectContaining({ id: 'idle' }))
  expect(onResumeSession).not.toHaveBeenCalled()
})

it('only reports caught up when even Earlier is empty', () => {
  $portalAttentionSections.set(true)
  $sessions.set([makeSessionInfo({ id: 'past', source: 'cli', started_at: 1, last_active: 1 })])
  renderSidebar()
  expect(screen.getByRole('button', { name: 'Earlier' })).toBeTruthy()
  expect(screen.queryByText('You’re all caught up')).toBeNull()
  act(() => $sessions.set([]))
  expect(screen.queryByText('You’re all caught up')).toBeNull()
  act(() => $sessionsLoading.set(false))
  expect(screen.getByText('You’re all caught up')).toBeTruthy()
})
