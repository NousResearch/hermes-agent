// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { StableNavigateProvider } from '@/app/stable-navigate'
import { SidebarProvider } from '@/components/ui/sidebar'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { createClientSessionState } from '@/lib/chat-runtime'
import { $portalAttentionSections } from '@/store/agent-sidebar-preferences'
import { $fleetRoster } from '@/store/fleet-roster'
import { $profiles } from '@/store/profile'
import { $sessions } from '@/store/session'
import { $sessionStates, clearAllSessionStates } from '@/store/session-states'
import { $hoveredSessionRow } from '@/store/sidebar-archive'
import { makeSessionInfo } from '@/test/session-info'

vi.mock('@/plugins/hermes-bots/roster-actions', () => ({ openRosterBot: vi.fn(async () => true) }))
vi.mock('@/plugins/hermes-bots/create-dialog', () => ({ CreateGroupChatDialog: () => null }))
vi.mock('@/plugins/hermes-bots/i18n', async original =>
  (await import('@/test/bots-screen-mocks')).botsI18nMock(original)
)

import { PortalSidebar } from './portal-sidebar'

const noop = () => undefined
const onArchiveSession = vi.fn()

beforeEach(() => {
  $profiles.set([{ is_default: true, name: 'default' }] as typeof $profiles.value)
  $sessions.set([
    // What the shared gateway stores for desktop chats.
    makeSessionInfo({ id: 'idle', source: 'local', title: 'Idle plan' }),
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
  $fleetRoster.set(null)
  $sessions.set([])
  $portalAttentionSections.set(false)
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
}

const titlesIn = (name: string) =>
  [...screen.getByRole('region', { name }).querySelectorAll('[data-slot="session-title"]')].map(el => el.textContent)

it('stays off by default', () => {
  renderSidebar()

  expect(screen.queryByRole('region', { name: 'Active' })).toBeNull()
  expect(screen.queryByRole('region', { name: 'Working' })).toBeNull()
})

// A chat waiting on an answer needs you, so it is Active, never Working; a pinned one keeps its
// place while it runs; a chat you did not start yourself stays under its agent.
it('moves your chats to Active, or to Working while a turn runs, and out of their agent', () => {
  $portalAttentionSections.set(true)
  renderSidebar()

  expect(titlesIn('Active').sort()).toEqual(['Asking plan', 'Idle plan'])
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
  expect(titlesIn('Active')).toContain('Busy plan')
  expect(screen.queryByRole('region', { name: 'Working' })).toBeNull()
  expect(screen.getAllByText('Busy plan')).toHaveLength(1)
})

it('keeps one reachable copy in Active and neither copy under the agents', () => {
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
      makeSessionInfo({ connection_id, id: 'same-chat', source: 'local', title: `Plan via ${connection_id}` })
    )
  )
  renderSidebar()

  expect(titlesIn('Active')).toEqual(['Plan via ssh'])
  expect(screen.getAllByText(/^Plan via /)).toHaveLength(1)
})

it('lets the Archive shortcut reach the hovered row without opening it', () => {
  $portalAttentionSections.set(true)
  renderSidebar()
  const row = within(screen.getByRole('region', { name: 'Active' }))
    .getByText('Idle plan')
    .closest<HTMLElement>('.portal-session-row')!

  fireEvent.mouseEnter(row)
  $hoveredSessionRow.get()?.archive()

  expect(onArchiveSession).toHaveBeenCalledWith('idle', expect.objectContaining({ id: 'idle' }))

  fireEvent.mouseLeave(row)

  expect($hoveredSessionRow.get()).toBeNull()
})
