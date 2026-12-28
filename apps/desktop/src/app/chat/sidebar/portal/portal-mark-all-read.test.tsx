// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { StableNavigateProvider } from '@/app/stable-navigate'
import { SidebarProvider } from '@/components/ui/sidebar'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { en } from '@/i18n/en'
import { $hiddenSidebarAgents, $sidebarAgentExpanded, agentSidebarKey } from '@/store/agent-sidebar-preferences'
import { $sidebarHideMessaging } from '@/store/layout'
import { $notifications, clearNotifications } from '@/store/notifications'
import { $profiles } from '@/store/profile'
import { $messagingSessions, $sessions, $sessionsLoading, $unreadFinishedSessionIds } from '@/store/session'
import { $sessionDotStateById } from '@/store/session-dot-state'
import { $unreadFinishedMarkers, markSessionUnreadFinished, ownerUnreadId } from '@/store/session-unread'
import { $unreadWriteGuard } from '@/store/session-unread-remote'
import { makeSessionInfo } from '@/test/session-info'

import { PortalSidebar } from './portal-sidebar'

const save = vi.hoisted(() => vi.fn())
vi.mock('@/hermes', async original => ({ ...(await original<object>()), setSessionUnreadRemote: save }))

const noop = () => {}

const mount = () =>
  render(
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

const button = () => screen.queryByRole('button', { name: en.sidebar.markAllRead })
const saved = () => save.mock.calls.map(([id, unread, owner]) => [id, unread, owner.connectionId, owner.profile])

const reset = () => {
  $apiRequestScope.set({ connectionId: null, profile: null })
  $hiddenSidebarAgents.set([])
  $sidebarAgentExpanded.set({})
  $sidebarHideMessaging.set(false)
  $profiles.set([])
  $sessions.set([])
  $messagingSessions.set([])
  $unreadWriteGuard.set(new Map())
  $unreadFinishedSessionIds.set([])
  $unreadFinishedMarkers.set({})
  clearNotifications()
}

beforeEach(() => {
  reset()
  $sessionsLoading.set(false)
  save.mockReset().mockResolvedValue({ ok: true })
})

afterEach(() => {
  cleanup()
  reset()
})

it('offers Mark all as read for chats marked unread by hand, and clears them on the backend that lists each', async () => {
  mount()
  expect(button()).toBeNull()

  act(() =>
    $sessions.set([
      makeSessionInfo({ id: 'recent', profile: 'work', title: 'Recent', unread: true }),
      makeSessionInfo({ connection_id: 'box', id: 'remote', profile: 'ops', title: 'Remote', unread: true }),
      makeSessionInfo({ id: 'read', title: 'Read', unread: false })
    ])
  )
  expect($sessionDotStateById.get()['recent']).toBe('unread')

  await act(async () => void fireEvent.click(button()!))

  expect(saved().sort()).toEqual([
    ['recent', false, undefined, 'work'],
    ['remote', false, 'box', 'ops']
  ])
  expect($sessionDotStateById.get()['recent']).toBeUndefined()
  expect(button()).toBeNull()
})

it('leaves every chat the list is not showing unread: filtered out, folded away or under a hidden agent', async () => {
  $sidebarHideMessaging.set(true)
  $hiddenSidebarAgents.set([agentSidebarKey({ connectionId: 'box', profile: 'hidden' })])
  $sidebarAgentExpanded.set({ [agentSidebarKey({ connectionId: 'box', profile: 'folded' })]: false })
  $sessions.set([
    makeSessionInfo({ id: 'shown', title: 'Shown', unread: true }),
    makeSessionInfo({ id: 'finished', title: 'Finished' }),
    makeSessionInfo({ connection_id: 'box', id: 'folded', profile: 'folded', title: 'Folded', unread: true }),
    makeSessionInfo({ connection_id: 'box', id: 'hidden', profile: 'hidden', title: 'Hidden', unread: true }),
    makeSessionInfo({ connection_id: 'box', id: 'hidden-finished', profile: 'hidden', title: 'Hidden finished' })
  ])
  $messagingSessions.set([
    makeSessionInfo({ connection_id: 'box', id: 'telegram', source: 'telegram', title: 'Telegram', unread: true })
  ])
  markSessionUnreadFinished('finished')
  markSessionUnreadFinished('hidden-finished', 'hidden')
  // Each agent's own Bot Chat: the folded agent's card is on screen, the hidden one's is not.
  markSessionUnreadFinished('bot', 'folded', 'box')
  markSessionUnreadFinished('bot', 'hidden', 'box')
  mount()
  expect(screen.getByText('Shown')).toBeTruthy()

  await act(async () => void fireEvent.click(button()!))

  const hiddenBot = ownerUnreadId('bot', 'hidden', 'box')
  expect(saved()).toEqual([['shown', false, undefined, 'default']])
  expect($unreadFinishedMarkers.get()).toEqual({ hidden: ['hidden-finished', hiddenBot] })
  expect([...$unreadFinishedSessionIds.get()].sort()).toEqual([hiddenBot, 'hidden-finished'])
  // Nothing left on screen to clear, though chats out of view are still unread.
  expect(button()).toBeNull()
})

it('puts the dot and the button back, and says so once, when the backend refuses', async () => {
  save.mockRejectedValue(new Error('offline'))
  $sessions.set([
    makeSessionInfo({ id: 'a', title: 'A', unread: true }),
    makeSessionInfo({ id: 'b', title: 'B', unread: true })
  ])
  mount()
  await act(async () => void fireEvent.click(button()!))

  await waitFor(() => expect(button()).not.toBeNull())
  expect($sessions.get().map(row => row.unread)).toEqual([true, true])
  expect($notifications.get()).toHaveLength(1)
})
