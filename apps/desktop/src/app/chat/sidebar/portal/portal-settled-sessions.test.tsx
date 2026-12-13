import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { StableNavigateProvider } from '@/app/stable-navigate'
import { SidebarProvider } from '@/components/ui/sidebar'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { $hiddenSidebarAgents, $sidebarAgentExpanded } from '@/store/agent-sidebar-preferences'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $fleetRoster } from '@/store/fleet-roster'
import { $pinnedSessionIds, $sidebarShowArchived, $sidebarStatusFilter } from '@/store/layout'
import { $profiles, $showAllProfiles } from '@/store/profile'
import {
  $cronSessions,
  $gatewayState,
  $messagingSessions,
  $sessions,
  $sessionsLoadError,
  $sessionsLoading
} from '@/store/session'
import { setPortalPreferred } from '@/store/shell-variant'
import { makeSessionInfo } from '@/test/session-info'

import { PortalSidebar } from './portal-sidebar'

vi.mock('@/plugins/hermes-bots/i18n', async original =>
  (await import('@/test/bots-screen-mocks')).botsI18nMock(original)
)
afterEach(() => {
  cleanup()
  $sessions.set([])
  setPortalPreferred(false)
  $showAllProfiles.set(false)
})

it('folds thirty handled chats once while active and unread chats stay in their agent', () => {
  setPortalPreferred(true)
  $apiRequestScope.set({ connectionId: null, profile: null })
  $gatewayState.set('idle')
  $connectionsRegistry.set(null)
  $fleetRoster.set(null)
  $hiddenSidebarAgents.set([])
  $sidebarAgentExpanded.set({})
  $profiles.set([{ name: 'default', is_default: true }] as typeof $profiles.value)
  $showAllProfiles.set(true)
  $sidebarShowArchived.set(false)
  $sidebarStatusFilter.set([])
  $pinnedSessionIds.set([])
  $sessionsLoading.set(false)
  $sessionsLoadError.set(false)
  $messagingSessions.set([])
  $cronSessions.set([])
  $sessions.set([
    ...Array.from({ length: 30 }, (_, index) =>
      makeSessionInfo({ id: `handled-${index}`, title: `Handled ${index}`, profile: 'default', settled_at: 100 })
    ),
    makeSessionInfo({ id: 'active-control', title: 'Active control', profile: 'default' }),
    makeSessionInfo({
      id: 'unread-control',
      title: 'Unread control',
      profile: 'default',
      settled_at: 100,
      unread: true
    })
  ])
  const noop = () => {}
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
  const details = screen.getByText('Settled (30)').closest('details') as HTMLDetailsElement
  expect(details.open).toBe(false)
  expect(screen.getByText('Handled 0').closest('details')).toBe(details)
  expect(screen.getByText('Active control').closest('details')).toBeNull()
  expect(screen.getByText('Unread control').closest('details')).toBeNull()
})
