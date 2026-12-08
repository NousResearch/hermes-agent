// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, render, screen, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { StableNavigateProvider } from '@/app/stable-navigate'
import { SidebarProvider } from '@/components/ui/sidebar'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { $portalPinnedSectionOpen, agentSidebarKey } from '@/store/agent-sidebar-preferences'
import { $portalAgentProjects } from '@/store/portal-projects'
import { $profiles } from '@/store/profile'
import { $sessions } from '@/store/session'
import { makeSessionInfo } from '@/test/session-info'

vi.mock('@/plugins/hermes-bots/roster-actions', () => ({ openRosterBot: vi.fn(async () => true) }))
vi.mock('@/plugins/hermes-bots/create-dialog', () => ({ CreateGroupChatDialog: () => null }))
vi.mock('@/plugins/hermes-bots/i18n', async original =>
  (await import('@/test/bots-screen-mocks')).botsI18nMock(original)
)

import { PortalSidebar } from './portal-sidebar'

const noop = () => undefined

beforeEach(() => {
  $portalPinnedSectionOpen.set(true)
  $profiles.set([{ is_default: true, name: 'default' }] as typeof $profiles.value)
  $portalAgentProjects.set({
    [agentSidebarKey({ connectionId: null, profile: 'default' })]: {
      projects: [{ createdAt: 1, id: 'launch', name: 'Launch prep' }],
      sessionProject: {}
    }
  })
})

afterEach(() => {
  cleanup()
  $portalAgentProjects.set({})
  $sessions.set([])
})

// A pinned branch is listed on its own, away from its parent: with no project of its own it names its
// parent's, as it files under its agent.
it("names each pinned chat's project, a pinned branch its parent's, and says so for none", () => {
  $sessions.set([
    makeSessionInfo({ id: 'parent', project_id: 'launch', title: 'Parent plan' }),
    makeSessionInfo({ _branched_from: 'parent', id: 'branch', pinned: true, title: 'Branch plan' }),
    makeSessionInfo({ id: 'loose', pinned: true, title: 'Loose plan' })
  ])
  render(
    <QueryClientProvider client={new QueryClient()}>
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
  const pinned = screen.getByRole('region', { name: 'Pinned' })
  const projectOf = (title: string) =>
    within(pinned).getByText(title).closest('.portal-session-row')?.querySelector('.portal-session-project')

  expect(projectOf('Branch plan')?.textContent).toBe('Launch prep')
  expect(projectOf('Loose plan')?.textContent).toBe('(no project)')
  expect(projectOf('Loose plan')?.querySelector('.portal-session-project-none')).toBeTruthy()
})
