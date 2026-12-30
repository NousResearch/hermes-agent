// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, render } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { StableNavigateProvider } from '@/app/stable-navigate'
import { SidebarProvider } from '@/components/ui/sidebar'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { $activeGatewayProfile } from '@/store/profile'
import { $projectTree } from '@/store/project-tree'
import { $gatewayState } from '@/store/session'

const refreshProjectTree = vi.hoisted(() => vi.fn(async () => undefined))
const refreshProjects = vi.hoisted(() => vi.fn(async () => undefined))
const scanAndRecordRepos = vi.hoisted(() => vi.fn(async () => undefined))

vi.mock('@/store/projects', async importOriginal => {
  const actual = await importOriginal<Record<string, unknown>>()

  return {
    ...actual,
    refreshProjectTree,
    refreshProjects,
    scanAndRecordRepos
  }
})

vi.mock('@/plugins/hermes-bots/roster-actions', () => ({ openRosterBot: vi.fn(async () => true) }))
vi.mock('@/plugins/hermes-bots/create-dialog', () => ({ CreateGroupChatDialog: () => null }))
vi.mock('@/plugins/hermes-bots/i18n', async original => (await import('@/test/bots-screen-mocks')).botsI18nMock(original))

import { PortalSidebar } from './portal-sidebar'

describe('PortalSidebar repo discovery warm-up', () => {
  const noop = () => undefined

  beforeEach(() => {
    vi.useFakeTimers()
    refreshProjectTree.mockClear()
    refreshProjects.mockClear()
    scanAndRecordRepos.mockClear()
    $projectTree.set([])
    $activeGatewayProfile.set('default')
    $gatewayState.set('open')
  })

  afterEach(() => {
    cleanup()
    vi.useRealTimers()
    $projectTree.set([])
    $activeGatewayProfile.set('default')
    $gatewayState.set('closed')
  })

  it('refreshes projects and triggers repo discovery on connect and profile switch', async () => {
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
                  onTriggerCronJob={async () => undefined}
                />
              </SidebarProvider>
            </RootTooltipProvider>
          </StableNavigateProvider>
        </MemoryRouter>
      </QueryClientProvider>
    )

    await act(async () => {
      await vi.advanceTimersByTimeAsync(1_250)
    })

    expect(refreshProjectTree).toHaveBeenCalledTimes(1)
    // Row colors resolve through `$projects`, which only the classic sidebar used to
    // warm: without this the launch renders a project's chats without their dots.
    expect(refreshProjects).toHaveBeenCalledTimes(1)
    expect(scanAndRecordRepos).toHaveBeenCalledTimes(1)

    // Even when $projectTree already holds items from the previous profile,
    // switching profiles warms and scans the newly focused profile.
    $projectTree.set([
      { id: '/srv/old', isAuto: true, label: 'old', path: '/srv/old', repos: [], sessionCount: 0 }
    ])

    await act(async () => {
      $activeGatewayProfile.set('coder')
      await vi.advanceTimersByTimeAsync(1_250)
    })

    expect(refreshProjectTree).toHaveBeenCalledTimes(2)
    expect(refreshProjects).toHaveBeenCalledTimes(2)
    expect(scanAndRecordRepos).toHaveBeenCalledTimes(2)
  })
})
