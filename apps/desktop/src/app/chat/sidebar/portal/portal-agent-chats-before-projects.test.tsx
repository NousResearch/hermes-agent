// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, render, screen, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { StableNavigateProvider } from '@/app/stable-navigate'
import { SidebarProvider } from '@/components/ui/sidebar'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { $portalAgentsSectionOpen } from '@/store/agent-sidebar-preferences'
import { $portalAgentProjects, createPortalProject } from '@/store/portal-projects'
import { $profiles } from '@/store/profile'
import { $sessions, $sessionsLoading } from '@/store/session'
import { setPortalPreferred } from '@/store/shell-variant'
import { makeSessionInfo } from '@/test/session-info'

vi.mock('@/plugins/hermes-bots/roster-actions', () => ({ openRosterBot: vi.fn(async () => true) }))
vi.mock('@/plugins/hermes-bots/create-dialog', () => ({ CreateGroupChatDialog: () => null }))
vi.mock('@/plugins/hermes-bots/i18n', async original => (await import('@/test/bots-screen-mocks')).botsI18nMock(original))

import { PortalSidebar } from './portal-sidebar'

const FOLDERS = 12

describe('PortalSidebar: an agent’s chats and its project folders', () => {
  const noop = () => undefined

  beforeEach(() => {
    setPortalPreferred(true)
    $portalAgentsSectionOpen.set(true)
    $portalAgentProjects.set({})
    $profiles.set([{ name: 'default', is_default: true }] as typeof $profiles.value)
    $sessions.set([makeSessionInfo({ id: 'regular', title: 'Regular chat', profile: 'default' })])
    $sessionsLoading.set(false)
  })

  afterEach(() => {
    cleanup()
    $portalAgentProjects.set({})
    $sessions.set([])
    setPortalPreferred(false)
  })

  it('lists the chats before the folders, so a long folder list cannot bury them', () => {
    for (let index = 0; index < FOLDERS; index++) {
      createPortalProject({ connectionId: null, profile: 'default' }, `Folder ${String(index).padStart(2, '0')}`)
    }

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

    const agent = within(screen.getByRole('group', { name: /^Hermes ·/ }))
    const chat = agent.getByText('Regular chat')
    const folders = agent.getAllByText(/^Folder \d\d$/)

    expect(folders).toHaveLength(FOLDERS)

    // Every folder follows the chat in the document: none stands between the agent card and its chats.
    for (const folder of folders) {
      expect(chat.compareDocumentPosition(folder) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    }

    // A caption stands between them, so the folders do not read as more chats.
    const caption = agent.getByText('Projects')

    expect(chat.compareDocumentPosition(caption) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()

    for (const folder of folders) {
      expect(caption.compareDocumentPosition(folder) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    }
  })
})
