// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, render, screen, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { StableNavigateProvider } from '@/app/stable-navigate'
import { SidebarProvider } from '@/components/ui/sidebar'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { $portalAgentProjects, createPortalProject } from '@/store/portal-projects'
import { $profiles } from '@/store/profile'
import { $freshDraftReady, $sessions, $sessionsLoading } from '@/store/session'
import { setPortalPreferred } from '@/store/shell-variant'
import { makeSessionInfo } from '@/test/session-info'

vi.mock('@/plugins/hermes-bots/roster-actions', () => ({ openRosterBot: vi.fn(async () => true) }))
vi.mock('@/plugins/hermes-bots/create-dialog', () => ({ CreateGroupChatDialog: () => null }))
vi.mock('@/plugins/hermes-bots/i18n', async original => (await import('@/test/bots-screen-mocks')).botsI18nMock(original))

import { PortalSidebar } from './portal-sidebar'

const FOLDERS = 12

const noop = () => undefined

function renderPortalSidebar() {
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
}

const follows = (a: Node, b: Node) => Boolean(a.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING)

function createFolders() {
  for (let index = 0; index < FOLDERS; index++) {
    createPortalProject({ connectionId: null, profile: 'default' }, `Folder ${String(index).padStart(2, '0')}`)
  }
}

describe('PortalSidebar: an agent’s chats and its project folders', () => {
  beforeEach(() => {
    setPortalPreferred(true)
    $portalAgentProjects.set({})
    $profiles.set([{ name: 'default', is_default: true }] as typeof $profiles.value)
    $sessions.set([makeSessionInfo({ id: 'regular', title: 'Regular chat', profile: 'default' })])
    $sessionsLoading.set(false)
  })

  afterEach(() => {
    cleanup()
    $portalAgentProjects.set({})
    $sessions.set([])
    $freshDraftReady.set(false)
    setPortalPreferred(false)
  })

  it('lists the chats before the folders, so a long folder list cannot bury them', () => {
    createFolders()
    renderPortalSidebar()

    const agent = within(screen.getByRole('group', { name: /^Hermes ·/ }))
    const chat = agent.getByText('Regular chat')
    const folders = agent.getAllByText(/^Folder \d\d$/)

    expect(folders).toHaveLength(FOLDERS)

    // Every folder follows the chat in the document: none stands between the agent card and its chats.
    for (const folder of folders) {
      expect(follows(chat, folder)).toBe(true)
    }

    // A caption stands between them, so the folders do not read as more chats.
    const caption = agent.getByText('Projects')

    expect(follows(chat, caption)).toBe(true)

    for (const folder of folders) {
      expect(follows(caption, folder)).toBe(true)
    }
  })

  it('puts a chat that was just started ahead of the older chats and every folder', () => {
    createFolders()
    $sessions.set(
      ['old-a', 'old-b', 'old-c', 'just-started'].map((id, index) =>
        makeSessionInfo({
          id,
          last_active: 1_000_000 + index * 60,
          profile: 'default',
          started_at: 1_000_000 + index * 60,
          title: id
        })
      )
    )
    renderPortalSidebar()

    const agent = within(screen.getByRole('group', { name: /^Hermes ·/ }))
    const fresh = agent.getByText('just-started')

    // The newest chat leads the agent's list, and no folder stands between it and the agent card.
    // The list shows a few chats before "Show more", so only the newest of the older ones need be listed.
    expect(follows(fresh, agent.getByText('old-c'))).toBe(true)

    for (const older of ['old-a', 'old-b']) {
      const row = agent.queryByText(older)

      expect(row === null || follows(fresh, row)).toBe(true)
    }

    for (const folder of agent.getAllByText(/^Folder \d\d$/)) {
      expect(follows(fresh, folder)).toBe(true)
    }
  })

  it('puts an unsent new chat ahead of every folder', () => {
    createFolders()
    $freshDraftReady.set(true)
    renderPortalSidebar()

    const agent = within(screen.getByRole('group', { name: /^Hermes ·/ }))
    const draft = agent.getByText('Untitled session')

    // The open draft is the row a user looks for right after New chat: it leads the agent's list.
    expect(follows(draft, agent.getByText('Regular chat'))).toBe(true)

    for (const folder of agent.getAllByText(/^Folder \d\d$/)) {
      expect(follows(draft, folder)).toBe(true)
    }
  })
})
