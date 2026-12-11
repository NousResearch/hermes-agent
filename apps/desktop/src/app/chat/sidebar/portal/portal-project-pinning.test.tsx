// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import * as sessionsApi from '@/api/sessions'
import { StableNavigateProvider } from '@/app/stable-navigate'
import { SidebarProvider } from '@/components/ui/sidebar'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { $portalAgentsSectionOpen, $portalPinnedSectionOpen } from '@/store/agent-sidebar-preferences'
import {
  $portalAgentProjects,
  $portalProjectExpanded,
  createPortalProject,
  moveSessionToPortalProject
} from '@/store/portal-projects'
import { $profiles } from '@/store/profile'
import { $sessions, $sessionsLoading } from '@/store/session'
import { resetSessionPinMirror } from '@/store/session-pin-sync'
import { setPortalPreferred } from '@/store/shell-variant'
import { makeSessionInfo } from '@/test/session-info'

import { $simplifiedPinnedRows } from '../use-simplified-pin-writes'

import { PortalSidebar } from './portal-sidebar'

vi.mock('@/plugins/hermes-bots/roster-actions', () => ({ openRosterBot: vi.fn(async () => true) }))
vi.mock('@/plugins/hermes-bots/create-dialog', () => ({ CreateGroupChatDialog: () => null }))
vi.mock('@/plugins/hermes-bots/i18n', async original => (await import('@/test/bots-screen-mocks')).botsI18nMock(original))

const noop = () => {}

afterEach(async () => {
  cleanup()
  // Let Radix finish its deferred focus restoration before tearing down jsdom.
  await new Promise<void>(resolve => setTimeout(resolve, 0))
  $portalAgentProjects.set({})
  $portalProjectExpanded.set({})
  $simplifiedPinnedRows.set(new Map())
  resetSessionPinMirror()
  $sessions.set([])
  setPortalPreferred(false)
  vi.restoreAllMocks()
})

it('keeps a chat in its project when it is pinned and unpinned', async () => {
  const owner = { connectionId: null, profile: 'default' }
  const { project } = createPortalProject(owner, 'Example project')!
  const title = 'Project conversation'
  const chat = makeSessionInfo({ id: 'project-chat', profile: owner.profile, title })
  const resume = vi.fn()
  moveSessionToPortalProject(owner, chat.id, project.id)
  $portalProjectExpanded.set({ [project.id]: true })
  $profiles.set([{ name: owner.profile, is_default: true }] as typeof $profiles.value)
  $sessions.set([chat])
  $sessionsLoading.set(false)
  $portalAgentsSectionOpen.set(true)
  $portalPinnedSectionOpen.set(true)
  setPortalPreferred(true)
  vi.spyOn(sessionsApi, 'mutateSessionHttp').mockResolvedValue({})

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
                onResumeSession={resume}
                onRetrySessions={noop}
                onTriggerCronJob={async () => {}}
              />
            </SidebarProvider>
          </RootTooltipProvider>
        </StableNavigateProvider>
      </MemoryRouter>
    </QueryClientProvider>
  )

  const projectRows = within(container.querySelector('[data-slot="portal-project-group"]')!)
  const actions = { name: `Session actions: ${title}` }
  expect(projectRows.getByText(title)).toBeTruthy()
  fireEvent.keyDown(projectRows.getByRole('button', actions), { key: 'Enter' })
  fireEvent.click(await screen.findByRole('menuitem', { name: /^Pin$/ }))

  const pins = within(screen.getByRole('region', { name: 'Pinned' }))
  expect(pins.getByText(title)).toBeTruthy()
  expect(projectRows.getByText(title)).toBeTruthy()
  expect(screen.getAllByText(title)).toHaveLength(2)
  fireEvent.click(projectRows.getByText(title))
  expect(resume).toHaveBeenCalledWith(chat.id, expect.objectContaining({ profile: owner.profile }))

  fireEvent.keyDown(pins.getByRole('button', actions), { key: 'Enter' })
  fireEvent.click(await screen.findByRole('menuitem', { name: /Unpin/ }))
  expect(screen.getAllByText(title)).toHaveLength(1)
  expect(projectRows.getByText(title)).toBeTruthy()
})
