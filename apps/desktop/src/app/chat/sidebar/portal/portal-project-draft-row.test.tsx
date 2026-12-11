import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, render } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { StableNavigateProvider } from '@/app/stable-navigate'
import { group } from '@/components/pane-shell/tree/model'
import { $layoutTree, noteActiveTreeGroup } from '@/components/pane-shell/tree/store'
import { SidebarProvider } from '@/components/ui/sidebar'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { agentSidebarKey } from '@/store/agent-sidebar-preferences'
import { noteDraftTabFolder } from '@/store/fresh-draft-cwd'
import {
  $portalAgentProjects,
  $portalProjectExpanded,
  armPortalProjectNewChat,
  setPortalProjectExpanded
} from '@/store/portal-projects'
import type * as ProfileModule from '@/store/profile'
import { $activeGatewayProfile, $profiles } from '@/store/profile'
import {
  $freshDraftReady,
  $selectedStoredSessionId,
  $sessions,
  setNewChatWorkspaceTarget,
  setUnlistedSessionOwnerRows
} from '@/store/session'
import { $sessionTiles } from '@/store/session-states'
import { setPortalPreferred } from '@/store/shell-variant'
import { makeSessionInfo } from '@/test/session-info'

import { PortalSidebar } from './portal-sidebar'

vi.mock('@/plugins/hermes-bots/roster-actions', () => ({ openRosterBot: vi.fn(async () => true) }))
vi.mock('@/plugins/hermes-bots/create-dialog', () => ({ CreateGroupChatDialog: () => <div role="dialog" /> }))
vi.mock('@/plugins/hermes-bots/i18n', async original =>
  (await import('@/test/bots-screen-mocks')).botsI18nMock(original)
)
vi.mock('@/store/profile', async importOriginal => ({
  ...(await importOriginal<typeof ProfileModule>()),
  ensureGatewayProfile: vi.fn(async () => {}),
  newSessionInProfile: vi.fn()
}))

const noop = () => {}
const OWNER = { connectionId: null, profile: 'default' }

function mount() {
  return render(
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
}

const draftRows = (root: HTMLElement) => [...root.querySelectorAll('.portal-session-row[data-provisional="true"]')]

const projectOf = (row: Element) =>
  row.closest('[data-slot="portal-project-group"]')?.querySelector('[data-slot="portal-project-row"]')?.textContent ??
  null

describe('an unsent project draft in the Portal sidebar (HADESK-705)', () => {
  beforeEach(() => {
    setPortalPreferred(true)
    $activeGatewayProfile.set('default')
    $profiles.set([{ is_default: true, name: 'default' }] as typeof $profiles.value)
    $sessions.set([])
    $selectedStoredSessionId.set(null)
    $portalAgentProjects.set({
      [agentSidebarKey(OWNER)]: {
        projects: [{ createdAt: 1, folders: ['/work/atlas'], id: 'p_atlas', name: 'Atlas', path: '/work/atlas' }],
        sessionProject: {}
      }
    })
    $portalProjectExpanded.set({ p_atlas: true })
    $freshDraftReady.set(true)
  })

  afterEach(() => {
    cleanup()
    $freshDraftReady.set(false)
    setNewChatWorkspaceTarget(undefined)
    setUnlistedSessionOwnerRows([])
    $sessionTiles.set([])
    $layoutTree.set(null)
    $portalAgentProjects.set({})
    $portalProjectExpanded.set({})
    setPortalPreferred(false)
  })

  it('renders inside the project it will be filed into, once, so the row never changes parent on the first send', () => {
    // A project's "+": main's fresh draft targets the project folder and the project is armed.
    setNewChatWorkspaceTarget('/work/atlas')
    armPortalProjectNewChat(OWNER, 'p_atlas', [], null)

    const view = mount()

    expect(draftRows(view.container)).toHaveLength(1)
    expect(projectOf(draftRows(view.container)[0]!)).toContain('Atlas')
    // The armed project's placeholder does not paint a second row for the same draft.
    expect(view.container.querySelectorAll('[data-slot="portal-project-draft-chat"]')).toHaveLength(0)

    // Moving the draft to Home moves its row out to the agent's own chats.
    act(() => {
      setNewChatWorkspaceTarget(null)
    })
    expect(draftRows(view.container)).toHaveLength(1)
    expect(projectOf(draftRows(view.container)[0]!)).toBeNull()
  })

  it('opens a collapsed project when the open draft is moved into its folder, and stays shut once the user closes it', () => {
    setPortalProjectExpanded('p_atlas', false)
    setNewChatWorkspaceTarget(null)

    const view = mount()

    expect(projectOf(draftRows(view.container)[0]!)).toBeNull()

    // The status-bar folder chip on a sessionless draft (changeSessionCwd's no-session branch).
    act(() => {
      setNewChatWorkspaceTarget('/work/atlas')
    })

    expect(draftRows(view.container)).toHaveLength(1)
    expect(projectOf(draftRows(view.container)[0]!)).toContain('Atlas')

    // A collapse the user makes afterwards is theirs to keep.
    act(() => {
      setPortalProjectExpanded('p_atlas', false)
    })

    expect(draftRows(view.container)).toHaveLength(0)
  })

  it('opens a collapsed project when the focused draft tab is moved into its folder', () => {
    setPortalProjectExpanded('p_atlas', false)
    $freshDraftReady.set(false)
    setUnlistedSessionOwnerRows([makeSessionInfo({ cwd: '/srv/launch', id: 'tab-1', profile: 'default' })])
    $sessionTiles.set([{ runtimeId: 'rt-tab-1', storedSessionId: 'tab-1' }])
    noteDraftTabFolder('rt-tab-1', '')
    $layoutTree.set(group(['workspace', 'session-tile:tab-1'], { active: 'session-tile:tab-1', id: 'main' }))
    noteActiveTreeGroup('main')

    const view = mount()

    expect(draftRows(view.container)).toHaveLength(1)
    expect(projectOf(draftRows(view.container)[0]!)).toBeNull()

    // An accepted session.cwd.set on the tab (changeSessionCwd's session branch).
    act(() => {
      noteDraftTabFolder('rt-tab-1', '/work/atlas')
    })

    expect(draftRows(view.container)).toHaveLength(1)
    expect(projectOf(draftRows(view.container)[0]!)).toContain('Atlas')
  })
})
