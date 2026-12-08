// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { group, split } from '@/components/pane-shell/tree/model'
import { $layoutTree, noteActiveTreeGroup } from '@/components/pane-shell/tree/store'
import { SidebarProvider } from '@/components/ui/sidebar'
import { registry } from '@/contrib/registry'
import { en } from '@/i18n/en'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import {
  $pinnedSessionIds,
  $sidebarBranchPinAdoptions,
  $sidebarMessagingOpenIds,
  $sidebarProjectFilter,
  $sidebarShowArchived,
  $sidebarStatusFilter,
  setSidebarAgentsGrouped,
  setSidebarGrouping
} from '@/store/layout'
import { $activeGatewayProfile, $profiles, setShowAllProfiles } from '@/store/profile'
import { $projectScope, ALL_PROJECTS } from '@/store/project-scope'
import { $projectTree } from '@/store/projects'
import {
  $currentCwd,
  $messagingSessions,
  $messagingTruncated,
  $selectedStoredSessionId,
  $sessions,
  $sessionsLoadError,
  $sessionsLoading,
  $workspaceCwdOwner
} from '@/store/session'
import { $removedSessionIds } from '@/store/session-removal'
import { SIDEBAR_NAV_PREFS_AREA } from '@/store/sidebar-nav'
import { makeSessionInfo } from '@/test/session-info'

import { type AppView, ROUTES_AREA, SIDEBAR_NAV_AREA } from '../../routes'

import { $gatewayGroupCollapsed } from './gateway-group-preferences'

import { ChatSidebar } from './index'

const noop = () => {}

const noopAsync = async () => {}

const sessionRows = [
  makeSessionInfo({ id: 'tile-one', last_active: 2, profile: 'default', started_at: 1, title: 'Tile one' }),
  makeSessionInfo({ id: 'tile-two', last_active: 2, profile: 'default', started_at: 1, title: 'Tile two' })
]

const renderSidebar = (pathname: string, currentView: AppView, onRetrySessions: () => Promise<void> = noopAsync) =>
  render(
    <MemoryRouter initialEntries={[pathname]}>
      <SidebarProvider>
        <ChatSidebar
          currentView={currentView}
          onArchiveSession={noop}
          onBranchSession={noop}
          onDeleteSession={noop}
          onLoadMoreSessions={noop}
          onManageCronJob={noop}
          onNavigate={noop}
          onNewSessionInWorkspace={noop}
          onNewSessionSplit={noop}
          onResumeSession={noop}
          onRetrySessions={onRetrySessions}
          onTriggerCronJob={noopAsync}
        />
      </SidebarProvider>
    </MemoryRouter>
  )

const currentButtons = () =>
  screen.queryAllByRole('button').filter(button => button.classList.contains('bg-(--ui-control-active-background)'))

const expectOnlyCurrent = (label: string | null) => {
  const button = label ? screen.getByRole('button', { name: label }) : null

  expect(currentButtons()).toEqual(button ? [button] : [])
}

const expectOnlySelectedSession = (title: string | null) => {
  const rows = ['Tile one', 'Tile two']
    .map(label => screen.queryByText(label)?.closest('.group.row-hover'))
    .filter(row => row !== undefined)

  const selectedRows = rows.filter(row => row?.className.includes('bg-(--ui-row-active-background)'))
  const expected = title ? [screen.getByText(title).closest('.group.row-hover')] : []

  expect(selectedRows).toEqual(expected)
}

const focus = (groupId: null | string) => act(() => noteActiveTreeGroup(groupId))

describe('ChatSidebar navigation activity', () => {
  let disposeContributions: () => void

  beforeEach(() => {
    disposeContributions = registry.registerMany([
      { area: ROUTES_AREA, id: 'kanban-page', data: { path: '/kanban' }, render: () => null },
      { area: ROUTES_AREA, id: 'reports-page', data: { path: '/reports' }, render: () => null },
      { area: SIDEBAR_NAV_AREA, id: 'kanban-nav', data: { codicon: 'project', label: 'Kanban', path: '/kanban' } },
      { area: SIDEBAR_NAV_AREA, id: 'reports-nav', data: { codicon: 'graph', label: 'Reports', path: '/reports' } }
    ])
    $selectedStoredSessionId.set('tile-one')
    $sessions.set(sessionRows)
    $removedSessionIds.set(new Set())
    $layoutTree.set(
      split('row', [
        group(['workspace'], { active: 'workspace', id: 'workspace-group' }),
        group(['session-tile:tile-one'], { active: 'session-tile:tile-one', id: 'tile-one-group' }),
        group(['session-tile:tile-two'], { active: 'session-tile:tile-two', id: 'tile-two-group' })
      ])
    )
    noteActiveTreeGroup('workspace-group')
  })

  afterEach(() => {
    cleanup()
    disposeContributions()
    $selectedStoredSessionId.set(null)
    $sessions.set([])
    $removedSessionIds.set(new Set())
    $layoutTree.set(null)
    noteActiveTreeGroup(null)
  })

  it('keeps navigation and session activity coherent with the focused pane', () => {
    renderSidebar('/kanban', 'extension')
    expectOnlyCurrent('Kanban')
    expectOnlySelectedSession(null)

    focus('tile-one-group')
    expectOnlyCurrent(null)
    expectOnlySelectedSession('Tile one')

    focus('tile-two-group')
    expectOnlyCurrent(null)
    expectOnlySelectedSession('Tile two')

    focus(null)
    expectOnlyCurrent('Kanban')
    expectOnlySelectedSession(null)

    focus('tile-two-group')
    act(() => {
      $removedSessionIds.set(new Set(['tile-two']))
      $sessions.set([sessionRows[0]])
    })
    expectOnlyCurrent(null)
    expectOnlySelectedSession(null)

    act(() => {
      $removedSessionIds.set(new Set())
      $sessions.set(sessionRows)
    })

    for (const [pathname, currentView, label] of [
      ['/capabilities', 'capabilities', 'Capabilities'],
      ['/messaging', 'messaging', 'Messaging'],
      ['/artifacts', 'artifacts', 'Artifacts'],
      ['/cron', 'cron', en.cron.title]
    ] as const) {
      cleanup()
      focus('workspace-group')
      renderSidebar(pathname, currentView)
      expectOnlyCurrent(label)
      expectOnlySelectedSession(null)

      focus('tile-one-group')
      expectOnlyCurrent(null)
      expectOnlySelectedSession('Tile one')
    }

    cleanup()
    focus('workspace-group')
    renderSidebar('/reports', 'extension')
    expectOnlyCurrent('Reports')

    cleanup()
    disposeContributions()
    disposeContributions = noop
    focus('workspace-group')
    renderSidebar('/kanban', 'extension')
    expect(screen.queryByRole('button', { name: 'Kanban' })).toBeNull()
    expectOnlyCurrent(null)
    expectOnlySelectedSession(null)
  })

  // Teardown proof: the loader disposes a plugin's contributions on disable,
  // and that disposer alone must bring the row back — no store to clear.
  it('hides a nav row while a sidebarNav.prefs contribution is registered and restores it on dispose', () => {
    renderSidebar('/kanban', 'extension')
    expect(screen.getByRole('button', { name: 'Kanban' })).toBeTruthy()

    let dispose = () => {}

    act(() => {
      dispose = registry.register({ area: SIDEBAR_NAV_PREFS_AREA, id: 'prefs', data: { hide: ['kanban-nav'] } })
    })
    expect(screen.queryByRole('button', { name: 'Kanban' })).toBeNull()
    // A hidden row is a preference, not a removal: the sibling nav row stays.
    expect(screen.getByRole('button', { name: 'Reports' })).toBeTruthy()

    act(() => dispose())
    expect(screen.getByRole('button', { name: 'Kanban' })).toBeTruthy()
  })
})

// #67600: a cold-start read that failed used to render as an empty account.
describe('ChatSidebar cold-start load failure', () => {
  afterEach(() => {
    cleanup()
    $sessions.set([])
    $sessionsLoading.set(true)
    $sessionsLoadError.set(false)
  })

  it('offers retry in place of the empty state', () => {
    const retry = vi.fn(noopAsync)
    $sessions.set([])
    $sessionsLoading.set(false)
    $sessionsLoadError.set(true)

    renderSidebar('/', 'chat', retry)

    expect(screen.getByText('Could not load sessions')).toBeTruthy()
    expect(screen.queryByText('No sessions yet')).toBeNull()

    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
    expect(retry).toHaveBeenCalledTimes(1)
  })
})

// #146510: see SidebarPinnedEmptyState.
describe('ChatSidebar pinned empty state under filters', () => {
  beforeEach(() => {
    $sessions.set(sessionRows)
    $sessionsLoading.set(false)
  })

  afterEach(() => {
    cleanup()
    $sidebarStatusFilter.set([])
    $sidebarProjectFilter.set([])
    $sidebarShowArchived.set(false)
    $pinnedSessionIds.set([])
    $sessions.set([])
    $sessionsLoading.set(true)
  })

  it('names the filter when it hides every pin', () => {
    $sessions.set([{ ...sessionRows[0], pinned: true }, sessionRows[1]])
    $pinnedSessionIds.set(['tile-one'])
    $sidebarStatusFilter.set(['working'])

    renderSidebar('/', 'chat')

    expect(screen.queryByText('Tile one')).toBeNull()
    expect(screen.queryByText('Shift-click a chat to pin')).toBeNull()
    // Pinned and Sessions both report the filter.
    expect(screen.getAllByText('No sessions match these filters')).toHaveLength(2)
  })

  it('keeps the pin hint when nothing is pinned and no filter is on', () => {
    renderSidebar('/', 'chat')

    expect(screen.getByText('Shift-click a chat to pin')).toBeTruthy()
    expect(screen.queryByText('No sessions match these filters')).toBeNull()
  })

  it('keeps the pin hint when the only filter is a project id the tree does not resolve', () => {
    $sidebarProjectFilter.set(['/repos/gone'])

    renderSidebar('/', 'chat')

    expect(screen.getByText('Shift-click a chat to pin')).toBeTruthy()
  })

  it('drops the pin hint in the Archived view when Pinned is empty', () => {
    $sidebarShowArchived.set(true)

    renderSidebar('/', 'chat')

    expect(screen.queryByText('Shift-click a chat to pin')).toBeNull()
    expect(screen.getAllByText('No sessions match these filters')).toHaveLength(2)
  })
})

// Entering a project is a scope switch: the conversation main is showing keeps
// its workspace, so Files/Review and the composer's Git context can't drift to
// the project while the transcript stays on the old chat (#72772).
describe('ChatSidebar project entry', () => {
  const project = {
    id: '/repos/new-project',
    label: 'new-project',
    path: '/repos/new-project',
    repos: [],
    sessionCount: 0
  }

  beforeEach(() => {
    setSidebarAgentsGrouped(true)
    $projectTree.set([project])
    $currentCwd.set('/repos/old-project')
  })

  afterEach(() => {
    cleanup()
    $projectScope.set(ALL_PROJECTS)
    $projectTree.set([])
    setSidebarAgentsGrouped(false)
    $currentCwd.set('')
    $selectedStoredSessionId.set(null)
    $workspaceCwdOwner.set(null)
    $sessions.set([])
  })

  it("leaves a stored conversation's workspace alone", () => {
    $sessions.set(sessionRows)
    $selectedStoredSessionId.set('tile-one')
    $workspaceCwdOwner.set('tile-one')
    $projectScope.set(project.id)

    renderSidebar('/tile-one', 'chat')

    expect($currentCwd.get()).toBe('/repos/old-project')
    expect($workspaceCwdOwner.get()).toBe('tile-one')
  })

  it('re-homes a fresh draft into the entered project', () => {
    $projectScope.set(project.id)

    renderSidebar('/', 'chat')

    expect($currentCwd.get()).toBe(project.path)
  })
})

// Messaging platforms group rows by owner the same way recents does once every
// profile is on screen, so a Telegram thread is attributable to its profile
// (#87715). The platform's row cap and load-more stay the section's.
describe('ChatSidebar section labels', () => {
  const realProject = {
    id: '/repos/new-project',
    label: 'new-project',
    path: '/repos/new-project',
    repos: [],
    sessionCount: 0
  }

  // The synthetic Home bucket the backend emits when no project claimed a
  // session (no cwd / deleted workspace): one lane, no repo structure.
  const homeOnly = [
    {
      ...realProject,
      id: '__no_project__',
      label: 'Home',
      path: null,
      isNoProject: true,
      sessionCount: 2
    }
  ]

  afterEach(() => {
    cleanup()
    $projectScope.set(ALL_PROJECTS)
    $projectTree.set([])
    setSidebarAgentsGrouped(false)
    $sessions.set([])
  })

  it('labels the section "Projects" when the grouped tree has a real project', () => {
    setSidebarAgentsGrouped(true)
    $projectTree.set([realProject])

    renderSidebar('/', 'chat')

    expect(screen.getByText('Projects')).toBeTruthy()
    expect(screen.queryByText('Sessions')).toBeNull()
  })

  it('keeps the "Sessions" label when grouping is on but no projects exist', () => {
    // The source-filter toggle with an empty tree: the section lists plain
    // chat sessions, so heading it "Projects" mislabeled them (#62537).
    setSidebarAgentsGrouped(true)
    $projectTree.set([])
    $sessions.set(sessionRows)

    renderSidebar('/', 'chat')

    expect(screen.getByText('Sessions')).toBeTruthy()
    expect(screen.queryByText('Projects')).toBeNull()
  })

  it('keeps the "Sessions" label when the grouped tree is only the synthetic Home bucket', () => {
    // No real projects — every session fell into Home. A lone Home bucket is
    // the flat session list wearing a project costume, not a switcher.
    setSidebarAgentsGrouped(true)
    $projectTree.set(homeOnly)
    $sessions.set(sessionRows)

    renderSidebar('/', 'chat')

    expect(screen.getByText('Sessions')).toBeTruthy()
    expect(screen.queryByText('Projects')).toBeNull()
  })
})

describe('ChatSidebar empty-profile sections', () => {
  // A profile with no normal sessions but messaging threads / cron jobs must
  // still show them: the session area (and the sections inside it) is gated by
  // showSessionSections, which used to key only on normal-session visibility
  // and collapsed these profiles to the blank state (#63593).
  const telegramThread = (id: string, last_active: number) =>
    makeSessionInfo({ connection_id: 'local', id, last_active, profile: 'default', source: 'telegram', title: id })

  beforeEach(() => {
    $connectionsRegistry.set({
      version: 2,
      primary: 'local',
      secureTokenStorage: true,
      connections: [{ id: 'local', label: 'This computer', kind: 'local', tokenSet: false, tokenPreview: null }]
    } as NonNullable<typeof $connectionsRegistry.value>)
    $profiles.set([{ name: 'default', is_default: true }] as typeof $profiles.value)
    $sessions.set([])
    $messagingSessions.set([telegramThread('tg-one', 60), telegramThread('tg-two', 30)])
    $messagingTruncated.set(false)
    $sidebarMessagingOpenIds.set(['telegram'])
    $sessionsLoading.set(false)
  })

  afterEach(() => {
    cleanup()
    $messagingSessions.set([])
    $sidebarMessagingOpenIds.set([])
    $sessions.set([])
  })

  it('shows the messaging section for a profile with no normal sessions', () => {
    const { container } = renderSidebar('/', 'chat')

    // The Telegram platform section renders with its threads…
    expect(screen.getAllByText('Telegram').length).toBeGreaterThan(0)
    expect(screen.getByText('tg-one')).toBeTruthy()
    // …and the sidebar did not collapse to the blank state: the search field
    // only renders inside the session area, so its presence proves the area
    // (and the messaging sections inside it) rendered.
    expect(screen.getByPlaceholderText('Search sessions…')).toBeTruthy()
  })

  it('still shows the blank state when a profile has nothing at all', () => {
    $messagingSessions.set([])
    $sidebarMessagingOpenIds.set([])

    // SidebarBlankState: a centered "No sessions yet" plus a "New project"
    // button, rendered INSTEAD of the whole session area (search included).
    const { container } = renderSidebar('/', 'chat')

    expect(container.textContent).toContain('No sessions yet')
    expect(screen.queryByPlaceholderText('Search sessions…')).toBeNull()
  })

  it('shows a section per profile when several profiles have no chats anywhere', () => {
    $messagingSessions.set([])
    $sidebarMessagingOpenIds.set([])
    $profiles.set([
      { name: 'default', is_default: true },
      { name: 'work', is_default: false }
    ] as typeof $profiles.value)
    setShowAllProfiles(true)
    setSidebarGrouping('profile')

    try {
      const { container } = renderSidebar('/', 'chat')

      const groups = [...container.querySelectorAll<HTMLElement>('[data-gateway-group]')].map(
        node => node.dataset.gatewayGroup
      )

      expect(screen.getByPlaceholderText('Search sessions…')).toBeTruthy()
      expect(groups.some(id => id?.includes('"default"'))).toBe(true)
      expect(groups.some(id => id?.includes('"work"'))).toBe(true)
    } finally {
      setSidebarGrouping('date')
      setShowAllProfiles(false)
    }
  })
})

describe('ChatSidebar messaging owners', () => {
  const telegram = (id: string, profile: string, last_active: number) =>
    makeSessionInfo({ connection_id: 'local', id, last_active, profile, source: 'telegram', title: id })

  // Newest first: the 3-row cap lets default-1, work-1 and default-2 through.
  const threads = [
    telegram('default-1', 'default', 50),
    telegram('work-1', 'work', 40),
    telegram('default-2', 'default', 30),
    telegram('work-2', 'work', 20),
    telegram('default-3', 'default', 10)
  ]

  let root: HTMLElement

  const mount = () => {
    root = renderSidebar('/', 'chat').container
  }

  const telegramGroups = () =>
    [...root.querySelectorAll<HTMLElement>('[data-gateway-group]')].filter(node =>
      node.dataset.gatewayGroup!.startsWith(JSON.stringify(['messaging:telegram']).slice(0, -1))
    )

  const titlesIn = (node: HTMLElement) =>
    threads.map(thread => thread.id).filter(title => within(node).queryByText(title))

  beforeEach(() => {
    $connectionsRegistry.set({
      version: 2,
      primary: 'local',
      secureTokenStorage: true,
      connections: [{ id: 'local', label: 'This computer', kind: 'local', tokenSet: false, tokenPreview: null }]
    } as NonNullable<typeof $connectionsRegistry.value>)
    $profiles.set([
      { name: 'default', is_default: true },
      { name: 'work', is_default: false }
    ] as typeof $profiles.value)
    $sessions.set([
      makeSessionInfo({ connection_id: 'local', id: 'desk', last_active: 60, profile: 'default', title: 'desk' })
    ])
    $messagingSessions.set(threads)
    $messagingTruncated.set(false)
    $sidebarMessagingOpenIds.set(['telegram'])
  })

  afterEach(() => {
    cleanup()
    setSidebarGrouping('date')
    setShowAllProfiles(false)
    $activeGatewayProfile.set('default')
    $gatewayGroupCollapsed.set([])
    $sidebarMessagingOpenIds.set([])
    $messagingSessions.set([])
    $sessions.set([])
    $profiles.set([])
    $connectionsRegistry.set(null)
  })

  it('groups the capped rows by owner, pages the platform as a whole, and keeps its own collapse keys', () => {
    setSidebarGrouping('profile')
    mount()

    const [defaultGroup, workGroup] = telegramGroups()

    expect(telegramGroups()).toHaveLength(2)
    expect(titlesIn(defaultGroup)).toEqual(['default-1', 'default-2'])
    expect(titlesIn(workGroup)).toEqual(['work-1'])

    fireEvent.click(screen.getByRole('button', { name: 'Load 2 more' }))

    expect(titlesIn(telegramGroups()[0])).toEqual(['default-1', 'default-2', 'default-3'])
    expect(titlesIn(telegramGroups()[1])).toEqual(['work-1', 'work-2'])
    expect(screen.queryByRole('button', { name: /^Load \d+ more$/ })).toBeNull()

    fireEvent.click(within(telegramGroups()[0]).getByRole('button', { name: 'Hide Hermes sessions' }))

    expect(screen.queryByText('default-1')).toBeNull()
    expect(screen.getByText('desk')).toBeTruthy()
  })

  it('tags rows with their profile under other groupings and stays flat when scoped to one profile', () => {
    setShowAllProfiles(true)
    setSidebarGrouping('date')
    mount()

    const row = (title: string) => screen.getByText(title).closest('.group.row-hover') as HTMLElement

    expect(telegramGroups()).toHaveLength(0)
    expect(within(row('work-1')).getByRole('img', { name: en.sidebar.row.ownedByProfile('work') })).toBeTruthy()

    cleanup()
    setSidebarGrouping('profile')
    setShowAllProfiles(false)
    mount()

    expect(telegramGroups()).toHaveLength(0)
    expect(screen.queryByText('work-1')).toBeNull()
    expect(within(row('default-1')).queryByRole('img', { name: en.sidebar.row.ownedByProfile('default') })).toBeNull()
  })
})

describe('ChatSidebar branch pin cascade', () => {
  const withBranch = (pinned: boolean) => {
    const parent = makeSessionInfo({
      id: 'pin-parent',
      last_active: 30,
      pinned,
      profile: 'default',
      started_at: 10,
      title: 'Branch parent'
    })

    const childA = makeSessionInfo({
      id: 'pin-child-a',
      last_active: 20,
      parent_session_id: 'pin-parent',
      pinned,
      profile: 'default',
      started_at: 11,
      title: 'Branch child A'
    })

    const childB = makeSessionInfo({
      id: 'pin-child-b',
      last_active: 15,
      parent_session_id: 'pin-parent',
      pinned,
      profile: 'default',
      started_at: 12,
      title: 'Branch child B'
    })

    const grandchild = makeSessionInfo({
      id: 'pin-grandchild',
      last_active: 5,
      parent_session_id: 'pin-child-a',
      pinned,
      profile: 'default',
      started_at: 13,
      title: 'Branch grandchild'
    })

    return [parent, childA, childB, grandchild]
  }

  // Every row `withBranch(true)` resolves as pinned is adopted once; the keys
  // are what block a later adoption pass from re-pinning a manual child unpin.
  const adoptedKeys = ['default::pin-parent', 'default::pin-child-a', 'default::pin-child-b', 'default::pin-grandchild']

  beforeEach(() => {
    $pinnedSessionIds.set([])
    $sidebarBranchPinAdoptions.set([])
    $messagingSessions.set([])
    $sessionsLoading.set(false)
  })

  afterEach(() => {
    cleanup()
    $pinnedSessionIds.set([])
    $sidebarBranchPinAdoptions.set([])
    $messagingSessions.set([])
    $sessions.set([])
    $sessionsLoading.set(true)
  })

  it('adopts the children of an already-pinned parent once', () => {
    $sessions.set(withBranch(true))
    $sessionsLoading.set(false)

    renderSidebar('/', 'chat')

    expect($pinnedSessionIds.get()).toEqual(['pin-child-a', 'pin-child-b', 'pin-grandchild'])
    expect(new Set($sidebarBranchPinAdoptions.get())).toEqual(
      new Set(['default::pin-parent', 'default::pin-child-a', 'default::pin-child-b', 'default::pin-grandchild'])
    )
    // The children render inside Pinned, not as parentless rows under Sessions.
    expect(screen.getAllByText('Branch child A')).toHaveLength(1)
    expect(screen.getAllByText('Branch grandchild')).toHaveLength(1)
  })

  it('adopts a pin that resolves on a later page instead of retiring after the first', async () => {
    const parentA = makeSessionInfo({
      id: 'page-parent-a',
      last_active: 30,
      pinned: true,
      profile: 'default',
      title: 'Page parent A'
    })

    const childA = makeSessionInfo({
      id: 'page-child-a',
      last_active: 20,
      parent_session_id: 'page-parent-a',
      pinned: true,
      profile: 'default',
      title: 'Page child A'
    })

    const parentB = makeSessionInfo({
      id: 'page-parent-b',
      last_active: 10,
      pinned: true,
      profile: 'default',
      title: 'Page parent B'
    })

    const childB = makeSessionInfo({
      id: 'page-child-b',
      last_active: 5,
      parent_session_id: 'page-parent-b',
      pinned: true,
      profile: 'default',
      title: 'Page child B'
    })

    // Both pins are stored, but only A's row is on the first page: the old
    // global "adopted" flag retired the migration here and B stayed unadopted.
    $pinnedSessionIds.set(['page-parent-a', 'page-parent-b'])
    $sessions.set([parentA, childA])
    $sessionsLoading.set(false)

    renderSidebar('/', 'chat')

    expect($pinnedSessionIds.get()).toEqual(['page-parent-a', 'page-parent-b', 'page-child-a'])

    act(() => $sessions.set([parentA, childA, parentB, childB]))

    await waitFor(() => expect($pinnedSessionIds.get()).toContain('page-child-b'))
    expect($pinnedSessionIds.get()).toEqual(['page-parent-a', 'page-parent-b', 'page-child-a', 'page-child-b'])
  })

  it('pins only the clicked profile when another slice carries twin ids', () => {
    const defaultParent = makeSessionInfo({
      id: 'twin-parent',
      last_active: 30,
      profile: 'default',
      title: 'Twin parent'
    })

    const defaultChild = makeSessionInfo({
      id: 'twin-default-child',
      last_active: 20,
      parent_session_id: 'twin-parent',
      profile: 'default',
      title: 'Twin default child'
    })

    const workParent = makeSessionInfo({
      id: 'twin-parent',
      last_active: 25,
      profile: 'work',
      source: 'telegram',
      title: 'Twin work parent'
    })

    const workChild = makeSessionInfo({
      id: 'twin-work-child',
      last_active: 15,
      parent_session_id: 'twin-parent',
      profile: 'work',
      source: 'telegram',
      title: 'Twin work child'
    })

    // The work twins ride the messaging slice, which the sidebar merges into
    // its branch rows unfiltered: their identical ids used to win the parent
    // mapping and the cascade pinned the work child instead.
    $sessions.set([defaultParent, defaultChild])
    $messagingSessions.set([workParent, workChild])
    $sessionsLoading.set(false)

    renderSidebar('/', 'chat')

    fireEvent.click(screen.getByText('Twin parent'), { shiftKey: true })

    expect($pinnedSessionIds.get()).toEqual(['twin-parent', 'twin-default-child'])
  })

  it('pins a parent together with its whole subtree', () => {
    $sessions.set(withBranch(false))
    $sessionsLoading.set(false)

    renderSidebar('/', 'chat')

    fireEvent.click(screen.getByText('Branch parent'), { shiftKey: true })

    expect($pinnedSessionIds.get()).toEqual(['pin-parent', 'pin-child-a', 'pin-child-b', 'pin-grandchild'])
    expect(screen.getAllByText('Branch parent')).toHaveLength(1)
  })

  it('unpins the whole subtree from the parent row', () => {
    $sessions.set(withBranch(true))
    $pinnedSessionIds.set(['pin-parent', 'pin-child-a', 'pin-child-b', 'pin-grandchild'])
    $sidebarBranchPinAdoptions.set(adoptedKeys)
    $sessionsLoading.set(false)

    renderSidebar('/', 'chat')

    fireEvent.click(screen.getByText('Branch parent'), { shiftKey: true })

    expect($pinnedSessionIds.get()).toEqual([])
  })

  it('unpins only a child subtree, leaving the parent pinned', () => {
    $sessions.set(withBranch(true))
    $pinnedSessionIds.set(['pin-parent', 'pin-child-a', 'pin-child-b', 'pin-grandchild'])
    $sidebarBranchPinAdoptions.set(adoptedKeys)
    $sessionsLoading.set(false)

    renderSidebar('/', 'chat')

    fireEvent.click(screen.getByText('Branch child A'), { shiftKey: true })

    expect($pinnedSessionIds.get()).toEqual(['pin-parent', 'pin-child-b'])

    // A later adoption pass must not re-add the child the owner unpinned.
    act(() => $sessions.set(withBranch(true)))
    expect($pinnedSessionIds.get()).toEqual(['pin-parent', 'pin-child-b'])
  })
})
