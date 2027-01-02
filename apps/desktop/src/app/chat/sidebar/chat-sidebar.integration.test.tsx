// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { group, split } from '@/components/pane-shell/tree/model'
import { $layoutTree, noteActiveTreeGroup } from '@/components/pane-shell/tree/store'
import { SidebarProvider } from '@/components/ui/sidebar'
import { registry } from '@/contrib/registry'
import * as hermesApi from '@/hermes'
import { en } from '@/i18n/en'
import { $portalPinnedByActivity } from '@/store/agent-sidebar-preferences'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import {
  $pinnedSessionIds,
  $sidebarHideMessaging,
  $sidebarMessagingOpenIds,
  $sidebarProjectFilter,
  $sidebarSessionOrderIds,
  $sidebarSessionOrderManual,
  $sidebarShowArchived,
  $sidebarStatusFilter,
  setSidebarAgentsGrouped,
  setSidebarGrouping,
  setSidebarHideMessaging,
  setSidebarOrdering,
  setSidebarSessionOrderIds,
  setSidebarSessionOrderManual
} from '@/store/layout'
import { $activeGatewayProfile, $profiles, setShowAllProfiles } from '@/store/profile'
import { $projectScope, ALL_PROJECTS } from '@/store/project-scope'
import * as projectsStore from '@/store/projects'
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
import { $removedSessionIds, tombstoneSessions, untombstoneSessions } from '@/store/session-removal'
import { $archivedSessions } from '@/store/sidebar-archive'
import { resetSidebarMessagingStateForTests } from '@/store/sidebar-messaging'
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
afterEach(() => $portalPinnedByActivity.set(false))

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

  it('keeps tied Classic replies stable when the gateway reverses the list', () => {
    setSidebarOrdering('updated')
    setSidebarAgentsGrouped(false)
    const rows = sessionRows.map(row => ({ ...row, last_completed_at: 2, message_count: 2 }))
    $sessions.set(rows)
    renderSidebar('/', 'chat')
    const titles = () => screen.getAllByText(/^Tile (one|two)$/).map(el => el.textContent)
    expect(titles()).toEqual(['Tile one', 'Tile two'])
    act(() => $sessions.set([...rows].reverse()))
    expect(titles()).toEqual(['Tile one', 'Tile two'])
  })

  it.each([true, false])('compares mixed epoch units in Classic (pinned: %s)', pinned => {
    $portalPinnedByActivity.set(true)
    setSidebarOrdering('updated')
    setSidebarAgentsGrouped(false)
    const [one, two] = sessionRows.map(row => ({ ...row, pinned, message_count: 2 }))
    $pinnedSessionIds.set(pinned ? [two.id, one.id] : [])
    $sessions.set([
      { ...two, last_active: 1800000001000, last_completed_at: 1800000001000 },
      { ...one, last_active: 1800000002, last_completed_at: 1800000002 }
    ])
    renderSidebar('/', 'chat')
    expect(screen.getAllByText(/^Tile (one|two)$/).map(el => el.textContent)).toEqual([one.title, two.title])
  })

  it.each([true, false])('ignores a cold-start heartbeat in Classic (pinned: %s)', pinned => {
    $portalPinnedByActivity.set(true)
    setSidebarOrdering('updated')
    setSidebarAgentsGrouped(false)
    const [one, two] = sessionRows.map(row => ({ ...row, pinned, message_count: 2 }))
    $pinnedSessionIds.set(pinned ? [one.id, two.id] : [])
    $sessions.set([{ ...two, last_active: 4, last_completed_at: 1, is_running: true }, one])
    renderSidebar('/', 'chat')
    expect(screen.getAllByText(/^Tile (one|two)$/).map(el => el.textContent)).toEqual([one.title, two.title])
  })

  it.each([true, false])('holds live activity until completion in Classic (pinned: %s)', pinned => {
    $portalPinnedByActivity.set(true)
    setSidebarOrdering('updated')
    setSidebarAgentsGrouped(false)
    const [one, two] = sessionRows.map(row => ({ ...row, pinned, message_count: 2 }))
    $pinnedSessionIds.set(pinned ? [one.id, two.id] : [])
    $sessions.set([one, { ...two, last_active: 1 }])
    renderSidebar('/', 'chat')
    const titles = () => screen.getAllByText(/^Tile (one|two)$/).map(el => el.textContent)
    expect(titles()).toEqual([one.title, two.title])
    act(() => $sessions.set([{ ...two, is_running: true, last_active: 3 }, one]))
    expect(titles()).toEqual([one.title, two.title])
    act(() => $sessions.set([{ ...two, is_running: false, last_active: 4 }, one]))
    expect(titles()).toEqual([two.title, one.title])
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

describe('ChatSidebar dragged order', () => {
  afterEach(() => {
    cleanup()
    setSidebarSessionOrderManual(false)
    setSidebarSessionOrderIds([])
    $sessions.set([])
    $sessionsLoading.set(true)
  })

  it('keeps the saved order while a launch has no chats listed yet', () => {
    $sessions.set([])
    setSidebarSessionOrderIds(['tile-two', 'tile-one'])
    setSidebarSessionOrderManual(true)

    renderSidebar('/', 'chat')
    act(() => $sessions.set(sessionRows))

    expect($sidebarSessionOrderManual.get()).toBe(true)
    expect($sidebarSessionOrderIds.get()).toEqual(['tile-two', 'tile-one'])
  })

  it.each([
    ['another agent', { profile: 'work' }],
    ['the same agent on another machine', { connection_id: 'mini', profile: 'default' }]
  ])('keeps the place of a chat whose copy on %s was removed', (_whose, owner) => {
    const saved = ['tile-two', 'not-loaded', 'tile-one']
    const own = { profile: 'default' }

    $sessions.set(sessionRows)
    setSidebarSessionOrderIds(saved)
    setSidebarSessionOrderManual(true)
    renderSidebar('/', 'chat')

    act(() => tombstoneSessions(['tile-two', 'not-loaded'], owner))
    expect($sidebarSessionOrderIds.get()).toEqual(saved)

    // The agent's own removal still gives the place up.
    act(() => tombstoneSessions(['not-loaded'], own))
    expect($sidebarSessionOrderIds.get()).toEqual(['tile-two', 'tile-one'])

    act(() => untombstoneSessions(['tile-two', 'not-loaded'], owner))
    act(() => untombstoneSessions(['not-loaded'], own))
  })

  // No connection is set here: this is This device, whose keys carry no suffix.
  it('keeps the ranks of chats that are not loaded, from an empty list to Load more', () => {
    const rows = Array.from({ length: 70 }, (_, index) =>
      makeSessionInfo({ id: `chat-${index}`, last_active: 1000 - index, profile: 'default', started_at: 1 })
    )

    const newest = makeSessionInfo({ id: 'brand-new', last_active: 2000, profile: 'default', started_at: 1 })
    // The oldest chat was dragged to the top.
    const saved = ['chat-69', ...rows.slice(0, 69).map(row => row.id)]
    const stored = () => JSON.parse(window.localStorage.getItem('hermes.desktop.sessionOrder') ?? '[]')

    $sessions.set([])
    setSidebarSessionOrderIds(saved)
    setSidebarSessionOrderManual(true)
    renderSidebar('/', 'chat')
    expect(stored()).toEqual(saved)

    for (const listed of [rows.slice(0, 5), rows.slice(0, 50), rows]) {
      act(() => $sessions.set(listed))
      expect(stored()).toEqual(saved)
    }

    // A new chat still goes on top; only a deleted or archived one gives up its place.
    act(() => $sessions.set([newest, ...rows.slice(0, 50)]))
    expect(stored()).toEqual(['brand-new', ...saved])

    act(() => tombstoneSessions(['chat-69']))
    expect(stored()).toEqual(['brand-new', ...saved.slice(1)])
    act(() => untombstoneSessions(['chat-69']))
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

  it('keeps a new session visible after it falls out of an expanded project preview', async () => {
    const row = (id: string, time: number) =>
      makeSessionInfo({ cwd: project.path, id, last_active: time, profile: 'default', title: id })
    const initial = [row('Old one', 5), row('Old two', 4), row('Old three', 3), row('Old four', 2)]
    const overview = { ...project, hasMore: false, previewSessions: initial.slice(0, 3), sessionCount: initial.length }
    const profile = vi.spyOn(projectsStore, 'projectProfile').mockReturnValue('default')
    const fetch = vi.spyOn(projectsStore, 'fetchProjectSessions').mockResolvedValue({
      ...overview,
      repos: [
        {
          id: 'repo',
          label: project.label,
          path: project.path,
          sessionCount: 4,
          groups: [{ id: 'lane', label: 'lane', path: project.path, sessions: initial }]
        }
      ]
    })

    try {
      $projectTree.set([overview])
      $sessions.set(initial)
      renderSidebar('/', 'chat')
      fireEvent.click(screen.getByRole('button', { name: 'Show all 4 sessions' }))
      expect(await screen.findByText('Old four')).toBeTruthy()

      const created = [row('New four', 9), row('New three', 8), row('New two', 7), row('New one', 6)]
      act(() => $sessions.set([...created, ...initial]))

      expect(screen.getByText('New one')).toBeTruthy()
      expect(fetch).toHaveBeenCalledTimes(1)
    } finally {
      fetch.mockRestore()
      profile.mockRestore()
    }
  })

  it('takes a pinned chat off the "Show all" count once', () => {
    const rows = Array.from({ length: 6 }, (_, index) =>
      makeSessionInfo({ cwd: project.path, id: `chat-${index}`, last_active: 9 - index, profile: 'default' })
    )
    $projectTree.set([{ ...project, hasMore: false, previewSessions: rows, sessionCount: rows.length }])
    $sessions.set(rows)
    $pinnedSessionIds.set(['chat-1'])

    try {
      renderSidebar('/', 'chat')
      expect(screen.getByRole('button', { name: 'Show all 5 sessions' })).toBeTruthy()
    } finally {
      $pinnedSessionIds.set([])
    }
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
    $pinnedSessionIds.set([])
    $messagingSessions.set([])
    $sidebarMessagingOpenIds.set([])
    $sessions.set([])
  })

  it.each([true, false])('holds running messaging chats until completion (pinned: %s)', pinned => {
    $portalPinnedByActivity.set(true)
    setSidebarOrdering('updated')
    const [one, two] = $messagingSessions.get().map(row => ({ ...row, pinned }))
    $pinnedSessionIds.set(pinned ? [one.id, two.id] : [])
    $sessions.set([makeSessionInfo({ id: 'desk', title: 'Desktop', profile: 'default' })])
    $messagingSessions.set([one, two])
    renderSidebar('/', 'chat')
    const titles = () => screen.getAllByText(/^tg-(one|two)$/).map(el => el.textContent)
    expect(titles()).toEqual([one.title, two.title])
    act(() => $messagingSessions.set([{ ...two, is_running: true, last_active: 90 }, one]))
    expect.soft(titles()).toEqual([one.title, two.title])
    act(() => $messagingSessions.set([{ ...two, is_running: false, last_active: 120 }, one]))
    expect(titles()).toEqual([two.title, one.title])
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

describe('ChatSidebar Hide messaging chats across pinned, archived, messaging sections, and search', () => {
  beforeEach(() => {
    resetSidebarMessagingStateForTests()
    $sessionsLoading.set(false)
    $sidebarShowArchived.set(false)
    $sidebarMessagingOpenIds.set(['telegram'])
    $pinnedSessionIds.set(['tg-pinned', 'local-pinned'])
    $sessions.set([
      makeSessionInfo({ id: 'local-pinned', last_active: 10, pinned: true, profile: 'default', source: 'desktop', title: 'Local pinned chat' }),
      makeSessionInfo({ id: 'local-recent', last_active: 9, profile: 'default', source: 'cli', title: 'Local recent chat' })
    ])
    $messagingSessions.set([
      makeSessionInfo({ id: 'tg-pinned', last_active: 11, pinned: true, profile: 'default', source: 'telegram', title: 'Telegram pinned chat' }),
      makeSessionInfo({ id: 'tg-unpinned', last_active: 8, profile: 'default', source: 'telegram', title: 'Telegram regular chat' })
    ])
    $archivedSessions.set([
      makeSessionInfo({ archived: true, id: 'tg-arch', last_active: 5, profile: 'default', source: 'telegram', title: 'Archived Telegram chat' }),
      makeSessionInfo({ archived: true, id: 'local-arch', last_active: 4, profile: 'default', source: 'desktop', title: 'Archived local chat' })
    ])
  })

  afterEach(() => {
    cleanup()
    vi.restoreAllMocks()
    resetSidebarMessagingStateForTests()
    $sidebarShowArchived.set(false)
    $sidebarMessagingOpenIds.set([])
    $pinnedSessionIds.set([])
    $sessions.set([])
    $messagingSessions.set([])
    $archivedSessions.set([])
    $sessionsLoading.set(true)
  })

  it('hides messaging chats across pinned, messaging sections, archived, and server search and restores them when unchecked', async () => {
    vi.spyOn(hermesApi, 'searchSessions').mockResolvedValue({
      results: [
        {
          last_active: 12,
          model: 'claude',
          profile: 'default',
          role: 'user',
          session_id: 'tg-server-hit',
          session_started: 12,
          snippet: 'match',
          source: 'telegram',
          title: 'Server search Telegram hit'
        },
        {
          last_active: 11,
          model: 'claude',
          profile: 'default',
          role: 'user',
          session_id: 'local-server-hit',
          session_started: 11,
          snippet: 'match',
          source: 'desktop',
          title: 'Server search local hit'
        }
      ]
    })

    renderSidebar('/', 'chat')

    // Unchecked: both pinned and unpinned Telegram rows are shown alongside local rows.
    expect(screen.getByText('Telegram pinned chat')).toBeTruthy()
    expect(screen.getByText('Telegram regular chat')).toBeTruthy()
    expect(screen.getByText('Local pinned chat')).toBeTruthy()
    expect(screen.getByText('Local recent chat')).toBeTruthy()

    // Check Hide messaging chats: pinned and unpinned messaging rows vanish; local rows remain.
    act(() => setSidebarHideMessaging(true))
    expect($sidebarHideMessaging.get()).toBe(true)
    expect(screen.queryByText('Telegram pinned chat')).toBeNull()
    expect(screen.queryByText('Telegram regular chat')).toBeNull()
    expect(screen.getByText('Local pinned chat')).toBeTruthy()
    expect(screen.getByText('Local recent chat')).toBeTruthy()

    // Archived view: archived Telegram chat stays hidden while archived local chat shows.
    act(() => $sidebarShowArchived.set(true))
    expect(screen.queryByText('Archived Telegram chat')).toBeNull()
    expect(screen.getByText('Archived local chat')).toBeTruthy()
    act(() => $sidebarShowArchived.set(false))

    // Server search while Hide messaging chats is active: Telegram hit is hidden, local hit appears.
    const searchInput = screen.getByPlaceholderText(en.sidebar.searchPlaceholder)
    fireEvent.change(searchInput, { target: { value: 'match' } })
    await waitFor(() => {
      expect(screen.getByText('Server search local hit')).toBeTruthy()
    })
    expect(screen.queryByText('Server search Telegram hit')).toBeNull()

    // Unchecking restores messaging rows cleanly.
    fireEvent.change(searchInput, { target: { value: '' } })
    act(() => setSidebarHideMessaging(false))
    expect(screen.getByText('Telegram pinned chat')).toBeTruthy()
    expect(screen.getByText('Telegram regular chat')).toBeTruthy()
  })
})
