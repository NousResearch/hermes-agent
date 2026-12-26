import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, renderHook, screen, waitFor, within } from '@testing-library/react'
import type { ComponentProps } from 'react'
import { MemoryRouter, useLocation } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import * as apiClient from '@/api/client'
import * as sessionsApi from '@/api/sessions'
import { PIN_DROP_SELECTOR } from '@/app/chat/session-drag'
import { useSessionListActions } from '@/app/session/hooks/use-session-list-actions'
import { StableNavigateProvider } from '@/app/stable-navigate'
import { $treeDragging, SESSION_TILE_DRAG } from '@/components/pane-shell/tree/store'
import { SidebarProvider } from '@/components/ui/sidebar'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { $pluginRecords } from '@/contrib/plugins-store'
import { $openBotChat, $pendingBotOpen } from '@/plugins/hermes-bots/bot-state'
import { $botMeta, $lastRoster } from '@/plugins/hermes-bots/data'
import { $groupChats } from '@/plugins/hermes-bots/group-chat'
import { botsText } from '@/plugins/hermes-bots/i18n'
import { openRosterBot } from '@/plugins/hermes-bots/roster-actions'
import {
  $hiddenSidebarAgents,
  $hiddenSidebarAgentsExpanded,
  $portalPinnedSectionOpen,
  $sidebarAgentExpanded,
  $sidebarAgentScroll,
  agentSidebarKey,
  setSidebarAgentHidden
} from '@/store/agent-sidebar-preferences'
import * as confirmStore from '@/store/confirm'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $fleetRoster } from '@/store/fleet-roster'
import {
  $pinnedSessionIds,
  $pinnedSortKey,
  $sessionsLimit,
  $sidebarOpen,
  $sidebarPinsOpen,
  $sidebarRecentsOpen,
  $sidebarShowArchived,
  $sidebarStatusFilter,
  requestSessionSearchFocus,
  setPinnedSortKey,
  setSidebarOpen,
  setSidebarOrdering,
  SIDEBAR_SESSIONS_PAGE_SIZE
} from '@/store/layout'
import {
  $portalCarriedSessions,
  $portalDetachedSessionIds,
  $portalNoProjectPreviewSessions,
  carryPortalSession,
  setPortalNoProjectPreviewSessions
} from '@/store/portal-projects-carried'
import { resetDetachedPortalSessionHydration } from '@/store/portal-projects-sync'
import type * as ProfileModule from '@/store/profile'
import {
  $activeGatewayProfile,
  $profiles,
  $profileScope,
  $sessionListProfileScope,
  $showAllProfiles,
  ALL_PROFILES,
  newSessionInProfile
} from '@/store/profile'
import { $worktreeDialog } from '@/store/projects'
import {
  $cronSessions,
  $freshDraftReady,
  $gatewayState,
  $messagingPlatformTotals,
  $messagingSessions,
  $messagingTruncated,
  $selectedStoredSessionId,
  $sessionProfilesTruncated,
  $sessions,
  $sessionsLoadError,
  $sessionsLoading
} from '@/store/session'
import { resetSessionPinMirror } from '@/store/session-pin-sync'
import { tombstoneSessions, untombstoneSessions } from '@/store/session-removal'
import { $sessionTiles } from '@/store/session-states'
import { $sessionWindows } from '@/store/session-windows'
import { $settingsScopeProfile } from '@/store/settings-scope'
import { setPortalPreferred } from '@/store/shell-variant'
import { $archivedSessions } from '@/store/sidebar-archive'
import { deferred } from '@/test/deferred'
import { makeSessionInfo } from '@/test/session-info'

import { AGENT_CHAT_CAP } from './portal/agent-chat-cap'
import { PortalSidebar } from './portal/portal-sidebar'
import { $sessionListPinDragging } from './reorderable-list'
import { $simplifiedPinnedRows } from './use-simplified-pin-writes'

vi.mock('@/plugins/hermes-bots/roster-actions', () => ({ openRosterBot: vi.fn(async () => true) }))
vi.mock('@/plugins/hermes-bots/create-dialog', () => ({ CreateGroupChatDialog: () => <div role="dialog" /> }))
// Bot Mode's copy hook reads the plugin runtime, which this harness never boots: bind it to the
// bundles directly, as the other Bot Mode component tests do (botsText()).
vi.mock('@/plugins/hermes-bots/i18n', async original => (await import('@/test/bots-screen-mocks')).botsI18nMock(original))

vi.mock('@/store/profile', async importOriginal => ({
  ...(await importOriginal<typeof ProfileModule>()),
  ensureGatewayProfile: vi.fn(async () => {}),
  newSessionInProfile: vi.fn()
}))
describe('Portal sidebar', () => {
  const Sidebar = PortalSidebar
  const navigate = vi.fn()
  const resume = vi.fn()

  const noop = () => {}

  function Route() {
    return <output data-testid="route">{useLocation().search}</output>
  }

  function mount(overrides: Partial<ComponentProps<typeof PortalSidebar>> = {}) {
    return render(
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <MemoryRouter><StableNavigateProvider>
          <RootTooltipProvider>
            <SidebarProvider>
              <Sidebar
                currentView="chat"
                onArchiveSession={noop}
                onBranchSession={noop}
                onDeleteSession={noop}
                onLoadMoreSessions={noop}
                onManageCronJob={noop}
                onNavigate={navigate}
                onNewSessionInWorkspace={noop}
                onNewSessionSplit={noop}
                onResumeSession={resume}
                onRetrySessions={noop}
                onTriggerCronJob={async () => {}}
                {...overrides}
              />
              <Route />
            </SidebarProvider>
          </RootTooltipProvider>
        </StableNavigateProvider></MemoryRouter>
      </QueryClientProvider>
    )
  }

  /** Types into session search, bringing the field out from the header's search button first. */
  function searchFor(value: string) {
    if (!screen.queryByRole('textbox', { name: 'Search sessions' })) {
      fireEvent.click(screen.getByRole('button', { name: 'Search sessions' }))
    }

    fireEvent.change(screen.getByRole('textbox', { name: 'Search sessions' }), { target: { value } })
  }

  beforeEach(() => {
    $hiddenSidebarAgents.set([])
    $hiddenSidebarAgentsExpanded.set(false)
    $sidebarAgentExpanded.set({})
    $sidebarAgentScroll.set(0)
    setPortalPreferred(true)
    $apiRequestScope.set({ connectionId: null, profile: null })
    $gatewayState.set('idle')
    $selectedStoredSessionId.set(null)
    $sessionTiles.set([])
    $openBotChat.set(null)
    $pendingBotOpen.set(null)
    vi.mocked(openRosterBot).mockClear()
    $connectionsRegistry.set(null)
    $fleetRoster.set(null)
    $profiles.set([
      { name: 'default', is_default: true },
      { name: 'research', display_name: 'Research', is_default: false }
    ] as typeof $profiles.value)
    $sessions.set([
      makeSessionInfo({ id: 'pinned', title: 'Pinned plan', profile: 'research', pinned: true }),
      makeSessionInfo({ id: 'regular', title: 'Regular chat', profile: 'default' })
    ])
    $sessionsLoading.set(false)
    $sessionsLoadError.set(false)
    $messagingTruncated.set(false)
    $messagingPlatformTotals.set({})
    $sessionProfilesTruncated.set({})
    $messagingSessions.set([])
    $cronSessions.set([])
    $pinnedSessionIds.set([])
    $botMeta.set({})
    $groupChats.set({})
    $lastRoster.set([])
    $treeDragging.set(null)
    $sessionListPinDragging.set(false)
    $worktreeDialog.set(null)
    $portalCarriedSessions.set({})
    $portalDetachedSessionIds.set({})
    $portalNoProjectPreviewSessions.set({})
    resetDetachedPortalSessionHydration()
    $sidebarPinsOpen.set(true)
    $sidebarRecentsOpen.set(true)
    $sidebarShowArchived.set(false)
    $archivedSessions.set([])
    $portalPinnedSectionOpen.set(true)
    navigate.mockClear()
    resume.mockClear()
  })
  afterEach(async () => {
    cleanup()
    // Radix restores focus on the next task; finish before JSDOM is torn down.
    const { promise, resolve } = Promise.withResolvers<void>()
    setTimeout(resolve, 0)
    await promise
    $simplifiedPinnedRows.set(new Map())
    // A sidebar pin write records module-global pin-sync state (guards, the local pin set).
    resetSessionPinMirror()
    $pluginRecords.set({})
    $botMeta.set({})
    $groupChats.set({})
    $sessionsLimit.set(SIDEBAR_SESSIONS_PAGE_SIZE)
    $sessionWindows.set({})
    $lastRoster.set([])
    $treeDragging.set(null)
    $sessionListPinDragging.set(false)
    $worktreeDialog.set(null)
    vi.restoreAllMocks()
    setPortalPreferred(false)
    $sessions.set([])
    $archivedSessions.set([])
    $sidebarShowArchived.set(false)
    $sessionTiles.set([])
    $apiRequestScope.set({ connectionId: null, profile: null })
    $gatewayState.set('idle')
    $selectedStoredSessionId.set(null)
    $openBotChat.set(null)
    $pendingBotOpen.set(null)
    $fleetRoster.set(null)
  })
  // A chat older than the loaded window, moved out of its project in this window, has no loaded row.
  it('lists an older chat moved out of its project under its agent until it is archived', () => {
    const older = makeSessionInfo({
      id: 'moved-older',
      last_active: 1,
      profile: 'default',
      started_at: 1,
      title: 'Older moved chat'
    })

    carryPortalSession({ connectionId: null, profile: 'default' }, 'moved-older', '', {
      hydrated: older,
      loaded: false
    })
    // A carried copy never shadows the chat's loaded row.
    const stale = makeSessionInfo({ id: 'regular', profile: 'default', title: 'Stale carried copy' })
    carryPortalSession({ connectionId: null, profile: 'default' }, 'regular', '', { hydrated: stale, loaded: false })
    mount()

    expect(screen.getByText('Older moved chat')).toBeTruthy()
    expect(screen.getByText('Regular chat')).toBeTruthy()
    expect(screen.queryByText('Stale carried copy')).toBeNull()

    act(() => tombstoneSessions(['moved-older']))
    expect(screen.queryByText('Older moved chat')).toBeNull()
    untombstoneSessions(['moved-older'])
  })

  it('lists an older detached chat from __no_project__ preview after reload without duplicating once loaded', () => {
    const olderDetached = makeSessionInfo({
      id: 'older-detached',
      last_active: 1,
      profile: 'default',
      project_id: '',
      started_at: 1,
      title: 'Detached after reload'
    })

    setPortalNoProjectPreviewSessions({ connectionId: null, profile: 'default' }, [olderDetached])
    mount()

    expect(screen.getAllByText('Detached after reload')).toHaveLength(1)

    // When Load more later loads the same session into $sessions with an updated title, it deduplicates cleanly.
    act(() => {
      $sessions.set([
        ...$sessions.get(),
        { ...olderDetached, title: 'Detached after reload (loaded)' }
      ])
    })

    expect(screen.queryByText('Detached after reload')).toBeNull()
    expect(screen.getAllByText('Detached after reload (loaded)')).toHaveLength(1)
  })

  it('does not list a carried chat of this machine under a remote one', () => {
    $apiRequestScope.set({ connectionId: 'remote-b', profile: 'default' })

    const older = makeSessionInfo({
      id: 'moved-here',
      last_active: 1,
      profile: 'default',
      started_at: 1,
      title: 'Carried local chat'
    })

    carryPortalSession({ connectionId: null, profile: 'default' }, 'moved-here', '', { hydrated: older, loaded: false })
    mount()

    expect(screen.getByText('Regular chat')).toBeTruthy()
    expect(screen.queryByText('Carried local chat')).toBeNull()
  })

  it('does not list a __no_project__ preview chat of this machine under a remote one', () => {
    $apiRequestScope.set({ connectionId: 'remote-b', profile: 'default' })

    const olderLocal = makeSessionInfo({
      id: 'preview-local',
      last_active: 1,
      profile: 'default',
      project_id: '',
      started_at: 1,
      title: 'Local loose preview'
    })
    const olderRemote = makeSessionInfo({
      connection_id: 'remote-b',
      id: 'preview-remote',
      last_active: 1,
      profile: 'default',
      project_id: '',
      started_at: 1,
      title: 'Remote loose preview'
    })

    setPortalNoProjectPreviewSessions({ connectionId: null, profile: 'default' }, [olderLocal])
    setPortalNoProjectPreviewSessions({ connectionId: 'remote-b', profile: 'default' }, [olderRemote])
    mount()

    expect(screen.getByText('Regular chat')).toBeTruthy()
    expect(screen.getByText('Remote loose preview')).toBeTruthy()
    expect(screen.queryByText('Local loose preview')).toBeNull()
  })

  it('mounts the one Worktree dialog, so ⌘⇧B and the git row open it in the redesign', async () => {
    mount()
    expect(screen.queryByRole('dialog')).toBeNull()

    act(() => $worktreeDialog.set({ repoPath: '/repo' }))

    expect(await screen.findByRole('dialog')).toBeTruthy()
    expect(screen.getByRole('heading', { name: 'New worktree' })).toBeTruthy()
  })

  it('focuses session search after reopening and remounting the redesigned sidebar', async () => {
    for (const initiallyOpen of [true, false, true]) {
      act(() => setSidebarOpen(initiallyOpen))
      const sidebar = mount()
      act(() => requestSessionSearchFocus())
      await waitFor(() => expect(globalThis.document.activeElement).toBe(screen.getByRole('textbox')))
      expect($sidebarOpen.get()).toBe(true)
      sidebar.unmount()
    }
  })

  it('keeps search behind the header button: it reveals and focuses the field, and Escape or the button puts it away', async () => {
    mount()
    const toggle = screen.getByRole('button', { name: 'Search sessions' })
    expect(screen.queryByRole('textbox', { name: 'Search sessions' })).toBeNull()
    expect(toggle.getAttribute('aria-expanded')).toBe('false')

    fireEvent.click(toggle)
    const field = screen.getByRole('textbox', { name: 'Search sessions' })
    await waitFor(() => expect(globalThis.document.activeElement).toBe(field))
    expect(toggle.getAttribute('aria-expanded')).toBe('true')

    fireEvent.keyDown(field, { key: 'Escape' })
    expect(screen.queryByRole('textbox', { name: 'Search sessions' })).toBeNull()
    expect(globalThis.document.activeElement).toBe(toggle)

    // Putting the search away ends it: it comes back empty.
    searchFor('missing')
    fireEvent.click(toggle)
    expect(screen.queryByRole('textbox', { name: 'Search sessions' })).toBeNull()
    fireEvent.click(toggle)
    expect((screen.getByRole('textbox', { name: 'Search sessions' }) as HTMLInputElement).value).toBe('')
  })

  it('gives session search New chat’s own row, so nothing under it moves when the field comes out', () => {
    const { container } = mount()
    const content = container.querySelector('.portal-sidebar-content')!
    // The slot the header hands down: New chat's row, or the search field standing in its place.
    const leadSlot = () =>
      [...content.children].findIndex(child =>
        child.matches('[data-slot="new-session-split"], .portal-sidebar-search-row')
      )

    const slot = leadSlot()
    expect(slot).toBeGreaterThan(0)
    expect(container.querySelector('[data-slot="new-session-split"]')).toBeTruthy()
    expect(container.querySelector('.portal-sidebar-search-row')).toBeNull()

    fireEvent.click(screen.getByRole('button', { name: 'Search sessions' }))

    // One row, not two: the field took New chat's place instead of sitting under it.
    expect(screen.getByRole('textbox', { name: 'Search sessions' })).toBeTruthy()
    expect(container.querySelector('[data-slot="new-session-split"]')).toBeNull()
    expect(container.querySelector('.portal-sidebar-search-row')).toBeTruthy()
    expect(leadSlot()).toBe(slot)

    fireEvent.keyDown(screen.getByRole('textbox', { name: 'Search sessions' }), { key: 'Escape' })
    expect(screen.queryByRole('textbox', { name: 'Search sessions' })).toBeNull()
    expect(container.querySelector('[data-slot="new-session-split"]')).toBeTruthy()
    expect(container.querySelector('.portal-sidebar-search-row')).toBeNull()
    expect(leadSlot()).toBe(slot)
  })

  it('highlights the focused chat owner without switching the ambient agent', () => {
    $activeGatewayProfile.set('default')
    $selectedStoredSessionId.set('pinned')
    mount()
    const research = screen.getByRole('group', { name: /^Research ·/ })
    const defaultAgent = screen.getByRole('group', { name: /^Hermes ·/ })
    expect(research.getAttribute('aria-current')).toBe('true')
    expect(defaultAgent.hasAttribute('aria-current')).toBe(false)

    act(() => $selectedStoredSessionId.set('regular'))
    expect(defaultAgent.getAttribute('aria-current')).toBe('true')
    expect(research.hasAttribute('aria-current')).toBe(false)
    expect($activeGatewayProfile.get()).toBe('default')
  })

  it('keeps server-pinned chats reachable and resumes the exact session', () => {
    mount()
    // Pinned owns the chat; its agent does not repeat it.
    expect(screen.getAllByText('Pinned plan')).toHaveLength(1)

    const research = screen.getByRole('group', { name: /^Research ·/ })

    expect(within(research).queryByText('Pinned plan')).toBeNull()
    fireEvent.click(within(screen.getByRole('region', { name: 'Pinned' })).getByText('Pinned plan'))
    expect(resume).toHaveBeenCalledWith('pinned', expect.objectContaining({ profile: 'research' }))

    const agentGroup = screen.getByRole('group', { name: /^Hermes ·/ })

    expect(within(agentGroup).getAllByRole('button', { name: 'Hermes' })).toHaveLength(1)
    expect(within(research).getAllByRole('button', { name: 'Research' })).toHaveLength(1)
    expect(screen.queryByRole('button', { name: 'Bot Chat' })).toBeNull()
    expect(within(agentGroup).queryByText('Pinned plan')).toBeNull()
    expect(within(agentGroup).queryByText('Chats', { exact: true })).toBeNull()
    expect(within(agentGroup).queryByLabelText('Agents: Hermes')).toBeNull()
    expect(screen.getByLabelText('Agents: research')).toBeTruthy()
    fireEvent.click(screen.getByText('Regular chat'))
    expect(resume).toHaveBeenCalledWith('regular', expect.objectContaining({ profile: 'default' }))
  })
  // HADESK-486: one gateway saved under a direct address and an SSH connection lists every chat
  // through both, so each pinned chat showed twice in Pinned.
  it('lists a pinned chat once when two connections reach the same gateway', () => {
    const source = (connectionId: string, installId: string) =>
      ({ connectionId, installId, kind: 'remote', label: connectionId, reachable: true }) as const
    $fleetRoster.set({
      sources: [source('lan-direct', 'gw-lan'), source('lan-ssh', 'gw-lan'), source('studio', 'gw-studio')],
      agents: []
    })
    const pinnedRow = (connection_id: string, title: string) =>
      makeSessionInfo({ id: 'shared-id', connection_id, pinned: true, profile: 'default', title })
    $sessions.set([
      pinnedRow('lan-direct', 'Release plan'),
      pinnedRow('lan-ssh', 'Release plan'),
      // The same stored id on another gateway is another chat.
      pinnedRow('studio', 'Studio plan')
    ])
    mount()

    const pinned = within(screen.getByRole('region', { name: 'Pinned' }))
    expect(pinned.getAllByText('Release plan')).toHaveLength(1)
    expect(pinned.getAllByText('Studio plan')).toHaveLength(1)
  })

  it('keeps the full menu on a pinned chat two connections list from one gateway', async () => {
    const source = (connectionId: string) =>
      ({ connectionId, installId: 'gw-shared', kind: 'ssh', label: connectionId, reachable: true }) as const
    $fleetRoster.set({ sources: [source('local'), source('ssh-box')], agents: [] })
    $sessions.set(['local', 'ssh-box'].map(connectionId =>
      makeSessionInfo({ connection_id: connectionId, id: 'shared-pin', pinned: true, title: 'Shared plan' })))
    mount()
    const pinned = within(screen.getByRole('region', { name: 'Pinned' }))
    expect(pinned.getAllByText('Shared plan')).toHaveLength(1)
    expect(pinned.getByRole('button', { name: 'Session actions: Shared plan' })).toBeTruthy()
    fireEvent.contextMenu(pinned.getByText('Shared plan'))
    expect(await screen.findByRole('menuitem', { name: /Rename/ })).toBeTruthy()
  })

  it('offers only Unpin on a pinned genuine twin and no menu on an unpinned twin', async () => {
    const update = vi.spyOn(sessionsApi, 'mutateSessionHttp').mockResolvedValue({})
    try {
      $fleetRoster.set({ sources: [
        { connectionId: 'local', installId: 'gw-home', kind: 'local', label: 'This device', reachable: true },
        { connectionId: 'remote-b', installId: 'gw-other', kind: 'remote', label: 'Beta', reachable: true }
      ], agents: [] })
      const row = (connection_id: string, id: string, title: string, pinned = false) =>
        makeSessionInfo({ connection_id, id, pinned, profile: 'default', title })
      $sessions.set([row('local', 'twin', 'Home plan', true), row('remote-b', 'twin', 'Box plan', true),
        row('local', 'loose', 'Home draft'), row('remote-b', 'loose', 'Box draft')])
      const { container } = mount()
      expect(container.querySelectorAll('.portal-session-item[data-actions]')).toHaveLength(2)
      fireEvent.contextMenu(screen.getByText('Home plan'))
      const menu = await screen.findByRole('menu')
      expect([/Rename/, /Archive/, /Delete/].some(name => within(menu).queryByRole('menuitem', { name }))).toBe(false)
      fireEvent.click(within(menu).getByRole('menuitem', { name: 'Unpin' }))
      await waitFor(() => expect(update).toHaveBeenCalledWith('twin', 'PATCH', { pinned: false },
        { connectionId: 'local', profile: 'default' }))
    } finally {
      update.mockRestore()
    }
  })

  it('keeps a pinned chat whose first copy sits under a hidden agent', () => {
    const source = (connectionId: string) =>
      ({ connectionId, installId: 'gw-lan', kind: 'remote', label: connectionId, reachable: true }) as const
    $fleetRoster.set({ sources: [source('lan-direct'), source('lan-ssh')], agents: [] })
    $hiddenSidebarAgents.set([agentSidebarKey({ connectionId: 'lan-direct', profile: 'default' })])
    $sessions.set(
      ['lan-direct', 'lan-ssh'].map(connection_id =>
        makeSessionInfo({ id: 'shared-id', connection_id, pinned: true, profile: 'default', title: 'Release plan' })
      )
    )
    mount()

    expect(within(screen.getByRole('region', { name: 'Pinned' })).getAllByText('Release plan')).toHaveLength(1)
  })

  it('lists the reachable copy of a pinned chat when its other connection is offline', () => {
    $fleetRoster.set({
      sources: [
        { connectionId: 'lan-direct', installId: 'gw-lan', kind: 'remote', label: 'direct', reachable: false },
        { connectionId: 'lan-ssh', installId: 'gw-lan', kind: 'remote', label: 'ssh', reachable: true }
      ],
      agents: []
    })
    const copy = (connection_id: string, title: string) =>
      makeSessionInfo({ id: 'shared-id', connection_id, pinned: true, profile: 'default', title })
    $sessions.set([copy('lan-direct', 'Stale copy'), copy('lan-ssh', 'Live copy')])
    mount()

    const pinned = within(screen.getByRole('region', { name: 'Pinned' }))
    expect(pinned.getByText('Live copy')).toBeTruthy()
    expect(pinned.queryByText('Stale copy')).toBeNull()
  })

  // The one pin left must open: the click guard refuses a copy on another route than the open tile,
  // and a signed-out connection answers its list but cannot open the chat.
  it.each([
    {
      name: 'the route its open tile uses',
      owner: 'lan-direct',
      sources: { 'lan-direct': {}, 'lan-ssh': {} },
      openOn: 'lan-ssh'
    },
    {
      name: 'a signed-in route over a signed-out one',
      owner: 'cloud',
      sources: { cloud: { needsSignIn: true }, 'lan-ssh': {} },
      openOn: undefined
    }
  ])('keeps the pinned copy that opens: $name', ({ owner, sources, openOn }) => {
    $apiRequestScope.set({ connectionId: owner, profile: null })
    $fleetRoster.set({
      sources: Object.entries(sources).map(([connectionId, extra]) => ({
        connectionId,
        installId: 'gw-lan',
        kind: 'remote',
        label: connectionId,
        reachable: true,
        ...extra
      })),
      agents: []
    })
    $sessions.set(
      Object.keys(sources).map(connection_id =>
        makeSessionInfo({ id: 'shared-id', connection_id, pinned: true, profile: 'default', title: `Plan via ${connection_id}` })
      )
    )

    if (openOn) {
      $sessionTiles.set([{ storedSessionId: 'shared-id', ownerRoute: { connectionId: openOn, profile: 'default' } }])
    }

    mount()

    const pinned = within(screen.getByRole('region', { name: 'Pinned' }))
    fireEvent.click(pinned.getByText('Plan via lan-ssh'))
    expect(pinned.queryByText(/Plan via (lan-direct|cloud)/)).toBeNull()
    expect(resume).toHaveBeenCalledWith('shared-id', expect.objectContaining({ connection_id: 'lan-ssh' }))
  })

  it('hides only the chosen machine’s agent, preserves its chats in search, and restores it after remount', async () => {
    vi.spyOn(apiClient, 'hermesApi').mockResolvedValue({ results: [] })
    $sessions.set([
      makeSessionInfo({ id: 'a', title: 'Alpha notes', profile: 'research', connection_id: 'alpha', pinned: true }),
      makeSessionInfo({ id: 'b', title: 'Beta notes', profile: 'research', connection_id: 'beta' })
    ])
    $profiles.set([])
    const original = $sessions.get()
    const view = mount()
    fireEvent.keyDown(
      within(screen.getByRole('group', { name: /^research · alpha$/i })).getByRole('button', {
        name: /^Agent actions:/
      }),
      { key: 'Enter' }
    )
    fireEvent.click(await screen.findByRole('menuitem', { name: /Hide from chat list/ }))
    expect($hiddenSidebarAgents.get()).toEqual([agentSidebarKey({ connectionId: 'alpha', profile: 'research' })])
    expect(screen.queryByText('Alpha notes')).toBeNull()
    expect(screen.getByText('Beta notes')).toBeTruthy()
    expect($sessions.get()).toBe(original)
    searchFor('Alpha notes')
    fireEvent.click(screen.getAllByText('Alpha notes')[0])
    expect(resume).toHaveBeenCalledWith('a', expect.objectContaining({ connection_id: 'alpha', profile: 'research' }))
    view.unmount()
    mount()
    expect(screen.queryByText('Alpha notes')).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: /Hidden agents/ }))
    fireEvent.click(screen.getByRole('button', { name: /^Show: research · alpha$/i }))
    expect(screen.getAllByText('Alpha notes')).toHaveLength(1)
    expect($hiddenSidebarAgents.get()).toEqual([])
    expect($sessions.get()).toBe(original)
  })

  it('pages older chats only inside the expanded agent whose list is truncated (HADESK-268)', async () => {
    $sessions.set([
      ...$sessions.get(),
      makeSessionInfo({ id: 'research-note', title: 'Research note', profile: 'research' })
    ])
    $sessionProfilesTruncated.set({ default: true })
    const loadMore = vi.fn()
    mount({ onLoadMoreSessions: loadMore })
    const hermes = () => screen.getByRole('group', { name: /^Hermes ·/ })

    // The one Load more sits in the truncated agent's own list, not at the foot of the sidebar.
    expect(await screen.findAllByRole('button', { name: 'Load more' })).toHaveLength(1)
    expect(within(hermes()).getByRole('button', { name: 'Load more' })).toBeTruthy()
    expect(
      within(screen.getByRole('group', { name: /^Research ·/ })).queryByRole('button', { name: 'Load more' })
    ).toBeNull()
    fireEvent.click(within(hermes()).getByRole('button', { name: 'Load more' }))
    expect(loadMore).toHaveBeenCalledTimes(1)

    // A collapsed agent offers its Expand toggle, never paging.
    fireEvent.click(screen.getByRole('button', { name: 'Collapse: Hermes' }))
    expect(screen.queryByRole('button', { name: 'Load more' })).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Expand: Hermes' }))
    expect(await within(hermes()).findByRole('button', { name: 'Load more' })).toBeTruthy()
  })
  it('states the folded chats on Show more and pages them in one click once expanded (HADESK-837)', async () => {
    $sessions.set(Array.from({ length: 20 }, (_, i) => makeSessionInfo({ id: `older-${i}`, profile: 'default' })))
    $sessionProfilesTruncated.set({ default: true })
    const loadMore = vi.fn()
    mount({ onLoadMoreSessions: loadMore })
    const hermes = () => screen.getByRole('group', { name: /^Hermes ·/ })
    const showMore = await within(hermes()).findByRole('button', { name: 'Show more (17+)' })
    expect(within(hermes()).queryByRole('button', { name: 'Load more' })).toBeNull()
    fireEvent.click(showMore)
    fireEvent.click(await within(hermes()).findByRole('button', { name: 'Show more (7+)' }))
    fireEvent.click(within(hermes()).getByRole('button', { name: 'Load more' }))
    expect(loadMore).toHaveBeenCalledTimes(1)
  })

  // HADESK-489: only the window's own machine reported truncation, so another machine's agent stopped at page one.
  it('pages older chats inside an agent on another machine once its window comes back full', async () => {
    const chat = (connection_id: string, n: number) =>
      makeSessionInfo({ id: `${connection_id}-${n}`, connection_id, profile: 'default', title: `${connection_id} chat ${n}` })
    $sessions.set([chat('lan', 1), chat('lan', 2), chat('lan', 3), chat('studio', 1)])
    $sessionsLimit.set(3)
    const loadMore = vi.fn()
    mount({ onLoadMoreSessions: loadMore })
    const lan = await screen.findByRole('group', { name: /· lan$/ })

    fireEvent.click(await within(lan).findByRole('button', { name: 'Load more' }))
    expect(loadMore).toHaveBeenCalledTimes(1)
    // A machine whose chats all fit in the window has nothing older to page.
    expect(
      within(screen.getByRole('group', { name: /· studio$/ })).queryByRole('button', { name: 'Load more' })
    ).toBeNull()
  })

  it('keeps Load more on another machine whose read of the raised page failed', async () => {
    const chat = (n: number) =>
      makeSessionInfo({ id: `lan-${n}`, connection_id: 'lan', profile: 'default', title: `lan chat ${n}` })
    $sessions.set([chat(1), chat(2), chat(3)])
    // Load more raised the page to 6; lan's read failed, so its rows are still the 3-row page.
    $sessionsLimit.set(6)
    $sessionWindows.set({ lan: 3 })
    mount()
    const lan = await screen.findByRole('group', { name: /· lan$/ })

    expect(await within(lan).findByRole('button', { name: 'Load more' })).toBeTruthy()
  })

  it('keeps an agent whose loaded chats are all pinned foldable while its older chats are unloaded', async () => {
    // Research's only loaded chat is pinned, so its own list starts empty: the page still waiting on
    // the backend is what the list holds, and the agent folds over it.
    $sessionProfilesTruncated.set({ research: true })
    mount()
    const research = () => screen.getByRole('group', { name: /^Research ·/ })

    expect(await within(research()).findByRole('button', { name: 'Load more' })).toBeTruthy()
    fireEvent.click(within(research()).getByRole('button', { name: 'Collapse: Research' }))
    expect(within(research()).queryByRole('button', { name: 'Load more' })).toBeNull()
    fireEvent.click(within(research()).getByRole('button', { name: 'Expand: Research' }))
    expect(await within(research()).findByRole('button', { name: 'Load more' })).toBeTruthy()
  })

  it('keeps an unloaded messaging page reachable from the agents that may own it', async () => {
    $sessions.set([
      ...$sessions.get(),
      makeSessionInfo({ id: 'research-note', title: 'Research note', profile: 'research' })
    ])
    const telegram = makeSessionInfo({ id: 'tg', source: 'telegram', connection_id: 'local', profile: 'default' })
    $messagingSessions.set([telegram])
    $messagingTruncated.set(true)
    vi.spyOn(apiClient, 'hermesApi').mockResolvedValue({
      sessions: [telegram],
      total: 2,
      profile_totals: { default: 1, research: 1 }
    })
    const actions = renderHook(() => useSessionListActions({ profileScope: ALL_PROFILES }))
    mount({ onLoadMoreMessaging: actions.result.current.loadMoreMessagingForPlatform })
    const hermes = () => screen.getByRole('group', { name: /^Hermes ·/ })
    const research = () => screen.getByRole('group', { name: /^Research ·/ })

    // Which profile the unloaded Telegram chats belong to is not known yet: folding the agent whose
    // chat was loaded hands the pager to the agents still open.
    expect(await within(hermes()).findByRole('button', { name: 'Load more' })).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Collapse: Hermes' }))
    expect(await within(research()).findByRole('button', { name: 'Load more' })).toBeTruthy()

    // A page reports each profile's share: the other Telegram chat is Research's, so its pager stays
    // with Research even after Hermes opens again.
    fireEvent.click(within(research()).getByRole('button', { name: 'Load more' }))
    await waitFor(() => expect($messagingPlatformTotals.get()).toMatchObject({ 'research:telegram': 1 }))
    fireEvent.click(screen.getByRole('button', { name: 'Expand: Hermes' }))
    await waitFor(() =>
      expect(within(research()).getByRole('button', { name: 'Load more' }).hasAttribute('disabled')).toBe(false)
    )
    expect(within(hermes()).queryByRole('button', { name: 'Load more' })).toBeNull()
  })

  it('offers Show less after a page only when folding would hide a chat', async () => {
    $sessionProfilesTruncated.set({ default: true })
    mount()
    const hermes = () => screen.getByRole('group', { name: /^Hermes ·/ })

    fireEvent.click(await within(hermes()).findByRole('button', { name: 'Load more' }))
    expect(within(hermes()).queryByRole('button', { name: 'Show less' })).toBeNull()
  })

  it('retains agent expansion across navigation remounts and hide/show', () => {
    $sessions.set([
      ...$sessions.get(),
      makeSessionInfo({ id: 'research-note', title: 'Research note', profile: 'research' })
    ])
    const view = mount()
    fireEvent.click(screen.getByRole('button', { name: 'Collapse: Research' }))
    expect(within(screen.getByRole('group', { name: /^Research ·/ })).queryByText('Research note')).toBeNull()
    view.unmount()
    mount()
    expect(screen.getByRole('button', { name: 'Expand: Research' }).getAttribute('aria-expanded')).toBe('false')
    expect(within(screen.getByRole('group', { name: /^Research ·/ })).queryByText('Research note')).toBeNull()
    act(() => setSidebarAgentHidden({ connectionId: null, profile: 'research' }, true))
    fireEvent.click(screen.getByRole('button', { name: /Hidden agents/ }))
    fireEvent.click(screen.getByRole('button', { name: /^Show: Research/ }))
    expect(screen.getByRole('button', { name: 'Expand: Research' }).getAttribute('aria-expanded')).toBe('false')
  })
  it('offers the fold only on an agent that has chats to fold', () => {
    $profiles.set([...$profiles.get(), { name: 'idle', display_name: 'Idle', is_default: false }] as typeof $profiles.value)
    mount()

    const idle = screen.getByRole('group', { name: /^Idle ·/ })

    expect(within(idle).queryByRole('button', { name: /^(Collapse|Expand): Idle$/ })).toBeNull()
    // Research's only chat is pinned (lives in Pinned), so it shows no dead fold chevron either.
    expect(screen.queryByRole('button', { name: /^(Collapse|Expand): Research$/ })).toBeNull()
    expect(screen.getByRole('button', { name: 'Collapse: Hermes' })).toBeTruthy()

    act(() => $sessions.set([...$sessions.get(), makeSessionInfo({ id: 'first', title: 'First chat', profile: 'idle' })]))
    expect(within(idle).getByRole('button', { name: 'Collapse: Idle' })).toBeTruthy()
  })
  it('hides an empty Pinned, bringing its drop target out only while a chat is dragged', () => {
    vi.spyOn(apiClient, 'hermesApi').mockImplementation(() => new Promise(() => {}))
    $sessions.set([makeSessionInfo({ id: 'regular', title: 'Regular chat', profile: 'default' })])
    const view = mount()
    const shelf = () => view.container.querySelector('[data-slot="pinned-shelf"]')

    // At rest: no section, no caption, no hint — only the drop target it keeps for a drag.
    expect(view.container.querySelector('[data-slot="pinned-section"]')).toBeNull()
    expect(view.container.querySelector('[data-slot="pinned-empty"]')).toBeNull()
    expect(screen.queryByText('Pinned')).toBeNull()
    expect(shelf()?.hasAttribute('data-dragging')).toBe(false)
    // The machinery's own pin target is the shelf, so a chat dropped on Pinned still pins (HADESK-58).
    expect(view.container.querySelector(PIN_DROP_SELECTOR)).toBe(shelf())

    // Dragging something that cannot pin (a pane) leaves the shelf down.
    act(() => $treeDragging.set('terminal'))
    expect(shelf()?.hasAttribute('data-dragging')).toBe(false)

    // A session drag brings Pinned's own target out, hint and all, so its drop still lands (HADESK-58).
    act(() => $treeDragging.set(SESSION_TILE_DRAG))
    expect(shelf()?.getAttribute('data-dragging')).toBe('')
    expect(screen.getByText('Pinned')).toBeTruthy()
    expect(view.container.querySelector('[data-slot="pinned-empty"]')).not.toBeNull()

    // Let go and Pinned stands down again.
    act(() => $treeDragging.set(null))
    expect(screen.queryByText('Pinned')).toBeNull()

    // A pinned chat draws the section itself, in the shelf's place.
    act(() => {
      $treeDragging.set(null)
      $sessions.set([makeSessionInfo({ id: 'pinned', title: 'Pinned plan', pinned: true })])
    })
    expect(screen.getByText('Pinned')).toBeTruthy()
    expect(shelf()).toBeNull()
    expect(view.container.querySelector(PIN_DROP_SELECTOR)).toBeTruthy()
  })

  it('brings an empty Pinned out for a sidebar row drag too, not only a session tab', () => {
    vi.spyOn(apiClient, 'hermesApi').mockImplementation(() => new Promise(() => {}))
    $sessions.set([makeSessionInfo({ id: 'regular', title: 'Regular chat', profile: 'default' })])
    const view = mount()
    const shelf = () => view.container.querySelector('[data-slot="pinned-shelf"]')

    // At rest the shelf is down: no session tab drag, no row drag.
    expect(shelf()?.hasAttribute('data-dragging')).toBe(false)
    expect(screen.queryByText('Pinned')).toBeNull()

    // A row lifted by dnd-kit (ReorderableList) arms its own flag — it never touches $treeDragging —
    // and the shelf comes straight out, hint and all, so elementsFromPoint can hit-test its target.
    act(() => $sessionListPinDragging.set(true))
    expect(shelf()?.getAttribute('data-dragging')).toBe('')
    expect(screen.getByText('Pinned')).toBeTruthy()
    expect(view.container.querySelector('[data-slot="pinned-empty"]')).not.toBeNull()
    expect(view.container.querySelector(PIN_DROP_SELECTOR)).toBe(shelf())

    // Let go and it stands down again.
    act(() => $sessionListPinDragging.set(false))
    expect(screen.queryByText('Pinned')).toBeNull()
  })

  it('hides an empty Group chats, keeping the first one a click away', async () => {
    $pluginRecords.set({ 'hermes-bots': { id: 'hermes-bots', kind: 'bundled', name: 'Bot Mode', status: 'loaded' } })
    mount()

    // No section, so no "+" of its own: New group chat stands in the Agents header instead.
    expect(screen.queryByText(botsText().roster.groupChats)).toBeNull()
    const newGroupChat = screen.getAllByRole('button', { name: botsText().group.newTitle })
    expect(newGroupChat).toHaveLength(1)

    fireEvent.click(newGroupChat[0]!)
    expect(await screen.findByRole('dialog')).toBeTruthy()
  })

  it('draws the Group chats section once it holds a room, with its own "+"', () => {
    $pluginRecords.set({ 'hermes-bots': { id: 'hermes-bots', kind: 'bundled', name: 'Bot Mode', status: 'loaded' } })
    $groupChats.set({
      Team: { engine: 'desktop', log: [], members: [{ connectionId: 'local', name: 'one' }], roomId: 'team', watermarks: {} }
    })
    mount()

    expect(screen.getByText(botsText().roster.groupChats)).toBeTruthy()
    expect(screen.getByText('Team')).toBeTruthy()
    // One way in, not two: the section's own "+" is the only one on screen.
    expect(screen.getAllByRole('button', { name: botsText().group.newTitle })).toHaveLength(1)
  })
  it('opens the agent canonical chat even while its side chats are collapsed', () => {
    $pluginRecords.set({ 'hermes-bots': { id: 'hermes-bots', kind: 'bundled', name: 'Bot Mode', status: 'loaded' } })
    $sessions.set([...$sessions.get(), makeSessionInfo({ id: 'research-side', title: 'Research side', profile: 'research' })])
    mount()
    fireEvent.click(screen.getByRole('button', { name: 'Collapse: Research' }))
    const agent = screen.getByRole('button', { name: 'Research' })
    fireEvent.click(agent)
    expect(openRosterBot).toHaveBeenCalledWith(
      expect.objectContaining({ name: 'research', targetProfile: 'research', sourceScoped: false }),
      { label: 'Research' }
    )
    expect(screen.getByRole('button', { name: 'Expand: Research' }).getAttribute('aria-expanded')).toBe('false')
    expect(screen.getByTestId('route').textContent).toBe('')
    act(() => {
      $selectedStoredSessionId.set('canonical-tip')
      $openBotChat.set({
        key: 'legacy::research',
        openedRegistryId: 'canonical-root',
        openedSessionId: 'canonical-tip'
      })
    })
    expect(agent.getAttribute('aria-current')).toBe('page')
    act(() => $selectedStoredSessionId.set('side-chat'))
    expect(agent.hasAttribute('aria-current')).toBe(false)
  })
  it('opens the clicked agent settings, including agents with no chats', async () => {
    mount()
    fireEvent.keyDown(
      within(screen.getByRole('group', { name: /^Research ·/ })).getByRole('button', { name: /^Agent actions:/ }),
      { key: 'Enter' }
    )
    fireEvent.click(await screen.findByRole('menuitem', { name: 'View and manage agent' }))
    await waitFor(() => expect($settingsScopeProfile.get()).toBe('research'))
    await waitFor(() => expect(screen.getByTestId('route').textContent).toBe('?agentProfile=research'))
    expect(openRosterBot).not.toHaveBeenCalled()
  })
  it('rolls back profile browsing without changing conversations, pins or active identity', () => {
    $showAllProfiles.set(false)
    $activeGatewayProfile.set('research')
    $selectedStoredSessionId.set('pinned')
    const sessions = $sessions.get()
    const pins = $pinnedSessionIds.get()
    expect($sessionListProfileScope.get()).toBe(ALL_PROFILES)
    expect($profileScope.get()).toBe('research')
    act(() => setPortalPreferred(false))
    expect($sessionListProfileScope.get()).toBe('research')
    expect($profileScope.get()).toBe('research')
    expect($sessions.get()).toBe(sessions)
    expect($pinnedSessionIds.get()).toBe(pins)
    expect($selectedStoredSessionId.get()).toBe('pinned')
    act(() => setPortalPreferred(true))
    mount()
    fireEvent.click(screen.getAllByText('Pinned plan')[0])
    expect(resume).toHaveBeenCalledWith('pinned', expect.objectContaining({ profile: 'research' }))
    expect($showAllProfiles.get()).toBe(false)
  })

  it('keeps same-named agents on different gateways separate and groups them by gateway', () => {
    $profiles.set([])
    $sessions.set([
      makeSessionInfo({ id: 'alpha', title: 'Alpha chat', profile: 'research', connection_id: 'a' }),
      makeSessionInfo({ id: 'beta', title: 'Beta chat', profile: 'research', connection_id: 'b' }),
      makeSessionInfo({ id: 'orphan', title: 'Unlisted agent chat', profile: 'writer', connection_id: 'a' })
    ])
    $fleetRoster.set({
      sources: [
        { connectionId: 'a', kind: 'remote', label: 'Alpha', reachable: true },
        { connectionId: 'b', kind: 'remote', label: 'Beta', reachable: true }
      ],
      agents: [
        {
          connectionId: 'b',
          connectionKind: 'remote',
          connectionLabel: 'Beta',
          profile: 'research',
          handle: 'research-beta'
        },
        {
          connectionId: 'a',
          connectionKind: 'remote',
          connectionLabel: 'Alpha',
          profile: 'research',
          handle: 'research-alpha'
        }
      ]
    })
    mount()
    const alpha = within(screen.getByRole('group', { name: 'research · Alpha' }))
    const beta = within(screen.getByRole('group', { name: 'research · Beta' }))
    expect(alpha.getByText('Alpha chat')).toBeTruthy()
    expect(alpha.queryByText('Beta chat')).toBeNull()
    expect(beta.getByText('Beta chat')).toBeTruthy()
    expect(screen.getByText('Unlisted agent chat')).toBeTruthy()
  })

  it('retains same-id chats across profiles and gateways, including pinned twins', () => {
    $sessions.set([
      makeSessionInfo({ id: 'same', title: 'Default twin', profile: 'default' }),
      makeSessionInfo({ id: 'same', title: 'Research twin', profile: 'research', pinned: true }),
      makeSessionInfo({ id: 'same', title: 'Remote twin', profile: 'research', connection_id: 'remote', pinned: true })
    ])
    mount()

    for (const title of ['Default twin', 'Research twin', 'Remote twin']) {
      fireEvent.click(screen.getAllByText(title)[0])
    }

    expect(resume.mock.calls.map(([, row]) => [row.profile, row.connection_id])).toEqual([
      ['default', undefined],
      ['research', undefined],
      ['research', 'remote']
    ])
  })

  it('keeps fetched native rows owned by local while the remote replacement is pending', async () => {
    const pending = deferred<sessionsApi.SidebarSessionsResponse>()
    const local = makeSessionInfo({ id: 'cached', title: 'Cached local', profile: 'default' })
    const mutate = vi.spyOn(sessionsApi, 'mutateSessionHttp').mockResolvedValue({})
    let switched = false
    $apiRequestScope.set({ connectionId: 'local', profile: 'default' })
    vi.spyOn(apiClient, 'hermesApi').mockImplementation(request => {
      if (request.path.includes('/api/profiles/sessions/sidebar')) {
        return (
          switched
            ? pending.promise
            : Promise.resolve({
                recents: { sessions: [local] },
                cron: { sessions: [] },
                messaging: { sessions: [] }
              })
        ) as never
      }

      return Promise.resolve([]) as never
    })
    const actions = renderHook(() => useSessionListActions({ profileScope: ALL_PROFILES }))
    await act(async () => {
      await actions.result.current.refreshSessions()
    })
    mount()
    switched = true
    act(() => $apiRequestScope.set({ connectionId: 'remote-b', profile: 'default' }))
    let refresh!: Promise<void>
    act(() => {
      refresh = actions.result.current.refreshSessions()
    })
    fireEvent.click(screen.getByText('Cached local'))
    expect(resume).toHaveBeenCalledWith('cached', expect.objectContaining({ connection_id: 'local' }))
    fireEvent.keyDown(screen.getByRole('button', { name: 'Session actions: Cached local' }), { key: 'Enter' })
    fireEvent.click(await screen.findByRole('menuitem', { name: /^Pin$/ }))
    await waitFor(() =>
      expect(mutate).toHaveBeenCalledWith(
        'cached',
        'PATCH',
        { pinned: true },
        { connectionId: 'local', profile: 'default' }
      )
    )
    await act(async () => {
      pending.resolve({ recents: { sessions: [] }, cron: { sessions: [] }, messaging: { sessions: [] } })
      await refresh
    })
  })

  it('pages messaging through the real totals writer without sending composite keys as sources', async () => {
    const telegram = makeSessionInfo({ id: 'tg', source: 'telegram', connection_id: 'local' })
    $messagingSessions.set([telegram])
    $messagingTruncated.set(true)
    const request = vi.spyOn(apiClient, 'hermesApi').mockResolvedValue({ sessions: [telegram], total: 160 })
    const actions = renderHook(() => useSessionListActions({ profileScope: ALL_PROFILES }))
    mount({ onLoadMoreMessaging: actions.result.current.loadMoreMessagingForPlatform })

    fireEvent.click(screen.getByRole('button', { name: 'Load more' }))
    await waitFor(() => expect($messagingPlatformTotals.get()).toEqual({ 'all:telegram': 160 }))
    await waitFor(() => expect(screen.getByRole('button', { name: 'Load more' }).hasAttribute('disabled')).toBe(false))
    fireEvent.click(screen.getByRole('button', { name: 'Load more' }))
    await waitFor(() =>
      expect(request.mock.calls.filter(([call]) => call.path.includes('/api/profiles/sessions?'))).toHaveLength(2)
    )

    for (const [call] of request.mock.calls.filter(([call]) => call.path.includes('/api/profiles/sessions?'))) {
      expect(new URL(call.path, 'https://example.test').searchParams.get('source')).toBe('telegram')
    }

    await waitFor(() => expect(screen.getByRole('button', { name: 'Load more' }).hasAttribute('disabled')).toBe(false))
    act(() => $messagingPlatformTotals.set({ 'all:telegram': 1 }))
    expect(screen.queryByRole('button', { name: 'Load more' })).toBeNull()
  })

  it('starts a separate chat from an agent row without opening its canonical chat or settings', () => {
    mount()
    fireEvent.click(
      within(screen.getByRole('group', { name: /^Research ·/ })).getByRole('button', {
        name: 'New chat with this agent: Research'
      })
    )
    expect(newSessionInProfile).toHaveBeenCalledWith('research')
    expect(screen.getByTestId('route').textContent).toBe('')
    expect(openRosterBot).not.toHaveBeenCalled()
  })

  it('offers Unpin in Pinned and returns the chat under its agent, keeping the owning profile', async () => {
    const update = vi.spyOn(sessionsApi, 'mutateSessionHttp').mockResolvedValue({})

    try {
      mount()

      const research = screen.getByRole('group', { name: /^Research ·/ })
      const pins = within(screen.getByRole('region', { name: 'Pinned' }))

      fireEvent.keyDown(pins.getByRole('button', { name: /^Session actions:/ }), { key: 'Enter' })
      fireEvent.click(await screen.findByRole('menuitem', { name: /Unpin/ }))
      expect(screen.getAllByText('Pinned plan')).toHaveLength(1)
      expect(within(research).getByText('Pinned plan')).toBeTruthy()
      expect(screen.queryByRole('region', { name: 'Pinned' })).toBeNull()
      await waitFor(() =>
        expect(update).toHaveBeenCalledWith(
          'pinned',
          'PATCH',
          { pinned: false },
          expect.objectContaining({ profile: 'research' })
        )
      )
    } finally {
      update.mockRestore()
    }
  })

  it('shows last activity under agents, keeps profile labels on pins, and refreshes age while idle', () => {
    vi.useFakeTimers()
    const now = new Date('2026-11-03T12:00:00Z').getTime()
    vi.setSystemTime(now)

    try {
      $sessions.set([
        makeSessionInfo({
          id: 'recent',
          title: 'Recent work',
          profile: 'research',
          pinned: true,
          started_at: now / 1000 - 3 * 86400,
          last_active: now / 1000 - 5 * 3600
        }),
        makeSessionInfo({
          id: 'older',
          title: 'Older work',
          profile: 'research',
          started_at: now / 1000 - 86400,
          last_active: now / 1000 - 2 * 3600
        })
      ])
      mount()

      const research = screen.getByRole('group', { name: /^Research ·/ })

      // The pinned chat keeps its profile label in Pinned; only the unpinned one sits under the agent.
      expect(within(research).queryByText('Recent work')).toBeNull()
      expect(within(screen.getByRole('region', { name: 'Pinned' })).getByText('Recent work')).toBeTruthy()
      expect(within(research).getByText('2h')).toBeTruthy()
      expect(within(research).queryByLabelText('Agents: research')).toBeNull()
      expect(screen.getByLabelText('Agents: research')).toBeTruthy()
      expect(research.querySelector('time')?.getAttribute('datetime')).toBe('2026-11-03T10:00:00.000Z')
      act(() => {
        vi.advanceTimersByTime(3600000)
      })
      expect(within(research).getByText('3h')).toBeTruthy()
    } finally {
      cleanup()
      vi.useRealTimers()
    }
  })

  it('marks only the active gateway and updates its status when the live connection drops', () => {
    $apiRequestScope.set({ connectionId: 'a', profile: 'default' })
    $gatewayState.set('open')
    $connectionsRegistry.set({
      version: 1,
      secureTokenStorage: true,
      primary: 'a',
      connections: [
        {
          id: 'a',
          kind: 'remote',
          label: 'Alpha',
          url: 'https://user:secret@alpha.example:9137/private?token=hidden',
          tokenSet: false,
          tokenPreview: null
        }
      ]
    })
    $fleetRoster.set({
      sources: [
        { connectionId: 'a', kind: 'remote', label: 'Alpha', reachable: true },
        { connectionId: 'b', kind: 'remote', label: 'Beta', reachable: false }
      ],
      agents: [
        { connectionId: 'a', connectionKind: 'remote', connectionLabel: 'Alpha', profile: 'default', handle: 'a' },
        { connectionId: 'b', connectionKind: 'remote', connectionLabel: 'Beta', profile: 'default', handle: 'b' }
      ]
    })
    mount()
    const alpha = window.document.querySelector<HTMLElement>('[data-slot="gateway-heading"][aria-label="Alpha"]')!
    const beta = window.document.querySelector<HTMLElement>('[data-slot="gateway-heading"][aria-label="Beta"]')!
    expect(alpha.textContent).not.toContain('secret')
    expect(alpha.textContent).not.toContain('hidden')
    expect(alpha.getAttribute('aria-current')).toBe('true')
    expect(beta.hasAttribute('aria-current')).toBe(false)
    expect(alpha.querySelector('.portal-status-value')?.textContent).toBe('Connected')
    expect(beta.querySelector('.portal-status-value')?.textContent).toBe('Offline')
    act(() => $gatewayState.set('closed'))
    expect(alpha.querySelector('.portal-status-value')?.textContent).toBe('Offline')
    act(() => $gatewayState.set('connecting'))
    expect(alpha.querySelector('.portal-status-value')?.textContent).toBe('Connecting')
    const alphaToggle = within(alpha).getAllByRole('button', { name: 'Collapse agents for Alpha' })[0]!
    const betaToggle = within(beta).getAllByRole('button', { name: 'Collapse agents for Beta' })[0]!
    fireEvent.click(alphaToggle)
    fireEvent.click(betaToggle)
    fireEvent.click(screen.getByText('Pinned plan'))
    expect(resume).toHaveBeenCalledWith('pinned', expect.objectContaining({ profile: 'research' }))
    expect([alphaToggle, betaToggle].map(toggle => toggle.getAttribute('aria-expanded'))).toEqual(['false', 'false'])
    expect(screen.getAllByText('Pinned plan')).toHaveLength(1)
  })

  it('keeps collapsed agents closed when a pinned chat owner is selected (HADESK-996)', () => {
    $sessions.set([...$sessions.get(), makeSessionInfo({ id: 'research-side', title: 'Research side', profile: 'research' })])
    mount()
    const research = screen.getByRole('button', { name: 'Collapse: Research', expanded: true })
    const defaultAgent = screen.getByRole('button', { name: 'Collapse: Hermes', expanded: true })
    fireEvent.click(research)
    fireEvent.click(screen.getByText('Regular chat'))
    act(() => {
      $selectedStoredSessionId.set('regular')
      $activeGatewayProfile.set('default')
    })
    expect(research.getAttribute('aria-expanded')).toBe('false')
    expect(defaultAgent.getAttribute('aria-expanded')).toBe('true')
    fireEvent.click(research)
    act(() => $selectedStoredSessionId.set('another-chat'))
    expect(research.getAttribute('aria-expanded')).toBe('true')
    fireEvent.click(research)
    fireEvent.click(defaultAgent)
    fireEvent.click(screen.getByText('Pinned plan'))
    act(() => {
      $selectedStoredSessionId.set('pinned')
      $activeGatewayProfile.set('research')
    })
    expect([research, defaultAgent].map(button => button.getAttribute('aria-expanded'))).toEqual(['false', 'false'])
    expect(screen.getAllByText('Pinned plan')).toHaveLength(1)
    fireEvent.click(research)
    fireEvent.click(screen.getByText('Pinned plan'))
    expect(research.getAttribute('aria-expanded')).toBe('true')
  })

  function rowTime(title: string) {
    return screen.getByText(title).closest('[data-session-key]')?.querySelector('time')?.dateTime
  }

  it('keeps the reported activity when a matching list row arrives after search', async () => {
    $profiles.set($profiles.get().filter(profile => profile.name === 'default'))
    $sessions.set([])
    const now = Math.floor(Date.now() / 1000)
    const old = now - 30 * 86_400
    const recent = now - 5 * 60

    const request = vi.spyOn(apiClient, 'hermesApi').mockResolvedValue({
      results: [
        { session_id: 'comet', title: 'Comet hit', session_started: old, last_active: recent, snippet: 'comet' }
      ]
    })

    mount()
    searchFor('comet')
    await screen.findByText('Comet hit')
    const expected = new Date(recent * 1000).toISOString()
    expect(rowTime('Comet hit')).toBe(expected)

    const cached = makeSessionInfo({
      id: 'comet',
      title: 'Comet list',
      started_at: old,
      last_active: old,
      message_count: 17
    })

    act(() => $sessions.set([cached]))
    expect(request.mock.calls.filter(([req]) => req.path.startsWith('/api/sessions/search?'))).toHaveLength(1)
    expect(rowTime('Comet list')).toBe(expected)
    fireEvent.click(screen.getByText('Comet list'))
    expect(resume).toHaveBeenCalledWith('comet', expect.objectContaining({ last_active: recent, message_count: 17 }))
    expect(cached.last_active).toBe(old)

    act(() => $sessions.set([{ ...cached, pinned: true }]))
    const pinned = within(screen.getByRole('region', { name: 'Pinned' })).getByText('Comet list')
    expect(pinned.closest('[data-session-key]')?.querySelector('time')?.dateTime).toBe(expected)
    expect(request.mock.calls.filter(([req]) => req.path.startsWith('/api/sessions/search?'))).toHaveLength(1)
  })

  it('advances only the same owner and never promotes the search mapper’s fallback clock', async () => {
    $apiRequestScope.set({ connectionId: 'alpha', profile: 'default' })

    const cached = (id: string, title: string, profile = 'default', connection_id = 'alpha', last_active = 1000) =>
      makeSessionInfo({ id, title, profile, connection_id, started_at: 900, last_active })

    $sessions.set([
      cached('same', 'Comet primary'),
      cached('same', 'Comet profile', 'research'),
      cached('same', 'Comet gateway', 'default', 'beta'),
      cached('bare', 'Comet bare'),
      cached('start', 'Comet start'),
      cached('ahead', 'Comet ahead', 'default', 'alpha', 3000)
    ])
    const hit = { snippet: 'comet', session_started: null }

    const results = [
      { ...hit, session_id: 'same', session_started: 2000, last_active: 2000 },
      { ...hit, session_id: 'bare' },
      { ...hit, session_id: 'start', session_started: 2000, last_active: null },
      { ...hit, session_id: 'ahead', last_active: 2000 },
      { ...hit, session_id: 'marker', title: 'Comet search-only' }
    ]

    vi.spyOn(apiClient, 'hermesApi').mockImplementation(async req => ({
      results: req.profile === 'default' && req.connectionId === 'alpha' ? results : []
    }))
    mount()
    searchFor('comet')
    await screen.findByText('Comet search-only')

    const seconds = (title: string) => Date.parse(rowTime(`Comet ${title}`) ?? '') / 1000
    expect(['profile', 'gateway', 'bare', 'start', 'ahead', 'primary'].map(seconds)).toEqual([
      1000, 1000, 1000, 1000, 3000, 2000
    ])
  })

  it('opens a real cross-gateway search-only result with its immutable tab owner', async () => {
    $apiRequestScope.set({ connectionId: 'local', profile: 'default' })
    $profiles.set([])
    $sessionTiles.set([])
    $fleetRoster.set({
      sources: [{ connectionId: 'remote-b', kind: 'remote', label: 'Beta', reachable: true }],
      agents: [
        {
          connectionId: 'remote-b',
          connectionKind: 'remote',
          connectionLabel: 'Beta',
          profile: 'research',
          handle: 'research'
        }
      ]
    })
    vi.spyOn(apiClient, 'hermesApi').mockResolvedValue({
      results: [
        { session_id: 'search-only-remote', title: 'Remote search result', snippet: 'remote', session_started: 1 }
      ]
    })
    mount()
    searchFor('remote')
    fireEvent.click(await screen.findByText('Remote search result'), { ctrlKey: true })
    expect($sessions.get().some(row => row.id === 'search-only-remote')).toBe(false)
    expect($sessionTiles.get()).toMatchObject([
      {
        storedSessionId: 'search-only-remote',
        ownerRoute: { connectionId: 'remote-b', profile: 'research' },
        workspaceMode: 'sessions'
      }
    ])
  })

  it('answers a search with an agent named by it even when the agent has no chats', async () => {
    vi.spyOn(apiClient, 'hermesApi').mockResolvedValue({ results: [] })
    $profiles.set([...$profiles.get(), { name: 'idle', display_name: 'Idle', is_default: false }] as typeof $profiles.value)
    mount()
    searchFor('Idle')

    await waitFor(() => expect(screen.queryByText('Loading…', { selector: '[role=status]' })).toBeNull())
    expect(screen.getByRole('group', { name: /^Idle ·/ })).toBeTruthy()
    expect(screen.queryByText(/No sessions match/)).toBeNull()
  })

  it('holds disclosures open during a search without recording a fold', async () => {
    vi.spyOn(apiClient, 'hermesApi').mockResolvedValue({ results: [] })
    mount()
    searchFor('Pinned')

    const research = screen.getByRole('group', { name: /^Research ·/ })
    const fold = within(research).getByRole('button', { name: 'Collapse: Research' })
    expect(fold.hasAttribute('disabled')).toBe(true)
    fireEvent.click(fold)

    const machine = screen.getAllByRole('button', { name: /^Collapse agents for / })[0]!
    expect(machine.getAttribute('aria-disabled')).toBe('true')
    fireEvent.click(machine)
    expect($sidebarAgentExpanded.get()).toEqual({})

    searchFor('')
    expect(within(screen.getByRole('region', { name: 'Pinned' })).getByText('Pinned plan')).toBeTruthy()
    expect(within(screen.getByRole('group', { name: /^Research ·/ })).queryByText('Pinned plan')).toBeNull()
  })

  it('files a roster agent’s chats, hide and fold under the profile its machine serves', async () => {
    $profiles.set([])
    $sessions.set([makeSessionInfo({ id: 'served', title: 'Served chat', profile: 'research', connection_id: 'alpha' })])
    $fleetRoster.set({
      sources: [{ connectionId: 'alpha', kind: 'ssh', label: 'Alpha', reachable: true }],
      agents: [
        {
          connectionId: 'alpha',
          connectionKind: 'ssh',
          connectionLabel: 'Alpha',
          profile: 'default',
          targetProfile: 'research',
          handle: 'default-alpha'
        }
      ]
    })
    mount()

    const agent = window.document.querySelector<HTMLElement>('[data-slot="agent-group"][aria-label="Alpha"]')!
    expect(within(agent).getByText('Served chat')).toBeTruthy()
    expect(window.document.querySelectorAll('[data-slot="agent-group"][aria-label="Alpha"]')).toHaveLength(1)

    fireEvent.click(within(agent).getByRole('button', { name: 'Collapse: Alpha' }))
    expect($sidebarAgentExpanded.get()).toEqual({ [agentSidebarKey({ connectionId: 'alpha', profile: 'research' })]: false })
  })

  it('shows loading rather than no matches while a search is pending', () => {
    vi.spyOn(apiClient, 'hermesApi').mockImplementation(() => new Promise(() => {}))

    try {
      mount()
      searchFor('not loaded yet')
      expect(screen.getByText('Loading…', { selector: '[role=status]' }).getAttribute('role')).toBe('status')
      expect(screen.queryByText(/No sessions match/)).toBeNull()
    } finally {
      vi.restoreAllMocks()
    }
  })

  it('withholds actions for a genuine search-only twin and restores the loaded row when search clears', async () => {
    vi.spyOn(apiClient, 'hermesApi')
      .mockResolvedValueOnce({ results: [] })
      .mockResolvedValue({
        results: [{ session_id: 'regular', title: 'Other owner chat', snippet: 'other', session_started: 1 }]
      })
    mount()
    searchFor('other')
    await screen.findByText('Other owner chat')

    // The research-only hit shares a stored id with the loaded default chat: two real owners, so the
    // bare-id verbs stand down rather than risk mutating the wrong profile's twin.
    expect(screen.queryByRole('button', { name: 'Session actions: Other owner chat' })).toBeNull()
    fireEvent.contextMenu(screen.getByText('Other owner chat'))
    expect(screen.queryByRole('menu')).toBeNull()

    fireEvent.click(screen.getByText('Other owner chat'))
    expect(resume).toHaveBeenCalledWith('regular', expect.objectContaining({ profile: 'research' }))

    searchFor('')
    expect(screen.getByRole('button', { name: 'Session actions: Regular chat' })).toBeTruthy()
  })

  it('treats an untagged ambient row and its `local`-tagged copy as one owner, not a twin', async () => {
    // The loaded list may stamp local as `local` while the search hit arrives bare; the same chat
    // must not look like its own twin and lose its menus (HADESK-608).
    $sessions.set([
      makeSessionInfo({ connection_id: 'local', id: 'ambient-local', profile: 'default', title: 'Ambient local chat' })
    ])
    vi.spyOn(apiClient, 'hermesApi').mockResolvedValue({
      results: [
        { profile: 'default', session_id: 'ambient-local', snippet: 'ambient', session_started: 1, title: 'Ambient local chat' }
      ]
    })
    mount()
    searchFor('ambient')
    await screen.findByText('Ambient local chat')

    // One row: the hit collapses onto the loaded chat despite the two owner spellings.
    expect(screen.getAllByText('Ambient local chat')).toHaveLength(1)
    expect(screen.getByRole('button', { name: 'Session actions: Ambient local chat' })).toBeTruthy()
    fireEvent.contextMenu(screen.getByText('Ambient local chat'))
    expect(await screen.findByRole('menu')).toBeTruthy()
    fireEvent.keyDown(screen.getByRole('menu'), { key: 'Escape' })

    searchFor('')
    expect(screen.getByRole('button', { name: 'Session actions: Ambient local chat' })).toBeTruthy()
  })

  it('still withholds actions when a search hit is a genuine same-ID twin on another machine', async () => {
    $sessions.set([makeSessionInfo({ id: 'twin-chat', profile: 'default', title: 'Twin chat' })])
    $fleetRoster.set({
      primaryConnectionId: 'local',
      sources: [{ connectionId: 'remote-b', kind: 'remote', label: 'Beta', reachable: true }],
      agents: [
        {
          connectionId: 'remote-b',
          connectionKind: 'remote',
          connectionLabel: 'Beta',
          profile: 'research',
          handle: 'research'
        }
      ]
    })
    vi.spyOn(apiClient, 'hermesApi').mockImplementation(async request => ({
      // Only the remote machine has this id; the local scopes see nothing.
      results:
        request.connectionId === 'remote-b'
          ? [{ profile: 'research', session_id: 'twin-chat', snippet: 'twin', session_started: 1, title: 'Twin chat' }]
          : []
    }))
    const { container } = mount()
    searchFor('twin')
    // The loaded row matches instantly; wait for the remote hit to land as the second row.
    await waitFor(() => expect(screen.getAllByText('Twin chat')).toHaveLength(2))

    // The local loaded row and the remote-only hit are different chats that share an id.
    expect(screen.queryAllByRole('button', { name: 'Session actions: Twin chat' })).toHaveLength(0)
    expect(container.querySelectorAll('.portal-session-item[data-actions]')).toHaveLength(0)

    searchFor('')
    expect(screen.getAllByRole('button', { name: 'Session actions: Twin chat' })).toHaveLength(1)
  })

  it('keeps an untagged remote-ambient row distinct from an explicit local hit with the same id', async () => {
    $apiRequestScope.set({ connectionId: 'remote-a', profile: 'default' })
    $sessions.set([makeSessionInfo({ id: 'twin-switch', profile: 'default', title: 'Cross machine chat' })])
    $fleetRoster.set({
      primaryConnectionId: 'remote-a',
      sources: [
        { connectionId: 'remote-a', kind: 'remote', label: 'Alpha', reachable: true },
        { connectionId: 'local', kind: 'local', label: 'This device', reachable: true }
      ],
      agents: [
        {
          connectionId: 'local',
          connectionKind: 'local',
          connectionLabel: 'This device',
          profile: 'default',
          handle: 'default'
        }
      ]
    })
    vi.spyOn(apiClient, 'hermesApi').mockImplementation(async request => ({
      // Only THIS machine has the chat; the remote ambient scopes see nothing.
      results:
        request.connectionId === 'local'
          ? [{ profile: 'default', session_id: 'twin-switch', snippet: 'twin', session_started: 1, title: 'Cross machine chat' }]
          : []
    }))
    mount()
    searchFor('cross')
    await waitFor(() => expect(screen.getAllByText('Cross machine chat')).toHaveLength(2))

    // The loaded bare row belongs to remote-a; the hit explicitly belongs to local. Same stored id,
    // different machines → both rows stand down, so neither can delete the other's chat.
    expect(screen.queryAllByRole('button', { name: 'Session actions: Cross machine chat' })).toHaveLength(0)
  })

  it('re-derives the twin guard when the ambient request moves in an owner-pinned window', () => {
    // A secondary window pins `owner` from its URL, so the session list identity does not change on
    // a connection switch. The twin guard reads the ambient request and must recompute from it.
    window.history.replaceState({}, '', '/?win=secondary&connectionId=local&profile=default')

    try {
      $apiRequestScope.set({ connectionId: null, profile: 'default' })
      $sessions.set([
        makeSessionInfo({ id: 'ambient-switch', profile: 'default', title: 'Ambient switch' }),
        makeSessionInfo({ connection_id: 'local', id: 'ambient-switch', profile: 'default', title: 'Ambient switch' })
      ])
      mount()
      // Local ambient: the bare row IS the local row, so the pair is one chat and both offer actions.
      expect(screen.getAllByRole('button', { name: 'Session actions: Ambient switch' })).toHaveLength(2)

      act(() => $apiRequestScope.set({ connectionId: 'remote-a', profile: 'default' }))

      // The bare row now answers remote-a; local is a genuine twin → both stand down at once.
      expect(screen.queryAllByRole('button', { name: 'Session actions: Ambient switch' })).toHaveLength(0)
    } finally {
      window.history.replaceState({}, '', '/')
    }
  })

  it('gives an older FTS-only hit its full menu and routes each verb through the serving owner', async () => {
    const branch = vi.fn()
    const archive = vi.fn()
    const remove = vi.fn()
    // The backend names the serving profile on every hit; both scopes answer with the same chat.
    vi.spyOn(apiClient, 'hermesApi').mockResolvedValue({
      results: [
        { session_id: 'older-only', title: 'Older FTS chat', snippet: 'older', session_started: 1, profile: 'research' }
      ]
    })
    mount({ onArchiveSession: archive, onBranchSession: branch, onDeleteSession: remove })
    searchFor('older')
    await screen.findByText('Older FTS chat')

    // One row, not one per requested scope: the backend's profile collapses the duplicate answer.
    expect(screen.getAllByText('Older FTS chat')).toHaveLength(1)
    expect($sessions.get().some(row => row.id === 'older-only')).toBe(false)

    const trigger = screen.getByRole('button', { name: 'Session actions: Older FTS chat' })
    fireEvent.keyDown(trigger, { key: 'Enter' })
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Branch' }))
    expect(branch).toHaveBeenCalledWith(
      'older-only',
      'research',
      expect.objectContaining({ id: 'older-only', profile: 'research' })
    )

    fireEvent.keyDown(trigger, { key: 'Enter' })
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Archive' }))
    expect(archive).toHaveBeenCalledWith('older-only', expect.objectContaining({ profile: 'research' }))

    // Delete keeps its explicit confirm; answering it removes the hit's own owner.
    const confirm = vi.spyOn(confirmStore, 'confirm').mockImplementation(async request => {
      await request.onConfirm?.()

      return true
    })
    fireEvent.keyDown(trigger, { key: 'Enter' })
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Delete' }))
    await waitFor(() =>
      expect(remove).toHaveBeenCalledWith('older-only', expect.objectContaining({ profile: 'research' }))
    )
    expect(confirm).toHaveBeenCalledWith(expect.objectContaining({ title: 'Delete session?' }))
  })

  it('keeps a newly pinned search result visible after clearing search, before the list refreshes', async () => {
    vi.spyOn(apiClient, 'hermesApi')
      .mockResolvedValueOnce({ results: [] })
      .mockResolvedValue({
        results: [{ session_id: 'older', title: 'Older plan', snippet: 'older', session_started: 1 }]
      })
    let resolve!: (value: unknown) => void
    vi.spyOn(sessionsApi, 'mutateSessionHttp').mockImplementation(
      () =>
        new Promise(done => {
          resolve = done
        })
    )

    try {
      mount()
      searchFor('older')
      await screen.findByText('Older plan')

      const research = screen.getByRole('group', { name: /^Research ·/ })

      fireEvent.keyDown(within(research).getByRole('button', { name: /^Session actions:/ }), { key: 'Enter' })
      fireEvent.click(await screen.findByRole('menuitem', { name: /^Pin$/ }))
      // A search lists the new pin in Pinned and under its agent (the match it just made).
      expect(screen.getAllByText('Older plan')).toHaveLength(2)
      searchFor('')
      // Clearing the search leaves it in Pinned alone; the agent must not repeat it.
      expect(screen.getAllByText('Older plan')).toHaveLength(1)
      expect(within(screen.getByRole('region', { name: 'Pinned' })).getByText('Older plan')).toBeTruthy()
      await act(async () => {
        resolve({ ok: true })
      })
      act(() =>
        $sessions.set([
          ...$sessions.get(),
          makeSessionInfo({ id: 'older', title: 'Older plan', profile: 'research', pinned: true })
        ])
      )
      expect(screen.getAllByText('Older plan')).toHaveLength(1)
      expect(within(screen.getByRole('group', { name: /^Research ·/ })).queryByText('Older plan')).toBeNull()
    } finally {
      vi.restoreAllMocks()
    }
  })

  it('keeps pinned chats in Pinned alone, out of their agent’s rows and cap', () => {
    $sessions.set([
      ...Array.from({ length: 4 }, (_, index) =>
        makeSessionInfo({
          id: `pin-${index}`,
          title: `Pinned ${index}`,
          profile: 'default',
          pinned: true,
          last_active: 900 - index
        })
      ),
      ...Array.from({ length: 5 }, (_, index) =>
        makeSessionInfo({ id: `chat-${index}`, title: `Recent ${index}`, profile: 'default', last_active: 500 - index })
      )
    ])
    vi.spyOn(apiClient, 'hermesApi').mockResolvedValue({ results: [] })
    mount()

    const pins = within(screen.getByRole('region', { name: 'Pinned' }))
    const agent = within(screen.getByRole('group', { name: /^Hermes ·/ }))

    // Pinned owns all four; the agent lists none of them, and still states all nine chats as its own.
    expect(pins.getAllByText(/^Pinned \d$/)).toHaveLength(4)
    expect(agent.queryAllByText(/^Pinned \d$/)).toHaveLength(0)
    expect(agent.queryAllByRole('img', { name: 'Pinned' })).toHaveLength(0)
    expect(agent.getAllByText(/^Recent \d$/)).toHaveLength(AGENT_CHAT_CAP)
    expect(agent.getByText('9 chats')).toBeTruthy()

    // The cap counts its five unpinned chats: Show more reveals the rest, still no pin among them.
    fireEvent.click(agent.getByRole('button', { name: /Show more/ }))
    expect(agent.getAllByText(/^Recent \d$/)).toHaveLength(5)
    expect(agent.queryAllByText(/^Pinned \d$/)).toHaveLength(0)

    // A search still lists a matching pinned chat under its agent, beside the Pinned hit.
    searchFor('Pinned 2')
    expect(pins.getAllByText(/^Pinned \d$/)).toHaveLength(1)
    expect(agent.getByText('Pinned 2')).toBeTruthy()
    fireEvent.click(pins.getByText('Pinned 2'))
    expect(resume).toHaveBeenCalledWith('pin-2', expect.objectContaining({ profile: 'default' }))
    searchFor('')
    expect(pins.getAllByText(/^Pinned \d$/)).toHaveLength(4)
    expect(agent.queryAllByText(/^Pinned \d$/)).toHaveLength(0)
  })

  it('keeps routine runs out of the resting agent chats, while pinned and search still reach them', () => {
    $sessions.set([
      makeSessionInfo({ id: 'human-newer', title: 'Human newer', profile: 'default', last_active: 500 }),
      makeSessionInfo({ id: 'human-older', title: 'Human older', profile: 'default', last_active: 400 })
    ])
    $cronSessions.set([
      ...Array.from({ length: AGENT_CHAT_CAP + 1 }, (_, index) =>
        makeSessionInfo({
          id: `filler-run-${index}`,
          title: `Routine filler ${index}`,
          profile: 'default',
          source: 'cron',
          last_active: 200 + index
        })
      ),
      makeSessionInfo({
        id: 'silent-run',
        title: 'Silent routine run',
        profile: 'default',
        source: 'cron',
        last_active: 300
      }),
      makeSessionInfo({
        id: 'pinned-run',
        title: 'Pinned routine run',
        profile: 'default',
        source: 'cron',
        pinned: true,
        last_active: 301
      })
    ])
    vi.spyOn(apiClient, 'hermesApi').mockResolvedValue({ results: [] })
    mount()

    const agent = within(screen.getByRole('group', { name: /^Hermes ·/ }))
    const pins = within(screen.getByRole('region', { name: 'Pinned' }))

    // Routine runs neither render nor spend the agent's rows: two chats, no folded "Show more".
    expect(agent.queryAllByText(/^Routine filler \d+$/)).toHaveLength(0)
    expect(agent.queryByText('Silent routine run')).toBeNull()
    expect(agent.queryByText('Pinned routine run')).toBeNull()
    expect(agent.getByText('Human newer')).toBeTruthy()
    expect(agent.getByText('Human older')).toBeTruthy()
    expect(agent.getByText('2 chats')).toBeTruthy()
    expect(agent.queryByRole('button', { name: /Show more/ })).toBeNull()

    // A pinned run stays reachable from Pinned, and search still finds a run to open explicitly.
    fireEvent.click(pins.getByText('Pinned routine run'))
    expect(resume).toHaveBeenCalledWith('pinned-run', expect.objectContaining({ source: 'cron' }))

    searchFor('Silent routine run')
    fireEvent.click(agent.getByText('Silent routine run'))
    expect(resume).toHaveBeenCalledWith('silent-run', expect.objectContaining({ source: 'cron' }))
  })

  it('keeps the Archived filter listing archived chats', () => {
    $sidebarShowArchived.set(true)
    $archivedSessions.set([
      makeSessionInfo({ id: 'archived-chat', title: 'Archived chat', profile: 'default', archived: true, last_active: 100 })
    ])
    // The background archive reload never resolves, so the seeded rows are what renders.
    vi.spyOn(apiClient, 'hermesApi').mockImplementation(() => new Promise<never>(() => {}))
    mount()

    const agent = within(screen.getByRole('group', { name: /^Hermes ·/ }))
    expect(agent.getByText('Archived chat')).toBeTruthy()
  })

  it('returns an unpinned chat to its agent in recency order, without a pin mark', async () => {
    vi.spyOn(sessionsApi, 'mutateSessionHttp').mockResolvedValue({})
    $sessions.set([
      makeSessionInfo({ id: 'newest', title: 'Newest', profile: 'research', last_active: 400 }),
      makeSessionInfo({ id: 'pin-newer', title: 'Pinned newer', profile: 'research', last_active: 300, pinned: true }),
      makeSessionInfo({ id: 'pin-older', title: 'Pinned older', profile: 'research', last_active: 200, pinned: true }),
      makeSessionInfo({ id: 'oldest', title: 'Oldest', profile: 'research', last_active: 100 })
    ])
    mount()

    const agent = within(screen.getByRole('group', { name: /^Research ·/ }))
    const pins = within(screen.getByRole('region', { name: 'Pinned' }))
    const titles = () =>
      agent.getAllByText(/^(Newest|Oldest|Pinned older)$/).map(row => row.textContent)

    // The resting list is its unpinned chats only, in recency order; both pins stay in Pinned.
    expect(titles()).toEqual(['Newest', 'Oldest'])
    expect(agent.queryAllByRole('img', { name: 'Pinned' })).toHaveLength(0)
    expect(pins.getByText('Pinned newer')).toBeTruthy()
    expect(pins.getByText('Pinned older')).toBeTruthy()

    fireEvent.keyDown(pins.getByRole('button', { name: 'Session actions: Pinned older' }), { key: 'Enter' })
    fireEvent.click(await screen.findByRole('menuitem', { name: /Unpin/ }))

    // Unpinned, it joins the agent's own list at its recency place; Pinned drops it.
    expect(titles()).toEqual(['Newest', 'Pinned older', 'Oldest'])
    expect(pins.queryByText('Pinned older')).toBeNull()
    expect(pins.getByText('Pinned newer')).toBeTruthy()
  })

  it.each([
    ['below', 350, 324],
    ['above', 20, 80],
    ['visible', 180, 200]
  ])(
    'reveals a searched pinned chat %s the Agents viewport without moving other scroll regions',
    (_position, rowTop, expected) => {
      vi.spyOn(apiClient, 'hermesApi').mockResolvedValue({ results: [] })
      mount()
      // A search is where a pinned chat is also listed under its agent, so a reveal has a row.
      searchFor('Pinned plan')

      const agents = screen.getByRole('region', { name: 'Agents' })
      const pins = screen.getByRole('region', { name: 'Pinned' })
      const scroller = agents.querySelector<HTMLElement>('.scroll-fade-y')!
      const pinScroller = pins.querySelector<HTMLElement>('.scroll-fade-y')!
      const pin = within(pins).getByText('Pinned plan').closest('button')!
      Object.defineProperty(scroller, 'clientHeight', { configurable: true, value: 200 })
      scroller.scrollTop = 200
      pinScroller.scrollTop = 33
      const nativeRect = HTMLElement.prototype.getBoundingClientRect
      vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (this: HTMLElement) {
        if (this === scroller) {
          return { top: 100, bottom: 300 } as DOMRect
        }

        if (agents.contains(this) && this.dataset.sessionKey && this.textContent?.includes('Pinned plan')) {
          return { top: rowTop, bottom: rowTop + 34 } as DOMRect
        }

        return nativeRect.call(this)
      })

      pin.focus()
      fireEvent.click(pin)
      expect(scroller.scrollTop).toBe(expected)
      expect(pinScroller.scrollTop).toBe(33)
      expect(window.document.activeElement).toBe(pin)

      // Background list refreshes must not repeat a completed reveal.
      scroller.scrollTop = 200
      act(() => $sessions.set([...$sessions.get()]))
      expect(scroller.scrollTop).toBe(200)

      // Explicitly clicking the same pin again is a new reveal request.
      fireEvent.click(pin)
      expect(scroller.scrollTop).toBe(expected)
    }
  )

  it('marks only chats with live status, so settled rows carry no dot', () => {
    $sessions.set([
      makeSessionInfo({ id: 'pinned', title: 'Pinned plan', profile: 'research', pinned: true, unread: true }),
      makeSessionInfo({ id: 'regular', title: 'Regular chat', profile: 'default' }),
      makeSessionInfo({ id: 'busy', title: 'Research note', profile: 'research', unread: true })
    ])
    mount()

    const row = (group: RegExp, title: string) =>
      within(screen.getByRole('group', { name: group }))
        .getByText(title)
        .closest<HTMLElement>('[data-session-key]')!

    const unreadRow = row(/^Research ·/, 'Research note')
    const regularRow = row(/^Hermes ·/, 'Regular chat')

    // HADESK-284: glyphs are decorative (`aria-hidden`) and the row's accessible name carries the state.
    expect(within(unreadRow).getByRole('button', { name: 'Research note, Finished — unread' })).toBeTruthy()
    expect(unreadRow.querySelector('[data-slot="session-status"]')?.getAttribute('data-state')).toBe('unread')
    expect(unreadRow.querySelector('[data-slot="session-status"]')?.getAttribute('aria-hidden')).toBe('true')
    expect(within(regularRow).getByRole('button', { name: 'Regular chat' })).toBeTruthy()
    expect(regularRow.querySelector('[data-slot="session-status"]')?.getAttribute('data-state')).toBe('idle')
    expect(within(unreadRow).queryByRole('status')).toBeNull()
  })

  it('walks sidebar rows with arrow, Home and End keys', () => {
    mount()
    const pinned = screen.getByRole('button', { name: 'Pinned', expanded: true })
    pinned.focus()

    fireEvent.keyDown(pinned, { key: 'ArrowDown' })
    expect(window.document.activeElement?.textContent).toContain('Pinned plan')
    fireEvent.keyDown(window.document.activeElement!, { key: 'ArrowUp' })
    expect(window.document.activeElement).toBe(pinned)
    fireEvent.keyDown(pinned, { key: 'End' })
    expect(window.document.activeElement).not.toBe(pinned)
    fireEvent.keyDown(window.document.activeElement!, { key: 'Home' })
    expect(window.document.activeElement).toBe(pinned)
  })

  it('collapses the Pinned section on its own preference, leaving classic Pinned untouched', () => {
    const view = mount()

    const pinnedList = () => within(screen.getByRole('region', { name: 'Pinned' })).queryByText('Pinned plan')

    expect(pinnedList()).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Pinned', expanded: true }))
    expect(pinnedList()).toBeNull()
    expect($portalPinnedSectionOpen.get()).toBe(false)
    expect($sidebarPinsOpen.get()).toBe(true)

    view.unmount()
    mount()
    fireEvent.click(screen.getByRole('button', { name: 'Pinned', expanded: false }))
    expect(pinnedList()).toBeTruthy()
  })

  it('HADESK-439: never flashes session skeletons when a filter narrows an already-populated list while revalidating', () => {
    $sessionsLoading.set(true)
    $sidebarStatusFilter.set(['needs-input'])

    try {
      const view = mount()
      expect(view.container.querySelectorAll('[data-slot="skeleton"]')).toHaveLength(0)
    } finally {
      $sidebarStatusFilter.set([])
      $sessionsLoading.set(false)
    }
  })

  it('HADESK-439: never renders session skeletons beneath search results while the unarchived pool is empty and loading', async () => {
    $sessions.set([])
    $cronSessions.set([])
    $messagingSessions.set([])
    $sessionsLoading.set(true)
    const apiSpy = vi.spyOn(apiClient, 'hermesApi').mockResolvedValue({
      results: [
        {
          last_active: 1000,
          message_count: 2,
          profile: 'default',
          session_id: 'search-hit-1',
          source: 'desktop',
          started_at: 900,
          title: 'Search match'
        }
      ]
    })

    try {
      const view = mount()
      searchFor('Search match')
      await waitFor(() => expect(screen.getAllByText('Search match').length).toBeGreaterThan(0))
      expect(view.container.querySelectorAll('[data-slot="skeleton"]')).toHaveLength(0)
    } finally {
      apiSpy.mockRestore()
      $sessionsLoading.set(false)
    }
  })

  it('HADESK-996: clicking an untagged pin keeps a collapsed local device heading closed', () => {
    const view = mount()
    const heading = () => view.container.querySelector('[data-slot="gateway-group"]')

    // Collapse the local device heading (writes canonical ["gateway","local"]: false).
    fireEvent.click(screen.getAllByRole('button', { name: 'Collapse agents for Hermes host' })[0]!)
    expect(heading()?.getAttribute('data-open')).toBe('false')

    // The pin stays highlighted in Pinned, but the user's collapse stands.
    fireEvent.click(within(screen.getByRole('region', { name: 'Pinned' })).getByText('Pinned plan'))
    expect(heading()?.getAttribute('data-open')).toBe('false')
    expect(within(screen.getByRole('region', { name: 'Pinned' })).getByText('Pinned plan')).toBeTruthy()
  })

  it('keeps all three baseline chats visible beside an open provisional draft with no Show more button', () => {
    $profiles.set([{ is_default: true, name: 'default' }] as typeof $profiles.value)
    $sessions.set([
      makeSessionInfo({ id: 'chat-3', last_active: 300, profile: 'default', title: 'Chat three' }),
      makeSessionInfo({ id: 'chat-2', last_active: 200, profile: 'default', title: 'Chat two' }),
      makeSessionInfo({ id: 'chat-1', last_active: 100, profile: 'default', title: 'Chat one' })
    ])
    $freshDraftReady.set(true)

    let view: ReturnType<typeof mount> | undefined

    try {
      view = mount()

      expect(view.container.querySelectorAll('.portal-session-row[data-provisional="true"]')).toHaveLength(1)
      expect(screen.getByText('Chat three')).toBeTruthy()
      expect(screen.getByText('Chat two')).toBeTruthy()
      expect(screen.getByText('Chat one')).toBeTruthy()
      expect(screen.queryByRole('button', { name: /Show more/ })).toBeNull()
    } finally {
      view?.unmount()
      $freshDraftReady.set(false)
    }
  })

  it('snaps Show more to all remaining stored chats when 12 stay hidden beside an open provisional draft', () => {
    $profiles.set([{ is_default: true, name: 'default' }] as typeof $profiles.value)
    $sessions.set(
      Array.from({ length: AGENT_CHAT_CAP + 12 }, (_, index) =>
        makeSessionInfo({
          id: `stored-${index}`,
          last_active: 1000 - index,
          profile: 'default',
          title: `Stored chat ${index}`
        })
      )
    )
    $freshDraftReady.set(true)

    let view: ReturnType<typeof mount> | undefined

    try {
      view = mount()

      // 3 baseline stored chats + provisional draft visible, 12 stored chats hidden (<= snap threshold).
      expect(view.container.querySelectorAll('.portal-session-row[data-provisional="true"]')).toHaveLength(1)
      expect(screen.getAllByText(/^Stored chat \d+$/)).toHaveLength(AGENT_CHAT_CAP)

      fireEvent.click(screen.getByRole('button', { name: /Show more/ }))

      expect(screen.getAllByText(/^Stored chat \d+$/)).toHaveLength(AGENT_CHAT_CAP + 12)
      expect(screen.queryByRole('button', { name: /Show more/ })).toBeNull()
    } finally {
      view?.unmount()
      $freshDraftReady.set(false)
    }
  })

  // The portal's Pinned section ranks by Pinned's OWN ordering store
  // ($pinnedSortKey), not by the sidebar-wide Ordering, and carries the same
  // header control the classic sidebar's Pinned section offers.
  describe('portal Pinned sort', () => {
    /** Pin order is hand-built: B, C, A — recency order is A, C, B. */
    const pinThree = () => {
      $sessions.set([
        makeSessionInfo({ id: 'plan-a', last_active: 900, pinned: true, profile: 'default', title: 'Plan A' }),
        makeSessionInfo({ id: 'plan-b', last_active: 100, pinned: true, profile: 'default', title: 'Plan B' }),
        makeSessionInfo({ id: 'plan-c', last_active: 500, pinned: true, profile: 'default', title: 'Plan C' })
      ])
      $pinnedSessionIds.set(['plan-b', 'plan-c', 'plan-a'])
    }

    const pinnedTitles = () => {
      const region = screen.getByRole('region', { name: 'Pinned' })

      return [...region.querySelectorAll('[data-session-key]')].map(row =>
        row.querySelector('[data-slot="session-title"]')?.textContent?.trim()
      )
    }

    it('keeps the hand-built pin order while the pinned key is manual', () => {
      pinThree()
      setPinnedSortKey('manual')

      mount()

      expect(pinnedTitles()).toEqual(['Plan B', 'Plan C', 'Plan A'])
    })

    it('follows $pinnedSortKey when the section is set to Updated', () => {
      pinThree()
      setPinnedSortKey('updated')

      mount()

      expect(pinnedTitles()).toEqual(['Plan A', 'Plan C', 'Plan B'])
    })

    it('ignores the sidebar-wide Ordering — Pinned is ranked by its own key', () => {
      pinThree()
      setSidebarOrdering('updated')
      setPinnedSortKey('manual')

      mount()

      expect(pinnedTitles()).toEqual(['Plan B', 'Plan C', 'Plan A'])
    })

    it('offers the sort control in the Pinned header and re-ranks the rows from it', async () => {
      pinThree()
      setSidebarOrdering('manual')
      setPinnedSortKey('manual')

      mount()

      const region = screen.getByRole('region', { name: 'Pinned' })
      const control = region.querySelector<HTMLElement>('[data-pinned-sort-portal]')
      expect(control).not.toBeNull()

      fireEvent.keyDown(within(control as HTMLElement).getByRole('button'), { key: 'Enter' })
      fireEvent.click(await screen.findByRole('menuitemradio', { name: /^Updated$/ }))

      // The control writes Pinned's own key, not the sidebar-wide Ordering.
      expect($pinnedSortKey.get()).toBe('updated')
      expect(within(region).queryAllByRole('menuitemradio')).toHaveLength(0)
      expect(pinnedTitles()).toEqual(['Plan A', 'Plan C', 'Plan B'])
    })

    it('hides the control when there is nothing to order', () => {
      $sessions.set([makeSessionInfo({ id: 'plan-a', pinned: true, profile: 'default', title: 'Plan A' })])
      $pinnedSessionIds.set(['plan-a'])

      mount()

      const region = screen.getByRole('region', { name: 'Pinned' })
      expect(region.querySelector('[data-pinned-sort-portal]')).toBeNull()
    })
  })
})
