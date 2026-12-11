import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, render, within } from '@testing-library/react'
import type { ComponentProps } from 'react'
import { MemoryRouter, useLocation } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { StableNavigateProvider } from '@/app/stable-navigate'
import { $treeDragging } from '@/components/pane-shell/tree/store'
import { SidebarProvider } from '@/components/ui/sidebar'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { $pluginRecords } from '@/contrib/plugins-store'
import { $openBotChat, $pendingBotOpen } from '@/plugins/hermes-bots/bot-state'
import { $botMeta, $lastRoster } from '@/plugins/hermes-bots/data'
import { $groupChats } from '@/plugins/hermes-bots/group-chat'
import { openRosterBot } from '@/plugins/hermes-bots/roster-actions'
import {
  $hiddenSidebarAgents,
  $hiddenSidebarAgentsExpanded,
  $portalPinnedSectionOpen,
  $sidebarAgentExpanded,
  $sidebarAgentScroll
} from '@/store/agent-sidebar-preferences'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $fleetRoster } from '@/store/fleet-roster'
import {
  $pinnedSessionIds,
  $sessionsLimit,
  $sidebarPinsOpen,
  $sidebarRecentsOpen,
  $sidebarShowArchived,
  SIDEBAR_SESSIONS_PAGE_SIZE
} from '@/store/layout'
import {
  $portalCarriedSessions,
  $portalDetachedSessionIds,
  $portalNoProjectPreviewSessions
} from '@/store/portal-projects-carried'
import { resetDetachedPortalSessionHydration } from '@/store/portal-projects-sync'
import type * as ProfileModule from '@/store/profile'
import { $profiles } from '@/store/profile'
import { $worktreeDialog } from '@/store/projects'
import {
  $cronSessions,
  $gatewayState,
  $messagingPlatformTotals,
  $messagingSessions,
  $messagingTruncated,
  $selectedStoredSessionId,
  $sessionProfilesTruncated,
  $sessions,
  $sessionsLoadError,
  $sessionsLoading,
  mergeSessionPage
} from '@/store/session'
import { resetSessionPinMirror } from '@/store/session-pin-sync'
import { $sessionTiles } from '@/store/session-states'
import { $sessionWindows } from '@/store/session-windows'
import { setPortalPreferred } from '@/store/shell-variant'
import { $archivedSessions } from '@/store/sidebar-archive'
import { makeSessionInfo } from '@/test/session-info'

import { PortalSidebar } from './portal/portal-sidebar'
import { $sessionListPinDragging } from './reorderable-list'
import { $simplifiedPinnedRows } from './use-simplified-pin-writes'

vi.mock('@/plugins/hermes-bots/roster-actions', () => ({ openRosterBot: vi.fn(async () => true) }))
vi.mock('@/plugins/hermes-bots/create-dialog', () => ({ CreateGroupChatDialog: () => <div role="dialog" /> }))
// Bot Mode's copy hook reads the plugin runtime, which this harness never boots: bind it to the
// bundles directly, as the other Bot Mode component tests do (botsText()).
vi.mock('@/plugins/hermes-bots/i18n', async original =>
  (await import('@/test/bots-screen-mocks')).botsI18nMock(original)
)

vi.mock('@/store/profile', async importOriginal => ({
  ...(await importOriginal<typeof ProfileModule>()),
  ensureGatewayProfile: vi.fn(async () => {}),
  newSessionInProfile: vi.fn()
}))
describe('Portal sidebar reset pin continuity', () => {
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
        <MemoryRouter>
          <StableNavigateProvider>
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
          </StableNavigateProvider>
        </MemoryRouter>
      </QueryClientProvider>
    )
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
  it('keeps the middle pin and one row while a reset replaces a retained pin row', () => {
    const alpha = makeSessionInfo({ id: 'alpha', title: 'Alpha', pinned: true })
    const bravo = makeSessionInfo({ id: 'bravo', title: 'Bravo', pinned: true })
    const charlie = makeSessionInfo({ id: 'charlie', title: 'Charlie', pinned: true })
    $sessions.set([alpha, bravo, charlie])
    $pinnedSessionIds.set(['alpha', 'bravo', 'charlie'])
    $selectedStoredSessionId.set('bravo')
    const pinnedKey = JSON.stringify(['', 'default', 'bravo'])
    $simplifiedPinnedRows.set(new Map([[pinnedKey, { row: bravo, removal: new Map() }]]))
    const view = mount()
    const titles = () =>
      [...view.container.querySelectorAll('[data-slot="pinned-section"] [data-session-key]')].map(
        row => JSON.parse(row.getAttribute('data-session-key')!)[2]
      )
    // The pin-write cache still has the old physical row when the list arrives.
    const lineage = ['bravo']
    for (const id of ['fresh-1', 'fresh-2']) {
      lineage.push(id)
      act(() =>
        $sessions.set([
          charlie,
          makeSessionInfo({
            ...bravo,
            id,
            _lineage_root_id: 'bravo',
            _lineage_ids: [...lineage]
          }),
          alpha
        ])
      )
      const shelf = view.container.querySelector('[data-slot="pinned-section"]')!
      expect(within(shelf as HTMLElement).getAllByText('Bravo')).toHaveLength(1)
      expect($pinnedSessionIds.get()).toEqual(['alpha', 'bravo', 'charlie'])
      expect(titles()).toEqual(['alpha', id, 'charlie'])
      act(() => $sessions.set(mergeSessionPage($sessions.get(), [alpha, bravo, charlie], $pinnedSessionIds.get())))
      expect(titles()).toEqual(['alpha', id, 'charlie'])
    }
  })
})
