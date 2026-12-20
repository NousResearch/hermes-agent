import type { ModelOptionsResult, PlanUsage, SessionAccountUsage } from '@hermes/shared'
import { act, cleanup, fireEvent, render, renderHook, screen } from '@testing-library/react'
import type { WritableAtom } from 'nanostores'
import { isValidElement, type ReactNode } from 'react'
import { MemoryRouter, useLocation } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { setApiRequestConnection, setApiRequestProfile } from '@/api/client'
import { renderMessageStream } from '@/app/session/hooks/use-message-stream/test-harness'
import { StatusbarControls, type StatusbarItem } from '@/app/shell/statusbar-controls'
import type { ClientSessionState } from '@/app/types'
import { group } from '@/components/pane-shell/tree/model'
import { $layoutTree, noteActiveTreeGroup } from '@/components/pane-shell/tree/store'
import { en } from '@/i18n/en'
import { createClientSessionState } from '@/lib/chat-runtime'
import type * as DesktopFs from '@/lib/desktop-fs'
import { modelOptionsQueryKey } from '@/lib/model-options'
import { queryClient } from '@/lib/query-client'
import { usageContextLabel } from '@/lib/statusbar'
import { $backendUpdateWait, resetBackendUpdateWait } from '@/store/backend-update-wait'
import { $freeTierStatus } from '@/store/free-tier'
import { setPrimaryGatewayConnectionId } from '@/store/gateway'
import { $primaryGatewayGeneration } from '@/store/gateway-primary-route'
import { $gatewaySwitching } from '@/store/gateway-switch'
import { INTERFACE_MODES, setInterfaceMode } from '@/store/interface-mode'
import { markOnboardingDecided, setOnboardingSurfaceActive } from '@/store/onboarding-presence'
import { $activeGatewayProfile } from '@/store/profile'
import { $projectTree } from '@/store/projects'
import {
  $busy,
  $connection,
  $currentCwd,
  $currentUsage,
  $selectedStoredSessionId,
  $sessions,
  $sessionStartedAt,
  $tileSessionFocusStartedAt,
  setActiveSessionId
} from '@/store/session'
import { $focusedTreePaneId as $focusedTreePaneIdMock } from '@/store/session-focus'
import { $runtimeSessionOwnersVersion } from '@/store/session-runtime-owners'
import { $sessionStates, $sessionTiles, publishSessionState } from '@/store/session-states'
import {
  $statusbarHiddenIds,
  $statusbarVisible,
  setStatusbarItemVisible
} from '@/store/statusbar-prefs'
import {
  $backendUpdateApply,
  $backendUpdateStatus,
  $desktopVersion,
  $updateStatus,
  resetUpdateApplyState
} from '@/store/updates'
import type { ContextBreakdown, FreeTierStatus, StatusResponse, UsageStats } from '@/types/hermes'

import { useStatusbarItems } from './use-statusbar-items'

// The mock above replaces the computed store with a writable atom.
const $focusedTreePaneId = $focusedTreePaneIdMock as unknown as WritableAtom<null | string>

const selectDesktopPaths = vi.hoisted(() => vi.fn<(options?: unknown) => Promise<string[]>>())

vi.mock('@/lib/desktop-fs', async importOriginal => ({
  ...(await importOriginal<typeof DesktopFs>()),
  selectDesktopPaths
}))

// The focused pane is derived from the layout tree; a settable atom stands in
// so a test can focus a tile without building a pane tree.
vi.mock('@/store/session-focus', async () => {
  const { atom, computed } = await import('nanostores')
  const { $selectedStoredSessionId } = await import('@/store/session')

  // The focused pane is derived from the layout tree; a settable atom stands
  // in so a test can focus a tile without building a pane tree.
  const $focusedTreePaneId = atom<null | string>(null)

  // The preview store (reached via session-states) derives $visiblePreviewTabs
  // from $focusedStoredSessionId at import time, and the timer tests depend on
  // the REAL derivation (tile focus overrides the primary selection), so the
  // mock mirrors session-focus's shape instead of stubbing a static atom.
  const TILE_PANE_PREFIX = 'session-tile:'

  return {
    isApprovalContentPane: (paneId?: string) =>
      paneId === 'workspace' ||
      Boolean(paneId?.startsWith(TILE_PANE_PREFIX) || paneId?.startsWith('plugin-workspace:')),
    TILE_PANE_PREFIX,
    $lastApprovalContentPane: $focusedTreePaneId,
    $focusedTreePaneId,
    $focusedSessionIsTile: computed($focusedTreePaneId, active => Boolean(active?.startsWith(TILE_PANE_PREFIX))),
    $focusedStoredSessionId: computed([$focusedTreePaneId, $selectedStoredSessionId], (active, selected) =>
      active?.startsWith(TILE_PANE_PREFIX) ? active.slice(TILE_PANE_PREFIX.length) : selected
    )
  }
})

// $focusedStoredSessionId derives from the LAYOUT TREE ($activeTreeGroup +
// $layoutTree), not from session-focus's pane atom: focusing a tile means the
// main zone's active pane IS that tile. Drive the tree the same way.
const MAIN_GROUP_ID = 'statusbar-test-main'

function focusPane(storedId: null | string): void {
  const tilePane = storedId ? `session-tile:${storedId}` : null

  $layoutTree.set(
    tilePane
      ? group(['workspace', tilePane], { active: tilePane, id: MAIN_GROUP_ID })
      : group(['workspace'], { active: 'workspace', id: MAIN_GROUP_ID })
  )
  noteActiveTreeGroup(MAIN_GROUP_ID)
  $focusedTreePaneId.set(tilePane)
}

const wrapper = ({ children }: { children: ReactNode }) => <MemoryRouter>{children}</MemoryRouter>

type GatewayRequest = <T = unknown>(method: string, params?: Record<string, unknown>) => Promise<T>

function renderStatusbarItemsResult(
  changeSessionCwd: (cwd: string, sessionId?: string) => Promise<void> = async () => {},
  statusSnapshot: StatusResponse | null = null,
  requestGateway: GatewayRequest = async () => undefined as never,
  gatewayState = 'ready'
) {
  return renderHook(
    () =>
      useStatusbarItems({
        agentsOpen: false,
        changeSessionCwd,
        chatOpen: true,
        commandCenterOpen: false,
        extraLeftItems: [],
        extraRightItems: [],
        freshDraftReady: false,
        gatewayState,
        inferenceStatus: null,
        openAgents: () => {},
        openCommandCenterSection: () => {},
        requestGateway,
        statusSnapshot,
        toggleCommandCenter: () => {}
      }),
    { wrapper }
  )
}

function renderStatusbarItems(
  changeSessionCwd: (cwd: string, sessionId?: string) => Promise<void> = async () => {},
  statusSnapshot: StatusResponse | null = null,
  requestGateway: GatewayRequest = async () => undefined as never,
  gatewayState = 'ready'
) {
  return renderStatusbarItemsResult(changeSessionCwd, statusSnapshot, requestGateway, gatewayState).result.current
}

function workspaceMenu(changeSessionCwd?: (cwd: string, sessionId?: string) => Promise<void>) {
  const workspace = renderStatusbarItems(changeSessionCwd).leftStatusbarItems.find(item => item.id === 'workspace-cwd')

  return (workspace?.menuItems ?? []).filter(item => !item.hidden)
}

function workspaceMenuIds(): string[] {
  return workspaceMenu().map(item => item.id)
}

afterEach(() => {
  cleanup()
  $busy.set(false)
  setApiRequestConnection(null)
  setApiRequestProfile(null)
  $connection.set(null)
  $currentCwd.set('')
  $sessionTiles.set([])
  focusPane(null)
  $selectedStoredSessionId.set(null)
  $sessions.set([])
  $sessionStartedAt.set(null)
  $tileSessionFocusStartedAt.set(null)
  $desktopVersion.set(null)
  $updateStatus.set(null)
  $backendUpdateStatus.set(null)
  resetUpdateApplyState()
  resetBackendUpdateWait()
})

describe('statusbar update channel vocabulary', () => {
  it('names a stable release update without presenting its commit distance', () => {
    act(() => {
      $desktopVersion.set({
        appVersion: '0.21.6',
        electronVersion: '37',
        hermesRoot: '/h',
        nodeVersion: '22',
        platform: 'linux'
      })
      $updateStatus.set({
        behind: 4,
        channel: 'stable',
        latestTag: 'v0.21.7',
        supported: true,
        updateAvailable: true
      })
    })

    const version = renderStatusbarItems().statusbarItems.find(item => item.id === 'version-client')

    expect(version?.label).toBe('v0.21.6 (update)')
    expect(version?.title).toContain('v0.21.7 is available')
  })

  it('names a stable release older than the checkout as a rollback', () => {
    act(() => {
      $desktopVersion.set({
        appVersion: '0.21.7',
        electronVersion: '37',
        hermesRoot: '/h',
        nodeVersion: '22',
        platform: 'linux'
      })
      $updateStatus.set({
        behind: -1,
        channel: 'stable',
        rollback: true,
        sourceVersion: '0.21.7',
        supported: true,
        updateAvailable: true
      })
    })

    const version = renderStatusbarItems().statusbarItems.find(item => item.id === 'version-client')

    expect(version?.title).toContain(en.settings.about.channel.rollbackBody('v0.21.7'))
    expect(version?.title).not.toContain(en.shell.statusbar.update)
  })
})

describe('statusbar workspace menu — "Open containing folder"', () => {
  it('offers reveal for a local workspace and hides it when the connection is remote', () => {
    $currentCwd.set('/home/me/project')
    $connection.set({ mode: 'local' } as never)
    expect(workspaceMenuIds()).toContain('reveal-workspace-finder')

    $connection.set({ mode: 'remote' } as never)
    expect(workspaceMenuIds()).not.toContain('reveal-workspace-finder')
  })

  // The reporter's topology (#115167): the window's primary is local but the
  // focused tile is a Connections-tagged session on a remote gateway. The gate
  // follows the FOCUSED session's owner, not the window's primary.
  it('hides reveal for a focused remote tile inside a local-primary window', () => {
    $connection.set({ mode: 'local' } as never)
    $selectedStoredSessionId.set('primary-local')
    $sessionTiles.set([
      {
        ownerRoute: { connectionId: 'conn-remote', mode: 'remote', profile: 'default' },
        storedSessionId: 'tile-remote'
      }
    ])
    focusPane('tile-remote')
    // A focused tile never inherits the primary's cwd; its stored row carries it.
    $sessions.set([{ cwd: '/srv/bot/workspace', id: 'tile-remote' }] as never)

    expect(workspaceMenuIds()).toContain('copy-workspace-path')
    expect(workspaceMenuIds()).not.toContain('reveal-workspace-finder')
  })
})

describe('statusbar workspace menu — change working directory', () => {
  it('re-homes the primary chat through the picker', async () => {
    const changeSessionCwd = vi.fn(async () => {})
    selectDesktopPaths.mockResolvedValueOnce(['/opt/data/profiles/austin'])
    $currentCwd.set('/opt/data')

    const item = workspaceMenu(changeSessionCwd).find(menuItem => menuItem.id === 'change-workspace-path')
    item?.onSelect?.()

    await vi.waitFor(() => expect(changeSessionCwd).toHaveBeenCalledWith('/opt/data/profiles/austin', undefined))
    expect(selectDesktopPaths).toHaveBeenCalledWith(
      expect.objectContaining({ defaultPath: '/opt/data', directories: true })
    )
  })

  it("targets a focused tile's own runtime, and is absent for a cold tile or another gateway's tile", async () => {
    const changeSessionCwd = vi.fn(async () => {})
    selectDesktopPaths.mockResolvedValueOnce(['/srv/bot'])
    $selectedStoredSessionId.set('primary')
    $sessions.set([{ cwd: '/opt/data', id: 'tile' }] as never)
    $sessionTiles.set([
      { ownerRoute: { connectionId: null, mode: 'local', profile: 'austin' }, storedSessionId: 'tile' }
    ] as never)
    focusPane('tile')

    expect(workspaceMenuIds()).not.toContain('change-workspace-path')

    $sessionTiles.set([
      {
        ownerRoute: { connectionId: null, mode: 'local', profile: 'austin' },
        runtimeId: 'tile-rt',
        storedSessionId: 'tile'
      }
    ] as never)
    workspaceMenu(changeSessionCwd)
      .find(menuItem => menuItem.id === 'change-workspace-path')
      ?.onSelect?.()
    await vi.waitFor(() => expect(changeSessionCwd).toHaveBeenCalledWith('/srv/bot', 'tile-rt'))

    $sessions.set([{ connection_id: 'conn-remote', cwd: '/opt/data', id: 'tile' }] as never)
    expect(workspaceMenuIds()).not.toContain('change-workspace-path')
  })
})

// A Webapp tab names the gateway serving it `local` and tags every listed row
// with it, so an existing chat's row is the front gateway's own.
describe('statusbar workspace menu — rows on the gateway in front', () => {
  const projectIds = () => workspaceMenuIds().filter(id => id.startsWith('workspace-project:'))

  beforeEach(() => {
    $projectTree.set([{ id: 'proj-1', label: 'Atlas', path: '/srv/atlas', repos: [], sessionCount: 1 }])
    $selectedStoredSessionId.set('existing')
  })

  afterEach(() => {
    $projectTree.set([])
    delete window.document.documentElement.dataset.hermesDesktopHost
  })

  it('offers projects and Change working directory for a row tagged with the gateway in front', () => {
    window.document.documentElement.dataset.hermesDesktopHost = 'browser'
    $connection.set({ connectionId: 'local', mode: 'remote' } as never)
    $sessions.set([{ connection_id: 'local', cwd: '/srv/atlas', id: 'existing' }] as never)

    expect(projectIds()).toEqual(['workspace-project:proj-1'])
    expect(workspaceMenuIds()).toContain('change-workspace-path')

    // A saved gateway's chat, relayed through the tab, still runs elsewhere.
    $sessions.set([{ connection_id: 'gw-mini', cwd: '/srv/atlas', id: 'existing' }] as never)
    expect(projectIds()).toEqual([])
    expect(workspaceMenuIds()).not.toContain('change-workspace-path')

    // Electron: This device foregrounded beside a remote primary tags its rows `local`.
    delete window.document.documentElement.dataset.hermesDesktopHost
    $connection.set({ connectionId: 'local', mode: 'local' } as never)
    $sessions.set([{ connection_id: 'local', cwd: '/srv/atlas', id: 'existing' }] as never)
    expect(projectIds()).toEqual(['workspace-project:proj-1'])
    expect(workspaceMenuIds()).toContain('change-workspace-path')

    // A remote primary's REST rows carry its own registry id.
    $connection.set({ connectionId: 'gw-mini', mode: 'remote' } as never)
    $sessions.set([{ connection_id: 'gw-mini', cwd: '/srv/atlas', id: 'existing' }] as never)
    expect(projectIds()).toEqual(['workspace-project:proj-1'])
    expect(workspaceMenuIds()).toContain('change-workspace-path')
  })

  it('keeps Electron unchanged for untagged local rows and for another gateway\'s rows', () => {
    $connection.set({ mode: 'local' } as never)
    $sessions.set([{ cwd: '/srv/atlas', id: 'existing' }] as never)

    expect(projectIds()).toEqual(['workspace-project:proj-1'])
    expect(workspaceMenuIds()).toEqual(expect.arrayContaining(['change-workspace-path', 'reveal-workspace-finder']))

    // This device's row while a remote gateway is in front is browsed on the wrong machine.
    $connection.set({ connectionId: 'gw-mini', mode: 'remote' } as never)
    $sessions.set([{ connection_id: 'local', cwd: '/srv/atlas', id: 'existing' }] as never)
    expect(projectIds()).toEqual([])
    expect(workspaceMenuIds()).not.toContain('change-workspace-path')
  })
})

const statusbarOptions = {
  agentsOpen: false,
  changeSessionCwd: async () => {},
  chatOpen: true,
  commandCenterOpen: false,
  extraLeftItems: [],
  extraRightItems: [],
  freshDraftReady: false,
  gatewayState: 'ready' as const,
  inferenceStatus: null,
  openAgents: () => {},
  openCommandCenterSection: () => {},
  requestGateway: async () => undefined as never,
  statusSnapshot: null,
  toggleCommandCenter: () => {}
}

function sessionTimerItem() {
  const { result } = renderHook(() => useStatusbarItems(statusbarOptions), { wrapper })

  return result.current.statusbarItems.find(item => item.id === 'session-timer')
}

function timerSince(item: ReturnType<typeof sessionTimerItem>): number | null {
  return isValidElement<{ since: number | null }>(item?.detail) ? item.detail.props.since : null
}

describe('statusbar session timer — focused since (#103123)', () => {
  const dayOldRowSeconds = 1_700_000_000

  it('uses the primary focus stamp, not the row age, and labels it so a long value is not a turn', () => {
    $selectedStoredSessionId.set('primary')
    $sessionStartedAt.set(4_000)
    $sessions.set([{ id: 'primary', started_at: dayOldRowSeconds }] as never)
    focusPane(null)

    const item = sessionTimerItem()

    expect(timerSince(item)).toBe(4_000)
    expect(item?.label).toBe('Focused for')
    expect(item?.title).toMatch(/not how long a turn/)
  })

  it('stamps tile focus instead of the day-old row, on the same labeled item', () => {
    const before = Date.now()

    $selectedStoredSessionId.set('primary')
    $sessionStartedAt.set(4_000)
    $sessions.set([{ id: 'tile-old', started_at: dayOldRowSeconds }] as never)
    focusPane('tile-old')

    const item = sessionTimerItem()
    const since = timerSince(item)

    expect(since).toBeGreaterThanOrEqual(before)
    expect(since).toBeLessThanOrEqual(Date.now())
    expect(since).not.toBe(dayOldRowSeconds * 1000)
    expect(since).not.toBe(4_000)
    expect(item?.label).toBe('Focused for')
    expect(item?.hidden).toBeFalsy()
  })

  it('re-stamps when the same tile is focused again after primary', () => {
    const now = vi.spyOn(Date, 'now')

    $selectedStoredSessionId.set('primary')
    now.mockReturnValue(10_000)
    focusPane('tile-old')
    expect($tileSessionFocusStartedAt.get()).toEqual({ since: 10_000, storedId: 'tile-old' })

    now.mockReturnValue(20_000)
    focusPane(null)
    expect($tileSessionFocusStartedAt.get()?.since).toBe(10_000)

    now.mockReturnValue(30_000)
    focusPane('tile-old')
    expect($tileSessionFocusStartedAt.get()).toEqual({ since: 30_000, storedId: 'tile-old' })

    now.mockRestore()
  })

  it('hides the item when a focused tile has no focus stamp', () => {
    $selectedStoredSessionId.set('primary')
    $sessionStartedAt.set(4_000)
    $sessions.set([{ id: 'tile-old', started_at: dayOldRowSeconds }] as never)
    focusPane('tile-old')
    $tileSessionFocusStartedAt.set(null)

    const item = sessionTimerItem()

    expect(timerSince(item)).toBeNull()
    expect(item?.hidden).toBe(true)
  })
})

describe('useStatusbarItems session timer — runtime cache anchor', () => {
  it("anchors a focused branch tile to its runtime cache instead of the parent's stored age", () => {
    const parentRowStartedAt = 1_600_000_000
    const branchRuntimeStartedAt = 1_800_000_000_000

    // The branch is a live runtime on the focused tile; its slice carries the
    // runtime's own start, which must win over the parent row's stored age.
    setActiveSessionId('branch-runtime')
    $selectedStoredSessionId.set('parent-stored')
    $sessionStartedAt.set(1_700_000_000_000)
    $sessions.set([
      { id: 'parent-stored', started_at: parentRowStartedAt },
      { id: 'branch-stored', parent_session_id: 'parent-stored', started_at: parentRowStartedAt }
    ] as never)
    $sessionTiles.set([
      {
        ownerRoute: { connectionId: null, mode: 'local', profile: 'default' },
        runtimeId: 'branch-runtime',
        storedSessionId: 'branch-stored'
      }
    ] as never)
    $sessionStates.set({
      'branch-runtime': { ...createClientSessionState('branch-stored'), runtimeStartedAt: branchRuntimeStartedAt }
    } as never)
    focusPane('branch-stored')

    const item = sessionTimerItem()
    const since = timerSince(item)

    expect(since).toBe(branchRuntimeStartedAt)
    expect(since).not.toBe(parentRowStartedAt * 1000)
  })
})

// The statusbar chip is a free-tier user's standing way in to a sign-in, and
// an interface mode decides whether the bar is mounted at all. Whatever a mode
// rests, a signed-out free-tier user keeps one visible Sign in.
describe('free-tier Sign in in every interface mode', () => {
  const freeTier = (available: boolean): FreeTierStatus => ({
    available,
    enabled: true,
    has_guest: available,
    label: 'Nous · free tier',
    model: 'nous/welcome',
    notice_pending: false
  })

  function signInChipVisible(): boolean {
    const { leftStatusbarItems, statusbarItems } = renderStatusbarItems()
    const chip = [...leftStatusbarItems, ...statusbarItems].find(item => item.id === 'free-tier')

    return $statusbarVisible.get() && chip !== undefined && !chip.hidden
  }

  beforeEach(() => markOnboardingDecided())

  afterEach(() => {
    $freeTierStatus.set(null)
    setOnboardingSurfaceActive('onboarding', false)
    setInterfaceMode('advanced')
  })

  it.each(INTERFACE_MODES)('shows the Sign in chip to a signed-out free-tier user in %s mode', mode => {
    setInterfaceMode(mode)
    $freeTierStatus.set(freeTier(true))

    expect(signInChipVisible()).toBe(true)
  })

  it('lets Simple rest the bar again once the user has signed in', () => {
    setInterfaceMode('simple')
    $freeTierStatus.set(freeTier(true))
    expect($statusbarVisible.get()).toBe(true)

    $freeTierStatus.set(freeTier(false))
    expect($statusbarVisible.get()).toBe(false)
  })

  it('shows the chip to a guest with connected apps but no trial, without the free model', () => {
    $freeTierStatus.set({ ...freeTier(false), has_guest: true })

    const { leftStatusbarItems, statusbarItems } = renderStatusbarItems()
    const chip = [...leftStatusbarItems, ...statusbarItems].find(item => item.id === 'free-tier')

    expect(signInChipVisible()).toBe(true)
    expect(chip?.title).toBe('Nous')
  })

  it('holds the chip while onboarding is open and brings it back after', () => {
    $freeTierStatus.set(freeTier(true))
    setOnboardingSurfaceActive('onboarding', true)
    expect(signInChipVisible()).toBe(false)

    setOnboardingSurfaceActive('onboarding', false)
    expect(signInChipVisible()).toBe(true)
  })
})

describe('context meter beside an agentless breakdown', () => {
  const agentless: ContextBreakdown = {
    categories: [{ color: '#888', id: 'system_prompt', label: 'System prompt', tokens: 3_200 }],
    context_estimated: false,
    context_max: 0,
    context_percent: 0,
    context_source: 'provider_usage',
    context_used: 0,
    estimated_total: 3_200,
    model: ''
  }

  const measured: UsageStats = {
    calls: 1,
    context_max: 100_000,
    context_percent: 40,
    context_used: 40_000,
    input: 100,
    output: 10,
    total: 110
  }

  async function contextItem(sessionUsage: UsageStats) {
    setStatusbarItemVisible('context-usage', true)
    setActiveSessionId('s1')
    $currentUsage.set(measured)
    $sessionStates.set({ s1: { ...createClientSessionState(), usage: sessionUsage } as never })

    const requestGateway = vi.fn(async (method: string) =>
      method === 'session.context_breakdown' ? agentless : undefined
    ) as never

    const { result } = renderHook(
      () =>
        useStatusbarItems({
          agentsOpen: false,
          changeSessionCwd: async () => {},
          chatOpen: true,
          commandCenterOpen: false,
          extraLeftItems: [],
          extraRightItems: [],
          freshDraftReady: false,
          gatewayState: 'ready',
          inferenceStatus: null,
          openAgents: () => {},
          openCommandCenterSection: () => {},
          requestGateway,
          statusSnapshot: null,
          toggleCommandCenter: () => {}
        }),
      { wrapper }
    )

    await act(async () => {
      for (let i = 0; i < 5; i++) {
        await Promise.resolve()
      }
    })

    return result.current.statusbarItems.find(entry => entry.id === 'context-usage')
  }

  afterEach(() => {
    setActiveSessionId(null)
    $currentUsage.set({ calls: 0, input: 0, output: 0, total: 0 })
    $sessionStates.set({})
  })

  it("keeps the session's measured reading and still hands the popover the categories", async () => {
    const item = await contextItem(measured)

    expect(item?.label).toBe(usageContextLabel(measured))
    expect(item?.detail).toBeDefined()

    const panel = item?.menuContent

    expect(isValidElement<{ breakdown: ContextBreakdown | null }>(panel) && panel.props.breakdown).toBe(agentless)
  })

  it('shows only estimated prompt tokens when neither the window nor a live reading is known', async () => {
    const item = await contextItem({ calls: 0, input: 1_900_000, output: 100_000, total: 2_000_000 })

    expect(item?.label).toBe('~3.2k tok')
    expect(item?.detail).toBeUndefined()
    const content = item?.menuContent
    const panel = render(typeof content === 'function' ? content(vi.fn()) : content)
    expect(panel.container.textContent).toContain('~3.2k tok')
    expect(panel.container.textContent).not.toContain('0% Full')
  })
})

describe('backend statusbar pill when /api/status reports an unknown version', () => {
  const unknownStatus = { version: 'unknown' } as StatusResponse

  const setWaiting = () => {
    $connection.set({ mode: 'remote' } as never)
    $backendUpdateApply.set({
      applying: true,
      command: null,
      error: null,
      log: [],
      message: 'Waiting for active work',
      percent: null,
      stage: 'pull'
    })
    $backendUpdateWait.set({
      ...$backendUpdateWait.get(),
      activeWork: [{ elapsed_s: 120, kind: 'chat', profile: 'default', session_id: 's1', title: 'Release run' }],
      canCancel: true,
      waitingForIdle: true
    })
  }

  it('falls back to backendUpdateStatus.currentVersion on shallow/tagless checkouts', () => {
    act(() => {
      setWaiting()
      $backendUpdateStatus.set({
        behind: 3,
        currentVersion: '0.23.6+10',
        supported: true,
        updateAvailable: true
      })
    })

    const item = renderStatusbarItems(undefined, unknownStatus).statusbarItems.find(
      entry => entry.id === 'version-backend'
    )

    expect(item?.hidden).toBe(false)
    expect(item?.label).toBe('backend v0.23.6+10 · waiting · 1')
  })

  it('falls back to desktopVersion.backendVersion when update check has no version', () => {
    act(() => {
      setWaiting()
      $desktopVersion.set({
        appVersion: '0.23.6',
        backendVersion: 'git.f035e45',
        electronVersion: '40',
        hermesRoot: '/h',
        nodeVersion: '26',
        platform: 'linux'
      })
    })

    const item = renderStatusbarItems(undefined, unknownStatus).statusbarItems.find(
      entry => entry.id === 'version-backend'
    )

    expect(item?.hidden).toBe(false)
    expect(item?.label).toBe('backend vgit.f035e45 · waiting · 1')
  })

  it('keeps the waiting pill visible without a version string when every version source is unknown', () => {
    act(() => {
      setWaiting()
    })

    const item = renderStatusbarItems(undefined, unknownStatus).statusbarItems.find(
      entry => entry.id === 'version-backend'
    )

    expect(item?.hidden).toBe(false)
    expect(item?.label).toBe('Backend · waiting · 1')
  })

  it('keeps an idle unknown-version backend pill hidden when no update is available or running', () => {
    act(() => {
      $connection.set({ mode: 'remote' } as never)
    })

    const item = renderStatusbarItems(undefined, unknownStatus).statusbarItems.find(
      entry => entry.id === 'version-backend'
    )

    expect(item?.hidden).toBe(true)
  })

  it('ignores cached versions from a previous remote gateway while replacement reads are pending', () => {
    act(() => {
      $connection.set({ baseUrl: 'http://gw-a:9119', connectionId: 'gw-a', mode: 'remote' } as never)
      setApiRequestConnection('gw-a')
      $backendUpdateStatus.set({
        behind: 2,
        currentVersion: '0.23.6+10',
        supported: true,
        updateAvailable: true
      })
      $desktopVersion.set({
        appVersion: '0.23.6',
        backendVersion: '0.23.6+10',
        electronVersion: '40',
        hermesRoot: '/h',
        nodeVersion: '26',
        platform: 'linux'
      })
      $backendUpdateApply.set({
        applying: true,
        command: null,
        error: null,
        log: [],
        message: 'Waiting for active work',
        percent: null,
        stage: 'pull'
      })
      $backendUpdateWait.set({
        ...$backendUpdateWait.get(),
        activeWork: [{ elapsed_s: 120, kind: 'chat', profile: 'default', session_id: 's1', title: 'Release run' }],
        canCancel: true,
        waitingForIdle: true
      })
    })

    // Switch to gateway B before its checkBackendUpdates / refreshDesktopVersion resolve.
    act(() => {
      $connection.set({ baseUrl: 'http://gw-b:9119', connectionId: 'gw-b', mode: 'remote' } as never)
      setApiRequestConnection('gw-b')
    })

    const whilePending = renderStatusbarItems(undefined, unknownStatus).statusbarItems.find(
      entry => entry.id === 'version-backend'
    )

    expect(whilePending?.hidden).toBe(false)
    expect(whilePending?.label).toBe('Backend · waiting · 1')
    expect(whilePending?.label).not.toContain('0.23.6+10')

    // Once gateway B's own check resolves, its version populates the fallback.
    act(() => {
      $backendUpdateStatus.set({
        behind: 1,
        currentVersion: '0.24.0+2',
        supported: true,
        updateAvailable: true
      })
    })

    const afterRefresh = renderStatusbarItems(undefined, unknownStatus).statusbarItems.find(
      entry => entry.id === 'version-backend'
    )

    expect(afterRefresh?.hidden).toBe(false)
    expect(afterRefresh?.label).toBe('backend v0.24.0+2 · waiting · 1')
  })
})

describe('OpenRouter credits chip', () => {
  interface CreditsRoute {
    connectionId?: null | string
    legacyLocalPrimary?: boolean
    profile?: string
    provider?: string
    targetProfile?: string
  }

  function mountCreditsRoute(
    requestGateway: GatewayRequest,
    {
      connectionId = 'conn-a',
      legacyLocalPrimary = false,
      profile = 'default',
      provider = 'openrouter',
      targetProfile
    }: CreditsRoute = {}
  ) {
    if (legacyLocalPrimary) {
      setPrimaryGatewayConnectionId('local', 'local', 'default')
      $connection.set({ connectionId: 'local', mode: 'local' } as never)
    }
    setActiveSessionId('rt-openrouter')
    $selectedStoredSessionId.set('stored-openrouter')
    $sessions.set([
      {
        ...(legacyLocalPrimary ? {} : { connection_id: connectionId }),
        id: 'stored-openrouter',
        profile
      }
    ] as never)

    const owner = legacyLocalPrimary
      ? 'default'
      : connectionId
        ? { connectionId, profile, ...(targetProfile ? { targetProfile } : {}) }
        : undefined
    if (targetProfile && connectionId) {
      $sessionTiles.set([
        {
          ownerRoute: { connectionId, profile, targetProfile },
          runtimeId: 'rt-openrouter',
          storedSessionId: 'stored-openrouter'
        }
      ] as never)
      focusPane('stored-openrouter')
    }

    const states = new Map<string, ClientSessionState>([
      [
        'rt-openrouter',
        {
          ...createClientSessionState('stored-openrouter'),
          owner
        }
      ]
    ])
    const stream = renderMessageStream('rt-openrouter', {
      states,
      updateSessionState: (id, updater) => {
        const next = updater(states.get(id) ?? createClientSessionState('stored-openrouter'))
        states.set(id, next)
        publishSessionState(id, next)

        return next
      }
    })
    const view = renderStatusbarItemsResult(undefined, null, requestGateway, 'open')
    const chip = () =>
      view.result.current.statusbarItems.find((entry: StatusbarItem) => entry.id === 'openrouter-credits')
    const emitInfo = (nextProvider: string, revision: number) => {
      act(() => {
        stream.handleEvent({
          type: 'session.info',
          session_id: 'rt-openrouter',
          payload: {
            model: 'vendor/model',
            provider: nextProvider,
            revision,
            running: false,
            stored_session_id: 'stored-openrouter',
            usage: { calls: 1, input: 100, output: 10, total: 110 }
          }
        })
      })
    }

    emitInfo(provider, 1)
    act(() => {
      stream.handleEvent({
        type: 'session.usage',
        session_id: 'rt-openrouter',
        payload: {
          api_calls: 1,
          input_tokens: 100,
          output_tokens: 10,
          provider,
          total_tokens: 110
        }
      })
    })

    const paintProvider = (nextProvider: string) => {
      const current = states.get('rt-openrouter') ?? createClientSessionState('stored-openrouter')
      const next = { ...current, provider: nextProvider }
      states.set('rt-openrouter', next)
      publishSessionState('rt-openrouter', next)
    }

    const setOwner = (nextProfile: string) => {
      const nextOwner = {
        connectionId: connectionId ?? '',
        profile: nextProfile,
        ...(targetProfile ? { targetProfile } : {})
      }
      const current = states.get('rt-openrouter') ?? createClientSessionState('stored-openrouter')
      const next = { ...current, owner: nextOwner }
      states.set('rt-openrouter', next)
      $sessionStates.set({ ...$sessionStates.get(), 'rt-openrouter': next })
      $sessionTiles.set([
        {
          ownerRoute: nextOwner,
          runtimeId: 'rt-openrouter',
          storedSessionId: 'stored-openrouter'
        }
      ] as never)
    }

    return { ...view, chip, emitInfo, paintProvider, setOwner }
  }

  const accountCalls = (requestGateway: ReturnType<typeof vi.fn>) =>
    requestGateway.mock.calls.filter(([method]) => method === 'session.account_usage')

  afterEach(() => {
    vi.useRealTimers()
    setPrimaryGatewayConnectionId(null, null)
    $gatewaySwitching.set(false)
    $sessionStates.set({})
    setActiveSessionId(null)
    $currentUsage.set({ calls: 0, input: 0, output: 0, total: 0 })
    queryClient.clear()
  })

  beforeEach(() => {
    $statusbarHiddenIds.set(['context-usage'])
    queryClient.clear()
  })

  it('uses the real session.info route and shows the structured balance', async () => {
    const requestGateway = vi.fn(() =>
      Promise.resolve({ provider: 'openrouter', credit_balance_usd: 12.34, lines: [], nous_route: false })
    )
    const { chip } = mountCreditsRoute(requestGateway as GatewayRequest)

    await vi.waitFor(() => {
      expect(chip()?.hidden).toBe(false)
      expect(chip()?.label).toBe('OpenRouter · $12.34')
    })
    expect(requestGateway).toHaveBeenCalledWith('session.account_usage', {
      session_id: 'rt-openrouter',
      profile: 'default'
    })
  })

  it('uses a legacy bare-profile owner on the local primary', async () => {
    const requestGateway = vi.fn(() =>
      Promise.resolve({ provider: 'openrouter', credit_balance_usd: 12.34, lines: [], nous_route: false })
    )
    const { chip } = mountCreditsRoute(requestGateway as GatewayRequest, { legacyLocalPrimary: true })

    await vi.waitFor(() => {
      expect(chip()?.hidden).toBe(false)
      expect(chip()?.label).toBe('OpenRouter · $12.34')
    })
    expect(accountCalls(requestGateway)).toHaveLength(1)
  })

  it('refreshes the balance after a turn finishes', async () => {
    const response = (credit_balance_usd: number) => ({
      provider: 'openrouter',
      credit_balance_usd,
      lines: [],
      nous_route: false
    })
    const requestGateway = vi.fn((_method: string) => Promise.resolve(response(12.34)))
    const { chip } = mountCreditsRoute(requestGateway as GatewayRequest)

    await vi.waitFor(() => expect(chip()?.label).toBe('OpenRouter · $12.34'))
    const initialCalls = accountCalls(requestGateway).length
    requestGateway.mockImplementation(() => Promise.resolve(response(10)))
    act(() => $busy.set(true))
    act(() => $busy.set(false))

    await vi.waitFor(() => expect(accountCalls(requestGateway)).toHaveLength(initialCalls + 1))
    await vi.waitFor(() => expect(chip()?.label).toBe('OpenRouter · $10.00'))
  })

  it('refreshes every five minutes while idle', async () => {
    vi.useFakeTimers()
    const requestGateway = vi.fn((_method: string) =>
      Promise.resolve({ provider: 'openrouter', credit_balance_usd: 12.34, lines: [], nous_route: false })
    )
    const { chip } = mountCreditsRoute(requestGateway as GatewayRequest)

    await act(async () => vi.advanceTimersByTimeAsync(0))
    expect(chip()?.label).toBe('OpenRouter · $12.34')
    const initialCalls = accountCalls(requestGateway).length

    await act(async () => vi.advanceTimersByTimeAsync(5 * 60 * 1000))

    expect(accountCalls(requestGateway)).toHaveLength(initialCalls + 1)
  })

  it('does not query account usage on another provider route', async () => {
    const requestGateway = vi.fn((_method: string) =>
      Promise.resolve({ provider: 'anthropic', lines: [], nous_route: false })
    )
    mountCreditsRoute(requestGateway as GatewayRequest, { provider: 'anthropic' })

    await act(async () => Promise.resolve())

    expect(accountCalls(requestGateway)).toHaveLength(0)
  })

  it('fences a deferred optimistic OpenRouter pick until session.info confirms its revision', async () => {
    const pending: Array<(value: SessionAccountUsage) => void> = []
    const requestGateway = vi.fn(
      () =>
        new Promise<SessionAccountUsage>(resolve => {
          pending.push(resolve)
        })
    )
    const { chip, emitInfo, paintProvider } = mountCreditsRoute(requestGateway as GatewayRequest, {
      provider: 'anthropic'
    })
    await act(async () => Promise.resolve())
    expect(accountCalls(requestGateway)).toHaveLength(0)

    // Model selection paints the requested provider before the resident agent accepts it.
    act(() => paintProvider('openrouter'))
    await act(async () => Promise.resolve())

    expect(accountCalls(requestGateway)).toHaveLength(0)
    expect(chip()?.hidden).toBe(true)

    emitInfo('openrouter', 2)

    await vi.waitFor(() => expect(accountCalls(requestGateway)).toHaveLength(1))
    await act(async () =>
      pending[0]({ provider: 'openrouter', credit_balance_usd: 12.34, lines: [], nous_route: false })
    )
    await vi.waitFor(() => expect(chip()?.label).toBe('OpenRouter · $12.34'))
  })

  it('invalidates a same-session balance when profile changes while targetProfile and generations stay fixed', async () => {
    let currentOwner = 'desktop-a'
    const pending: Array<{ owner: string; resolve: (value: SessionAccountUsage) => void }> = []
    const requestGateway = vi.fn(
      () =>
        new Promise<SessionAccountUsage>(resolve => {
          pending.push({ owner: currentOwner, resolve })
        })
    )
    const balance = (credit_balance_usd: number): SessionAccountUsage => ({
      provider: 'openrouter',
      credit_balance_usd,
      lines: [],
      nous_route: false
    })
    const { chip, setOwner } = mountCreditsRoute(requestGateway as GatewayRequest, {
      connectionId: 'c',
      profile: 'desktop-a',
      targetProfile: 'shared'
    })

    await vi.waitFor(() => expect(pending).toHaveLength(1))
    expect(requestGateway).toHaveBeenCalledWith('session.account_usage', {
      session_id: 'rt-openrouter',
      profile: 'shared'
    })
    await act(async () => pending[0].resolve(balance(11.11)))
    await vi.waitFor(() => expect(chip()?.label).toBe('OpenRouter · $11.11'))

    // Keep an old-owner request in flight across the switch as well as a painted old balance.
    act(() => $busy.set(true))
    act(() => $busy.set(false))
    await vi.waitFor(() => expect(pending).toHaveLength(2))
    const generations = [$primaryGatewayGeneration.get(), $runtimeSessionOwnersVersion.get()]

    act(() => {
      currentOwner = 'desktop-b'
      setOwner('desktop-b')
    })

    expect([$primaryGatewayGeneration.get(), $runtimeSessionOwnersVersion.get()]).toEqual(generations)
    expect(chip()?.hidden).toBe(true)
    expect(chip()?.label).toBeUndefined()
    await vi.waitFor(() => expect(pending).toHaveLength(3))

    await act(async () => pending[1].resolve(balance(99.99)))
    expect(chip()?.hidden).toBe(true)
    expect(chip()?.label).toBeUndefined()

    await act(async () => pending[2].resolve(balance(22.22)))
    await vi.waitFor(() => expect(chip()?.label).toBe('OpenRouter · $22.22'))
    expect(pending.map(call => call.owner)).toEqual(['desktop-a', 'desktop-a', 'desktop-b'])
  })

  it('does not let a stale cached catalog override the authoritative session.info provider', async () => {
    queryClient.setQueryData(modelOptionsQueryKey($activeGatewayProfile.get(), 'rt-openrouter'), {
      providers: [],
      provider: 'anthropic'
    })
    const requestGateway = vi.fn((_method: string) =>
      Promise.resolve({ provider: 'openrouter', credit_balance_usd: 12.34, lines: [], nous_route: false })
    )
    const { chip } = mountCreditsRoute(requestGateway as GatewayRequest)

    await vi.waitFor(() => expect(chip()?.label).toBe('OpenRouter · $12.34'))
    expect(accountCalls(requestGateway)).toHaveLength(1)
  })

  it('fails closed for an unknown owner even when usage and a stale catalog name OpenRouter', async () => {
    queryClient.setQueryData(modelOptionsQueryKey($activeGatewayProfile.get(), 'rt-openrouter'), {
      providers: [],
      provider: 'openrouter'
    })
    const requestGateway = vi.fn((_method: string) =>
      Promise.resolve({ provider: 'openrouter', credit_balance_usd: 12.34, lines: [], nous_route: false })
    )
    mountCreditsRoute(requestGateway as GatewayRequest, { connectionId: null })

    await act(async () => Promise.resolve())

    expect(accountCalls(requestGateway)).toHaveLength(0)
  })

  it('fails closed while the gateway owner route is changing', async () => {
    queryClient.setQueryData(modelOptionsQueryKey($activeGatewayProfile.get(), 'rt-openrouter'), {
      providers: [],
      provider: 'openrouter'
    })
    $gatewaySwitching.set(true)
    const requestGateway = vi.fn((_method: string) =>
      Promise.resolve({ provider: 'openrouter', credit_balance_usd: 12.34, lines: [], nous_route: false })
    )
    mountCreditsRoute(requestGateway as GatewayRequest)

    await act(async () => Promise.resolve())

    expect(accountCalls(requestGateway)).toHaveLength(0)
  })

  it('fails closed when the focused owner and the routing owner disagree during a switch', async () => {
    const requestGateway = vi.fn((_method: string) =>
      Promise.resolve({ provider: 'openrouter', credit_balance_usd: 12.34, lines: [], nous_route: false })
    )
    const { chip } = mountCreditsRoute(requestGateway as GatewayRequest)
    await vi.waitFor(() => expect(chip()?.label).toBe('OpenRouter · $12.34'))
    const initialCalls = accountCalls(requestGateway).length

    act(() => {
      $sessions.set([{ connection_id: 'conn-b', id: 'stored-openrouter', profile: 'default' }] as never)
    })

    expect(chip()?.hidden).toBe(true)
    expect(chip()?.label).toBeUndefined()
    expect(accountCalls(requestGateway)).toHaveLength(initialCalls)
  })

  it('invalidates the balance when session.info changes the provider route', async () => {
    queryClient.setQueryData(modelOptionsQueryKey($activeGatewayProfile.get(), 'rt-openrouter'), {
      providers: [],
      provider: 'openrouter'
    })
    const requestGateway = vi.fn((_method: string) =>
      Promise.resolve({ provider: 'openrouter', credit_balance_usd: 12.34, lines: [], nous_route: false })
    )
    const { chip, emitInfo } = mountCreditsRoute(requestGateway as GatewayRequest)
    await vi.waitFor(() => expect(chip()?.label).toBe('OpenRouter · $12.34'))
    const initialCalls = accountCalls(requestGateway).length

    emitInfo('anthropic', 2)

    expect(chip()?.hidden).toBe(true)
    expect(chip()?.label).toBeUndefined()
    expect(accountCalls(requestGateway)).toHaveLength(initialCalls)
  })
})

const EMPTY_USAGE = { calls: 0, input: 0, output: 0, total: 0 }
const SESSION_GAUGE = { id: 'day', label: 'today', resets_at_ms: null, used_bp: 1_000 }
const WINDOW_PLAN: PlanUsage = {
  gauges: [{ label: 'day', left_fraction: 0.58, resets_at_ms: 4_000_000_000_000, scope: 'all', style: 'green', title: 'today' }],
  kind: 'usage_window'
}

function cachedNousModels(planUsage: null | PlanUsage): ModelOptionsResult {
  return { providers: [{ name: 'Nous', plan_usage: planUsage, slug: 'nous' }] } as unknown as ModelOptionsResult
}

function planItem() {
  return renderStatusbarItems().statusbarItems.find(item => item.id === 'plan-usage')
}

function LocationProbe() {
  const location = useLocation()

  return <output data-testid="location">{location.pathname + location.search}</output>
}

describe('plan usage chip', () => {
  const cacheKey = () => modelOptionsQueryKey($activeGatewayProfile.get(), null)

  beforeEach(() => {
    $statusbarHiddenIds.set([])
    setActiveSessionId(null)
    $currentUsage.set(EMPTY_USAGE)
    queryClient.clear()
  })

  afterEach(() => {
    cleanup()
    queryClient.clear()
  })

  it('navigates to Settings Billing when clicked', () => {
    $currentUsage.set({ ...EMPTY_USAGE, plan_gauge: SESSION_GAUGE })
    const item = planItem()!

    expect(item.variant).toBe('action')
    expect(item.to).toBe('/settings?tab=billing')

    render(
      <MemoryRouter initialEntries={['/']}>
        <StatusbarControls items={[item]} />
        <LocationProbe />
      </MemoryRouter>
    )

    fireEvent.click(screen.getByRole('button', { name: /Today 10%/ }))

    expect(screen.getByTestId('location').textContent).toBe('/settings?tab=billing')
  })

  it('falls back to the cached account gauge on a resumed session with no plan_gauge', () => {
    queryClient.setQueryData(cacheKey(), cachedNousModels(WINDOW_PLAN))

    const item = planItem()

    expect(item?.hidden).toBe(false)
    expect(item?.label).toBe('Today 42%')
    expect(item?.toggleLabel).toBe(en.shell.statusbar.togglePlanUsage)
    expect(item?.to).toBe('/settings?tab=billing')
  })

  it("prefers the session's own gauge over the cached account one", () => {
    $currentUsage.set({ ...EMPTY_USAGE, plan_gauge: SESSION_GAUGE })
    queryClient.setQueryData(cacheKey(), cachedNousModels(WINDOW_PLAN))

    expect(planItem()?.label).toBe('Today 10%')
  })

  it('keeps the chip and its menu row off when no gauge is known', () => {
    const item = planItem()

    expect(item?.hidden).toBe(true)
    expect(item?.toggleLabel).toBeUndefined()
  })

  it("reads the focused tile's own owner catalog for the popover allowance, and swaps back with focus", () => {
    const codex = (used: number) =>
      ({
        provider: 'openai-codex',
        providers: [
          { name: 'Nous', plan_usage: WINDOW_PLAN, slug: 'nous' },
          { name: 'OpenAI Codex', slug: 'openai-codex', usage: { windows: [{ label: 'Session', used_percent: used }] } }
        ]
      }) as unknown as ModelOptionsResult

    const local = {
      provider: 'custom:local',
      providers: [
        { is_user_defined: true, name: 'Local', slug: 'custom:local' },
        { name: 'Nous', plan_usage: WINDOW_PLAN, slug: 'nous' }
      ]
    } as unknown as ModelOptionsResult

    // The primary chat runs a local route on the window's connection; its composer keys the catalog by it.
    $connection.set({ connectionId: 'local', mode: 'local' } as never)
    $selectedStoredSessionId.set('primary')
    setActiveSessionId('rt-primary')
    queryClient.setQueryData(modelOptionsQueryKey($activeGatewayProfile.get(), 'rt-primary', 'local'), local)
    // A tile owned by another agent on another gateway: its catalog lives under ITS owner route only.
    $sessionTiles.set([
      {
        ownerRoute: { connectionId: 'gw-b', mode: 'remote', profile: 'work' },
        runtimeId: 'rt-tile',
        storedSessionId: 'tile-b'
      }
    ] as never)
    queryClient.setQueryData(modelOptionsQueryKey($activeGatewayProfile.get(), 'rt-tile'), codex(92))

    const popover = () => {
      const item = renderStatusbarItems().statusbarItems.find(entry => entry.id === 'context-usage')
      const { container, unmount } = render(<>{item?.menuContent as ReactNode}</>)
      const section = container.querySelector('[data-slot="context-allowance"]')?.textContent ?? null
      unmount()

      return section
    }

    // A local route has no allowance; the signed-in Nous plan next to it is not this route's.
    expect(popover()).toBeNull()
    focusPane('tile-b')
    expect(popover()).toBeNull() // No owner result yet; the ambient account cannot stand in.
    queryClient.setQueryData(modelOptionsQueryKey('work', 'rt-tile', 'gw-b'), codex(30))
    expect(popover()).toContain('OpenAI Codex')
    expect(popover()).toContain('30% used')
    focusPane(null)
    expect(popover()).toBeNull()
  })

  it('drops a fallback gauge whose reset has passed', () => {
    queryClient.setQueryData(
      cacheKey(),
      cachedNousModels({
        ...WINDOW_PLAN,
        gauges: [{ label: 'day', left_fraction: 0.58, resets_at_ms: Date.now() - 1_000, scope: 'all', style: 'green' }]
      })
    )

    const item = planItem()

    expect(item?.hidden).toBe(true)
    expect(item?.toggleLabel).toBeUndefined()
  })
})
