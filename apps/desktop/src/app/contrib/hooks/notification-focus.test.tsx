import { act, renderHook } from '@testing-library/react'
import { afterEach, beforeAll, beforeEach, expect, it, vi } from 'vitest'

import { paneMirror } from '@/app/chat/pane-mirror'
import { sessionRoute, syncWorkspaceRoute } from '@/app/routes'
import { group } from '@/components/pane-shell/tree/model'
import * as tree from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
import {
  $activeSessionId,
  $connection,
  $selectedStoredSessionId,
  $sessionResumeRequest,
  _resetSessionOwnerHintsForTests,
  setSessionOwnerHint,
  setSessions
} from '@/store/session'
import {
  $sessionTiles,
  clearAllSessionStates,
  closeSessionTile,
  discardSessionTile,
  openSessionTile,
  patchSessionTile,
  recordSessionEventScope
} from '@/store/session-states'
import { setSessionTabsEnabled } from '@/store/session-tabs'
import { $portalPreferred, setPortalPreferred } from '@/store/shell-variant'

import { useDesktopIntegrations } from './use-desktop-integrations'

const originalBridge = window.hermesDesktop

beforeAll(() => {
  const dispose = registry.register({
    area: 'panes',
    data: { placement: 'main', uncloseable: true },
    id: 'workspace',
    render: () => null,
    title: 'Chat'
  })

  tree.watchContributedPanes()
  paneMirror({
    source: $sessionTiles,
    key: tile => tile.storedSessionId,
    prefix: 'session-tile',
    dir: () => 'center',
    minWidth: '20rem',
    title: id => id,
    render: () => null,
    close: closeSessionTile
  })()

  return dispose
})

beforeEach(() => {
  window.localStorage.clear()
  tree.declareDefaultTree(group(['workspace'], { active: 'workspace', id: 'main' }))
  tree.$layoutTree.set(group(['workspace'], { active: 'workspace', id: 'main' }))
  $selectedStoredSessionId.set('main-chat')
  syncWorkspaceRoute('/main-chat')
})

afterEach(() => {
  for (const tile of $sessionTiles.get()) {
    discardSessionTile(tile.storedSessionId)
  }

  $selectedStoredSessionId.set(null)
  window.hermesDesktop = originalBridge
  syncWorkspaceRoute('/')
})

it('a native click reveals the existing remote Bot tab without changing its owner or duplicating main', () => {
  let fire!: (id: string) => void
  window.hermesDesktop = {
    onFocusSession: callback => {
      fire = callback

      return () => undefined
    }
  } as Window['hermesDesktop']
  const navigate = vi.fn()
  renderHook(() =>
    useDesktopIntegrations({
      activeProfile: 'default',
      chatOpen: false,
      hasPreview: false,
      locationPathname: '/settings',
      navigate,
      profileReady: false,
      refreshSessions: vi.fn(),
      resumeLastSession: false,
      resumeExhaustedSessionId: null,
      routedSessionId: null,
      runtimeIdByStoredSessionId: { current: new Map() },
      sessions: []
    })
  )

  const scope = {
    ownerRoute: { connectionId: 'remote-writer', profile: 'writer', mode: 'remote' as const },
    workspaceMode: 'bots' as const,
    workspaceOwnerKey: 'remote-writer::writer',
    workspaceTabTitle: 'Bot Chat'
  }

  openSessionTile('bot-chat', 'center', 'workspace', undefined, scope)
  patchSessionTile('bot-chat', { runtimeId: 'bot-runtime' })
  tree.revealTreePane('workspace')
  const before = $sessionTiles.get()

  act(() => fire('bot-runtime'))

  expect(tree.isPaneVisible('session-tile:bot-chat')).toBe(true)
  expect($sessionTiles.get()).toEqual(before)
  expect($selectedStoredSessionId.get()).toBe('main-chat')
  // Close the overlay without navigating main onto the tile's conversation.
  expect(navigate).toHaveBeenCalledWith(sessionRoute('main-chat'), { replace: true })
})

it.each([true, false])(
  'opens a validated Mini pop-out without touching or clobbering a colliding Hub tile (portal=%s)',
  async portal => {
    let fire!: (id: string, owner?: { connectionId?: null | string; profile?: null | string }) => void
    const openSessionWindow = vi.fn().mockResolvedValue({ ok: true })
    const bridge: Partial<Window['hermesDesktop']> = {
      onFocusSession: callback => {
        fire = callback

        return () => undefined
      },
      openSessionWindow
    }
    window.hermesDesktop = bridge as Window['hermesDesktop']
    const navigate = vi.fn()
    const prevPortal = $portalPreferred.get()
    setPortalPreferred(portal)

    try {
      renderHook(() =>
        useDesktopIntegrations({
          activeProfile: 'default',
          chatOpen: true,
          hasPreview: false,
          locationPathname: '/main-chat',
          navigate,
          profileReady: true,
          refreshSessions: vi.fn(),
          resumeLastSession: false,
          resumeExhaustedSessionId: null,
          routedSessionId: 'main-chat',
          runtimeIdByStoredSessionId: { current: new Map() },
          sessions: []
        })
      )

      openSessionTile('shared-chat', 'center', 'workspace', undefined, {
        ownerRoute: { connectionId: 'local', mode: 'local', profile: 'default' },
        workspaceMode: 'sessions'
      })
      tree.revealTreePane('workspace')
      expect(tree.isPaneVisible('session-tile:shared-chat')).toBe(false)

      await act(async () => {
        fire('shared-chat', { connectionId: 'mini', profile: 'default' })
        await Promise.resolve()
        await Promise.resolve()
      })

      // Hub tile stays untouched (hidden and still owned by Hub), and Mini opens via pop-out.
      expect(tree.isPaneVisible('session-tile:shared-chat')).toBe(false)
      expect($sessionTiles.get().find(tile => tile.storedSessionId === 'shared-chat')?.ownerRoute).toEqual({
        connectionId: 'local',
        mode: 'local',
        profile: 'default'
      })
      expect(openSessionWindow).toHaveBeenCalledWith('shared-chat', {
        connectionId: 'mini',
        profile: 'default',
        watch: undefined
      })

      // A matching Hub notification still focuses the Hub tile directly.
      act(() => fire('shared-chat', { connectionId: 'local', profile: 'default' }))
      expect(tree.isPaneVisible('session-tile:shared-chat')).toBe(true)
    } finally {
      setPortalPreferred(prevPortal)
    }
  }
)

it('uses runtimeSessionOwner on an ownerless tile before falling back to ambient $connection', async () => {
  let fire!: (id: string, owner?: { connectionId?: null | string; profile?: null | string }) => void
  const openSessionWindow = vi.fn().mockResolvedValue({ ok: true })
  const bridge: Partial<Window['hermesDesktop']> = {
    onFocusSession: callback => {
      fire = callback

      return () => undefined
    },
    openSessionWindow
  }
  window.hermesDesktop = bridge as Window['hermesDesktop']
  $connection.set({ connectionId: 'local', mode: 'remote', profile: 'default' } as never)

  try {
    renderHook(() =>
      useDesktopIntegrations({
        activeProfile: 'default',
        chatOpen: true,
        hasPreview: false,
        locationPathname: '/main-chat',
        navigate: vi.fn(),
        profileReady: true,
        refreshSessions: vi.fn(),
        resumeLastSession: false,
        resumeExhaustedSessionId: null,
        routedSessionId: 'main-chat',
        runtimeIdByStoredSessionId: { current: new Map() },
        sessions: []
      })
    )

    // Tile has no explicit ownerRoute, only a runtime bound to Mini while Hub is foreground.
    openSessionTile('shared-chat', 'center', 'workspace', undefined, { workspaceMode: 'sessions' })
    patchSessionTile('shared-chat', { runtimeId: 'mini-rt' })
    recordSessionEventScope({ connectionId: 'mini', profile: 'default', session_id: 'mini-rt' })
    tree.revealTreePane('workspace')
    expect(tree.isPaneVisible('session-tile:shared-chat')).toBe(false)

    await act(async () => {
      fire('shared-chat', { connectionId: 'local', profile: 'default' })
      await Promise.resolve()
      await Promise.resolve()
    })

    expect(tree.isPaneVisible('session-tile:shared-chat')).toBe(false)
    expect(openSessionWindow).toHaveBeenCalledWith('shared-chat', {
      connectionId: 'local',
      profile: 'default',
      watch: undefined
    })
  } finally {
    clearAllSessionStates()
    $connection.set(null)
  }
})

it('detects a colliding Hub tile via compression lineage aliases so Mini notifications pop out separately', async () => {
  let fire!: (id: string, owner?: { connectionId?: null | string; profile?: null | string }) => void
  const openSessionWindow = vi.fn().mockResolvedValue({ ok: true })
  const bridge: Partial<Window['hermesDesktop']> = {
    onFocusSession: callback => {
      fire = callback

      return () => undefined
    },
    openSessionWindow
  }
  window.hermesDesktop = bridge as Window['hermesDesktop']
  setSessions([
    {
      _lineage_ids: ['hub-old-tip', 'shared-tip'],
      _lineage_root_id: 'hub-old-tip',
      id: 'shared-tip',
      profile: 'default',
      source: 'desktop'
    } as never
  ])

  try {
    renderHook(() =>
      useDesktopIntegrations({
        activeProfile: 'default',
        chatOpen: true,
        hasPreview: false,
        locationPathname: '/main-chat',
        navigate: vi.fn(),
        profileReady: true,
        refreshSessions: vi.fn(),
        resumeLastSession: false,
        resumeExhaustedSessionId: null,
        routedSessionId: 'main-chat',
        runtimeIdByStoredSessionId: { current: new Map() },
        sessions: []
      })
    )

    openSessionTile('hub-old-tip', 'center', 'workspace', undefined, {
      ownerRoute: { connectionId: 'local', mode: 'local', profile: 'default' },
      workspaceMode: 'sessions'
    })
    tree.revealTreePane('workspace')
    expect(tree.isPaneVisible('session-tile:hub-old-tip')).toBe(false)

    await act(async () => {
      fire('shared-tip', { connectionId: 'mini', profile: 'default' })
      await Promise.resolve()
      await Promise.resolve()
    })

    expect(tree.isPaneVisible('session-tile:hub-old-tip')).toBe(false)
    expect(openSessionWindow).toHaveBeenCalledWith('shared-tip', {
      connectionId: 'mini',
      profile: 'default',
      watch: undefined
    })
  } finally {
    setSessions([])
  }
})

it('pops out Mini when an earlier Hub tile becomes the first lineage alias match ahead of an open Mini tile', async () => {
  let fire!: (id: string, owner?: { connectionId?: null | string; profile?: null | string }) => void
  const openSessionWindow = vi.fn().mockResolvedValue({ ok: true })
  const bridge: Partial<Window['hermesDesktop']> = {
    onFocusSession: callback => {
      fire = callback

      return () => undefined
    },
    openSessionWindow
  }
  window.hermesDesktop = bridge as Window['hermesDesktop']

  try {
    renderHook(() =>
      useDesktopIntegrations({
        activeProfile: 'default',
        chatOpen: true,
        hasPreview: false,
        locationPathname: '/main-chat',
        navigate: vi.fn(),
        profileReady: true,
        refreshSessions: vi.fn(),
        resumeLastSession: false,
        resumeExhaustedSessionId: null,
        routedSessionId: 'main-chat',
        runtimeIdByStoredSessionId: { current: new Map() },
        sessions: []
      })
    )

    // Both tiles open before a compression refresh aliases their stored ids.
    openSessionTile('hub-old-tip', 'center', 'workspace', undefined, {
      ownerRoute: { connectionId: 'local', mode: 'local', profile: 'default' },
      workspaceMode: 'sessions'
    })
    openSessionTile('shared-tip', 'center', 'workspace', undefined, {
      ownerRoute: { connectionId: 'mini', mode: 'remote', profile: 'default' },
      workspaceMode: 'sessions'
    })
    tree.revealTreePane('workspace')
    setSessions([
      {
        _lineage_ids: ['hub-old-tip', 'shared-tip'],
        _lineage_root_id: 'hub-old-tip',
        id: 'shared-tip',
        profile: 'default',
        source: 'desktop'
      } as never
    ])

    await act(async () => {
      fire('shared-tip', { connectionId: 'mini', profile: 'default' })
      await Promise.resolve()
      await Promise.resolve()
    })

    // focusOpenSession would reveal the first alias match (Hub), so we must pop out Mini instead.
    expect(tree.isPaneVisible('session-tile:hub-old-tip')).toBe(false)
    expect(openSessionWindow).toHaveBeenCalledWith('shared-tip', {
      connectionId: 'mini',
      profile: 'default',
      watch: undefined
    })
  } finally {
    setSessions([])
  }
})

it.each([true, false])('keeps the notification owner when opening in main (tabs enabled: %s)', tabsEnabled => {
  let fire!: (id: string, owner?: { connectionId?: null | string; profile?: null | string }) => void
  window.hermesDesktop = {
    onFocusSession: callback => {
      fire = callback

      return () => undefined
    }
  } as Window['hermesDesktop']
  const navigate = vi.fn()
  setSessionTabsEnabled(tabsEnabled)
  $selectedStoredSessionId.set(tabsEnabled ? null : 'main-chat')
  $activeSessionId.set(null)
  $sessionResumeRequest.set(null)
  $connection.set({ connectionId: 'local', mode: 'remote', profile: 'default' } as never)
  setSessionOwnerHint('shared-chat', { connectionId: 'local', mode: 'local', profile: 'default' })

  try {
    renderHook(() =>
      useDesktopIntegrations({
        activeProfile: 'default',
        chatOpen: true,
        hasPreview: false,
        locationPathname: '/',
        navigate,
        profileReady: true,
        refreshSessions: vi.fn(),
        resumeLastSession: false,
        resumeExhaustedSessionId: null,
        routedSessionId: null,
        runtimeIdByStoredSessionId: { current: new Map() },
        sessions: []
      })
    )

    act(() => fire('shared-chat', { connectionId: 'mini', profile: 'research' }))

    expect(navigate).toHaveBeenCalledWith(sessionRoute('shared-chat', { connectionId: 'mini', profile: 'research' }))
    expect($sessionResumeRequest.get()).toMatchObject({
      ownerRoute: { connectionId: 'mini', profile: 'research' },
      sessionId: 'shared-chat'
    })
  } finally {
    setSessionTabsEnabled(true)
    _resetSessionOwnerHintsForTests({ storage: true })
    $sessionResumeRequest.set(null)
    $connection.set(null)
  }
})
