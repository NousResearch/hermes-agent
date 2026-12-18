import { createHash, webcrypto } from 'node:crypto'
import { MessageChannel } from 'node:worker_threads'

import { LOCAL_CONNECTION_ID } from '@hermes/shared'
import { act, renderHook } from '@testing-library/react'
import { afterEach, beforeAll, beforeEach, expect, it, vi } from 'vitest'

import { paneMirror } from '@/app/chat/pane-mirror'
import { sessionRoute, syncWorkspaceRoute } from '@/app/routes'
import { group } from '@/components/pane-shell/tree/model'
import * as tree from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
import {
  bindBrowserNotificationAdmission,
  takeBrowserNotificationTurn,
  trackBrowserNotificationTurn
} from '@/lib/browser-notification-turns'
import { $composerDraft, setComposerDraft } from '@/store/composer'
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
  window.history.replaceState(null, '', '/')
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
  $connection.set(null)
  setComposerDraft('')
  window.document.documentElement.removeAttribute('data-hermes-desktop-host')
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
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

it('queues requestSessionResume with the captured notification owner when opening into a blank main draft', () => {
  let fire!: (id: string, owner?: { connectionId?: null | string; profile?: null | string }) => void
  window.hermesDesktop = {
    onFocusSession: callback => {
      fire = callback

      return () => undefined
    }
  } as Window['hermesDesktop']
  const navigate = vi.fn()
  $selectedStoredSessionId.set(null)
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
    _resetSessionOwnerHintsForTests({ storage: true })
    $sessionResumeRequest.set(null)
    $connection.set(null)
  }
})
const scenarios = ['authorized', 'wrong profile', 'expired', 'not the admitting document', 'stale at activation',
  'expired commit', 'listener removed']

it.each(scenarios)(
  'handles a Web Push offer at the live renderer boundary (%s)',
  async scenario => {
    const serviceWorker = new EventTarget()
    const sourceUrl = new URL('/hermes-notifications-sw.js', window.location.origin).href

    class WorkerSource {
      scriptURL = sourceUrl
    }
    vi.stubGlobal('navigator', { serviceWorker })
    vi.stubGlobal('ServiceWorker', WorkerSource)
    vi.stubGlobal('isSecureContext', true)
    vi.stubGlobal('PushManager', class {})
    vi.stubGlobal('crypto', webcrypto)
    vi.stubGlobal('__HERMES_AUTH_REQUIRED__', true)
    vi.stubGlobal('__HERMES_UI_SURFACE__', 'webapp')
    window.document.documentElement.dataset.hermesDesktopHost = 'browser'
    vi.spyOn(window.document, 'visibilityState', 'get').mockReturnValue('hidden')
    window.localStorage.setItem('hermes:web-push-installation:', 'b'.repeat(64))
    Reflect.deleteProperty(window, 'hermesDesktop')
    const prior = { connectionId: LOCAL_CONNECTION_ID, profile: 'work' } as NonNullable<ReturnType<typeof $connection.get>>
    $connection.set(prior)

    const fetch = vi.fn().mockResolvedValue(scenario === 'expired'
      ? new Response(null, { status: 401 })
      : new Response(JSON.stringify({ allowed: true })))

    vi.stubGlobal('fetch', fetch)
    const navigate = vi.fn()
    const draft = 'Unsent text in another conversation'
    setComposerDraft(draft)

    const admission = (scenarios.indexOf(scenario) + 1).toString().repeat(32)

    if (scenario !== 'not the admitting document') {
      trackBrowserNotificationTurn('notification-submit')

      if (scenario !== 'authorized') { bindBrowserNotificationAdmission('notification-submit', admission) }

      expect(takeBrowserNotificationTurn('notification-submit', admission)).toBe('notification-submit')
    }

    const { unmount } = renderHook(() =>
      useDesktopIntegrations({
        activeProfile: 'work',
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

    const { port1, port2 } = new MessageChannel()
    let response: unknown
    let settled = false

    port1.on('message', (data: unknown) => { response = data })
    port1.on('close', () => { settled = true })

    try {
      const deadline = Date.now() + 950
      const commitBy = deadline + 1000
      act(() => serviceWorker.dispatchEvent(Object.assign(new Event('message'), {
        source: new WorkerSource(),
        ports: [port2],
        data: { type: 'hermes:prepare-push-click', version: 2, deadline, commitBy, proof: createHash('sha256').update(admission).digest('hex'),
          profile: scenario === 'wrong profile' ? 'other' : 'work', session: 'old-chat' }
      })))
      const canCommit = ['authorized', 'stale at activation', 'expired commit', 'listener removed'].includes(scenario)
      await vi.waitFor(() => expect(response).toEqual(canCommit ? { ready: true, version: 2, id: admission } : { ready: false }), { timeout: 850 })
      expect($sessionTiles.get()).toHaveLength(0)

      if (scenario === 'stale at activation') { $connection.set({ ...prior, profile: 'other' }) }

      if (scenario === 'expired commit') { vi.spyOn(Date, 'now').mockReturnValue(commitBy + 1) }

      if (scenario === 'listener removed') { unmount() }

      if (canCommit) {
        port1.postMessage({ open: true })
        await vi.waitFor(() => expect(response).toEqual({ outcome: scenario === 'authorized' ? 'applied' : 'rejected' }))
        await vi.waitFor(() => expect(settled).toBe(true))
      }

      if (scenario === 'authorized') {
        await vi.waitFor(() => expect(tree.isPaneVisible('session-tile:old-chat')).toBe(true))
        expect($sessionTiles.get()[0]?.ownerRoute).toEqual({ connectionId: LOCAL_CONNECTION_ID, mode: 'local', profile: 'work' })
        // Main's route is not replaced: the only navigation is the state-only visit entry on the current route.
        expect(navigate).toHaveBeenCalledTimes(1)
        const [to, options] = navigate.mock.calls[0] as [string, { state?: Record<string, unknown> }]
        expect(to).not.toContain('old-chat')
        expect(options?.state?.hermesSessionVisit).toMatchObject({
          scope: { ownerRoute: { connectionId: LOCAL_CONNECTION_ID, mode: 'local', profile: 'work' } },
          sessionId: 'old-chat'
        })
      } else {
        expect($sessionTiles.get()).toHaveLength(0)
        expect(navigate).not.toHaveBeenCalled()
      }

      expect(window.history.state).toBeNull()
      expect($selectedStoredSessionId.get()).toBe('main-chat')
      expect($composerDraft.get()).toBe(draft)

      if (scenario === 'wrong profile' || scenario === 'not the admitting document') {
        expect(fetch).not.toHaveBeenCalled()
      } else {
        expect(fetch).toHaveBeenCalledWith(expect.objectContaining({ pathname: '/api/webapp/web-push/open', search: '?profile=work' }),
          expect.objectContaining({ redirect: 'error', credentials: 'same-origin' }))
      }
    } finally {
      port1.close()
      port2.close()
      unmount()
    }
  }
)
