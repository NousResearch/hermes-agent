// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { ackComposerInsert } from '@/app/chat/composer/focus'
import { registry } from '@/contrib/registry'
import { createClientSessionState } from '@/lib/chat-runtime'
import { host } from '@/sdk'
import { $selectedStoredSessionId, setActiveSessionId, setAwaitingResponse, setBusy } from '@/store/session'
import { clearAllSessionStates, publishSessionState } from '@/store/session-states'

// The warm path must route through the guarded prewarm resolver (hover dwell,
// per-profile throttle), not dial the gateway directly: mocking the store's
// dialers lets the tests observe the ONLY side effect that matters — whether
// openGatewayForProfile was dialed.
const warmMocks = vi.hoisted(() => ({
  completeMcpDesktopOAuth: vi.fn(async () => ({ ok: true, tools: [] })),
  openGatewayForAgent: vi.fn(async (_connectionId: null | string, _profile: string) => undefined),
  openGatewayForProfile: vi.fn(async (_profile: string) => undefined),
  requestGatewayForAgent: vi.fn(async () => ({ ok: true }))
}))

vi.mock('@/lib/mcp-dashboard-oauth', async importOriginal => ({
  ...((await importOriginal()) as Record<string, unknown>),
  completeMcpDesktopOAuth: warmMocks.completeMcpDesktopOAuth
}))

vi.mock('@/store/gateway', async importOriginal => ({
  ...((await importOriginal()) as Record<string, unknown>),
  openGatewayForAgent: warmMocks.openGatewayForAgent,
  openGatewayForProfile: warmMocks.openGatewayForProfile,
  requestGatewayForAgent: warmMocks.requestGatewayForAgent
}))

// host.sessions.startDrag delegates to the app's own pointer drag; observe the
// payload it resolves without running the drag machinery.
const dragMocks = vi.hoisted(() => ({ startSessionDrag: vi.fn() }))

vi.mock('@/app/chat/session-drag', async importOriginal => ({
  ...((await importOriginal()) as Record<string, unknown>),
  startSessionDrag: dragMocks.startSessionDrag
}))

describe('host.warmProfile routing contract', () => {
  beforeEach(() => {
    warmMocks.openGatewayForProfile.mockClear()
    warmMocks.openGatewayForAgent.mockClear()
  })

  it('dials the profile through the guarded prewarm path', () => {
    host.warmProfile('warm-free-slot')

    expect(warmMocks.openGatewayForProfile).toHaveBeenCalledWith('warm-free-slot')
  })

  it('ignores an empty profile name', () => {
    host.warmProfile('   ')

    expect(warmMocks.openGatewayForProfile).not.toHaveBeenCalled()
  })
})

describe('host.completeMcpOAuth', () => {
  it('ignores a catalog preset instead of adding the server from the retired MCP catalog', async () => {
    warmMocks.completeMcpDesktopOAuth.mockClear()
    warmMocks.requestGatewayForAgent.mockClear()

    await expect(
      host.completeMcpOAuth({
        catalogPreset: 'linear',
        profile: { connectionId: 'studio', profile: 'p' },
        serverName: 'linear'
      })
    ).resolves.toEqual({ ok: true, tools: [] })

    expect(warmMocks.completeMcpDesktopOAuth).toHaveBeenCalledWith(
      expect.objectContaining({
        profile: expect.objectContaining({ connectionId: 'studio', profile: 'p' }),
        serverName: 'linear'
      })
    )
    expect(warmMocks.requestGatewayForAgent).not.toHaveBeenCalled()
  })

  it('routes browser-hosted calls through the gateway REST flow with connectionId and profile intact', async () => {
    const originalDesktop = (window as unknown as { hermesDesktop?: Window['hermesDesktop'] }).hermesDesktop
    const callbackUrl = 'https://studio.example/api/mcp/oauth/callback/linear'
    const authUrl = `https://idp.example/authorize?state=s1&redirect_uri=${encodeURIComponent(callbackUrl)}`
    const popup = { closed: false, close: vi.fn(), location: { href: '' }, opener: {} as unknown }
    const open = vi.spyOn(window, 'open').mockReturnValue(popup as unknown as Window)
    const api = vi.fn(async (request: { method?: string; path: string }) => {
      if (request.method === 'POST') {
        return {
          authorization_url: authUrl,
          error: null,
          flow_id: 'sdk-f1',
          server_name: 'linear',
          status: 'authorization_required'
        }
      }

      return {
        authorization_url: authUrl,
        error: null,
        flow_id: 'sdk-f1',
        server_name: 'linear',
        status: 'approved',
        tools: []
      }
    })

    warmMocks.completeMcpDesktopOAuth.mockClear()
    document.documentElement.dataset.hermesDesktopHost = 'browser'
    ;(window as unknown as { hermesDesktop?: unknown }).hermesDesktop = {
      api,
      connections: {
        list: vi.fn(async () => ({
          connections: [{ id: 'studio', kind: 'remote', label: 'Studio', url: 'https://studio.example' }],
          primary: 'local',
          secureTokenStorage: true,
          version: 2
        }))
      },
      openExternal: vi.fn(async () => {})
    }

    try {
      await expect(
        host.completeMcpOAuth({
          profile: { connectionId: 'studio', profile: 'p' },
          serverName: 'linear',
          sleep: async () => {}
        })
      ).resolves.toMatchObject({ flow_id: 'sdk-f1', status: 'approved' })

      expect(warmMocks.completeMcpDesktopOAuth).not.toHaveBeenCalled()
      expect(api).toHaveBeenNthCalledWith(
        1,
        expect.objectContaining({
          connectionId: 'studio',
          method: 'POST',
          path: '/api/mcp/servers/linear/auth',
          profile: 'p'
        })
      )
      expect(popup.location.href).toBe(authUrl)
    } finally {
      delete document.documentElement.dataset.hermesDesktopHost
      ;(window as unknown as { hermesDesktop?: Window['hermesDesktop'] }).hermesDesktop = originalDesktop
      open.mockRestore()
    }
  })
})

describe('host.state turn flags', () => {
  afterEach(() => {
    setActiveSessionId(null)
    setBusy(false)
    setAwaitingResponse(false)
    clearAllSessionStates()
  })

  it('uses the draft atoms when there is no runtime session', () => {
    expect(host.state.busy.get()).toBe(false)
    expect(host.state.awaitingResponse.get()).toBe(false)

    setBusy(true)
    setAwaitingResponse(true)

    expect(host.state.busy.get()).toBe(true)
    expect(host.state.awaitingResponse.get()).toBe(true)
  })

  it('reads the focused session slice once a runtime exists', () => {
    setBusy(false)
    setAwaitingResponse(false)
    setActiveSessionId('rt-focus')
    publishSessionState('rt-focus', {
      ...createClientSessionState('stored-focus'),
      awaitingResponse: true,
      busy: true
    })

    expect(host.state.busy.get()).toBe(true)
    expect(host.state.awaitingResponse.get()).toBe(true)

    publishSessionState('rt-focus', {
      ...createClientSessionState('stored-focus'),
      awaitingResponse: false,
      busy: true
    })

    expect(host.state.busy.get()).toBe(true)
    expect(host.state.awaitingResponse.get()).toBe(false)
  })

  it('notifies busyBySession subscribers only when a busy flag flips, not per streamed delta', () => {
    const state = { ...createClientSessionState('stored-stream'), busy: true }
    publishSessionState('rt-stream', state)

    const seen: Array<Record<string, boolean>> = []
    const stop = host.state.busyBySession.listen(map => void seen.push(map))

    // A streaming turn republishes the session state per message delta.
    for (let i = 0; i < 25; i += 1) {
      publishSessionState('rt-stream', { ...state, awaitingResponse: i % 2 === 0 })
    }

    expect(seen).toHaveLength(0)

    publishSessionState('rt-stream', { ...state, busy: false })
    stop()

    expect(seen).toEqual([{ 'rt-stream': false }])
  })

  it('does not pick up a background session', () => {
    setActiveSessionId('rt-focus')
    publishSessionState('rt-focus', createClientSessionState('stored-focus'))
    publishSessionState('rt-bg', {
      ...createClientSessionState('stored-bg'),
      awaitingResponse: true,
      busy: true
    })

    expect(host.state.busy.get()).toBe(false)
    expect(host.state.awaitingResponse.get()).toBe(false)
  })

  it('follows a focused session tile, not the primary', async () => {
    const tree = await import('@/components/pane-shell/tree/store')
    const model = await import('@/components/pane-shell/tree/model')
    const { registry } = await import('@/contrib/registry')
    const { $sessionTiles } = await import('@/store/session-states')

    // A second chat zone holding a session tile, next to the main workspace.
    for (const id of ['workspace', 'session-tile:tile-a']) {
      registry.register({
        area: 'panes',
        data: id === 'workspace' ? { placement: 'main', uncloseable: true } : { placement: 'main' },
        id,
        render: () => null,
        title: id
      })
    }

    tree.declareDefaultTree(
      model.split('row', [
        model.group(['workspace'], { active: 'workspace', id: 'grp-main' }),
        model.group(['session-tile:tile-a'], { active: 'session-tile:tile-a', id: 'grp-side' })
      ])
    )

    // Primary chat is idle; the tile's session is mid-turn.
    setActiveSessionId('rt-primary')
    publishSessionState('rt-primary', createClientSessionState('stored-primary'))
    $sessionTiles.set([{ runtimeId: 'rt-tile-a', storedSessionId: 'tile-a' }])
    publishSessionState('rt-tile-a', {
      ...createClientSessionState('tile-a'),
      awaitingResponse: true,
      busy: true
    })

    // Focusing the tile zone moves the flags onto the tile's session…
    tree.noteActiveTreeGroup('grp-side')
    expect(host.state.busy.get()).toBe(true)
    expect(host.state.awaitingResponse.get()).toBe(true)

    // …and homing back to the workspace returns to the (idle) primary.
    tree.noteActiveTreeGroup('grp-main')
    expect(host.state.busy.get()).toBe(false)
    expect(host.state.awaitingResponse.get()).toBe(false)

    $sessionTiles.set([])
  })
})

describe('host.connections', () => {
  const desktopWindow = window as unknown as { hermesDesktop?: Window['hermesDesktop'] }
  const originalDesktop = desktopWindow.hermesDesktop

  const connection = (id: string, label: string) => ({
    id,
    kind: 'remote' as const,
    label,
    tokenPreview: null,
    tokenSet: true,
    url: `https://${id}.example`
  })

  const stubBridge = (list: () => Promise<unknown>) => {
    desktopWindow.hermesDesktop = {
      ...originalDesktop,
      connections: { list }
    } as unknown as Window['hermesDesktop']
  }

  afterEach(() => {
    desktopWindow.hermesDesktop = originalDesktop
  })

  it('returns the registry rows, not the envelope that carries them (#89823)', async () => {
    stubBridge(async () => ({
      connections: [connection('local', 'This Mac'), connection('homelab', 'Homelab')],
      primary: 'local',
      secureTokenStorage: true,
      version: 2
    }))

    const connections = await host.connections()

    expect(Array.isArray(connections)).toBe(true)
    expect(connections.map(entry => entry.id)).toEqual(['local', 'homelab'])
    expect(connections[1]).toMatchObject({ kind: 'remote', label: 'Homelab', url: 'https://homelab.example' })
  })

  it('leaves a tool-only SSH machine out of the plugin connection list', async () => {
    stubBridge(async () => ({
      connections: [
        connection('local', 'This Mac'),
        {
          agentExec: true,
          agentToolsOnly: true,
          host: 'hass.lan',
          id: 'hass',
          kind: 'ssh',
          label: 'Hass',
          tokenPreview: null,
          tokenSet: false
        }
      ],
      primary: 'local',
      secureTokenStorage: true,
      version: 2
    }))

    expect((await host.connections()).map(entry => entry.id)).toEqual(['local'])
  })

  it('folds the envelope-level primary id down onto the row that owns it', async () => {
    stubBridge(async () => ({
      connections: [connection('local', 'This Mac'), connection('homelab', 'Homelab')],
      primary: 'homelab',
      secureTokenStorage: true,
      version: 2
    }))

    expect((await host.connections()).map(entry => [entry.id, entry.primary])).toEqual([
      ['local', false],
      ['homelab', true]
    ])
  })

  it('reads as a single-source desktop when the payload carries no rows', async () => {
    stubBridge(async () => ({ primary: '', secureTokenStorage: true, version: 1 }))

    await expect(host.connections()).resolves.toEqual([])
  })

  it('still rejects on a Desktop build without the connection registry', async () => {
    desktopWindow.hermesDesktop = undefined

    await expect(host.connections()).rejects.toThrow('This Desktop build has no connection registry')
  })
})

describe('host workspace scope', () => {
  afterEach(async () => {
    host.setWorkspaceScope('sessions')
    const tree = await import('@/components/pane-shell/tree/store')
    tree.$newSessionTabAction.set(null)
    tree.removeTreePane('plugin-workspace:scope-test')
  })

  it('uses the shared tab action for an exact Bot owner without moving Sessions', async () => {
    const tree = await import('@/components/pane-shell/tree/store')
    const { $workspaceNewSessionTarget } = await import('@/components/pane-shell/workspace-scope')
    const opened: string[] = []

    const route = {
      connectionId: 'connection-b',
      mode: 'remote' as const,
      profile: 'writer',
      targetProfile: 'writer'
    }

    tree.$newSessionTabAction.set(() => opened.push('tab'))
    host.newChat(route, { workspaceMode: 'bots', workspaceOwnerKey: 'bot:connection-b::writer' })

    expect(opened).toEqual(['tab'])
    expect($workspaceNewSessionTarget.get()).toEqual({ kind: 'route', route })
  })
})

describe('host.composer draft facade', () => {
  afterEach(() => {
    setActiveSessionId(null)
    $selectedStoredSessionId.set(null)
    clearAllSessionStates()
  })

  it('routes insertText and focus by address: tile for a session, resolved-active for null', async () => {
    const seen: string[] = []

    const onInsert = (event: Event) => {
      const { mode, target, token } = (event as CustomEvent).detail

      seen.push(`insert:${mode}:${target}`)
      // A mounted surface acknowledges the insert like the real composer does.
      ackComposerInsert(token, true)
    }

    const onFocus = (event: Event) => seen.push(`focus:${(event as CustomEvent<{ target: string }>).detail.target}`)

    window.addEventListener('hermes:composer-insert', onInsert)
    window.addEventListener('hermes:composer-focus', onFocus)

    const [tileOk, activeOk] = await Promise.all([
      host.composer.insertText('sess-1', ' snippet ', { mode: 'inline' }),
      host.composer.insertText(null, 'to active')
    ])

    host.composer.focus('sess-1')
    host.composer.focus(null)
    // requestComposerFocus defers a plain focus request one macrotask.
    await new Promise(resolve => window.setTimeout(resolve, 0))

    window.removeEventListener('hermes:composer-insert', onInsert)
    window.removeEventListener('hermes:composer-focus', onFocus)

    expect([tileOk, activeOk]).toEqual([true, true])
    // A session id never resolves to the primary unless the primary shows it —
    // an absent tile drops the request rather than reaching the wrong pane.
    expect(seen).toEqual(['insert:inline:tile:sess-1', 'insert:block:main', 'focus:tile:sess-1', 'focus:main'])
  })

  it('falls back to the persisted stash, keyed by the stored id, when no surface answers', async () => {
    const { stashSessionDraft } = await import('@/store/composer')

    stashSessionDraft('sess-stash', 'stashed draft', [])
    // The stash is keyed by the durable id; a plugin holding the runtime id
    // must still reach it once the session states map runtime → stored.
    publishSessionState('rt-stash', createClientSessionState('stored-stash'))
    stashSessionDraft('stored-stash', 'runtime-addressed', [])

    await expect(host.composer.getDraft('sess-stash')).resolves.toBe('stashed draft')
    await expect(host.composer.getDraft('rt-stash')).resolves.toBe('runtime-addressed')
  })
})

describe('host.sessions session-list mutations', () => {
  beforeEach(async () => {
    const layout = await import('@/store/layout')
    const color = await import('@/store/session-color')
    const session = await import('@/store/session')

    layout.$pinnedSessionIds.set([])
    layout.$sidebarSessionOrderIds.set([])
    layout.$sidebarSessionOrderManual.set(false)
    color.$sessionColorOverrides.set({})
    session.$sessions.set([])
    session.$messagingSessions.set([])
    session.$cronSessions.set([])
    dragMocks.startSessionDrag.mockClear()
  })

  it('pin/unpin write the pinned store the sidebar reads', async () => {
    const { $pinnedSessionIds } = await import('@/store/layout')

    host.sessions.pin('row-1')
    expect($pinnedSessionIds.get()).toEqual(['row-1'])

    host.sessions.pin('row-2')
    expect($pinnedSessionIds.get()).toEqual(['row-1', 'row-2'])

    host.sessions.pin('row-1', false)
    expect($pinnedSessionIds.get()).toEqual(['row-2'])

    // Drop-target pinning (drag-to-pin) slots the pin at an index instead of
    // appending — the same `pinSession(id, index)` the sidebar's drop uses.
    host.sessions.pin('row-0', true, 0)
    expect($pinnedSessionIds.get()).toEqual(['row-0', 'row-2'])
  })

  it('resolves a live id to its durable lineage root before pinning', async () => {
    const { $pinnedSessionIds } = await import('@/store/layout')
    const { $sessions } = await import('@/store/session')
    const { makeSessionInfo } = await import('@/test/session-info')

    $sessions.set([makeSessionInfo({ _lineage_root_id: 'root-9', id: 'tip-9' })])

    host.sessions.pin('tip-9')

    expect($pinnedSessionIds.get()).toEqual(['root-9'])
  })

  it('reorder persists the manual order the drag path writes, in the LIVE id space', async () => {
    const { $sidebarSessionOrderIds, $sidebarSessionOrderManual } = await import('@/store/layout')
    const { $sessions } = await import('@/store/session')
    const { makeSessionInfo } = await import('@/test/session-info')

    // `c` was compressed: the row slot hands a plugin its durable root `c`,
    // but the order store (and the sidebar's reconcile effect) key rows by
    // the live id `c-tip`. Feeding the durable id back verbatim would drop
    // the row from the order and flip the manual flag off on the next render.
    $sessions.set([makeSessionInfo({ _lineage_root_id: 'c', id: 'c-tip' }), makeSessionInfo({ id: 'a' })])

    host.sessions.reorder(['c', 'a', 'b'])

    expect($sidebarSessionOrderManual.get()).toBe(true)
    expect($sidebarSessionOrderIds.get()).toEqual(['c-tip', 'a', 'b'])

    // Empty list = clear the manual order, back to the default sort.
    host.sessions.reorder([])

    expect($sidebarSessionOrderManual.get()).toBe(false)
    expect($sidebarSessionOrderIds.get()).toEqual([])
  })

  it('reorderPinned permutes the Pinned section through the same setter the drag uses', async () => {
    const { $pinnedSessionIds } = await import('@/store/layout')
    const { inPinnedOrderIds } = await import('@/store/pinned-order')
    const { $sessions } = await import('@/store/session')
    const { makeSessionInfo } = await import('@/test/session-info')

    $sessions.set([makeSessionInfo({ _lineage_root_id: 'p1', id: 'p1-tip' })])
    $pinnedSessionIds.set(['p1', 'p2', 'unloaded'])

    // Durable ids (the slot's) and live ids both resolve; an unmentioned pin keeps its slot.
    host.sessions.reorderPinned(['p2', 'p1-tip'])

    expect(inPinnedOrderIds($pinnedSessionIds.get())).toEqual(['p2', 'p1', 'unloaded'])
  })

  it('setColor writes the durable-keyed colour override and clears with null', async () => {
    const { $sessionColorOverrides } = await import('@/store/session-color')

    host.sessions.setColor('row-1', '#ff8800')
    expect($sessionColorOverrides.get()).toEqual({ 'row-1': '#ff8800' })

    host.sessions.setColor('row-1', null)
    expect($sessionColorOverrides.get()).toEqual({})
  })

  it('startDrag hands the sidebar drag the loaded row: live id, profile, title', async () => {
    const { $sessions } = await import('@/store/session')
    const { makeSessionInfo } = await import('@/test/session-info')

    // The plugin holds the durable root; the drag (tile, @session chip) keys
    // off the live row like a sidebar drag does. A loaded row's own profile and
    // title win over the caller's fallbacks.
    $sessions.set([
      makeSessionInfo({ _lineage_root_id: 'd-root', id: 'd-tip', profile: 'work', title: 'Loaded title' })
    ])
    const event = { button: 0 } as never
    const onTap = vi.fn()

    host.sessions.startDrag('d-root', event, { onTap, profile: 'other', title: 'Fallback' })

    expect(dragMocks.startSessionDrag).toHaveBeenCalledWith(
      { id: 'd-tip', profile: 'work', title: 'Loaded title' },
      event,
      { onTap }
    )
  })

  it.each(['$messagingSessions', '$cronSessions'] as const)(
    'startDrag resolves a lineage root loaded only in %s',
    async slice => {
      const store = await import('@/store/session')
      const { makeSessionInfo } = await import('@/test/session-info')

      store[slice].set([
        makeSessionInfo({
          _lineage_root_id: 'root',
          connection_id: 'remote',
          id: 'live',
          profile: 'work',
          title: 'Loaded'
        })
      ])

      host.sessions.startDrag('root', { button: 0 } as never)

      expect(dragMocks.startSessionDrag.mock.calls[0][0]).toEqual({
        id: 'live',
        ownerRoute: { connectionId: 'remote', profile: 'work' },
        profile: 'work',
        title: 'Loaded'
      })
    }
  )

  it('startDrag selects the exact owner of a shared id and keeps an unloaded owner scoped', async () => {
    const { $sessions } = await import('@/store/session')
    const { makeSessionInfo } = await import('@/test/session-info')
    const event = { button: 0 } as never
    const ownerRoute = { connectionId: 'b', profile: 'alias', targetProfile: 'work' }

    $sessions.set([
      makeSessionInfo({ connection_id: 'a', id: 'shared', profile: 'work', title: 'Wrong connection' }),
      makeSessionInfo({ connection_id: 'b', id: 'shared', profile: 'home', title: 'Wrong profile' }),
      makeSessionInfo({ connection_id: 'b', id: 'shared', profile: 'work', title: 'Right copy' })
    ])

    host.sessions.startDrag('shared', event, { ownerRoute })
    const missing = { connectionId: 'c', profile: 'other' }
    host.sessions.startDrag('shared', event, { ownerRoute: missing, title: 'Not loaded' })

    expect(dragMocks.startSessionDrag.mock.calls.map(call => call[0])).toEqual([
      { id: 'shared', ownerRoute: { connectionId: 'b', profile: 'work' }, profile: 'work', title: 'Right copy' },
      { id: 'shared', ownerRoute: missing, profile: 'other', title: 'Not loaded' }
    ])
  })

  it('startDrag labels an unloaded session from the caller, defaulting the profile', () => {
    const event = { button: 0 } as never

    host.sessions.startDrag('not-loaded', event, { title: 'From plugin' })
    host.sessions.startDrag('bare', event)

    expect(dragMocks.startSessionDrag.mock.calls.map(call => call[0])).toEqual([
      { id: 'not-loaded', profile: 'default', title: 'From plugin' },
      { id: 'bare', profile: 'default', title: '' }
    ])
  })
})

describe('host.openWorkspace approval scope', () => {
  const paneData = (id: string) =>
    registry.getArea('panes').find(pane => pane.id === `plugin-workspace:${id}`)?.data as
      | undefined
      | { approvalScope?: string }

  it('records a declared per-profile scope and drops it when the same id reopens without one', () => {
    const render = () => null
    const close = host.openWorkspace('scope-probe', { approvalScope: 'per-profile', render })

    try {
      expect(paneData('scope-probe')?.approvalScope).toBe('per-profile')
      host.openWorkspace('scope-probe', { render })
      expect(paneData('scope-probe')).toBeDefined()
      expect(paneData('scope-probe')?.approvalScope).toBeUndefined()
    } finally {
      close()
    }

    expect(paneData('scope-probe')).toBeUndefined()
  })
})

describe('host.openWorkspace plugin caption frame', () => {
  it('wraps headerVeto workspaces in a data-plugin-page frame and leaves tabbed workspaces unwrapped', () => {
    const closeVeto = host.openWorkspace('veto-probe', { headerVeto: true, render: () => 'veto-body' })
    const closeTabbed = host.openWorkspace('tabbed-probe', { render: () => 'tabbed-body' })

    try {
      const vetoPane = registry.getArea('panes').find(pane => pane.id === 'plugin-workspace:veto-probe')
      const tabbedPane = registry.getArea('panes').find(pane => pane.id === 'plugin-workspace:tabbed-probe')
      const vetoTree = vetoPane?.render?.() as { props?: { 'data-plugin-page'?: string; children?: { props?: { children?: unknown } } } }

      expect(vetoTree?.props?.['data-plugin-page']).toBe('')
      expect(vetoTree?.props?.children?.props?.children).toBe('veto-body')
      expect(tabbedPane?.render?.()).toBe('tabbed-body')
    } finally {
      closeVeto()
      closeTabbed()
    }
  })
})
