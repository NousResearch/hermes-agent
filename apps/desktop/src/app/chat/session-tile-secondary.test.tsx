import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, renderHook, screen, waitFor } from '@testing-library/react'
import { useRef } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import * as tiles from '@/app/chat/session-tile'
import * as delegate from '@/app/contrib/hooks/use-session-tile-delegate'
import * as opener from '@/app/open-session'
import * as stateCache from '@/app/session/hooks/use-session-state-cache'
import { group } from '@/components/pane-shell/tree/model'
import * as tree from '@/components/pane-shell/tree/renderer'
import * as treeStore from '@/components/pane-shell/tree/store'
import * as contributions from '@/contrib/registry'
import type { DesktopConnectionsRegistry, HermesApiRequest, HermesConnection } from '@/global'
import * as hermes from '@/hermes'
import * as registryState from '@/store/connection-registry-state'
import * as gateway from '@/store/gateway'
import * as session from '@/store/session'
import * as tileState from '@/store/session-states'
import * as shell from '@/store/shell-policy'
import { deferred } from '@/test/deferred'
import { FakeWebSocket } from '@/test/fake-gateway-socket'
import { stubMenuDomApis } from '@/test/jsdom'
import type { SessionInfo } from '@/types/hermes'

import { tagRegistrySessionResponse } from '../../../electron/profile-session-routing'

const A = 'fixture-a'
const B = 'fixture-b'
const PROFILE = 'default'
const PERSONAL = 'personal-chat'
const SAVED = 'secondary-chat'
const PERSONAL_TITLE = 'Personal A'
const SAVED_TITLE = 'Saved on B'
const PERSONAL_BODY = "A's personal transcript"
const SAVED_BODY = "B's saved transcript"
const DECOY_BODY = "A's same-id copy"
const BY_ID = `/api/sessions/${SAVED}?profile=${PROFILE}`
const TILES_KEY = 'hermes.desktop.sessionTiles.v2'
const WRONG_BACKEND = /^Wrong backend — this session lives on another connection/
const STILL_AVAILABLE = 'Session is still available — retry resuming it.'
const UNAVAILABLE = 'Session unavailable — you can retry resuming it.'
const missing = () => new Error('404 session not found')
const noOp = () => undefined
const nothing = async () => undefined
const disposers: Array<() => void> = []
const watched = new WeakSet<() => void>()

// Collect the renderer graph outside the test timeout. Only the reload case
// discards it and imports it again, with real window storage carried forward.
const initialRenderer = {
  ...tiles,
  ...delegate,
  ...opener,
  ...stateCache,
  ...tree,
  ...treeStore,
  ...contributions,
  ...hermes,
  ...registryState,
  ...gateway,
  ...session,
  ...tileState,
  ...shell
}

async function reloadRenderer(): Promise<typeof initialRenderer> {
  vi.resetModules()
  return {
    ...(await import('@/app/chat/session-tile')),
    ...(await import('@/app/contrib/hooks/use-session-tile-delegate')),
    ...(await import('@/app/open-session')),
    ...(await import('@/app/session/hooks/use-session-state-cache')),
    ...(await import('@/components/pane-shell/tree/renderer')),
    ...(await import('@/components/pane-shell/tree/store')),
    ...(await import('@/contrib/registry')),
    ...(await import('@/hermes')),
    ...(await import('@/store/connection-registry-state')),
    ...(await import('@/store/gateway')),
    ...(await import('@/store/session')),
    ...(await import('@/store/session-states')),
    ...(await import('@/store/shell-policy'))
  }
}

function descriptor(id: string): HermesConnection {
  return {
    baseUrl: `https://${id}.example.invalid`,
    connectionId: id,
    isFullscreen: false,
    logs: [],
    mode: 'remote',
    nativeOverlayWidth: 0,
    profile: PROFILE,
    token: 'fixture',
    windowButtonPosition: null,
    wsUrl: `wss://${id}.example.invalid/api/ws`
  }
}

function transcript(content: string) {
  return [{ content, role: 'assistant' }]
}

class SessionSocket extends FakeWebSocket {
  static rpc = vi.fn<(host: string, method: string, params: Record<string, unknown>) => unknown>()
  private responseListeners = new Set<(ev: unknown) => void>()

  override addEventListener(type: string, fn: (ev: unknown) => void) {
    super.addEventListener(type, fn)
    if (type === 'message') {
      this.responseListeners.add(fn)
    }
  }

  override removeEventListener(type: string, fn: (ev: unknown) => void) {
    super.removeEventListener(type, fn)
    if (type === 'message') {
      this.responseListeners.delete(fn)
    }
  }

  override send(data: string) {
    const { id, method, params } = JSON.parse(data)
    if (!method || method === 'ping' || method === 'gateway.ping' || id === undefined) {
      super.send(data)
      return
    }
    let answer: object
    try {
      answer = { result: SessionSocket.rpc(new URL(this.url).hostname, method, params) }
    } catch (error) {
      answer = { error: { code: 404, message: (error as Error).message } }
    }
    queueMicrotask(() => {
      for (const listener of this.responseListeners) {
        listener({ data: JSON.stringify({ ...answer, id, jsonrpc: '2.0' }) })
      }
    })
  }
}

afterEach(() => {
  cleanup()
  disposers
    .splice(0)
    .reverse()
    .forEach(dispose => dispose())
  vi.unstubAllGlobals()
  window.localStorage.clear()
  window.sessionStorage.clear()
})

async function startRenderer({
  reload = false,
  missingResume = false,
  lookup = 'found',
  lookupBarrier = Promise.resolve()
} = {}) {
  const app = reload ? await reloadRenderer() : initialRenderer
  const registry: DesktopConnectionsRegistry = {
    connections: [
      { id: A, kind: 'remote', label: 'Fixture A', tokenPreview: null, tokenSet: true },
      { host: 'ssh.example.invalid', id: B, kind: 'ssh', label: 'Fixture B', tokenPreview: null, tokenSet: false }
    ],
    primary: A,
    secureTokenStorage: true,
    version: 2
  }
  const row = (id: string, connection: string, title: string) =>
    ({ connection_id: connection, id, message_count: 1, profile: PROFILE, title }) as SessionInfo
  const savedRow = row(SAVED, B, SAVED_TITLE)
  const api = vi.fn(async ({ connectionId, path, profile }: HermesApiRequest) => {
    if (path === BY_ID) {
      if (profile !== PROFILE || (connectionId !== A && connectionId !== B)) {
        throw missing()
      }
      if (connectionId === B && lookup === 'missing') {
        throw missing()
      }
      await lookupBarrier
      const id = connectionId === B && lookup === 'different' ? 'different-chat' : SAVED
      return tagRegistrySessionResponse(path, { id, profile: PROFILE, title: SAVED_TITLE }, connectionId)
    }
    if (path.startsWith(`/api/sessions/${SAVED}/messages`)) {
      if (profile !== PROFILE || (connectionId !== A && connectionId !== B) || (connectionId === B && missingResume)) {
        throw missing()
      }
      return { messages: transcript(connectionId === B ? SAVED_BODY : DECOY_BODY), session_id: SAVED }
    }
    return {}
  })
  SessionSocket.rpc.mockReset().mockImplementation((host, method, params) => {
    if (method !== 'session.resume') {
      return {}
    }
    if (params.session_id === PERSONAL && host === `${A}.example.invalid`) {
      return { messages: transcript(PERSONAL_BODY), session_id: 'a-personal-runtime' }
    }
    if (params.session_id === SAVED && host === `${A}.example.invalid`) {
      return { messages: transcript(DECOY_BODY), session_id: 'a-decoy-runtime' }
    }
    if (params.session_id === SAVED && host === `${B}.example.invalid` && !missingResume) {
      return { messages: transcript(SAVED_BODY), session_id: 'b-saved-runtime' }
    }
    throw missing()
  })
  const conn = descriptor(A)
  const list = async () => registry
  vi.stubGlobal('hermesDesktop', {
    api,
    connections: { list },
    getConnection: async () => conn,
    getConnectionFor: async ({ connectionId }: { connectionId: string }) => {
      if (connectionId !== B) {
        throw new Error(`Unexpected descriptor lookup: ${connectionId}`)
      }
      return descriptor(B)
    }
  })
  vi.stubGlobal('WebSocket', SessionSocket)
  expect(app.$sessionListSpansProfiles.get()).toBe(true)
  app.$connectionsRegistry.set(await list())
  const primary = new app.HermesGateway()
  await primary.connect(conn.wsUrl)
  app.setPrimaryGateway(primary)
  app.setPrimaryGatewayConnection(conn, PROFILE)
  app.configureGatewayRegistry({ onEvent: noOp, primaryConnection: () => conn })
  app.setConnection(conn, PROFILE)
  await app.openGatewayForAgent(B, PROFILE)
  expect(
    FakeWebSocket.instances.some(
      sock => new URL(sock.url).hostname === `${B}.example.invalid` && sock.readyState === FakeWebSocket.OPEN
    )
  ).toBe(true)
  app.setSessions([row(PERSONAL, A, PERSONAL_TITLE), savedRow, row(SAVED, A, 'Same-id copy on A')])

  const wiring = renderHook(() => {
    const cache = app.useSessionStateCache({
      activeSessionId: null,
      busyRef: useRef(false),
      selectedStoredSessionId: null,
      setAwaitingResponse: noOp,
      setBusy: noOp,
      setMessages: noOp
    })
    app.useSessionTileDelegate({
      archiveSession: nothing,
      branchLoadedSession: async () => false,
      branchStoredSession: nothing,
      executeSlashCommand: nothing as never,
      removeSession: nothing,
      requestGateway: primary.request.bind(primary),
      ...cache
    })
  })
  if (!watched.has(app.watchSessionTiles)) {
    app.watchSessionTiles()
    watched.add(app.watchSessionTiles)
  }
  const stopBackfill = app.startUnrestoredTileTitleBackfill()
  let stopGuard = noOp as () => void
  act(() => {
    stopGuard = app.startTileBackendIdentityGuard()
  })
  function dispose() {
    stopGuard()
    stopBackfill()
    wiring.unmount()
    app.saveTiles([])
    app.closeSecondaryGateways()
    primary.close()
    app.setPrimaryGateway(null)
    app.setConnection(null)
    app.setSessions([])
    app.$connectionsRegistry.set(null)
  }
  disposers.push(dispose)

  function mountTabs(active: string) {
    stubMenuDomApis()
    const removeWorkspace = app.registry.register({
      area: 'panes',
      data: { placement: 'main', uncloseable: true },
      id: 'workspace',
      render: () => null,
      title: 'Workspace'
    })
    const priorTree = app.$layoutTree.get()
    const paneIds = ['workspace', ...app.$sessionTiles.get().map(tile => `session-tile:${tile.storedSessionId}`)]
    app.$layoutTree.set(group(paneIds, { active: `session-tile:${active}`, id: 'routing-fixture' }))
    app.adoptContributedPanes()
    const query = new QueryClient()
    render(
      <MemoryRouter>
        <QueryClientProvider client={query}>
          <app.LayoutTreeRoot />
        </QueryClientProvider>
      </MemoryRouter>
    )
    disposers.push(() => {
      query.clear()
      removeWorkspace()
      app.$layoutTree.set(priorTree)
    })
  }
  return {
    dispose,
    mountTabs,
    open: (id = SAVED, connectionId = B) =>
      act(() =>
        app.openSession(id, noOp, 'tab', {
          ownerRoute: { connectionId, profile: PROFILE },
          workspaceMode: 'sessions'
        })
      ),
    route: () => [
      app.$connectionsRegistry.get()?.primary,
      app.$connection.get()?.connectionId,
      app.$connection.get()?.profile
    ],
    republishPrimary: () =>
      app.setConnection(current => current && { ...current, isFullscreen: !current.isFullscreen }, PROFILE),
    resumes: () =>
      SessionSocket.rpc.mock.calls
        .filter(([, method]) => method === 'session.resume')
        .map(([host, , params]) => [host, params.profile, params.session_id]),
    byIdReads: () =>
      api.mock.calls
        .map(([req]) => req)
        .filter(req => req.path === BY_ID)
        .map(({ connectionId, profile }) => [connectionId, profile]),
    savedReads: () => api.mock.calls.map(([req]) => req).filter(req => req.path.startsWith(`/api/sessions/${SAVED}`)),
    recover: () => {
      missingResume = false
    },
    retireOwner: () => {
      app.$connectionsRegistry.set({ ...registry, connections: registry.connections.filter(entry => entry.id !== B) })
      app.closeSecondaryGateways()
    }
  }
}

const tab = (name: string) => screen.getByRole('tab', { name })
const select = (name: string) => fireEvent.keyDown(tab(name), { key: 'Enter' })
const primaryRoute = [A, A, PROFILE]
const personalResume = [`${A}.example.invalid`, PROFILE, PERSONAL]
const savedResume = [`${B}.example.invalid`, PROFILE, SAVED]

async function expectVisibleTranscript(text: string) {
  const transcript = await screen.findByText(text)
  expect(transcript.closest('[hidden], [aria-hidden="true"], [data-pane-hidden], [inert]')).toBeNull()
}

function awayAndBack() {
  const visibility = vi.spyOn(window.document, 'visibilityState', 'get')
  try {
    act(() => {
      visibility.mockReturnValue('hidden')
      fireEvent.blur(window)
      fireEvent(window.document, new Event('visibilitychange'))
      visibility.mockReturnValue('visible')
      fireEvent(window.document, new Event('visibilitychange'))
      fireEvent.focus(window)
    })
  } finally {
    visibility.mockRestore()
  }
}

it.each(['fresh', 'restored'] as const)(
  'switches between personal and %s secondary tabs without changing the primary',
  async kind => {
    if (kind === 'restored') {
      const earlier = await startRenderer()
      earlier.open()
      const persisted = window.sessionStorage.getItem(TILES_KEY)
      expect(persisted).toContain(SAVED)
      earlier.dispose()
      disposers.pop()
      window.sessionStorage.setItem(TILES_KEY, persisted!)
    }

    const app = await startRenderer({ reload: kind === 'restored' })
    app.open(PERSONAL, A)
    app.mountTabs(PERSONAL)
    await expectVisibleTranscript(PERSONAL_BODY)
    expect(app.resumes()).toEqual([personalResume])
    for (const visit of [0, 1]) {
      awayAndBack()
      select(PERSONAL_TITLE)
      expect(tab(PERSONAL_TITLE).getAttribute('data-active')).toBe('true')
      await expectVisibleTranscript(PERSONAL_BODY)
      if (kind === 'fresh' && visit === 0) {
        app.open()
      } else {
        select(SAVED_TITLE)
      }
      expect(tab(SAVED_TITLE).getAttribute('data-active')).toBe('true')
      await expectVisibleTranscript(SAVED_BODY)
      expect(screen.queryByText(DECOY_BODY)).toBeNull()
      expect(app.route()).toEqual(primaryRoute)
    }
    expect(app.resumes()).toEqual([personalResume, savedResume])
    expect(app.savedReads().every(req => req.connectionId === B && req.profile === PROFILE)).toBe(true)
  }
)

it('keeps the secondary transcript open when primary window chrome republishes its descriptor', async () => {
  const app = await startRenderer()
  app.open()
  app.mountTabs(SAVED)
  await expectVisibleTranscript(SAVED_BODY)
  act(app.republishPrimary)
  expect(app.route()).toEqual(primaryRoute)
  expect(tab(SAVED_TITLE).getAttribute('data-active')).toBe('true')
  await expectVisibleTranscript(SAVED_BODY)
  expect(app.resumes()).toEqual([savedResume])
  expect(app.byIdReads()).toEqual([])
})

it.each([
  ['found', STILL_AVAILABLE],
  ['missing', UNAVAILABLE],
  ['different', UNAVAILABLE]
] as const)('diagnoses an owner-side resume 404 using an exact by-id lookup (%s)', async (lookup, text) => {
  const app = await startRenderer({ lookup, missingResume: true })
  app.open()
  app.mountTabs(SAVED)
  await screen.findByRole('button', { name: 'Retry' })
  expect(app.resumes()).toEqual([savedResume])
  expect(screen.queryByText(DECOY_BODY)).toBeNull()
  expect(screen.queryByText(WRONG_BACKEND)).toBeNull()
  expect(screen.getByText(text)).toBeTruthy()
  expect(app.byIdReads()).toEqual([[B, PROFILE]])

  if (lookup === 'found') {
    app.recover()
  }
  fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
  await waitFor(() => expect(app.resumes()).toEqual([savedResume, savedResume]))
  if (lookup === 'found') {
    await expectVisibleTranscript(SAVED_BODY)
  } else {
    expect(await screen.findByText(text)).toBeTruthy()
    expect(app.byIdReads()).toEqual([
      [B, PROFILE],
      [B, PROFILE]
    ])
  }
  expect(app.savedReads().every(req => req.connectionId === B && req.profile === PROFILE)).toBe(true)
  expect(app.route()).toEqual(primaryRoute)
})

it('does not present a late by-id reply as proof after the secondary route is removed', async () => {
  const pending = deferred<void>()
  const app = await startRenderer({ lookupBarrier: pending.promise, missingResume: true })
  app.open()
  app.mountTabs(SAVED)
  await waitFor(() => expect(app.byIdReads()).toEqual([[B, PROFILE]]))

  act(app.retireOwner)
  await act(async () => pending.resolve())
  expect(await screen.findByText(WRONG_BACKEND)).toBeTruthy()
  expect(screen.queryByText(STILL_AVAILABLE)).toBeNull()
  expect(screen.queryByText(DECOY_BODY)).toBeNull()
  expect(app.resumes()).toEqual([savedResume])
  expect(app.savedReads().every(req => req.connectionId === B && req.profile === PROFILE)).toBe(true)
})
