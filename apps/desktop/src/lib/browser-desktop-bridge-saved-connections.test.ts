// @vitest-environment jsdom
import { atom } from 'nanostores'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { DesktopConnectionsRegistry, DesktopRegistryConnection } from '@/global'
import { $defaultProfileRoute, setDefaultProfile } from '@/store/default-profile'
import { $connection, workspaceCwdForNewSession } from '@/store/session'
import { dropTilesForProfile } from '@/store/session-states'
import { providePortalPresentation } from '@/store/shell-presentation'
import { clearWebappSession, seedWebappSession } from '@/test/webapp-session'
import { browserOpensWebappWindows, stubBroadcastChannels } from '@/test/webapp-windows'

import { installBrowserDesktopBridge } from './browser-desktop-bridge'
import { WEBAPP_LAUNCH_REQUIRED } from './browser-launch-session'
import { dropBrowserProfilePrefs, migrateBrowserProfilePrefs } from './browser-profile-prefs'
import { RELAYED_ROSTER_TIMEOUT_MS } from './browser-saved-connections'
import { UnservedProfileError } from './browser-served-profiles'
import { BrowserReauthRequiredError, CloudMachineAsleepError } from './browser-transport'

type RelayWindow = Window & {
  __HERMES_AUTH_REQUIRED__?: boolean
  __HERMES_BASE_PATH__?: string
  __HERMES_UI_SURFACE__?: string
  hermesDesktop?: Window['hermesDesktop']
}

const win = window as unknown as RelayWindow

const LOCAL: DesktopRegistryConnection = {
  id: 'local',
  kind: 'local',
  label: 'Hub',
  tokenPreview: null,
  tokenSet: false
}

const MINI: DesktopRegistryConnection = {
  authMode: 'token',
  headerNames: [],
  id: 'mini',
  kind: 'remote',
  label: 'Mini',
  tokenPreview: '...abcdef',
  tokenSet: true,
  url: 'https://mini.example.ts.net'
}

const SSH_BOX: DesktopRegistryConnection = {
  host: 'box.example',
  id: 'box',
  kind: 'ssh',
  label: 'Work Box',
  port: 2222,
  tokenPreview: null,
  tokenSet: false,
  user: 'operator'
}

const registryWith = (rows: DesktopRegistryConnection[]): DesktopConnectionsRegistry => ({
  connections: [LOCAL, ...rows],
  lastUsed: 'local',
  launchMode: 'primary',
  primary: 'local',
  secureTokenStorage: true,
  version: 2
})

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { headers: { 'content-type': 'application/json' }, status })

interface RecordedRequest {
  background: boolean
  body?: unknown
  method: string
  path: string
  search: string
}

/** Record one request; whether it carries the Webapp's background marker. */
function recorded(requests: RecordedRequest[], url: URL, init?: RequestInit): boolean {
  const background = new Headers(init?.headers).get('X-Hermes-Background') === '1'
  const body = init?.body ? JSON.parse(String(init.body)) : undefined
  requests.push({ background, body, method: init?.method || 'GET', path: url.pathname, search: url.search })

  return background
}

const relayedBackground = (path: string, background: boolean) =>
  background && path.startsWith('/hermes/api/relay/mini/')

/**
 * The serving gateway at /hermes, whose machine saved Mini; answers by path and records every
 * request. A stalled Mini takes the request and never answers it. `miniServes` is the served set
 * Mini reports (its multiplexer's `gateway_shared_with`); left out, Mini reports none, as an older
 * one does. `miniProfiles` is what Mini has installed. A test changes either array to change Mini,
 * and changes `mini` to point the saved entry elsewhere (`row`) or have it run as another profile.
 */
function servingGateway({
  mini = { own: 'default', row: MINI },
  miniProfiles = ['default', 'research'],
  miniServes,
  miniStalled = false,
  miniAsleep = false
}: {
  mini?: { own: string; row: DesktopRegistryConnection }
  miniProfiles?: string[]
  miniServes?: string[]
  miniStalled?: boolean
  /** Mini is a sleeping Hermes Cloud machine: the relay refuses background reads of it. */
  miniAsleep?: boolean
} = {}) {
  const requests: RecordedRequest[] = []
  const saved = { rows: [mini.row] }

  const fetchMock = vi.fn(async (url: URL, init?: RequestInit) => {
    const path = url.pathname
    const method = init?.method || 'GET'
    const background = recorded(requests, url, init)

    if (miniAsleep && relayedBackground(path, background)) {
      return json({ connection_id: 'mini', detail: '"Mini" is asleep', error: 'machine_asleep' }, 409)
    }
    saved.rows = saved.rows.map(row => (row.id === 'mini' ? mini.row : row))

    if (path === '/hermes/api/gateway-connections' && method === 'GET') {
      return json(registryWith(saved.rows))
    }

    if (path.startsWith('/hermes/api/gateway-connections') && method === 'POST') {
      return json({ ok: true, registry: registryWith(saved.rows) })
    }

    if (path === '/hermes/api/gateway-connections/mini' && method === 'DELETE') {
      saved.rows = []

      return json({ ok: true, registry: registryWith(saved.rows) })
    }

    if (path === '/hermes/api/relay/mini/api/profiles') {
      if (miniStalled) {
        return new Promise<Response>((_resolve, reject) =>
          init?.signal?.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError')))
        )
      }

      return json({ profiles: miniProfiles.map(name => ({ name })) })
    }

    if (path === '/hermes/api/relay/mini/api/profiles/sessions') {
      return json({ sessions: [{ id: 'm1', profile: 'research', title: 'On Mini' }], total: 1 })
    }

    if (path === '/hermes/api/relay/mini/api/status') {
      return json(miniServes ? { gateway_shared_with: miniServes } : {})
    }

    if (path === '/hermes/api/relay/mini/api/profiles/active') {
      return json({ active: mini.own, current: mini.own })
    }

    if (path === '/hermes/api/profiles') {
      return json({ profiles: [{ name: 'default' }] })
    }

    if (path.endsWith('/api/webapp/socket-ticket')) {
      const socket = url.searchParams.get('socket')
      const where = path.startsWith('/hermes/api/relay/mini/') ? 'mini' : 'hub'

      return json({ ticket: `${where}-${socket}`, ttl_seconds: 30 })
    }

    return json({})
  })

  vi.stubGlobal('fetch', fetchMock)

  return Object.assign(requests, { saved })
}

function install({ surface = 'webapp' } = {}) {
  win.__HERMES_AUTH_REQUIRED__ = true
  win.__HERMES_BASE_PATH__ = '/hermes'
  win.__HERMES_UI_SURFACE__ = surface

  expect(installBrowserDesktopBridge()).toBe(true)

  return win.hermesDesktop!
}

// Refusal wording below is classic's (`main`'s); shell-copy.test.ts covers the redesign's.
beforeEach(() => {
  providePortalPresentation(atom(false))
})

afterEach(() => {
  delete win.__HERMES_AUTH_REQUIRED__
  delete win.__HERMES_BASE_PATH__
  delete win.__HERMES_UI_SURFACE__
  clearWebappSession()
  Reflect.deleteProperty(win, 'hermesDesktop')
  document.documentElement.removeAttribute('data-hermes-desktop-host')
  window.localStorage.clear()
  window.history.replaceState(null, '', '/#/')
  $connection.set(null)
  $defaultProfileRoute.set(null)
  vi.useRealTimers()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe('a Webapp on a machine with saved gateway connections', () => {
  it("lists the machine's saved connections with native Desktop's ids", async () => {
    servingGateway()
    const registry = await install().connections!.list()

    expect(registry.connections.map(connection => [connection.id, connection.kind])).toEqual([
      ['local', 'local'],
      ['mini', 'remote']
    ])
    expect(registry.primary).toBe('local')
  })

  it('saves, removes, sets the primary and the launch mode on the one list, and reports each change', async () => {
    const requests = servingGateway()
    const desktop = install()
    await desktop.connections!.list()
    const events: string[] = []
    desktop.connections!.onChanged!(event => events.push(`${event.connectionId}:${event.reason}`))

    await desktop.connections!.setLaunchMode!('last-used')
    await desktop.connections!.setPrimary('mini')
    await desktop.connections!.save({ kind: 'remote', label: 'Mini', token: 'tok', url: MINI.url })
    await desktop.connections!.remove('mini')

    expect(requests.filter(r => r.method !== 'GET').map(r => [r.method, r.path, r.body])).toEqual([
      ['POST', '/hermes/api/gateway-connections/launch-mode', { mode: 'last-used' }],
      ['POST', '/hermes/api/gateway-connections/mini/primary', undefined],
      ['POST', '/hermes/api/gateway-connections', { kind: 'remote', label: 'Mini', token: 'tok', url: MINI.url }],
      ['DELETE', '/hermes/api/gateway-connections/mini', undefined]
    ])
    expect(events).toContain('mini:removed')
  })

  it('reports a connection native Desktop re-pointed as updated, so its sockets redial', async () => {
    const mini = { own: 'default', row: MINI }
    servingGateway({ mini })
    const desktop = install()
    await desktop.connections!.list()
    const events: string[] = []
    desktop.connections!.onChanged!(event => events.push(`${event.connectionId}:${event.reason}`))

    mini.row = { ...MINI, label: 'Mini PC' }
    await desktop.connections!.list()
    mini.row = { ...MINI, label: 'Mini PC', url: 'https://mini-2.example.ts.net' }
    await desktop.connections!.list()

    expect(events).toEqual(['mini:saved', 'mini:updated'])
  })

  it("sends a relayed connection's requests through the relay and owns their rows to it", async () => {
    const requests = servingGateway()
    const desktop = install()
    await desktop.connections!.list()

    const listed = await desktop.api<{ sessions: { connection_id?: string }[] }>({
      connectionId: 'mini',
      path: '/api/profiles/sessions'
    })

    expect(requests.at(-1)?.path).toBe('/hermes/api/relay/mini/api/profiles/sessions')
    expect(listed.sessions.map(session => session.connection_id)).toEqual(['mini'])
  })

  it("dials a saved gateway's socket with only the serving gateway's relay ticket", async () => {
    servingGateway()
    const desktop = install()
    await desktop.connections!.list()

    const dial = (await desktop.getGatewayWsUrlFor!({ connectionId: 'mini', profile: 'research' })) as {
      ok: boolean
      wsUrl: string
    }

    expect(dial.ok).toBe(true)
    const url = new URL(dial.wsUrl)
    expect(url.pathname).toBe('/hermes/api/relay/mini/api/ws')
    // The serving gateway mints Mini's own credential for the dial; none rides the browser's URL.
    expect(url.searchParams.has('ticket')).toBe(false)
    expect(url.searchParams.has('native_dial')).toBe(false)
    expect(url.searchParams.get('relay_ticket')).toBe('hub-relay')
    expect(url.searchParams.get('profile')).toBe('research')

    // The descriptor carries no credential; each dial mints its own pair.
    const connection = await desktop.getConnectionFor!({ connectionId: 'mini', profile: 'research' })
    expect(connection.connectionId).toBe('mini')
    expect(new URL(connection.wsUrl).searchParams.has('ticket')).toBe(false)
  })

  it('follows the window onto a saved gateway for its host terminal and files', async () => {
    servingGateway()
    const desktop = install()
    await desktop.connections!.list()
    $connection.set({ ...(await desktop.getConnectionFor!({ connectionId: 'mini' })) })

    const dialed: URL[] = []

    vi.stubGlobal(
      'WebSocket',
      class {
        static OPEN = 1
        readyState = 0
        onclose: ((event: CloseEvent) => void) | null = null
        onerror: (() => void) | null = null
        onmessage: ((event: MessageEvent) => void) | null = null
        onopen: (() => void) | null = null
        constructor(url: string | URL) {
          dialed.push(new URL(url))
          queueMicrotask(() => this.onclose?.(new CloseEvent('close', { code: 4401 })))
        }
        close() {}
        send() {}
      }
    )

    await desktop.terminal.start({ restoreKey: 'relayed' }).catch(() => undefined)
    expect(dialed[0]?.pathname).toBe('/hermes/api/relay/mini/api/host-terminal')
    expect(dialed[0]?.searchParams.has('ticket')).toBe(false)
    expect(dialed[0]?.searchParams.get('relay_ticket')).toBe('hub-relay')

    const stream = new URL(await desktop.getGatewayFileStreamUrl!({ connectionId: 'mini', path: '/tmp/a.png' }))
    expect(stream.pathname.startsWith('/hermes/api/relay/mini/')).toBe(true)
  })

  it('closes a terminal on the gateway it started on after the window moves to another', async () => {
    servingGateway()
    const desktop = install()
    await desktop.connections!.list()
    const onMini = { ...(await desktop.getConnectionFor!({ connectionId: 'mini' })) }
    $connection.set(onMini)
    const dialed: URL[] = []
    const META = '\u0000HERMES_TERMINAL_META:'

    vi.stubGlobal(
      'WebSocket',
      class {
        static OPEN = 1
        readyState = 1
        binaryType = 'blob'
        onclose: ((event: CloseEvent) => void) | null = null
        onerror: (() => void) | null = null
        onmessage: ((event: MessageEvent) => void) | null = null
        constructor(url: string | URL) {
          const target = new URL(url)
          dialed.push(target)
          // A shell starts as `t1`; a close dial is acknowledged, then closes normally.
          const closing = target.searchParams.get('action') === 'close'

          queueMicrotask(() => {
            const meta = closing ? { closed: true, terminalId: 't1' } : { cwd: '/', shell: 'bash', terminalId: 't1' }
            this.onmessage?.(new MessageEvent('message', { data: META + JSON.stringify(meta) }))

            if (closing) {
              this.onclose?.(new CloseEvent('close', { code: 1000 }))
            }
          })
        }
        close() {}
        send() {}
      }
    )

    const started = await desktop.terminal.start({ restoreKey: 'tab-1' })
    // A new chat on this gateway's own sidebar "+" moves the window; the shell stays on Mini.
    $connection.set({ ...onMini, connectionId: 'local' })
    await desktop.terminal.dispose(started.id)

    expect(dialed.map(url => [url.pathname, url.searchParams.get('action')])).toEqual([
      ['/hermes/api/relay/mini/api/host-terminal', null],
      ['/hermes/api/relay/mini/api/host-terminal', 'close']
    ])
    expect(dialed[1]?.searchParams.get('attach')).toBe('t1')
  })

  it("loads an HTML preview's own scripts from this gateway while the window is on a relayed one", async () => {
    servingGateway()
    const desktop = install()
    await desktop.connections!.list()
    $connection.set({ ...(await desktop.getConnectionFor!({ connectionId: 'mini' })) })
    const blobs: Blob[] = []

    vi.spyOn(URL, 'createObjectURL').mockImplementation(blob => {
      blobs.push(blob as Blob)

      return 'blob:https://hub.example/preview'
    })

    // The wrapper is a document on this origin, so its outer script runs as this gateway's page.
    await desktop.saveImageBuffer(new TextEncoder().encode('<p>hi</p>'), '.html')
    const wrapper = new DOMParser().parseFromString(await blobs[0]!.text(), 'text/html')

    expect(new URL(wrapper.querySelector('script')!.src).pathname).toBe('/hermes/assets/webapp-preview.js')
    expect(new URL(wrapper.querySelector('iframe')!.src).pathname).toBe('/hermes/assets/webapp-preview.html')
  })

  it("keeps the default folder a saved gateway's profile chose apart from this gateway's", async () => {
    servingGateway()
    const desktop = install()
    await desktop.connections!.list()
    const onMini = { ...(await desktop.getConnectionFor!({ connectionId: 'mini', profile: 'research' })) }
    const onHub = { ...onMini, connectionId: 'local' }

    $connection.set(onHub)
    await desktop.settings.setDefaultProjectDir('/srv/hub')
    $connection.set(onMini)
    await desktop.settings.setDefaultProjectDir('/srv/mini')
    expect(workspaceCwdForNewSession('research')).toBe('/srv/mini')

    $connection.set(onHub)
    expect((await desktop.settings.getDefaultProjectDir()).dir).toBe('/srv/hub')
    expect(workspaceCwdForNewSession('research')).toBe('/srv/hub')

    // Renaming the profile on Mini takes Mini's folder with it and leaves this gateway's alone.
    $connection.set(onMini)
    migrateBrowserProfilePrefs('research', 'notes')
    expect(workspaceCwdForNewSession('notes')).toBe('/srv/mini')
    $connection.set(onHub)
    expect(workspaceCwdForNewSession('research')).toBe('/srv/hub')
    expect(workspaceCwdForNewSession('notes')).toBe('')
  })

  it("keeps this gateway's saved profile prefs when a same-named profile changes on a relayed one", async () => {
    servingGateway()
    const desktop = install()
    await desktop.connections!.list()
    const onMini = { ...(await desktop.getConnectionFor!({ connectionId: 'mini', profile: 'research' })) }
    const onHub = { ...onMini, connectionId: 'local' }
    const hubDefault = { connectionId: 'local', profile: 'research' }

    $connection.set(onHub)
    await desktop.settings.setDefaultProjectDir('/srv/hub')
    await setDefaultProfile(hubDefault)
    $connection.set(onMini)
    await desktop.settings.setDefaultProjectDir('/srv/mini')

    // Creating `research` on Mini clears what an earlier Mini `research` left there, nothing here.
    dropBrowserProfilePrefs('research')
    expect(workspaceCwdForNewSession('research')).toBe('')
    // Deleting it from a window on this gateway names the route it was deleted on.
    $connection.set(onHub)
    dropTilesForProfile('research', { connectionId: 'mini', profile: 'research' })

    expect(workspaceCwdForNewSession('research')).toBe('/srv/hub')
    expect(await desktop.profile.getDefault()).toEqual(hubDefault)
    expect($defaultProfileRoute.get()).toEqual(hubDefault)
  })

  it('opens a relayed session in a new window with its validated connectionId and profile without touching the opener', async () => {
    const requests = servingGateway()
    window.history.replaceState(null, '', '/hermes?profile=default#/local-chat')
    const desktop = install()
    await desktop.connections!.list()
    const openerConn = await desktop.getConnection()
    $connection.set(openerConn)
    const { open } = browserOpensWebappWindows()

    const requestsBeforeOpen = requests.length
    const result = await desktop.openSessionWindow('m1', { connectionId: 'mini', profile: 'research', watch: true })

    expect(result).toEqual({ ok: true })
    expect(requests.length).toBe(requestsBeforeOpen)
    expect(open).toHaveBeenCalledOnce()
    const [rawUrl, target, features] = open.mock.calls[0]
    const url = new URL(String(rawUrl))
    expect(url.pathname).toBe('/hermes')
    expect(url.searchParams.get('win')).toBe('secondary')
    expect(url.searchParams.get('connectionId')).toBe('mini')
    expect(url.searchParams.get('profile')).toBe('research')
    expect(url.searchParams.get('watch')).toBe('1')
    expect(url.hash).toBe('#/m1')
    expect(target).toBe('_blank')
    expect(features).toBe('noopener,noreferrer')
    expect($connection.get()).toBe(openerConn)
    expect(window.location.href).toContain('/hermes?profile=default#/local-chat')
  })

  it('loads saved connections before validating a relayed pop-out when the cache is cold, and refuses unknown or untrusted ids', async () => {
    servingGateway()
    window.history.replaceState(null, '', '/hermes?profile=default#/local-chat')
    const desktop = install()
    const { open } = browserOpensWebappWindows()

    const opened = await desktop.openSessionWindow('m1', { connectionId: 'mini', profile: 'research' })
    expect(opened).toEqual({ ok: true })
    expect(open).toHaveBeenCalledOnce()
    open.mockClear()

    for (const badId of ['deleted-mini', 'https://evil.example', '../local']) {
      const refused = await desktop.openSessionWindow('m1', { connectionId: badId, profile: 'research' })
      expect(refused.ok).toBe(false)
      expect(refused.error).toContain(`No connection with id "${badId}"`)
    }

    expect(open).not.toHaveBeenCalled()
  })

  it('hands a relayed pop-out through /webapp/window under privateSession without putting any token in the URL', async () => {
    const token = 't'.repeat(43)
    const ticket = 'w'.repeat(43)
    win.__HERMES_BASE_PATH__ = '/hermes'
    win.__HERMES_UI_SURFACE__ = 'webapp'
    seedWebappSession(token)
    window.history.replaceState(null, '', '/hermes?profile=default#/local-chat')
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: URL, init?: RequestInit) => {
        if (url.pathname === '/hermes/api/gateway-connections') {
          return json(registryWith([MINI]))
        }

        if (url.pathname === '/hermes/api/webapp/window-ticket' && init?.method === 'POST') {
          return json({ ticket })
        }

        return json({})
      })
    )
    stubBroadcastChannels()
    const open = vi.spyOn(window, 'open').mockImplementation(raw => {
      const handoff = new URL(String(raw))
      const params = new URLSearchParams(handoff.hash.slice(1))
      const ch = new BroadcastChannel(`hermes.webapp.window:${params.get('channel')}`)
      ch.onmessage = event => {
        if (event.data?.ticket) {
          ch.postMessage({ type: 'done' })
          ch.close()
        }
      }
      queueMicrotask(() => ch.postMessage({ type: 'ready' }))

      return null
    })

    expect(installBrowserDesktopBridge()).toBe(true)
    const desktop = win.hermesDesktop!
    await desktop.connections!.list()

    const result = await desktop.openSessionWindow('m1', { connectionId: 'mini', profile: 'research' })
    expect(result).toEqual({ ok: true })
    const handoffUrl = new URL(String(open.mock.calls[0]?.[0]))
    expect(handoffUrl.pathname).toBe('/hermes/webapp/window')
    expect(handoffUrl.href).not.toContain(token)
    expect(handoffUrl.href).not.toContain(ticket)
    const fragment = new URLSearchParams(handoffUrl.hash.slice(1))
    const query = new URLSearchParams(fragment.get('query') || '')
    expect(query.get('win')).toBe('secondary')
    expect(query.get('connectionId')).toBe('mini')
    expect(query.get('profile')).toBe('research')
    expect(fragment.get('route')).toBe('/m1')
  })

  it('preserves the refusal for another gateway when the host serves no saved connections (standalone dashboard)', async () => {
    servingGateway()
    const desktop = install({ surface: 'dashboard' })
    const open = vi.spyOn(window, 'open').mockReturnValue(null)

    const result = await desktop.openSessionWindow('m1', { connectionId: 'mini', profile: 'research' })

    expect(result.ok).toBe(false)
    expect(result.error).toMatch(/another gateway/)
    expect(open).not.toHaveBeenCalled()

    providePortalPresentation(atom(true))
    const redesigned = await desktop.openSessionWindow('m1', { connectionId: 'mini', profile: 'research' })

    expect(redesigned.error).toBe('A chat on another machine opens in this tab, not in a new window.')
  })

  it('surfaces sign-in and launch-required errors instead of swallowing them into missing-connection errors', async () => {
    win.__HERMES_BASE_PATH__ = '/hermes'
    win.__HERMES_UI_SURFACE__ = 'webapp'
    vi.stubGlobal('fetch', vi.fn())
    expect(installBrowserDesktopBridge()).toBe(true)

    await expect(win.hermesDesktop!.getConnectionFor!({ connectionId: 'mini', profile: 'research' })).rejects.toThrow(
      WEBAPP_LAUNCH_REQUIRED
    )

    Reflect.deleteProperty(win, 'hermesDesktop')
    document.documentElement.removeAttribute('data-hermes-desktop-host')
    win.__HERMES_AUTH_REQUIRED__ = true
    window.addEventListener('hermes:browser-reauth-required', event => event.preventDefault(), { once: true })
    vi.stubGlobal(
      'fetch',
      vi
        .fn()
        .mockResolvedValue(
          json({ detail: 'Sign in required', error: 'session_expired', login_url: '/hermes/login?next=%2F' }, 401)
        )
    )
    expect(installBrowserDesktopBridge()).toBe(true)

    await expect(
      win.hermesDesktop!.getConnectionFor!({ connectionId: 'mini', profile: 'research' })
    ).rejects.toBeInstanceOf(BrowserReauthRequiredError)
  })

  it('lists the profiles of every saved gateway in the agent roster', async () => {
    servingGateway()
    const roster = await install().getAgentRoster!()

    expect(roster.agents.filter(agent => agent.connectionId === 'mini').map(agent => agent.profile)).toEqual([
      'default',
      'research'
    ])
    expect(roster.sources.map(source => [source.connectionId, source.reachable])).toEqual([
      ['local', true],
      ['mini', true]
    ])
  })

  it('lists a sleeping Cloud machine as available without waking it; a user request still reaches it', async () => {
    const requests = servingGateway({ miniAsleep: true })
    const desktop = install()
    const roster = await desktop.getAgentRoster!()

    // The roster's read is marked background, so the relay did not wake Mini for it.
    const reads = requests.filter(entry => entry.path === '/hermes/api/relay/mini/api/profiles')
    expect(reads.map(entry => entry.background)).toEqual([true])
    expect(roster.sources.find(source => source.connectionId === 'mini')).toMatchObject({
      error: 'connect-on-demand',
      reachable: true
    })
    expect(roster.agents.filter(agent => agent.connectionId === 'mini').map(agent => agent.profile)).toEqual([
      'default'
    ])
    // Opening it is the user's: unmarked, so it goes through (and wakes the machine).
    await expect(desktop.getGatewayWsUrlFor!({ connectionId: 'mini', profile: 'default' })).resolves.toMatchObject({
      ok: true
    })
    // Only the roster's own read was marked: nothing the user does carries the marker.
    expect(requests.filter(entry => entry.background).map(entry => entry.path)).toEqual([
      '/hermes/api/relay/mini/api/profiles'
    ])
  })

  it('reaches a Cloud machine on bring-up only for the user’s own open, never for any other dial', async () => {
    const cloud = { ...MINI, cloudAccountId: 'acct', cloudMachineId: 'm1', kind: 'cloud' as const }
    const requests = servingGateway({ mini: { own: 'default', row: cloud }, miniAsleep: true })
    const desktop = install()
    await desktop.connections!.list()
    const reached = () => requests.filter(entry => entry.path === '/hermes/api/relay/mini/api/status').length

    // A reconnect, probe, boot or plugin dial resolves the connection without sending it anything.
    await desktop.getConnectionFor!({ connectionId: 'mini', profile: 'default' })
    expect(reached()).toBe(0)
    // The user's open is the one request that may wake it: unmarked, so the relay sends it on.
    await desktop.getConnectionFor!({ connectionId: 'mini', profile: 'default', wake: true })
    expect(requests.filter(entry => entry.path === '/hermes/api/relay/mini/api/status').map(e => e.background)).toEqual([
      false
    ])
  })

  it('never dials a sleeping Cloud machine’s socket for an automatic redial; the user’s open still does', async () => {
    const cloud = { ...MINI, cloudAccountId: 'acct', cloudMachineId: 'm1', kind: 'cloud' as const }
    const requests = servingGateway({ mini: { own: 'default', row: cloud }, miniAsleep: true })
    const desktop = install()
    await desktop.connections!.list()
    const relayTickets = () => requests.filter(entry => entry.search === '?socket=relay').length

    // The store's redial after this gateway restarted (wake: false): refused without minting the
    // socket's relay ticket, so the relay never mints the machine's ws-ticket that would wake it.
    await expect(desktop.getGatewayWsUrlFor!({ connectionId: 'mini', profile: 'default', wake: false })).rejects.toThrow(
      CloudMachineAsleepError
    )
    expect(relayTickets()).toBe(0)
    // The user's open (wake: true) dials it.
    await expect(
      desktop.getGatewayWsUrlFor!({ connectionId: 'mini', profile: 'default', wake: true })
    ).resolves.toMatchObject({ ok: true })
    expect(relayTickets()).toBe(1)
  })

  it('keeps the agents a Cloud machine last answered with listed once it falls asleep', async () => {
    servingGateway()
    const desktop = install()
    await desktop.getAgentRoster!()
    servingGateway({ miniAsleep: true })
    const roster = await desktop.getAgentRoster!()

    expect(roster.agents.filter(agent => agent.connectionId === 'mini').map(agent => agent.profile)).toEqual([
      'default',
      'research'
    ])
    expect(roster.sources.find(source => source.connectionId === 'mini')).toMatchObject({
      error: 'connect-on-demand',
      reachable: true
    })
  })

  it("lists a saved gateway's installed but unserved profile as unreachable and refuses its dial", async () => {
    // Mini serves only its own `default`; `research` is installed there but parked or standalone.
    servingGateway({ miniServes: ['default'] })
    const desktop = install()
    const roster = await desktop.getAgentRoster!()

    expect(
      roster.agents.filter(agent => agent.connectionId === 'mini').map(agent => [agent.profile, agent.reachable])
    ).toEqual([
      ['default', undefined],
      ['research', false]
    ])
    await expect(desktop.getGatewayWsUrlFor!({ connectionId: 'mini', profile: 'research' })).rejects.toBeInstanceOf(
      UnservedProfileError
    )
    await expect(desktop.getGatewayWsUrlFor!({ connectionId: 'mini', profile: 'default' })).resolves.toMatchObject({
      ok: true
    })
  })

  it('opens a profile created on a saved gateway since the last roster read', async () => {
    // Mini serves its `default`; `fresh` is created there, and served, after the roster was read.
    const miniProfiles = ['default', 'research']
    const miniServes = ['default']
    servingGateway({ miniProfiles, miniServes })
    const desktop = install()
    await desktop.getAgentRoster!()

    miniProfiles.push('fresh')
    miniServes.push('fresh')

    await expect(desktop.getGatewayWsUrlFor!({ connectionId: 'mini', profile: 'fresh' })).resolves.toMatchObject({
      ok: true
    })
    await expect(desktop.getGatewayWsUrlFor!({ connectionId: 'mini', profile: 'research' })).rejects.toBeInstanceOf(
      UnservedProfileError
    )
  })

  it("reads a re-pointed connection's served profiles afresh though it keeps its id", async () => {
    // Native Desktop edits Mini to point at another gateway, keeping the id `mini`. The new one has
    // the same profiles installed but runs as, and serves, `research` only.
    const mini = { own: 'default', row: MINI }
    const miniServes = ['default']
    servingGateway({ mini, miniServes })
    const desktop = install()
    await desktop.getAgentRoster!()

    mini.own = 'research'
    mini.row = { ...MINI, url: 'https://mini-2.example.ts.net' }
    miniServes.splice(0, miniServes.length)
    const roster = await desktop.getAgentRoster!()

    expect(
      roster.agents.filter(agent => agent.connectionId === 'mini').map(agent => [agent.profile, agent.reachable])
    ).toEqual([
      ['default', false],
      ['research', undefined]
    ])
    await expect(desktop.getGatewayWsUrlFor!({ connectionId: 'mini', profile: 'research' })).resolves.toMatchObject({
      ok: true
    })
  })

  it('lists a saved gateway that never answers as unreachable without holding the roster', async () => {
    servingGateway({ miniStalled: true })
    vi.useFakeTimers()
    let settled = false
    const pending = install().getAgentRoster!().finally(() => (settled = true))

    await vi.advanceTimersByTimeAsync(RELAYED_ROSTER_TIMEOUT_MS)
    expect(settled).toBe(true)

    const roster = await pending
    expect(roster.agents.map(agent => [agent.connectionId, agent.profile])).toEqual([['local', 'default']])
    expect(roster.sources.map(source => [source.connectionId, source.reachable])).toEqual([
      ['local', true],
      ['mini', false]
    ])
  })

  it('lists each saved gateway as its own roster source under its registry id and label', async () => {
    servingGateway()
    const roster = await install().getAgentRoster!()

    expect(roster.sources.map(source => [source.connectionId, source.kind, source.label])).toEqual([
      ['local', 'local', 'Hub'],
      ['mini', 'remote', 'Mini']
    ])
    expect(roster.agents.find(agent => agent.connectionId === 'mini')).toMatchObject({
      connectionKind: 'remote',
      connectionLabel: 'Mini'
    })
    // The landing machine's own row carries the saved connection's label, so its default agent reads "Hub".
    expect(roster.agents.find(agent => agent.connectionId === 'local')).toMatchObject({ connectionKind: 'local', connectionLabel: 'Hub' })
  })

  it('reaches only its own gateway where the host serves no saved connections', async () => {
    const requests = servingGateway()
    const desktop = install({ surface: 'dashboard' })

    expect(desktop.connections).toBeUndefined()
    await expect(desktop.getConnectionFor!({ connectionId: 'mini' })).rejects.toThrow(/mini/)
    expect(requests.some(request => request.path.includes('/relay/'))).toBe(false)
  })
})

describe('saved SSH machines in the Webapp', () => {
  function sshGateway({
    box = { own: 'default', row: SSH_BOX },
    boxDelayMs = 0,
    boxError,
    boxProfiles = ['default', 'research'],
    boxServes,
    boxStalled = false,
    includeStalledMini = false
  }: {
    box?: { own: string; row: DesktopRegistryConnection }
    boxDelayMs?: number
    boxError?: { body: unknown; status: number }
    boxProfiles?: string[]
    boxServes?: string[]
    boxStalled?: boolean
    includeStalledMini?: boolean
  } = {}) {
    const signals = new Map<string, AbortSignal | undefined>()

    const fetchMock = vi.fn(async (url: URL, init?: RequestInit) => {
      const path = url.pathname

      if (path === '/hermes/api/gateway-connections') {
        const rows = includeStalledMini ? [MINI, box.row] : [box.row]

        return json(registryWith(rows))
      }

      if (path === '/hermes/api/profiles') {
        return json({ profiles: [{ name: 'default' }] })
      }

      if (path === '/hermes/api/relay/mini/api/profiles') {
        signals.set('mini', init?.signal ?? undefined)

        return new Promise<Response>((_resolve, reject) =>
          init?.signal?.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError')))
        )
      }

      if (path === '/hermes/api/relay/box/api/profiles') {
        signals.set('box', init?.signal ?? undefined)

        if (boxStalled) {
          return new Promise<Response>((_resolve, reject) =>
            init?.signal?.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError')))
          )
        }

        if (boxDelayMs > 0) {
          await new Promise<void>((resolve, reject) => {
            const timer = window.setTimeout(resolve, boxDelayMs)

            init?.signal?.addEventListener('abort', () => {
              window.clearTimeout(timer)
              reject(new DOMException('aborted', 'AbortError'))
            })
          })
        }

        if (boxError) {
          return json(boxError.body, boxError.status)
        }

        return json({ profiles: boxProfiles.map(name => ({ name })) })
      }

      if (path === '/hermes/api/relay/box/api/status') {
        return json(boxServes ? { gateway_shared_with: boxServes } : {})
      }

      if (path === '/hermes/api/relay/box/api/profiles/active') {
        return json({ active: box.own, current: box.own })
      }

      if (path.endsWith('/api/webapp/socket-ticket')) {
        return json({ ticket: `hub-${url.searchParams.get('socket')}`, ttl_seconds: 30 })
      }

      return json({})
    })

    vi.stubGlobal('fetch', fetchMock)

    return { fetchMock, signals }
  }

  it('leaves a tool-only SSH machine out of the roster and never relays to it', async () => {
    const { fetchMock } = sshGateway({
      box: { own: 'default', row: { ...SSH_BOX, agentExec: true, agentToolsOnly: true } }
    })
    const desktop = install()
    const roster = await desktop.getAgentRoster!()

    expect(roster.sources.map(source => [source.connectionId, source.reachable])).toEqual([['local', true]])
    expect(roster.agents.some(agent => agent.connectionId === 'box')).toBe(false)
    expect(fetchMock.mock.calls.some(([url]) => String(url).includes('/api/relay/box/'))).toBe(false)
    // It stays in the saved machine list for Settings → Machines.
    expect((await desktop.connections!.list()).connections.map(row => row.id)).toContain('box')
  })

  it("lists a saved SSH machine's profiles in the roster and opens its descriptor, socket and pop-out through the relay", async () => {
    sshGateway({ boxServes: ['default', 'research'] })
    window.history.replaceState(null, '', '/hermes?profile=default#/local-chat')
    const desktop = install()
    const { open } = browserOpensWebappWindows()

    const roster = await desktop.getAgentRoster!()
    expect(
      roster.agents
        .filter(agent => agent.connectionId === 'box')
        .map(agent => [agent.profile, agent.connectionKind, agent.connectionLabel])
    ).toEqual([
      ['default', 'ssh', 'Work Box'],
      ['research', 'ssh', 'Work Box']
    ])
    expect(roster.sources).toContainEqual({
      connectionId: 'box',
      kind: 'ssh',
      label: 'Work Box',
      reachable: true
    })

    const connection = await desktop.getConnectionFor!({ connectionId: 'box', profile: 'research' })
    expect(connection).toMatchObject({
      connectionId: 'box',
      mode: 'remote',
      profile: 'research',
      registryScoped: true,
      remoteHost: 'operator@box.example:2222',
      remoteKind: 'ssh'
    })

    const dial = (await desktop.getGatewayWsUrlFor!({ connectionId: 'box', profile: 'research' })) as {
      ok: boolean
      wsUrl: string
    }

    expect(dial.ok).toBe(true)
    const dialUrl = new URL(dial.wsUrl)
    expect(dialUrl.pathname).toBe('/hermes/api/relay/box/api/ws')
    expect(dialUrl.searchParams.get('profile')).toBe('research')
    expect(dialUrl.searchParams.get('relay_ticket')).toBe('hub-relay')

    const popped = await desktop.openSessionWindow('s1', { connectionId: 'box', profile: 'research' })
    expect(popped).toEqual({ ok: true })
    const poppedUrl = new URL(String(open.mock.calls[0]?.[0]))
    expect(poppedUrl.searchParams.get('connectionId')).toBe('box')
    expect(poppedUrl.searchParams.get('profile')).toBe('research')
    expect(poppedUrl.hash).toBe('#/s1')
  })

  it('gives a cold SSH machine past its 15 s connect window while keeping 8 s for remote rows', async () => {
    vi.useFakeTimers()
    const { signals } = sshGateway({ boxDelayMs: 16_000, includeStalledMini: true })
    let settled = false
    const pending = install().getAgentRoster!().finally(() => (settled = true))

    await vi.advanceTimersByTimeAsync(RELAYED_ROSTER_TIMEOUT_MS)
    expect(signals.get('mini')?.aborted).toBe(true)
    expect(signals.get('box')?.aborted).toBe(false)
    expect(settled).toBe(false)

    await vi.advanceTimersByTimeAsync(7_500)
    expect(signals.get('box')?.aborted).toBe(false)
    expect(settled).toBe(false)

    await vi.advanceTimersByTimeAsync(500)
    const roster = await pending
    expect(settled).toBe(true)
    expect(roster.agents.filter(agent => agent.connectionId === 'box').map(agent => agent.profile)).toEqual([
      'default',
      'research'
    ])
    expect(roster.sources.map(source => [source.connectionId, source.reachable])).toEqual([
      ['local', true],
      ['mini', false],
      ['box', true]
    ])
  })

  it('bounds a hung SSH machine so it still settles as unreachable without holding the roster forever', async () => {
    vi.useFakeTimers()
    sshGateway({ boxStalled: true })
    let settled = false
    const pending = install().getAgentRoster!().finally(() => (settled = true))

    await vi.advanceTimersByTimeAsync(15_500)
    expect(settled).toBe(false)

    await vi.advanceTimersByTimeAsync(15_000)
    const roster = await pending
    expect(settled).toBe(true)
    expect(roster.agents.map(agent => [agent.connectionId, agent.profile])).toEqual([['local', 'default']])
    expect(roster.sources.map(source => [source.connectionId, source.reachable])).toEqual([
      ['local', true],
      ['box', false]
    ])
  })

  it('surfaces a Windows serving host unsupported-platform refusal as plain text on the roster source', async () => {
    const refusal = 'Gateway SSH connections need OpenSSH ControlMaster, which Windows does not support.'

    sshGateway({
      boxError: {
        body: { connection_id: 'box', detail: refusal, error: 'relay_reconnect' },
        status: 409
      }
    })

    const roster = await install().getAgentRoster!()
    expect(roster.agents.filter(agent => agent.connectionId === 'box')).toEqual([])
    expect(roster.sources.find(source => source.connectionId === 'box')).toEqual({
      connectionId: 'box',
      error: refusal,
      kind: 'ssh',
      label: 'Work Box',
      reachable: false
    })
  })

  it('brackets an IPv6 SSH host before appending a non-default port on the connection descriptor', async () => {
    sshGateway({ box: { own: 'default', row: { ...SSH_BOX, host: '2001:db8::1', port: 2222 } } })
    const desktop = install()
    await desktop.connections!.list()

    const connection = await desktop.getConnectionFor!({ connectionId: 'box', profile: 'default' })
    expect(connection).toMatchObject({
      remoteHost: 'operator@[2001:db8::1]:2222',
      remoteKind: 'ssh'
    })
  })

  it.each([
    ['user', { user: 'bob' }],
    ['keyPath', { keyPath: '/keys/other' }],
    ['remoteHermesPath', { remoteHermesPath: '/opt/hermes/bin/hermes' }],
    ['remoteProfile', { remoteProfile: 'ops' }]
  ] as const)('reports an edited SSH %s as updated and re-reads its served profiles', async (_field, patch) => {
    const box = { own: 'default', row: { ...SSH_BOX, user: 'alice' } }
    const boxServes = ['default']
    sshGateway({ box, boxServes })
    const desktop = install()
    await desktop.getAgentRoster!()

    const events: string[] = []
    desktop.connections!.onChanged!(event => events.push(`${event.connectionId}:${event.reason}`))

    box.own = 'research'
    box.row = { ...box.row, ...patch }
    boxServes.splice(0, boxServes.length)
    await desktop.connections!.list()
    expect(events).toEqual(['box:updated'])

    const roster = await desktop.getAgentRoster!()
    expect(
      roster.agents.filter(agent => agent.connectionId === 'box').map(agent => [agent.profile, agent.reachable])
    ).toEqual([
      ['default', false],
      ['research', undefined]
    ])
  })

  it('merges saved remote gateways into all-profiles sidebar reads without starving remote-only profiles or waking asleep ones', async () => {
    const requests: RecordedRequest[] = []
    const localRows = Array.from({ length: 50 }, (_, index) => ({
      id: `local-${index}`,
      last_active: 2000 - index,
      profile: 'default',
      title: `Local ${index}`
    }))
    const miniRows = [
      { id: 'mini-unpinned-1', last_active: 1500, profile: 'agent-a', title: 'Remote unpinned chat' },
      { id: 'mini-pinned-1', last_active: 1000, pinned: true, profile: 'agent-a', title: 'Remote pinned chat' }
    ]

    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: URL, init?: RequestInit) => {
        const path = url.pathname
        const background = recorded(requests, url, init)

        if (path === '/hermes/api/gateway-connections') {
          return json(registryWith([MINI]))
        }

        if (path === '/hermes/api/profiles/sessions/sidebar') {
          return json({
            cron: { sessions: [] },
            errors: [],
            messaging: { sessions: [], total: 0 },
            recents: { profile_totals: { default: 50 }, sessions: localRows, total: 50 }
          })
        }

        if (path === '/hermes/api/relay/mini/api/profiles/sessions/sidebar') {
          expect(background).toBe(true)
          expect(url.searchParams.has('profile')).toBe(false)

          return json({
            cron: { sessions: [] },
            errors: [],
            messaging: { sessions: [], total: 0 },
            recents: { profile_totals: { 'agent-a': 2 }, sessions: miniRows, total: 2 }
          })
        }

        return json({})
      })
    )

    const desktop = install()
    const sidebar = await desktop.api<{
      recents: {
        sessions: Array<{ connection_id?: string; id: string; profile?: string }>
        uncovered_connections?: string[]
      }
    }>({
      path: '/api/profiles/sessions/sidebar?recents_profile=all&recents_limit=50&cron_limit=50&messaging_limit=100',
      profile: 'local-only-ambient'
    })

    const miniRecents = sidebar.recents.sessions.filter(row => row.connection_id === 'mini')
    expect(miniRecents.map(row => `${row.profile}:${row.id}`)).toEqual([
      'agent-a:mini-unpinned-1',
      'agent-a:mini-pinned-1'
    ])
    expect(sidebar.recents.sessions.filter(row => row.connection_id === 'local')).toHaveLength(50)
    expect(sidebar.recents.uncovered_connections).toEqual([])
    expect(
      requests.some(req => req.path === '/hermes/api/relay/mini/api/profiles/sessions/sidebar' && req.background)
    ).toBe(true)
  })

  it('reports sleeping saved gateways in uncovered_connections without failing the sidebar read', async () => {
    const requests = servingGateway({ miniAsleep: true })
    const desktop = install()
    await desktop.connections!.list()

    const sidebar = await desktop.api<{
      recents: { sessions?: unknown[]; uncovered_connections?: string[] }
    }>({
      path: '/api/profiles/sessions/sidebar?recents_profile=all&recents_limit=50'
    })

    expect(sidebar.recents.uncovered_connections).toEqual(['mini'])
    expect(
      requests.some(req => req.path === '/hermes/api/relay/mini/api/profiles/sessions/sidebar' && req.background)
    ).toBe(true)
  })

  it('excludes non-archived pinned backfill rows when merging archived=only pages across gateways', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: URL) => {
        if (url.pathname === '/hermes/api/gateway-connections') {
          return json(registryWith([MINI]))
        }

        if (url.pathname === '/hermes/api/profiles/sessions') {
          return json({ sessions: [{ archived: false, id: 'local-pin', pinned: true, profile: 'default' }], total: 0 })
        }

        if (url.pathname === '/hermes/api/relay/mini/api/profiles/sessions') {
          return json({
            sessions: [
              { archived: true, id: 'mini-arch', pinned: false, profile: 'agent-a' },
              { archived: false, id: 'mini-pin', pinned: true, profile: 'agent-a' }
            ],
            total: 1
          })
        }

        return json({})
      })
    )

    const desktop = install()
    const page = await desktop.api<{ sessions: Array<{ connection_id?: string; id: string }> }>({
      path: '/api/profiles/sessions?limit=500&offset=0&archived=only&order=recent&profile=all'
    })

    expect(page.sessions.map(row => `${row.connection_id}:${row.id}`)).toEqual(['mini:mini-arch'])
  })

  it('keeps a secondary gateway covered on partial per-profile HTTP 200 failures and emits connection-tagged profile errors', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: URL) => {
        if (url.pathname === '/hermes/api/gateway-connections') {
          return json(registryWith([MINI]))
        }

        if (url.pathname === '/hermes/api/profiles/sessions/sidebar') {
          return json({
            cron: { sessions: [] },
            errors: [],
            messaging: { sessions: [], total: 0 },
            recents: {
              profile_totals: { default: 1 },
              sessions: [{ id: 'local-1', last_active: 2000, profile: 'default' }],
              total: 1
            }
          })
        }

        if (url.pathname === '/hermes/api/relay/mini/api/profiles/sessions/sidebar') {
          return json({
            cron: { sessions: [] },
            errors: [{ error: 'database is locked', profile: 'agent-a' }],
            messaging: { sessions: [], total: 0 },
            recents: {
              errors: [{ error: 'database is locked', profile: 'agent-a' }],
              profiles_failed: { 'agent-a': { error: 'database is locked', failed: true, retry: true } },
              sessions: [{ id: 'mini-default-1', last_active: 1000, profile: 'default' }],
              total: 1
            }
          })
        }

        return json({})
      })
    )

    const desktop = install()
    const sidebar = await desktop.api<{
      errors?: Array<{ connection_id?: string; error?: string; profile?: string }>
      recents: {
        errors?: Array<{ connection_id?: string; error?: string; profile?: string }>
        profiles_failed?: string[]
        sessions: Array<{ connection_id?: string; id: string }>
        uncovered_connections?: string[]
      }
    }>({
      path: '/api/profiles/sessions/sidebar?recents_profile=all&recents_limit=50'
    })

    expect(sidebar.recents.sessions.map(row => `${row.connection_id}:${row.id}`)).toEqual([
      'local:local-1',
      'mini:mini-default-1'
    ])
    expect(sidebar.recents.uncovered_connections).toEqual([])
    // Partial per-profile secondary scan errors are tagged with the failing gateway's
    // `connection_id` so carry-forward preserves only that gateway's failed profile while
    // healthy sibling profiles on the same gateway remain covered.
    expect(sidebar.recents.errors).toEqual([
      { connection_id: 'mini', error: 'database is locked', profile: 'agent-a' }
    ])
    expect(sidebar.recents.profiles_failed).toBeUndefined()
    expect(sidebar.errors).toEqual([])
  })

  it('marks a secondary gateway uncovered on whole-slice HTTP 200 failed: true without polluting errors', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: URL) => {
        if (url.pathname === '/hermes/api/gateway-connections') {
          return json(registryWith([MINI]))
        }

        if (url.pathname === '/hermes/api/profiles/sessions/sidebar') {
          return json({
            cron: { sessions: [] },
            errors: [],
            messaging: { sessions: [], total: 0 },
            recents: {
              profile_totals: { default: 1 },
              sessions: [{ id: 'local-1', last_active: 1000, profile: 'default' }],
              total: 1
            }
          })
        }

        if (url.pathname === '/hermes/api/relay/mini/api/profiles/sessions/sidebar') {
          return json({
            cron: { sessions: [] },
            errors: [],
            messaging: { sessions: [], total: 0 },
            recents: {
              failed: true,
              sessions: [],
              total: 0
            }
          })
        }

        return json({})
      })
    )

    const desktop = install()
    const sidebar = await desktop.api<{
      recents: {
        errors?: Array<{ connection_id?: string; error?: string; profile?: string }>
        sessions: Array<{ connection_id?: string; id: string }>
        uncovered_connections?: string[]
      }
    }>({
      path: '/api/profiles/sessions/sidebar?recents_profile=all&recents_limit=50'
    })

    expect(sidebar.recents.sessions.map(row => `${row.connection_id}:${row.id}`)).toEqual(['local:local-1'])
    expect(sidebar.recents.uncovered_connections).toEqual(['mini'])
    expect(sidebar.recents.errors).toBeUndefined()
  })

  it('marks local uncovered and keeps primary failure errors when local returns failed: true alongside a partial secondary failure', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: URL) => {
        if (url.pathname === '/hermes/api/gateway-connections') {
          return json(registryWith([MINI]))
        }

        if (url.pathname === '/hermes/api/profiles/sessions/sidebar') {
          return json({
            cron: { sessions: [] },
            errors: [{ error: 'primary io error', profile: 'default' }],
            messaging: { sessions: [], total: 0 },
            recents: {
              errors: [{ error: 'primary io error', profile: 'default' }],
              failed: true,
              sessions: [],
              total: 0
            }
          })
        }

        if (url.pathname === '/hermes/api/relay/mini/api/profiles/sessions/sidebar') {
          return json({
            cron: { sessions: [] },
            errors: [],
            messaging: { sessions: [], total: 0 },
            recents: {
              errors: [{ error: 'mini locked', profile: 'work' }],
              sessions: [{ id: 'mini-ok', last_active: 1000, profile: 'default' }],
              total: 1
            }
          })
        }

        return json({})
      })
    )

    const desktop = install()
    const sidebar = await desktop.api<{
      recents: {
        errors?: Array<{ connection_id?: string; error?: string; profile?: string }>
        sessions: Array<{ connection_id?: string; id: string }>
        uncovered_connections?: string[]
      }
    }>({
      path: '/api/profiles/sessions/sidebar?recents_profile=all&recents_limit=50'
    })

    expect(sidebar.recents.uncovered_connections).toEqual(['local'])
    expect(sidebar.recents.errors).toEqual([
      { connection_id: 'local', error: 'primary io error', profile: 'default' },
      { connection_id: 'mini', error: 'mini locked', profile: 'work' }
    ])
  })

  it('falls back to legacy /api/sessions for an older primary gateway without discarding healthy secondaries', async () => {
    const primaryRows = Array.from({ length: 120 }, (_, index) => ({
      id: `primary-legacy-${index}`,
      last_active: 4000 - index,
      profile: 'default'
    }))
    const primaryLegacyLimits: number[] = []

    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: URL) => {
        if (url.pathname === '/hermes/api/gateway-connections') {
          return json(registryWith([MINI]))
        }

        if (url.pathname === '/hermes/api/profiles/sessions') {
          return json({ detail: 'Not Found' }, 404)
        }

        if (url.pathname === '/hermes/api/sessions') {
          const limit = Number(url.searchParams.get('limit') || 20)
          const offset = Number(url.searchParams.get('offset') || 0)
          primaryLegacyLimits.push(limit)

          if (limit > 100) {
            return json({ detail: 'limit must be <= 100' }, 422)
          }

          return json({
            sessions: primaryRows.slice(offset, offset + limit),
            total: primaryRows.length
          })
        }

        if (url.pathname === '/hermes/api/relay/mini/api/profiles/sessions') {
          return json({
            sessions: [{ id: 'mini-1', last_active: 5000, profile: 'agent-a' }],
            total: 1
          })
        }

        return json({})
      })
    )

    const desktop = install()
    const result = await desktop.api<{
      sessions: Array<{ connection_id?: string; id: string }>
      uncovered_connections?: string[]
    }>({
      path: '/api/profiles/sessions?limit=500&offset=0&order=recent&profile=all'
    })

    expect(primaryLegacyLimits).toEqual([100, 20])
    expect(result.uncovered_connections).toEqual([])
    expect(result.sessions.filter(row => row.connection_id === 'local')).toHaveLength(120)
    expect(result.sessions.some(row => row.connection_id === 'mini' && row.id === 'mini-1')).toBe(true)
  })

  it('derives profiles_truncated when primary falls back from missing /sidebar to per-slice /api/profiles/sessions', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: URL) => {
        if (url.pathname === '/hermes/api/gateway-connections') {
          return json(registryWith([MINI]))
        }

        if (url.pathname === '/hermes/api/profiles/sessions/sidebar') {
          return json({ detail: 'Not Found' }, 404)
        }

        if (url.pathname === '/hermes/api/profiles/sessions') {
          const source = url.searchParams.get('source')

          if (source === 'cron') {
            return json({ sessions: [], total: 0 })
          }

          if (url.searchParams.get('exclude_sources')?.includes('cron')) {
            return json({
              sessions: [
                { id: 'local-1', last_active: 3000, profile: 'default' },
                { id: 'local-2', last_active: 2000, profile: 'default' }
              ],
              storage: { broken: 'corrupt' },
              total: 5
            })
          }

          return json({ sessions: [], total: 0 })
        }

        if (url.pathname === '/hermes/api/relay/mini/api/profiles/sessions/sidebar') {
          return json({
            cron: { sessions: [] },
            errors: [],
            messaging: { sessions: [], total: 0 },
            recents: {
              profiles_truncated: { 'agent-a': false },
              sessions: [{ id: 'mini-1', last_active: 1000, profile: 'agent-a' }],
              total: 1
            },
            storage: { 'remote-only': 'corrupt' }
          })
        }

        return json({})
      })
    )

    const desktop = install()
    const sidebar = await desktop.api<{
      recents: {
        profiles_truncated?: Record<string, boolean>
        sessions: Array<{ connection_id?: string; id: string }>
      }
      storage?: Record<string, string>
    }>({
      path: '/api/profiles/sessions/sidebar?recents_profile=all&recents_limit=2&recents_exclude=cron'
    })

    expect(sidebar.recents.profiles_truncated).toMatchObject({ default: true })
    expect(sidebar.storage).toEqual({ broken: 'corrupt' })
    expect(sidebar.recents.sessions.map(row => `${row.connection_id}:${row.id}`)).toEqual([
      'local:local-1',
      'local:local-2',
      'mini:mini-1'
    ])
  })

  it('returns healthy secondary rows with the failed primary in uncovered_connections when primary returns 503', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: URL) => {
        if (url.pathname === '/hermes/api/gateway-connections') {
          return json(registryWith([MINI]))
        }

        if (url.pathname === '/hermes/api/relay/mini/api/profiles/sessions/sidebar') {
          return json({ detail: 'service unavailable' }, 503)
        }

        if (url.pathname === '/hermes/api/profiles/sessions/sidebar') {
          return json({
            cron: { sessions: [] },
            errors: [],
            messaging: { sessions: [], total: 0 },
            recents: {
              profile_totals: { default: 1 },
              sessions: [{ id: 'local-1', last_active: 1000, profile: 'default' }],
              total: 1
            }
          })
        }

        return json({})
      })
    )

    const desktop = install()
    const sidebar = await desktop.api<{
      recents: {
        sessions: Array<{ connection_id?: string; id: string }>
        uncovered_connections?: string[]
      }
    }>({
      connectionId: 'mini',
      path: '/api/profiles/sessions/sidebar?recents_profile=all&recents_limit=50'
    })

    expect(sidebar.recents.sessions.map(row => `${row.connection_id}:${row.id}`)).toEqual(['local:local-1'])
    expect(sidebar.recents.uncovered_connections).toEqual(['mini'])
  })

  it('rethrows the primary error when both primary and every secondary fail', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: URL) => {
        if (url.pathname === '/hermes/api/gateway-connections') {
          return json(registryWith([MINI]))
        }

        return json({ detail: 'service unavailable' }, 503)
      })
    )

    const desktop = install()

    await expect(
      desktop.api({
        connectionId: 'mini',
        path: '/api/profiles/sessions/sidebar?recents_profile=all&recents_limit=50'
      })
    ).rejects.toThrow(/503/)
  })

  it('starts the primary sidebar read without waiting for a stalled cold registry discovery request', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: URL) => {
        if (url.pathname === '/hermes/api/gateway-connections') {
          return new Promise(() => undefined)
        }

        if (url.pathname === '/hermes/api/profiles/sessions/sidebar') {
          return json({
            cron: { sessions: [] },
            errors: [],
            messaging: { sessions: [], total: 0 },
            recents: {
              profile_totals: { default: 1 },
              sessions: [{ id: 'local-1', last_active: 1000, profile: 'default' }],
              total: 1
            }
          })
        }

        return json({})
      })
    )

    const desktop = install()
    const sidebar = await desktop.api<{
      recents: { sessions: Array<{ connection_id?: string; id: string }> }
    }>({
      path: '/api/profiles/sessions/sidebar?recents_profile=all&recents_limit=50',
      timeoutMs: 30
    })

    expect(sidebar.recents.sessions.map(row => `${row.connection_id}:${row.id}`)).toEqual(['local:local-1'])
  })

  it('applies requested offset on the single-gateway fast path when no saved remotes exist', async () => {
    const localRows = Array.from({ length: 600 }, (_, index) => ({
      archived: true,
      id: `local-arch-${index}`,
      last_active: 5000 - index,
      profile: 'default'
    }))

    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: URL) => {
        if (url.pathname === '/hermes/api/gateway-connections') {
          return json(registryWith([]))
        }

        if (url.pathname === '/hermes/api/profiles/sessions') {
          const limit = Number(url.searchParams.get('limit') || 20)
          const offset = Number(url.searchParams.get('offset') || 0)

          return json({
            limit,
            offset,
            sessions: localRows.slice(offset, offset + limit),
            total: localRows.length
          })
        }

        return json({})
      })
    )

    const desktop = install()
    const page2 = await desktop.api<{
      sessions: Array<{ connection_id?: string; id: string }>
      total: number
    }>({
      path: '/api/profiles/sessions?limit=500&offset=500&archived=only&order=recent&profile=all'
    })

    expect(page2.total).toBe(600)
    expect(page2.sessions).toHaveLength(100)
    expect(page2.sessions[0]).toMatchObject({ connection_id: 'local', id: 'local-arch-500' })
    expect(page2.sessions[99]).toMatchObject({ connection_id: 'local', id: 'local-arch-599' })

    // Once the empty registry is warm, subsequent single-gateway pages forward offset directly.
    const warmOffsets: number[] = []
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: URL) => {
        if (url.pathname === '/hermes/api/profiles/sessions') {
          const limit = Number(url.searchParams.get('limit') || 20)
          const offset = Number(url.searchParams.get('offset') || 0)
          warmOffsets.push(offset)

          return json({
            limit,
            offset,
            sessions: localRows.slice(offset, offset + limit),
            total: localRows.length
          })
        }

        return json({})
      })
    )

    const warmPage2 = await desktop.api<{
      sessions: Array<{ connection_id?: string; id: string }>
      total: number
    }>({
      path: '/api/profiles/sessions?limit=500&offset=500&archived=only&order=recent&profile=all'
    })

    expect(warmOffsets).toEqual([500])
    expect(warmPage2.sessions).toHaveLength(100)
    expect(warmPage2.sessions[0]).toMatchObject({ connection_id: 'local', id: 'local-arch-500' })
  })

  it('reports local in uncovered_connections when a remote gateway is primary and the local secondary read fails', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: URL) => {
        if (url.pathname === '/hermes/api/gateway-connections') {
          return json(registryWith([MINI]))
        }

        if (url.pathname === '/hermes/api/relay/mini/api/profiles/sessions/sidebar') {
          return json({
            cron: { sessions: [] },
            errors: [],
            messaging: { sessions: [], total: 0 },
            recents: {
              profile_totals: { default: 1 },
              sessions: [{ id: 'mini-1', last_active: 1000, profile: 'default' }],
              total: 1
            }
          })
        }

        if (url.pathname === '/hermes/api/profiles/sessions/sidebar') {
          return json({ detail: 'internal error' }, 500)
        }

        return json({})
      })
    )

    const desktop = install()
    const sidebar = await desktop.api<{
      recents: {
        sessions: Array<{ connection_id?: string; id: string }>
        uncovered_connections?: string[]
      }
    }>({
      connectionId: 'mini',
      path: '/api/profiles/sessions/sidebar?recents_profile=all&recents_limit=50'
    })

    expect(sidebar.recents.sessions.map(row => `${row.connection_id}:${row.id}`)).toEqual(['mini:mini-1'])
    expect(sidebar.recents.uncovered_connections).toEqual(['local'])
  })

  it('paginates multi-gateway archive pages past offset=500 without double-slicing rows away', async () => {
    const localArchived = Array.from({ length: 600 }, (_, index) => ({
      archived: true,
      id: `local-arch-${index}`,
      last_active: 5000 - index,
      profile: 'default'
    }))
    const miniArchived = Array.from({ length: 5 }, (_, index) => ({
      archived: true,
      id: `mini-arch-${index}`,
      last_active: 4300 - index,
      profile: 'agent-a'
    }))

    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: URL) => {
        if (url.pathname === '/hermes/api/gateway-connections') {
          return json(registryWith([MINI]))
        }

        const offset = Number(url.searchParams.get('offset') || 0)
        const limit = Number(url.searchParams.get('limit') || 50)

        if (url.pathname === '/hermes/api/profiles/sessions') {
          expect(limit).toBeLessThanOrEqual(500)

          return json({
            sessions: localArchived.slice(offset, offset + limit),
            total: localArchived.length
          })
        }

        if (url.pathname === '/hermes/api/relay/mini/api/profiles/sessions') {
          expect(limit).toBeLessThanOrEqual(500)

          return json({
            sessions: miniArchived.slice(offset, offset + limit),
            total: miniArchived.length
          })
        }

        return json({})
      })
    )

    const desktop = install()
    const page2 = await desktop.api<{
      sessions: Array<{ connection_id?: string; id: string }>
      total: number
    }>({
      path: '/api/profiles/sessions?limit=500&offset=500&archived=only&order=recent&profile=all'
    })

    expect(page2.total).toBe(605)
    expect(page2.sessions).toHaveLength(105)
    expect(page2.sessions[0]).toMatchObject({ connection_id: 'local', id: 'local-arch-500' })
    expect(page2.sessions[99]).toMatchObject({ connection_id: 'local', id: 'local-arch-599' })
    expect(page2.sessions[100]).toMatchObject({ connection_id: 'mini', id: 'mini-arch-0' })
    expect(page2.sessions[104]).toMatchObject({ connection_id: 'mini', id: 'mini-arch-4' })
  })

  it('pages legacy /api/sessions fallback at <=100 rows per request and preserves pinned backfill', async () => {
    const legacyRows = Array.from({ length: 135 }, (_, index) => ({
      archived: false,
      id: `legacy-${index}`,
      last_active: 3000 - index,
      pinned: index === 134,
      profile: 'default'
    }))
    const legacyLimits: number[] = []

    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: URL) => {
        if (url.pathname === '/hermes/api/gateway-connections') {
          return json(registryWith([MINI]))
        }

        if (url.pathname === '/hermes/api/profiles/sessions') {
          return json({ sessions: [{ id: 'local-0', last_active: 4000, profile: 'default' }], total: 1 })
        }

        if (url.pathname === '/hermes/api/relay/mini/api/profiles/sessions') {
          return json({ detail: 'Not Found' }, 404)
        }

        if (url.pathname === '/hermes/api/relay/mini/api/sessions') {
          const limit = Number(url.searchParams.get('limit') || 20)
          const offset = Number(url.searchParams.get('offset') || 0)
          legacyLimits.push(limit)

          if (limit > 100) {
            return json({ detail: 'limit must be <= 100' }, 422)
          }

          const window = legacyRows.slice(offset, offset + limit)
          // Legacy `/api/sessions` backfills aged-out pinned rows past the window.
          const pinnedBackfill = legacyRows.slice(offset + limit).filter(row => row.pinned)

          return json({
            sessions: [...window, ...pinnedBackfill],
            total: legacyRows.length
          })
        }

        return json({})
      })
    )

    const desktop = install()
    const result = await desktop.api<{
      sessions: Array<{ connection_id?: string; id: string }>
      uncovered_connections?: string[]
    }>({
      path: '/api/profiles/sessions?limit=500&offset=0&order=recent&profile=all'
    })

    expect(legacyLimits).toEqual([100, 35])
    expect(result.uncovered_connections).toEqual([])
    expect(result.sessions.filter(row => row.connection_id === 'mini')).toHaveLength(135)
    expect(result.sessions.some(row => row.connection_id === 'mini' && row.id === 'legacy-134')).toBe(true)
  })

  it('keeps relayed secondary pop-out session lists isolated from Hub and other gateways', async () => {
    const requests: RecordedRequest[] = []
    const sidebarPage = (id: string, lastActive: number) =>
      json({
        cron: { sessions: [] },
        errors: [],
        messaging: { sessions: [], total: 0 },
        recents: { profile_totals: { default: 1 }, sessions: [{ id, last_active: lastActive, profile: 'default' }], total: 1 }
      })
    window.history.replaceState(null, '', '/hermes/?win=secondary&connectionId=mini&profile=default')

    try {
      vi.stubGlobal(
        'fetch',
        vi.fn(async (url: URL, init?: RequestInit) => {
          recorded(requests, url, init)
          if (url.pathname === '/hermes/api/gateway-connections') {
            return json(registryWith([MINI]))
          }

          if (url.pathname === '/hermes/api/profiles/sessions/sidebar') {
            return sidebarPage('hub-1', 2000)
          }

          if (url.pathname === '/hermes/api/relay/mini/api/profiles/sessions/sidebar') {
            return sidebarPage('mini-1', 1000)
          }

          return json({})
        })
      )

      const desktop = install()
      const sidebar = await desktop.api<{ recents: { sessions: Array<{ connection_id?: string; id: string }> } }>({
        connectionId: 'mini',
        path: '/api/profiles/sessions/sidebar?recents_profile=all&recents_limit=50'
      })

      expect(sidebar.recents.sessions).toEqual([
        expect.objectContaining({ connection_id: 'mini', id: 'mini-1', profile: 'default' })
      ])
      expect(requests.some(req => req.path === '/hermes/api/profiles/sessions/sidebar')).toBe(false)
      expect(requests.some(req => req.path === '/hermes/api/relay/mini/api/profiles/sessions/sidebar')).toBe(true)
    } finally {
      window.history.replaceState(null, '', '/hermes/')
    }
  })

  it('preserves legacy /api/sessions fallback in a pinned relayed pop-out without calling Hub', async () => {
    const requests: RecordedRequest[] = []
    const legacyRows = Array.from({ length: 135 }, (_, index) => ({
      archived: false,
      id: `mini-legacy-${index}`,
      last_active: 3000 - index,
      pinned: index === 134,
      profile: 'default'
    }))
    const legacyLimits: number[] = []
    window.history.replaceState(null, '', '/hermes/?win=secondary&connectionId=mini&profile=default')

    try {
      vi.stubGlobal(
        'fetch',
        vi.fn(async (url: URL, init?: RequestInit) => {
          recorded(requests, url, init)
          if (url.pathname === '/hermes/api/gateway-connections') {
            return json(registryWith([MINI]))
          }

          if (
            url.pathname === '/hermes/api/relay/mini/api/profiles/sessions/sidebar' ||
            url.pathname === '/hermes/api/relay/mini/api/profiles/sessions'
          ) {
            return json({ detail: 'Not Found' }, 404)
          }

          if (url.pathname === '/hermes/api/relay/mini/api/sessions') {
            const limit = Number(url.searchParams.get('limit') || 20)
            const offset = Number(url.searchParams.get('offset') || 0)

            if (limit > 100) {
              return json({ detail: 'limit must be <= 100' }, 422)
            }
            if (url.searchParams.get('source') === 'cron' || url.searchParams.get('exclude_source') === 'cli') {
              return json({ sessions: [], total: 0 })
            }
            legacyLimits.push(limit)
            const windowRows = legacyRows.slice(offset, offset + limit)
            const pinnedBackfill = legacyRows.slice(offset + limit).filter(row => row.pinned)

            return json({ sessions: [...windowRows, ...pinnedBackfill], total: legacyRows.length })
          }

          return json({})
        })
      )

      const desktop = install()
      const sidebar = await desktop.api<{ recents: { sessions: Array<{ connection_id?: string; id: string }> } }>({
        connectionId: 'mini',
        path: '/api/profiles/sessions/sidebar?recents_profile=all&recents_limit=50&cron_limit=50&messaging_limit=100'
      })
      expect(sidebar.recents.sessions[0]).toMatchObject({ connection_id: 'mini', id: 'mini-legacy-0' })
      expect(sidebar.recents.sessions.some(row => row.id === 'mini-legacy-134')).toBe(true)

      legacyLimits.length = 0
      const archive = await desktop.api<{ sessions: Array<{ connection_id?: string; id: string }> }>({
        path: '/api/profiles/sessions?limit=500&offset=0&order=recent&profile=all'
      })
      expect(legacyLimits).toEqual([100, 35])
      expect(archive.sessions).toHaveLength(135)
      expect(archive.sessions.every(row => row.connection_id === 'mini')).toBe(true)
      expect(
        requests.some(
          req =>
            req.path === '/hermes/api/profiles/sessions/sidebar' ||
            req.path === '/hermes/api/profiles/sessions' ||
            req.path === '/hermes/api/sessions'
        )
      ).toBe(false)
    } finally {
      window.history.replaceState(null, '', '/hermes/')
    }
  })

  it('excludes non-archived pinned backfill on archived=only reads in a pinned relayed pop-out', async () => {
    window.history.replaceState(null, '', '/hermes/?win=secondary&connectionId=mini&profile=default')

    try {
      vi.stubGlobal(
        'fetch',
        vi.fn(async (url: URL) => {
          if (url.pathname === '/hermes/api/gateway-connections') {
            return json(registryWith([MINI]))
          }

          if (url.pathname === '/hermes/api/relay/mini/api/profiles/sessions') {
            expect(url.searchParams.get('offset')).toBe('500')

            return json({
              sessions: [
                { archived: true, id: 'mini-arch-500', pinned: false, profile: 'default' },
                { archived: false, id: 'mini-live-pin', pinned: true, profile: 'default' }
              ],
              total: 501
            })
          }

          return json({})
        })
      )

      const desktop = install()
      const page = await desktop.api<{ sessions: Array<{ connection_id?: string; id: string }> }>({
        connectionId: 'mini',
        path: '/api/profiles/sessions?limit=500&offset=500&archived=only&order=recent&profile=all'
      })
      expect(page.sessions.map(row => `${row.connection_id}:${row.id}`)).toEqual(['mini:mini-arch-500'])
    } finally {
      window.history.replaceState(null, '', '/hermes/')
    }
  })
})
