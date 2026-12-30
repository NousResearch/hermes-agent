import { act, cleanup, fireEvent, render } from '@testing-library/react'
import { HashRouter, Link, useLocation } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { ROUTES_AREA, routeSessionOwnerFromHash, sessionRoute } from '@/app/routes'
import { $diskPluginsScanPending } from '@/contrib/plugins-store'
import { registry } from '@/contrib/registry'
import { installBrowserDesktopBridge } from '@/lib/browser-desktop-bridge'
import { $desktopBoot } from '@/store/boot'
import {
  closeSecondaryGateways,
  isActivePrimary,
  requestGatewayForAgent,
  requestGatewayForProfile
} from '@/store/gateway'
import { $activeGatewayProfile, ensureGatewayProfile } from '@/store/profile'
import { $connection, $gatewayState } from '@/store/session'
import { clearWebappSession, seedWebappSession } from '@/test/webapp-session'

import { FakeWebSocket } from '../../../test/fake-gateway-socket'

import { takeGatewaySurvivor } from './gateway-hmr-survivor'
import { useGatewayBoot } from './use-gateway-boot'

// A Webapp tab has one socket, and the serving gateway answers it for the profile it was launched as
// whenever a request names no profile, exactly as its REST does. A tab loaded or reloaded on
// `?profile=<name>` (or opened on the origin's saved default) therefore keeps that launch profile as its
// primary and selects <name> on top of it, the way a live switch does: every request for <name> carries
// `profile`. These tests boot the real hook against the real browser bridge.

vi.mock(import('@/store/notifications'), async importOriginal => ({
  ...(await importOriginal()),
  notifyError: vi.fn()
}))

vi.mock(import('@/store/terminal-backend-warning'), () => ({
  warnIfTerminalBackendUnavailable: vi.fn(async () => false)
}))

type WebappWindow = Window & { __HERMES_DASHBOARD_PROFILE__?: string }

function Harness() {
  useGatewayBoot({
    beforeConnectionSwitch: () => undefined,
    handleGatewayEvent: () => undefined,
    handleServerRequest: () => false,
    onConnectionReady: () => undefined,
    onGatewayReady: () => undefined,
    refreshHermesConfig: async () => undefined,
    refreshSessions: async () => undefined,
    routePathname: useLocation().pathname
  })

  return (
    <>
      <Link to="/artifacts">Artifacts</Link>
      <Link to="/settings">Settings</Link>
      <Link to="/work-chat?profile=work">Work chat</Link>
    </>
  )
}

function closeSurvivor() {
  try {
    takeGatewaySurvivor()?.gateway.close()
  } catch {
    // ignore
  }
}

const originalWebSocket = globalThis.WebSocket
const mints: URL[] = []
// What the gateway reports: every installed profile on /api/profiles, the ones it serves on
// /api/status (null: a backend that does not report the set).
let installed: string[] = []
let served: null | string[] = null
const frames: { method?: string; params?: Record<string, unknown> }[] = []

async function flush() {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(0)
  })
}

function startWebappTab(url: string, launch = 'default', firstProfileLookupGate?: Promise<void>) {
  ;(window as WebappWindow).__HERMES_DASHBOARD_PROFILE__ = launch
  window.history.replaceState(null, '', url)
  seedWebappSession('served-token')
  expect(installBrowserDesktopBridge()).toBe(true)
  if (firstProfileLookupGate) {
    const desktop = window.hermesDesktop!
    const getProfileRoutes = desktop.getProfileRoutes.bind(desktop)
    vi.spyOn(desktop, 'getProfileRoutes').mockImplementationOnce(async (...args) => {
      const routes = await getProfileRoutes(...args)
      await firstProfileLookupGate
      return routes
    })
  }

  return render(
    <HashRouter useTransitions={false}>
      <Harness />
    </HashRouter>
  )
}

async function finishWebappBoot() {
  for (let i = 0; i < 10 && $desktopBoot.get().running; i += 1) {
    await flush()
  }

  expect($desktopBoot.get()).toMatchObject({ error: null, running: false })
}

/** Boot a Webapp tab at `url` against a gateway launched as `launch`; resolves once boot is done. */
async function bootWebappTab(url: string, launch = 'default') {
  startWebappTab(url, launch)
  await finishWebappBoot()
}

/** The params the tab's socket carried for one request to `profile`. */
async function sentFor(profile: string, method: string) {
  frames.length = 0
  void requestGatewayForProfile(profile, method, {}).catch(() => undefined)
  await flush()

  return frames.find(frame => frame.method === method)?.params
}

beforeEach(() => {
  closeSurvivor()
  closeSecondaryGateways()
  $activeGatewayProfile.set('default')
  $connection.set(null)
  mints.length = 0
  frames.length = 0
  installed = ['default', 'research']
  served = null
  vi.useFakeTimers()
  FakeWebSocket.mode = 'open'
  FakeWebSocket.instances = []
  FakeWebSocket.pingMode = 'pong'
  ;(globalThis as { WebSocket: unknown }).WebSocket = FakeWebSocket
  vi.spyOn(FakeWebSocket.prototype, 'send').mockImplementation(function (this: FakeWebSocket, data: string) {
    frames.push(JSON.parse(data) as (typeof frames)[number])
  })
  vi.stubGlobal(
    'fetch',
    vi.fn(async (url: URL) => {
      if (url.pathname.endsWith('/api/webapp/socket-ticket')) {
        mints.push(url)

        return new Response(JSON.stringify({ ticket: `ticket-${mints.length}` }), { status: 200 })
      }

      if (url.pathname.endsWith('/api/status')) {
        return new Response(JSON.stringify({ gateway_running: true, gateway_shared_with: served }), { status: 200 })
      }

      return new Response(JSON.stringify({ profiles: installed.map(name => ({ name })) }), { status: 200 })
    })
  )
  $gatewayState.set('idle')
  $desktopBoot.set({
    error: null,
    fakeMode: false,
    message: '',
    phase: 'init',
    progress: 0,
    running: true,
    timestamp: Date.now(),
    visible: true
  })
})

afterEach(() => {
  cleanup()
  $diskPluginsScanPending.set(false)
  closeSurvivor()
  closeSecondaryGateways()
  $connection.set(null)
  $activeGatewayProfile.set('default')
  vi.useRealTimers()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
  ;(globalThis as { WebSocket: unknown }).WebSocket = originalWebSocket
  Reflect.deleteProperty(window, 'hermesDesktop')
  delete (window as WebappWindow).__HERMES_DASHBOARD_PROFILE__
  document.documentElement.removeAttribute('data-hermes-desktop-host')
  clearWebappSession()
  window.localStorage.clear()
  window.history.replaceState(null, '', '/#/')
})

it('a tab loaded on ?profile=<name> asks its socket for that profile, by name', async () => {
  await bootWebappTab('/?profile=research#/')
  expect($activeGatewayProfile.get()).toBe('research')

  // The live-status poll and every other request for the tab's profile name it on the wire...
  expect(await sentFor('research', 'session.active_list')).toEqual({ profile: 'research' })
  // ...through the owner door a session's silence probe takes as well...
  frames.length = 0
  void requestGatewayForAgent('local', 'research', 'session.active_list', {}).catch(() => undefined)
  await flush()
  expect(frames.find(frame => frame.method === 'session.active_list')?.params).toEqual({ profile: 'research' })
  // ...and the gateway's own profile is the one a request without `profile` reaches.
  expect(await sentFor('default', 'session.active_list')).toEqual({})

  // One socket, minted for the gateway's own profile: the mint names no other.
  expect(FakeWebSocket.instances).toHaveLength(1)
  expect(mints.map(url => url.searchParams.get('profile'))).toEqual([null])
  expect($connection.get()).toMatchObject({ profile: 'research', sharedPrimary: true })
  expect(isActivePrimary()).toBe(true)
})

it('a bare tab on a gateway launched as a named profile names default when it asks for it', async () => {
  await bootWebappTab('/#/', 'research')

  expect($activeGatewayProfile.get()).toBe('research')
  expect(await sentFor('research', 'session.active_list')).toEqual({})
  expect(await sentFor('default', 'session.active_list')).toEqual({ profile: 'default' })
})

it('a bare tab opens on the saved default the same way, and records it in its address as a switch does', async () => {
  window.localStorage.setItem(
    'hermes:webapp:default-profile:/',
    JSON.stringify({ connectionId: 'local', profile: 'research' })
  )
  await bootWebappTab('/#/')

  expect($activeGatewayProfile.get()).toBe('research')
  expect(await sentFor('research', 'session.active_list')).toEqual({ profile: 'research' })
  expect(mints.map(url => url.searchParams.get('profile'))).toEqual([null])
  // Files, uploads and the terminal fall back to the address's profile whenever the connection
  // descriptor names none (a reconnect publishes the tab's own socket), so it must name this one.
  expect(new URLSearchParams(window.location.search).get('profile')).toBe('research')
})

it("a tab loaded on a profile the gateway no longer has stays on the gateway's own and names it in its address", async () => {
  await bootWebappTab('/?profile=gone#/')

  expect($activeGatewayProfile.get()).toBe('default')
  expect(await sentFor('default', 'session.active_list')).toEqual({})
  // A reload lands on the profile the tab is really on, not on the stale link's.
  expect(new URLSearchParams(window.location.search).get('profile')).toBe('default')
})

it("a tab loaded on a profile its gateway does not serve stays on the gateway's own", async () => {
  installed = ['default', 'research', 'solo']
  served = ['default', 'research']
  await bootWebappTab('/?profile=solo#/')

  expect($activeGatewayProfile.get()).toBe('default')
  expect(new URLSearchParams(window.location.search).get('profile')).toBe('default')
  expect(FakeWebSocket.instances).toHaveLength(1)
})

it('picking a profile the gateway does not serve is refused with the reason and dials nothing', async () => {
  installed = ['default', 'research', 'solo']
  served = ['default', 'research']
  await bootWebappTab('/?profile=research#/')
  expect($activeGatewayProfile.get()).toBe('research')

  await expect(ensureGatewayProfile('solo')).rejects.toMatchObject({ name: 'UnservedProfileError', profile: 'solo' })
  expect($activeGatewayProfile.get()).toBe('research')
  expect(FakeWebSocket.instances).toHaveLength(1)
  expect(mints.map(url => url.searchParams.get('profile'))).toEqual([null])
})

it('a refused pick is final: the store does not redial the profile the gateway does not serve', async () => {
  installed = ['default', 'research', 'solo']
  served = ['default', 'research']
  await bootWebappTab('/?profile=research#/')
  const dials = vi.spyOn(window.hermesDesktop!, 'getGatewayWsUrl')

  await expect(ensureGatewayProfile('solo')).rejects.toMatchObject({ name: 'UnservedProfileError', profile: 'solo' })
  // Well past the redial ladder's ceiling: every scheduled redial would have run by now.
  await act(async () => {
    await vi.advanceTimersByTimeAsync(120_000)
  })

  expect(dials.mock.calls.filter(([profile]) => profile === 'solo')).toHaveLength(1)
  expect(FakeWebSocket.instances).toHaveLength(1)
})

it("a tab reloaded on an agent's chat opens on the agent that chat's route names", async () => {
  // Opening the chat dropped the tab's own `?profile=`: only the route in the hash names the agent.
  await bootWebappTab(`/#${sessionRoute('chat-1', { connectionId: 'local', profile: 'research' })}`)

  expect($activeGatewayProfile.get()).toBe('research')
  expect($connection.get()).toMatchObject({ profile: 'research', sharedPrimary: true })
  expect(await sentFor('research', 'groups.list')).toEqual({ profile: 'research' })
  expect(new URLSearchParams(window.location.search).get('profile')).toBe('research')
  expect(routeSessionOwnerFromHash()).toEqual({ connectionId: 'local', profile: 'research' })
})

it('a direct session URL without ?profile= does not stamp the saved default profile into the address bar', async () => {
  window.localStorage.setItem(
    'hermes:webapp:default-profile:/',
    JSON.stringify({ connectionId: 'local', profile: 'research' })
  )
  await bootWebappTab('/#/remote-chat-1?connection=dados-fly&profile=default')

  expect($activeGatewayProfile.get()).toBe('default')
  expect(new URLSearchParams(window.location.search).has('profile')).toBe(false)
  expect(window.location.hash).toBe('#/remote-chat-1?connection=dados-fly&profile=default')
})

it('a default-profile session link opened on a gateway launched as a named profile keeps its default owner', async () => {
  const defaultRoute = sessionRoute('shared-1', { connectionId: 'local', profile: 'default' })
  expect(defaultRoute).toBe('/shared-1?profile=default')

  await bootWebappTab(`/#${defaultRoute}`, 'research')

  // The tab shows the agent whose chat is on screen, not the gateway's own.
  expect($activeGatewayProfile.get()).toBe('default')
  expect(new URLSearchParams(window.location.search).get('profile')).toBe('default')
  expect(routeSessionOwnerFromHash()).toEqual({ connectionId: 'local', profile: 'default' })
  expect(await sentFor('default', 'session.active_list')).toEqual({ profile: 'default' })
})

it.for([
  { path: '/late-board', outer: 'default', inner: 'research' },
  { path: '/late-board', outer: 'research', inner: 'default' },
  { path: '/LATE-BOARD', outer: 'default', inner: 'research' }
])(
  'a late plugin page $path keeps outer profile $outer over hash profile $inner',
  async ({ path, outer, inner }, { onTestFinished }) => {
    const hash = `#${path}?profile=${inner}`
    $diskPluginsScanPending.set(true)
    startWebappTab(`/?profile=${outer}${hash}`)
    await flush()

    expect($desktopBoot.get().running).toBe(true)
    expect($activeGatewayProfile.get()).toBe('default')
    expect(window.location.search).toBe(`?profile=${outer}`)
    expect(window.location.hash).toBe(hash)

    act(() => {
      onTestFinished(
        registry.register({
          area: ROUTES_AREA,
          id: 'late-board',
          data: { path: '/late-board' },
          render: () => null
        })
      )
    })
    await finishWebappBoot()

    expect($activeGatewayProfile.get()).toBe(outer)
    expect(window.location.search).toBe(`?profile=${outer}`)
    expect(window.location.hash).toBe(hash)
  }
)

it('a genuine chat uses its hash owner once plugin discovery finishes', async () => {
  const hash = '#/stored-chat?profile=research'
  $diskPluginsScanPending.set(true)
  startWebappTab(`/?profile=default${hash}`)
  await flush()

  expect($desktopBoot.get().running).toBe(true)
  expect($activeGatewayProfile.get()).toBe('default')
  expect(window.location.search).toBe('?profile=default')

  act(() => $diskPluginsScanPending.set(false))
  await finishWebappBoot()

  expect($activeGatewayProfile.get()).toBe('research')
  expect($connection.get()?.profile).toBe('research')
  expect(window.location.search).toBe('?profile=research')
  expect(window.location.hash).toBe(hash)
})

it('a profile picked during discovery wins over the original chat link without waiting for the scan', async () => {
  const hash = '#/stored-chat?profile=research'
  installed = ['default', 'research', 'work']
  $diskPluginsScanPending.set(true)
  startWebappTab(`/?profile=default${hash}`)
  await flush()

  expect($desktopBoot.get().running).toBe(true)
  expect($gatewayState.get()).toBe('open')

  await act(async () => {
    await ensureGatewayProfile('work')
    await window.hermesDesktop!.profile.remember('work')
  })
  await finishWebappBoot()

  expect($activeGatewayProfile.get()).toBe('work')
  expect($connection.get()?.profile).toBe('work')
  expect(window.location.search).toBe('?profile=work')
  expect(window.location.hash).toBe(hash)
})

it('a known page uses the tab profile without waiting for plugin discovery', async () => {
  $diskPluginsScanPending.set(true)
  await bootWebappTab('/?profile=research#/artifacts?profile=default')

  expect($activeGatewayProfile.get()).toBe('research')
  expect(window.location.search).toBe('?profile=research')
  expect(window.location.hash).toBe('#/artifacts?profile=default')
})

it.each(['', '#?source=link'])(
  'a root route with hash %j uses the tab profile while plugin discovery runs',
  async hash => {
    $diskPluginsScanPending.set(true)
    await bootWebappTab(`/?profile=research${hash}`)

    expect($activeGatewayProfile.get()).toBe('research')
    expect(window.location.search).toBe('?profile=research')
    expect(window.location.hash).toBe(hash)
  }
)

it('navigating to Artifacts finishes boot while plugin discovery runs', async () => {
  $diskPluginsScanPending.set(true)
  const tab = startWebappTab('/?profile=research#/stored-chat?profile=default')
  await flush()

  expect($desktopBoot.get().running).toBe(true)
  expect($activeGatewayProfile.get()).toBe('default')

  fireEvent.click(tab.getByRole('link', { name: 'Artifacts' }))
  await finishWebappBoot()

  expect($activeGatewayProfile.get()).toBe('research')
  expect($connection.get()?.profile).toBe('research')
  expect(window.location.search).toBe('?profile=research')
  expect(window.location.hash).toBe('#/artifacts')
})

it.each([
  { initial: 'Artifacts', hash: '#/artifacts', unresolved: false },
  { initial: 'an unresolved route', hash: '#/stored-chat?profile=default', unresolved: true }
])(
  'boot keeps the tab profile when Settings replaces Artifacts during lookup, starting on $initial',
  async ({ hash, unresolved }) => {
    const lookup = Promise.withResolvers<void>()
    $diskPluginsScanPending.set(true)
    const tab = startWebappTab(`/?profile=research${hash}`, 'default', lookup.promise)
    const getProfileRoutes = window.hermesDesktop!.getProfileRoutes
    await flush()

    if (unresolved) {
      expect(getProfileRoutes).not.toHaveBeenCalled()
      fireEvent.click(tab.getByRole('link', { name: 'Artifacts' }))
      await flush()
    }

    expect(getProfileRoutes).toHaveBeenCalledWith(['research'])
    expect($activeGatewayProfile.get()).toBe('default')

    fireEvent.click(tab.getByRole('link', { name: 'Settings' }))
    lookup.resolve()
    await finishWebappBoot()

    expect($activeGatewayProfile.get()).toBe('research')
    expect($connection.get()?.profile).toBe('research')
    expect(window.location.search).toBe('?profile=research')
    expect(window.location.hash).toBe('#/settings')
  }
)

it('boot uses the new chat owner when a chat replaces Artifacts during profile lookup', async () => {
  installed.push('work')
  const lookup = Promise.withResolvers<void>()
  const tab = startWebappTab('/?profile=research#/artifacts', 'default', lookup.promise)
  await flush()

  expect(window.hermesDesktop!.getProfileRoutes).toHaveBeenCalledWith(['research'])
  fireEvent.click(tab.getByRole('link', { name: 'Work chat' }))
  lookup.resolve()
  await finishWebappBoot()

  expect($activeGatewayProfile.get()).toBe('work')
  expect($connection.get()?.profile).toBe('work')
  expect(window.location.search).toBe('?profile=work')
  expect(window.location.hash).toBe('#/work-chat?profile=work')
})

it('a profile picked during route lookup wins over the boot profile', async () => {
  installed.push('work')
  const lookup = Promise.withResolvers<void>()
  startWebappTab('/?profile=research#/artifacts', 'default', lookup.promise)
  await flush()

  expect(window.hermesDesktop!.getProfileRoutes).toHaveBeenCalledWith(['research'])
  await act(async () => {
    await ensureGatewayProfile('work')
    await window.hermesDesktop!.profile.remember('work')
  })
  expect($activeGatewayProfile.get()).toBe('work')

  lookup.resolve()
  await flush()
  await finishWebappBoot()

  expect($activeGatewayProfile.get()).toBe('work')
  expect($connection.get()?.profile).toBe('work')
  expect(window.location.search).toBe('?profile=work')
  expect(window.location.hash).toBe('#/artifacts')
})

it('a remote new-chat draft hash URL does not stamp the saved local default or apply a stale ?profile=', async () => {
  $diskPluginsScanPending.set(true)
  window.localStorage.setItem(
    'hermes:webapp:default-profile:/',
    JSON.stringify({ connectionId: 'local', profile: 'research' })
  )
  await bootWebappTab('/#/?connection=hosted&profile=Reviewer')

  expect($activeGatewayProfile.get()).toBe('default')
  expect(new URLSearchParams(window.location.search).has('profile')).toBe(false)
  expect(window.location.hash).toBe('#/?connection=hosted&profile=Reviewer')
})
