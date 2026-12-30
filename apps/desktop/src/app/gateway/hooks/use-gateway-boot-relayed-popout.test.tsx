// @vitest-environment jsdom
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { runInNewContext } from 'node:vm'

import { act, cleanup, render } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $apiRequestScope, hermesApi } from '@/api/client'
import type { DesktopConnectionsRegistry, DesktopRegistryConnection } from '@/global'
import { installBrowserDesktopBridge } from '@/lib/browser-desktop-bridge'
import { WEBAPP_LAUNCH_REQUIRED } from '@/lib/browser-launch-session'
import { $desktopBoot } from '@/store/boot'
import { closeSecondaryGateways } from '@/store/gateway'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection, $gatewayState } from '@/store/session'
import { secondaryWindowOwnerRoute } from '@/store/windows'
import { clearWebappSession, seedWebappSession } from '@/test/webapp-session'

import { FakeWebSocket } from '../../../test/fake-gateway-socket'

import { takeGatewaySurvivor } from './gateway-hmr-survivor'
import { useGatewayBoot } from './use-gateway-boot'

vi.mock(import('@/store/notifications'), async importOriginal => ({
  ...(await importOriginal()),
  notifyError: vi.fn()
}))

vi.mock(import('@/store/terminal-backend-warning'), () => ({
  warnIfTerminalBackendUnavailable: vi.fn(async () => false)
}))

type WebappWindow = Window & {
  __HERMES_AUTH_REQUIRED__?: boolean
  __HERMES_BASE_PATH__?: string
  __HERMES_DASHBOARD_PROFILE__?: string
  __HERMES_UI_SURFACE__?: string
}

const win = window as unknown as WebappWindow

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

function registry(rows: DesktopRegistryConnection[]): DesktopConnectionsRegistry {
  return {
    connections: [LOCAL, ...rows],
    lastUsed: 'local',
    launchMode: 'primary',
    primary: 'local',
    secureTokenStorage: true,
    version: 2
  }
}

function Harness() {
  useGatewayBoot({
    beforeConnectionSwitch: () => undefined,
    handleGatewayEvent: () => undefined,
    handleServerRequest: () => false,
    onConnectionReady: () => undefined,
    onGatewayReady: () => undefined,
    refreshHermesConfig: async () => undefined,
    refreshSessions: async () => undefined
  })

  return null
}

function closeSurvivor() {
  try {
    takeGatewaySurvivor()?.gateway.close()
  } catch {
    // ignore
  }
}

const originalWebSocket = globalThis.WebSocket
const requests: URL[] = []
let savedGateways: DesktopRegistryConnection[] = []
let gated401 = false

async function flush() {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(0)
  })
}

async function bootTab(
  url: string,
  {
    authRequired = true,
    launchToken = true,
    surface = 'webapp'
  }: { authRequired?: boolean; launchToken?: boolean; surface?: string } = {}
) {
  win.__HERMES_AUTH_REQUIRED__ = authRequired
  win.__HERMES_BASE_PATH__ = '/hermes'
  win.__HERMES_DASHBOARD_PROFILE__ = 'default'
  win.__HERMES_UI_SURFACE__ = surface
  window.history.replaceState(null, '', url)

  if (!authRequired && launchToken) {
    seedWebappSession('s'.repeat(43))
  }

  expect(installBrowserDesktopBridge()).toBe(true)
  render(<Harness />)

  for (let i = 0; i < 15 && $desktopBoot.get().running; i += 1) {
    await flush()
  }
}

beforeEach(() => {
  closeSurvivor()
  closeSecondaryGateways()
  $activeGatewayProfile.set('default')
  $connection.set(null)
  $apiRequestScope.set({ connectionId: null, profile: null })
  requests.length = 0
  savedGateways = [MINI]
  gated401 = false
  vi.useFakeTimers()
  FakeWebSocket.mode = 'open'
  FakeWebSocket.instances = []
  FakeWebSocket.pingMode = 'pong'
  ;(globalThis as { WebSocket: unknown }).WebSocket = FakeWebSocket
  vi.stubGlobal(
    'fetch',
    vi.fn(async (url: URL) => {
      requests.push(url)

      if (gated401) {
        return new Response(
          JSON.stringify({ detail: 'Sign in required', error: 'session_expired', login_url: '/hermes/login?next=%2F' }),
          { headers: { 'content-type': 'application/json' }, status: 401 }
        )
      }

      if (url.pathname === '/hermes/api/gateway-connections') {
        return new Response(JSON.stringify(registry(savedGateways)), { status: 200 })
      }

      if (url.pathname === '/hermes/api/webapp/socket-ticket') {
        return new Response(JSON.stringify({ ticket: `ticket-${url.searchParams.get('socket')}` }), { status: 200 })
      }

      if (url.pathname === '/hermes/api/relay/mini/api/sessions/m1') {
        return new Response(JSON.stringify({ id: 'm1', profile: 'research', title: 'On Mini' }), { status: 200 })
      }

      if (url.pathname === '/hermes/api/profiles') {
        return new Response(JSON.stringify({ profiles: [{ name: 'default' }] }), { status: 200 })
      }

      return new Response(JSON.stringify({}), { status: 200 })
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
  closeSurvivor()
  closeSecondaryGateways()
  $connection.set(null)
  $activeGatewayProfile.set('default')
  $apiRequestScope.set({ connectionId: null, profile: null })
  vi.useRealTimers()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
  ;(globalThis as { WebSocket: unknown }).WebSocket = originalWebSocket
  Reflect.deleteProperty(window, 'hermesDesktop')
  delete win.__HERMES_AUTH_REQUIRED__
  delete win.__HERMES_BASE_PATH__
  delete win.__HERMES_DASHBOARD_PROFILE__
  delete win.__HERMES_UI_SURFACE__
  window.document.documentElement.removeAttribute('data-hermes-desktop-host')
  clearWebappSession()
  window.localStorage.clear()
  window.history.replaceState(null, '', '/#/')
})

it('boots a relayed secondary pop-out on its saved connection and profile without dialing local', async () => {
  await bootTab('/hermes/?win=secondary&connectionId=mini&profile=research#/m1')

  expect($desktopBoot.get().running).toBe(false)
  expect($desktopBoot.get().error).toBeNull()
  expect($connection.get()).toMatchObject({
    connectionId: 'mini',
    mode: 'remote',
    profile: 'research',
    registryScoped: true
  })
  expect($activeGatewayProfile.get()).toBe('research')
  expect($apiRequestScope.get()).toEqual({ connectionId: 'mini', profile: 'research' })

  expect(FakeWebSocket.instances).toHaveLength(1)
  const wsUrl = new URL(FakeWebSocket.instances[0]!.url)
  expect(wsUrl.pathname).toBe('/hermes/api/relay/mini/api/ws')
  expect(wsUrl.searchParams.get('profile')).toBe('research')
  expect(wsUrl.searchParams.get('relay_ticket')).toBe('ticket-relay')

  // Never probes hub's local /api/profiles or local /api/ws for the relayed profile.
  expect(requests.some(url => url.pathname === '/hermes/api/profiles')).toBe(false)
  expect(requests.some(url => url.pathname === '/hermes/api/gateway-connections')).toBe(true)

  const session = await hermesApi<{ connection_id?: string; id: string }>({ path: '/api/sessions/m1' })
  expect(session).toMatchObject({ connection_id: 'mini', id: 'm1' })
  expect(requests.at(-1)?.pathname).toBe('/hermes/api/relay/mini/api/sessions/m1')
})

it('fails boot cleanly without falling back to local when the saved connection was deleted before the tab loads', async () => {
  savedGateways = []
  await bootTab('/hermes/?win=secondary&connectionId=mini&profile=research#/m1')

  expect($desktopBoot.get().running).toBe(false)
  expect($desktopBoot.get().error).toContain('No connection with id "mini"')
  expect(FakeWebSocket.instances).toHaveLength(0)
  expect($connection.get()).toBeNull()
})

it('refuses a relayed secondary URL on a standalone dashboard without saved connections', async () => {
  await bootTab('/hermes/?win=secondary&connectionId=mini&profile=research#/m1', { surface: 'dashboard' })

  expect($desktopBoot.get().running).toBe(false)
  expect($desktopBoot.get().error).toContain('No connection with id "mini"')
  expect(FakeWebSocket.instances).toHaveLength(0)
  expect(requests.some(url => url.pathname.includes('/relay/'))).toBe(false)
})

it('fails boot with launch-required when a privateSession relayed pop-out opens without a launch token', async () => {
  await bootTab('/hermes/?win=secondary&connectionId=mini&profile=research#/m1', {
    authRequired: false,
    launchToken: false
  })

  expect($desktopBoot.get().running).toBe(false)
  expect($desktopBoot.get().error).toBe(WEBAPP_LAUNCH_REQUIRED)
  expect(FakeWebSocket.instances).toHaveLength(0)
})

it('surfaces reauth and never falls back to local when a gated sign-in cookie expired', async () => {
  gated401 = true
  let reauthLoginUrl = ''
  window.addEventListener(
    'hermes:browser-reauth-required',
    event => {
      event.preventDefault()
      reauthLoginUrl = String((event as CustomEvent<{ loginUrl?: string }>).detail.loginUrl || '')
    },
    { once: true }
  )

  await bootTab('/hermes/?win=secondary&connectionId=mini&profile=research#/m1', { authRequired: true })

  expect($desktopBoot.get().running).toBe(false)
  expect($desktopBoot.get().error).toContain('session_expired')
  expect(new URL(reauthLoginUrl).pathname).toBe('/hermes/login')
  expect(FakeWebSocket.instances).toHaveLength(0)
})

it('boots the URL opened by notification-worker.js for a cold relayed click onto the relayed gateway', async () => {
  const source = readFileSync(resolve(import.meta.dirname, '../../../../public/notification-worker.js'), 'utf8')
  const listeners = new Map<string, (event: unknown) => void>()
  const openedUrls: string[] = []
  const scope = {
    addEventListener: (type: string, listener: (event: unknown) => void) => listeners.set(type, listener),
    clients: {
      matchAll: async () => [],
      openWindow: async (url: string) => {
        openedUrls.push(url)

        return null
      }
    },
    registration: { scope: 'https://hub.example/hermes/' },
    skipWaiting: () => Promise.resolve(),
    URL,
    URLSearchParams
  }
  runInNewContext(source, { ...scope, self: scope })

  let done: Promise<unknown> = Promise.resolve()
  listeners.get('notificationclick')?.({
    notification: {
      close: vi.fn(),
      data: { connectionId: 'mini', focusSessionId: 'm1', profile: 'research' }
    },
    waitUntil: (promise: Promise<unknown>) => {
      done = promise
    }
  })
  await done

  expect(openedUrls).toHaveLength(1)
  const opened = new URL(openedUrls[0]!)
  await bootTab(`${opened.pathname}${opened.search}${opened.hash}`)

  expect(secondaryWindowOwnerRoute()).toEqual({ connectionId: 'mini', profile: 'research' })
  expect($desktopBoot.get().running).toBe(false)
  expect($desktopBoot.get().error).toBeNull()
  expect($connection.get()).toMatchObject({
    connectionId: 'mini',
    mode: 'remote',
    profile: 'research',
    registryScoped: true
  })
  expect(FakeWebSocket.instances).toHaveLength(1)
  const wsUrl = new URL(FakeWebSocket.instances[0]!.url)
  expect(wsUrl.pathname).toBe('/hermes/api/relay/mini/api/ws')
  expect(wsUrl.searchParams.get('profile')).toBe('research')
  expect(requests.some(url => url.pathname === '/hermes/api/profiles')).toBe(false)
})

it('boots a full-chrome relayed agent peer window onto the relayed gateway', async () => {
  await bootTab('/hermes/?peer=1&profileWindow=1&connectionId=mini&profile=research#/')

  expect(secondaryWindowOwnerRoute()).toBeNull()
  expect($desktopBoot.get().running).toBe(false)
  expect($desktopBoot.get().error).toBeNull()
  expect($connection.get()).toMatchObject({
    connectionId: 'mini',
    mode: 'remote',
    profile: 'research',
    registryScoped: true
  })
  expect(FakeWebSocket.instances).toHaveLength(1)
  const wsUrl = new URL(FakeWebSocket.instances[0]!.url)
  expect(wsUrl.pathname).toBe('/hermes/api/relay/mini/api/ws')
  expect(wsUrl.searchParams.get('profile')).toBe('research')
  expect(requests.some(url => url.pathname === '/hermes/api/profiles')).toBe(false)
})

it('fails closed on a relayed agent peer window when the saved connection was removed', async () => {
  savedGateways = []
  await bootTab('/hermes/?peer=1&profileWindow=1&connectionId=mini&profile=research#/')

  expect($desktopBoot.get().running).toBe(false)
  expect($desktopBoot.get().error).toContain('No connection with id "mini"')
  expect(FakeWebSocket.instances).toHaveLength(0)
  expect($connection.get()).toBeNull()
})
