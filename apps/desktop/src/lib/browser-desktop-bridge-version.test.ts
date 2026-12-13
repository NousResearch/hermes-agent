// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'

import type { DesktopRegistryConnection } from '@/global'
import { clearWebappSession } from '@/test/webapp-session'

import { installBrowserDesktopBridge } from './browser-desktop-bridge'

type RelayWindow = Window & {
  __HERMES_AUTH_REQUIRED__?: boolean
  __HERMES_BASE_PATH__?: string
  __HERMES_UI_SURFACE__?: string
  hermesDesktop?: Window['hermesDesktop']
}

const win = window as unknown as RelayWindow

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

const json = (body: unknown) => new Response(JSON.stringify(body), { headers: { 'content-type': 'application/json' } })

afterEach(() => {
  delete win.__HERMES_AUTH_REQUIRED__
  delete win.__HERMES_BASE_PATH__
  delete win.__HERMES_UI_SURFACE__
  clearWebappSession()
  Reflect.deleteProperty(win, 'hermesDesktop')
  vi.unstubAllGlobals()
})

// The app is the serving host's checkout; the backend is whichever gateway the request names.
it("labels the app with the serving host's version and a relayed gateway's backend with its own", async () => {
  const backgroundReads: string[] = []
  vi.stubGlobal(
    'fetch',
    vi.fn(async (url: URL, init?: RequestInit) => {
      if (new Headers(init?.headers).get('X-Hermes-Background') === '1') {
        backgroundReads.push(url.pathname)
      }

      const routes: Record<string, unknown> = {
        '/hermes/api/gateway-connections': {
          connections: [{ id: 'local', kind: 'local', label: 'Hub', tokenPreview: null, tokenSet: false }, MINI],
          lastUsed: 'local',
          launchMode: 'primary',
          primary: 'local',
          secureTokenStorage: true,
          version: 2
        },
        '/hermes/api/health': { version: '1.0.3' },
        '/hermes/api/relay/mini/api/health': { version: '1.0.2' }
      }

      return json(routes[url.pathname] ?? {})
    })
  )
  win.__HERMES_AUTH_REQUIRED__ = true
  win.__HERMES_BASE_PATH__ = '/hermes'
  win.__HERMES_UI_SURFACE__ = 'webapp'
  expect(installBrowserDesktopBridge()).toBe(true)
  const desktop = win.hermesDesktop!
  await desktop.connections!.list()

  await expect(desktop.getVersion({ connectionId: 'mini' })).resolves.toMatchObject({
    appVersion: '1.0.3',
    backendVersion: '1.0.2'
  })
  await expect(desktop.getVersion()).resolves.toMatchObject({ appVersion: '1.0.3', backendVersion: '1.0.3' })
  // A label refresh never wakes a sleeping Cloud machine or prompts a sign-in.
  expect(backgroundReads).toContain('/hermes/api/relay/mini/api/health')
})
