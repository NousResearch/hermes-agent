// @vitest-environment jsdom
import { atom } from 'nanostores'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { DesktopConnectionsRegistry, DesktopRegistryConnection } from '@/global'
import { $connection } from '@/store/session'
import { providePortalPresentation } from '@/store/shell-presentation'
import { clearWebappSession } from '@/test/webapp-session'

import { installBrowserDesktopBridge } from './browser-desktop-bridge'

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

function install() {
  win.__HERMES_AUTH_REQUIRED__ = true
  win.__HERMES_BASE_PATH__ = '/hermes'
  win.__HERMES_UI_SURFACE__ = 'webapp'

  expect(installBrowserDesktopBridge()).toBe(true)

  return win.hermesDesktop!
}

beforeEach(() => {
  providePortalPresentation(atom(false))
})

afterEach(() => {
  delete win.__HERMES_AUTH_REQUIRED__
  delete win.__HERMES_BASE_PATH__
  delete win.__HERMES_UI_SURFACE__
  clearWebappSession()
  Reflect.deleteProperty(win, 'hermesDesktop')
  window.localStorage.clear()
  $connection.set(null)
  vi.unstubAllGlobals()
})

it('asks a re-pointed connection again in the background after its old target refused the Nous login', async () => {
  let row: DesktopRegistryConnection = {
    ...MINI,
    cloudAccountId: 'acct',
    cloudMachineId: 'm1',
    id: 'owl-edit',
    kind: 'cloud'
  }
  let refuses = true
  const polls: string[] = []

  vi.stubGlobal(
    'fetch',
    vi.fn(async (url: URL) => {
      if (url.pathname === '/hermes/api/gateway-connections') {
        return json(registryWith([row]))
      }

      if (url.pathname === '/hermes/api/relay/owl-edit/api/profiles') {
        polls.push(url.pathname)

        return refuses
          ? new Response(JSON.stringify({ connection_id: 'owl-edit', error: 'cloud_signin_required' }), {
              headers: { 'X-Hermes-Relay-Refusal': 'cloud_signin_required' },
              status: 409
            })
          : json({ profiles: [{ name: 'default' }] })
      }

      return json({})
    })
  )
  const desktop = install()
  await desktop.connections!.list()
  // Two roster polls: the first meets the refusal, the second is answered from it.
  await desktop.getAgentRoster!()
  await desktop.getAgentRoster!()
  expect(polls).toHaveLength(1)

  // Re-pointed under the same id: the refusal was the old address's, so the next poll asks.
  row = { ...row, url: 'https://owl-moved.example.ts.net' }
  refuses = false
  await desktop.connections!.list()
  await desktop.getAgentRoster!()
  expect(polls).toHaveLength(2)
})
