// @vitest-environment jsdom
/** A restored tab that names no owner, on a Webapp whose window is on a saved gateway: through the real browser bridge. */
import { afterEach, expect, it, vi } from 'vitest'

import { setApiRequestConnection } from '@/api/client'
import { getProfiles } from '@/api/profiles'
import { probeStoredSession } from '@/app/session/hooks/use-session-actions/utils'
import { getSessionMessages } from '@/hermes'
import { installBrowserDesktopBridge } from '@/lib/browser-desktop-bridge'
import { clearWebappSession, seedWebappSession } from '@/test/webapp-session'

import { $activeGatewayProfile, $profiles } from './profile'
import { $connection, $sessions } from './session'
import { knownOwnerForSession } from './session-states'

const RELAY = '/api/relay/mini'
const local = { id: 'local', kind: 'local', label: 'Hub' }
const mini = { authMode: 'token', id: 'mini', kind: 'remote', label: 'Mini', url: 'https://mini.example.test' }

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { headers: { 'content-type': 'application/json' }, status })

afterEach(() => {
  setApiRequestConnection(null)
  clearWebappSession()
  Reflect.deleteProperty(window, 'hermesDesktop')
  document.documentElement.removeAttribute('data-hermes-desktop-host')
  $connection.set(null)
  $profiles.set([])
  $sessions.set([])
  vi.unstubAllGlobals()
})

it('keeps the machine it was located on, so its next request goes there', async () => {
  const requests: string[] = []

  vi.stubGlobal(
    'fetch',
    vi.fn(async (url: URL) => {
      requests.push(url.pathname + url.search)

      switch (url.pathname) {
        case '/api/gateway-connections':
          return json({ connections: [local, mini], launchMode: 'primary', primary: 'local', version: 2 })

        case `${RELAY}/api/profiles`:
          return json({
            locate_sessions: true,
            profiles: ['default', 'research', 'writing'].map(name => ({ is_default: name === 'default', name }))
          })

        case `${RELAY}/api/profiles/sessions/locate`:
          return json({
            agents: ['default', 'research', 'writing'],
            errors: [],
            found: { tab: ['research'] },
            missing: [],
            rows: { tab: { research: { id: 'tab', pinned: 0, profile: 'research', title: 'On Mini' } } }
          })

        case `${RELAY}/api/sessions/tab/messages`:
          return json({ messages: [], session_id: 'tab' })
      }

      return json({ detail: 'Session not found' }, 404)
    })
  )

  seedWebappSession('served-token')
  expect(installBrowserDesktopBridge()).toBe(true)
  await window.hermesDesktop.connections!.list()
  setApiRequestConnection('mini')
  $activeGatewayProfile.set('default')
  $profiles.set((await getProfiles()).profiles)

  expect(await probeStoredSession('tab')).toMatchObject({ session: { connection_id: 'mini', profile: 'research' } })
  expect(knownOwnerForSession('tab')).toMatchObject({ connectionId: 'mini', profile: 'research' })

  // The window is back on the serving machine: only the row's own machine still leads to the chat.
  setApiRequestConnection(null)
  requests.length = 0
  await getSessionMessages('tab')
  expect(requests).toHaveLength(1)
  expect(requests[0]).toContain(`${RELAY}/api/sessions/tab/messages?`)
  expect(requests[0]).toContain('profile=research')
})
