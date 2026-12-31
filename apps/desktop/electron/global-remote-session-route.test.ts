import assert from 'node:assert/strict'

import { test } from 'vitest'

import { createGlobalRemoteSessionRoute, probeRemoteAuthMode } from './global-remote-session-route'
import { fetchPrimaryProfileSessions, primaryAggregateConnectionId } from './profile-session-routing'

// Mixed remote mode (#81198): app-global remote + an explicit override on the active profile.
const globalConn = {
  authMode: 'token',
  baseUrl: 'https://global.example',
  connectionId: 'conn-global',
  headers: { 'cf-access-client-id': 'abc' }
}

const overrideConn = { baseUrl: 'https://override.example', connectionId: 'conn-override', mode: 'remote' }

function route(overrides: Record<string, unknown> = {}) {
  const ready: unknown[] = []

  const deps = {
    globalRemoteActive: () => true,
    primaryHasRemoteOverride: () => true,
    request: async (conn: { baseUrl: string }) => ({
      sessions: [{ id: `on:${conn.baseUrl}` }],
      total: 1,
      profile_totals: { default: 1 }
    }),
    requestPrimary: async () => ({ sessions: [], total: 0, profile_totals: {} }),
    resolveGlobalRemote: async () => globalConn,
    resolvePrimary: async () => overrideConn,
    waitReady: async (conn: unknown) => {
      ready.push(conn)
    },
    ...overrides
  }

  return { ready, sessions: createGlobalRemoteSessionRoute(deps as never) }
}

test('readiness sees the saved access-proxy headers of the global remote', async () => {
  const { ready, sessions } = route()

  await sessions.request('/api/profiles/sessions?profile=all', 'GET')
  assert.deepEqual(ready, [globalConn])
})

test('an offline global remote settles as a named error instead of holding the sidebar', async () => {
  const { sessions } = route({ readBudgetMs: 50, waitReady: () => new Promise(() => {}) })
  const started = Date.now()

  const result = await fetchPrimaryProfileSessions(
    new URLSearchParams({ profile: 'all' }),
    async () => {
      throw new Error('primary must not serve the aggregate in mixed mode')
    },
    { prefixForMerge: true, aggregate: sessions.fetchOptions() }
  )

  assert.ok(Date.now() - started < 2_000)
  assert.deepEqual(result.sessions, [])
  assert.match(String(result.errors?.[0]?.error), /did not respond within 50ms/)
})

test('the aggregate owner is the global remote it was read from, not the override', async () => {
  const { sessions } = route()

  assert.equal(await primaryAggregateConnectionId(sessions.aggregateBackend), 'conn-global')
  const plain = route({ primaryHasRemoteOverride: () => false }).sessions
  assert.equal(await primaryAggregateConnectionId(plain.aggregateBackend), 'conn-override')
})

test('a list names the backend that answered it and a failed read never dials again to find out', async () => {
  const { sessions } = route()
  const read = sessions.fetchOptions()
  await read.fetchJsonForGlobalRemote?.('default', '/api/profiles/sessions?profile=all')
  assert.equal(await primaryAggregateConnectionId(read.servedBy), 'conn-global')

  let dials = 0

  const failed = route({
    waitReady: async () => {
      dials += 1
      throw new Error('connect ECONNREFUSED')
    }
  }).sessions.fetchOptions()

  await assert.rejects(async () => failed.fetchJsonForGlobalRemote?.('default', '/api/profiles/sessions?profile=all'))
  assert.equal(await failed.servedBy(), null)
  assert.equal(dials, 1)
})

// --- probeRemoteAuthMode ---------------------------------------------------

// #167625: a gated gateway whose only registered provider is a provisioned
// session token must probe as token authentication. The old classifier read
// `auth_required` only, so the setup flow auto-saved an OAuth mode whose
// ticket mint can never succeed against that server and the token entry box
// never appeared.
test('a gated session-token-only gateway probes as token authentication', async () => {
  const fetchPublicJson = async (url: string) => {
    if (url !== 'https://remote.example/api/status') {
      throw new Error('503: no auth providers registered')
    }

    return {
      auth_flows: ['cookie'],
      auth_providers: ['session-token'],
      auth_required: true,
      version: '1.0.0'
    }
  }

  const probe = await probeRemoteAuthMode('https://remote.example', fetchPublicJson)

  assert.equal(probe.reachable, true)
  assert.equal(probe.authMode, 'token')
})

test('a gated gateway with an interactive provider still probes as oauth', async () => {
  const fetchPublicJson = async (url: string) => {
    if (url !== 'https://nous.example/api/status') {
      return { providers: [{ display_name: 'Nous Research', name: 'nous' }] }
    }

    return {
      auth_flows: ['cookie', 'native_pkce'],
      auth_providers: ['nous', 'session-token'],
      auth_required: true
    }
  }

  const probe = await probeRemoteAuthMode('https://nous.example', fetchPublicJson)

  assert.equal(probe.reachable, true)
  assert.equal(probe.authMode, 'oauth')
  assert.equal(probe.acceptsSessionToken, true)
  assert.deepEqual(probe.providers, [{ displayName: 'Nous Research', name: 'nous', supportsPassword: false }])
})

test.each([
  ['0.22.6', false],
  ['0.23.0', false],
  ['0.23.1', true],
  ['1.1.1', true],
  ['0.0.0', true],
  ['unknown', true]
])('a sign-in gateway on %s offers its token only when REST takes one: %s', async (version, expected) => {
  const probe = await probeRemoteAuthMode('https://nous.example', async () => ({
    auth_flows: ['cookie', 'native_pkce'],
    auth_providers: ['nous', 'session-token'],
    auth_required: true,
    version
  }))

  assert.equal(probe.authMode, 'oauth')
  assert.equal(probe.acceptsSessionToken, expected)
})

test('a sign-in gateway without the session-token provider does not offer a token', async () => {
  const probe = await probeRemoteAuthMode('https://nous.example', async () => ({
    auth_flows: ['cookie', 'native_pkce'],
    auth_providers: ['nous'],
    auth_required: true
  }))

  assert.equal(probe.authMode, 'oauth')
  assert.equal(probe.acceptsSessionToken, false)
})

test('an unreachable gateway stays unknown instead of guessing a mode', async () => {
  const probe = await probeRemoteAuthMode('https://down.example', async () => {
    throw new Error('connect ECONNREFUSED')
  })

  assert.equal(probe.reachable, false)
  assert.equal(probe.authMode, 'unknown')
})
