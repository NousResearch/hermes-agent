import assert from 'node:assert/strict'

import { test } from 'vitest'

import { normalizeRegistry, REGISTRY_VERSION } from './connection-registry'
import { appWideRouteOwner } from './connection-route-identity'
import { tagAppWideResponse, tagPrimaryAggregateRows } from './profile-session-routing'
import { resolveRemoteLaunchTarget } from './remote-launch-target'

const URL = 'http://127.0.0.1:49119'
// Stored secrets are sealed per copy; only opened ones compare.
const secrets = {
  headers: (sealed: unknown) => (sealed || {}) as Record<string, unknown>,
  token: (sealed: unknown) => String((sealed as null | { value?: string })?.value ?? '').replace(/^sealed\d:/, '')
}
const saved = (id: string, token: string) => ({
  id,
  kind: 'remote',
  label: id,
  url: URL,
  authMode: 'token',
  token: { encoding: 'plain', value: token }
})
const owner = (connections: object[], route: Record<string, unknown> = {}) =>
  appWideRouteOwner(
    normalizeRegistry({
      version: REGISTRY_VERSION,
      primary: 'local',
      connections: [{ id: 'local', kind: 'local', label: 'This device' }, ...connections]
    }),
    {
      kind: 'remote',
      source: 'settings',
      url: URL,
      authMode: 'token',
      token: { encoding: 'plain', value: 'sealed1:alice' },
      ...route
    } as never,
    secrets
  )

test('the app-wide remote is the saved machine with its whole route, never just its address', () => {
  assert.equal(owner([saved('alice', 'sealed2:alice'), saved('bob', 'sealed3:bob')]), 'alice')
  assert.equal(owner([saved('bob', 'sealed3:bob')]), undefined)
  assert.equal(owner([saved('alice', 'sealed2:alice'), saved('copy', 'sealed3:alice')]), undefined)
  // HERMES_DESKTOP_REMOTE_URL is nobody's saved machine.
  assert.equal(owner([saved('alice', 'sealed2:alice')], { source: 'env' }), undefined)
})

test("an unpinned window files a saved remote primary's rows under that machine and leaves this device's bare", async () => {
  const tag = async (served: unknown) => {
    const base: { sessions: { connection_id?: string; id: string }[] } = { sessions: [{ id: 's1' }] }
    await tagPrimaryAggregateRows(base, async () => served, null)

    return base.sessions[0].connection_id
  }

  assert.equal(await tag({ connectionId: 'alice', mode: 'remote' }), 'alice')
  assert.equal(await tag({ mode: 'local' }), undefined)
  assert.equal(await tag({ mode: 'remote' }), undefined)
  assert.equal(await tag(null), undefined)
})

test("a list the app-wide remote answers directly is that machine's and covers it", () => {
  const answer = tagAppWideResponse(
    { path: '/api/profiles/sessions?profile=all' },
    { connectionId: 'alice', source: 'settings' },
    { sessions: [{ id: 's1' }] },
    () => [
      { id: 'alice', kind: 'remote' },
      { id: 'bob', kind: 'remote' }
    ]
  )

  assert.deepEqual(answer, { sessions: [{ connection_id: 'alice', id: 's1' }], uncovered_connections: ['bob'] })
})

test('the launch preview is filed under the same machine as the live connection', () => {
  const target = resolveRemoteLaunchTarget({
    profile: 'default',
    config: {
      mode: 'remote',
      remote: { url: URL, authMode: 'token', token: { encoding: 'plain', value: 'sealed1:alice' } }
    },
    registry: normalizeRegistry({
      version: REGISTRY_VERSION,
      primary: 'local',
      connections: [{ id: 'local', kind: 'local', label: 'This device' }, saved('alice', 'sealed2:alice')]
    }),
    env: {},
    normalizeBaseUrl: url => url,
    loadNativeTokens: () => null,
    decryptSecret: secrets.token
  })

  assert.equal(target?.connectionId, 'alice')
})
