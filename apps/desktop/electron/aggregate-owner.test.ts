import assert from 'node:assert/strict'

import { test } from 'vitest'

import { normalizeRegistry, REGISTRY_VERSION } from './connection-registry'
import { connectionIdForBackendUrl } from './connection-route-identity'
import { tagPrimaryAggregateRows } from './profile-session-routing'

function registry(connections: Record<string, unknown>[]) {
  return normalizeRegistry({
    version: REGISTRY_VERSION,
    primary: 'local',
    connections: [{ id: 'local', kind: 'local', label: 'This device' }, ...connections]
  })
}

const mini = {
  id: 'mini',
  kind: 'remote',
  label: 'Mini',
  url: 'http://127.0.0.1:49119'
}

test('a backend URL names the one saved connection it belongs to', () => {
  assert.equal(connectionIdForBackendUrl(registry([mini]), 'http://127.0.0.1:49119'), 'mini')
  // A trailing slash is the same host; anything else is not this connection's.
  assert.equal(connectionIdForBackendUrl(registry([mini]), 'http://127.0.0.1:49119/'), 'mini')
  assert.equal(connectionIdForBackendUrl(registry([mini]), 'http://127.0.0.1:49120'), undefined)
  assert.equal(connectionIdForBackendUrl(registry([mini]), ''), undefined)
  assert.equal(connectionIdForBackendUrl(registry([mini]), 'not a url'), undefined)
  // A saved cloud host is not the same identity as a saved remote one.
  assert.equal(connectionIdForBackendUrl(registry([mini]), 'http://127.0.0.1:49119', 'cloud'), undefined)
})

test('two saved connections on one URL stay unresolved instead of guessing', () => {
  const ambiguous = registry([mini, { ...mini, id: 'mini-copy', label: 'Mini copy' }])

  assert.equal(connectionIdForBackendUrl(ambiguous, 'http://127.0.0.1:49119'), undefined)
})

test('an unpinned aggregate read from a saved remote tags its rows with that gateway', async () => {
  // The app-global remote (v1 connection.json mode: remote) can serve the primary aggregate while the window
  // sits on this machine. Its rows are that host's, so they must not stay bare: a bare row is filed under
  // "This device" by the sidebar and resumed against a backend that never stored it.
  const base = { sessions: [{ id: 'm1', profile: 'default' }, { id: 'm2', profile: 'default' }] }
  const saved = registry([mini])

  const owner = await tagPrimaryAggregateRows(
    base,
    async () => ({ baseUrl: 'http://127.0.0.1:49119', mode: 'remote' }),
    '',
    () => saved
  )

  assert.equal(owner, 'mini')
  assert.deepEqual(
    base.sessions.map(row => (row as { connection_id?: string }).connection_id),
    ['mini', 'mini']
  )
})

test('a local aggregate read stays bare so the renderer keeps its own stamp', async () => {
  const base = { sessions: [{ id: 'l1', profile: 'default' }] }

  const owner = await tagPrimaryAggregateRows(base, async () => ({ mode: 'local' }), '', () => registry([mini]))

  assert.equal(owner, 'local')
  assert.equal('connection_id' in (base.sessions[0] as object), false)
})

test('an aggregate from a host no saved connection names keeps its old behavior', async () => {
  const base = { sessions: [{ id: 'x1', profile: 'default' }] }

  const owner = await tagPrimaryAggregateRows(
    base,
    async () => ({ baseUrl: 'https://unregistered.test', mode: 'remote' }),
    '',
    () => registry([mini])
  )

  assert.equal(owner, null)
  assert.equal('connection_id' in (base.sessions[0] as object), false)
})
