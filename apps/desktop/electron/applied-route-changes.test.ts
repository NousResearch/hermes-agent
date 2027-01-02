import assert from 'node:assert/strict'

import { test } from 'vitest'

import { retargetedGateways } from './applied-route-changes'
import { type ConnectionRegistry, normalizeRegistry, reconcileAppliedGlobalConnection } from './connection-registry'

// Settings Apply writes the global route into the saved-machine list. Connections already open to a
// saved gateway carry the token they were dialed with, so an Apply that changes how that gateway is
// dialed must name it: main then drops those connections, as it does for an edit in the machine list.

const URL = 'https://studio.example.com'
const token = (value: string) => ({ encoding: 'plain', value })

const applied = (registry: ConnectionRegistry, remote: Record<string, unknown>, mode = 'remote') =>
  reconcileAppliedGlobalConnection(registry, { mode, remote: { url: URL, authMode: 'token', ...remote } })

const saved = applied(normalizeRegistry(null), { token: token('old') })
const studio = saved.primary

test('an Apply that replaces a saved gateway token names that gateway', () => {
  const after = applied(saved, { token: token('new') })

  assert.equal(after.primary, studio)
  assert.deepEqual(retargetedGateways({ before: saved, after }), [{ connectionId: studio, reason: 'updated' }])
})

test('an Apply that changes how a saved gateway signs in names it too', () => {
  const after = applied(saved, { authMode: 'oauth' })

  assert.deepEqual(retargetedGateways({ before: saved, after }), [{ connectionId: studio, reason: 'updated' }])
})

test('an Apply that changes nothing about the dial names nothing', () => {
  assert.deepEqual(retargetedGateways({ before: saved, after: applied(saved, { token: token('old') }) }), [])
})

test('a gateway saved by this Apply has no older connections to drop', () => {
  const after = applied(normalizeRegistry(null), { token: token('new') })

  assert.deepEqual(retargetedGateways({ before: normalizeRegistry(null), after }), [])
})

test('switching the route to This device leaves the saved gateway alone', () => {
  const after = reconcileAppliedGlobalConnection(saved, { mode: 'local' })

  assert.deepEqual(retargetedGateways({ before: saved, after }), [])
})

test('an SSH machine is left to its own editor', () => {
  const ssh = (host: string): ConnectionRegistry => ({
    ...saved,
    connections: [...saved.connections, { host, id: 'attic', kind: 'ssh', label: 'Attic' } as never]
  })

  assert.deepEqual(retargetedGateways({ before: ssh('attic.lan'), after: ssh('attic.example.com') }), [])
})
