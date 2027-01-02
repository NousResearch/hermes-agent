/**
 * The machine link (`cloudAccountId` + `cloudMachineId`) is what makes a saved row a Hermes Cloud
 * machine for the roster and updates, whatever kind the row was saved with.
 */

import assert from 'node:assert/strict'

import { test } from 'vitest'

import { normalizeRegistry, rememberSshEnumeration, rosterSourceKind, updateEligibility } from './connection-registry'

test('a row with the machine link is a Hermes Cloud machine whatever kind it was saved with', () => {
  const adopted = { kind: 'remote' as const, cloudAccountId: 'user-1:o1', cloudMachineId: 'm2' }

  assert.equal(rosterSourceKind(adopted), 'cloud')
  assert.equal(rosterSourceKind({ kind: 'remote' }), 'remote')
  assert.equal(rosterSourceKind({ kind: 'remote', cloudAccountId: 'user-1:o1' }), 'remote')
  // Seeded like a sleeping Cloud machine, not dropped like an undialed URL remote.
  assert.deepEqual(
    rememberSshEnumeration({ profiles: null, error: 'connect-on-demand' }, null, rosterSourceKind(adopted)),
    { profiles: ['default'], error: 'connect-on-demand' }
  )
  assert.equal(
    updateEligibility({ id: 'mine', label: 'Mine', url: 'https://two.example.test', ...adopted }).eligible,
    false
  )
})

// An awake Cloud machine whose pass this Nous login is refused, on a fresh start (nothing cached):
// it stays in the sidebar with its default agent and the refusal, never vanishes (INTENT rule 2).
test('a Cloud machine whose first enumeration is refused keeps its default agent and the reason', () => {
  const cloud = { kind: 'cloud' as const, cloudAccountId: 'user-1:o1', cloudMachineId: 'm2' }
  const refusal = '409: {"error":"cloud_signin_required","connection_id":"owl","reason":"insufficient_scope"}'

  assert.deepEqual(rememberSshEnumeration({ profiles: null, error: refusal }, null, rosterSourceKind(cloud)), {
    profiles: ['default'],
    error: refusal
  })
  // An unreachable URL remote is still not evidence a backend exists there.
  assert.deepEqual(rememberSshEnumeration({ profiles: null, error: 'down' }, null, 'remote'), {
    profiles: null,
    error: 'down'
  })
})

test('normalizeRegistry preserves cloudSelfAccountId and cloudSelfLabel on local rows only', () => {
  const registry = normalizeRegistry({
    version: 2,
    connections: [
      { id: 'local', kind: 'local', label: 'Spark', cloudSelfAccountId: 'u1:o1', cloudSelfLabel: 'Spark' },
      {
        id: 'r1',
        kind: 'remote',
        label: 'Peer',
        url: 'https://peer.example.test',
        cloudSelfAccountId: 'u1:o1',
        cloudSelfLabel: 'Peer'
      }
    ]
  })
  const local = registry.connections.find(c => c.id === 'local')
  const remote = registry.connections.find(c => c.id === 'r1')

  assert.equal(local?.cloudSelfAccountId, 'u1:o1')
  assert.equal(local?.cloudSelfLabel, 'Spark')
  assert.equal(remote?.cloudSelfAccountId, undefined)
  assert.equal(remote?.cloudSelfLabel, undefined)
})
