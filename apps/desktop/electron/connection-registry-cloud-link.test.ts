/**
 * The machine link (`cloudAccountId` + `cloudMachineId`) is what makes a saved row a Hermes Cloud
 * machine for the roster and updates, whatever kind the row was saved with.
 */

import assert from 'node:assert/strict'

import { test } from 'vitest'

import { rememberSshEnumeration, rosterSourceKind, updateEligibility } from './connection-registry'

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
