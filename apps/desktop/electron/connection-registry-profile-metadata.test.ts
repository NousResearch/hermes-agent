/**
 * Tests for connection-registry-profile-metadata.ts::profileMetadataFromApiProfiles — the projection of a remote
 * connection's `/api/profiles` into the cross-connection roster metadata (#139548).
 */

import assert from 'node:assert/strict'

import { test } from 'vitest'

import { profileMetadataFromApiProfiles } from './connection-registry-profile-metadata'

test('remote API profile descriptions are retained for the roster, including an empty description', () => {
  assert.deepEqual(
    profileMetadataFromApiProfiles([
      { name: 'builder', description: '  Personal project developer  ' },
      { name: 'empty', description: '' },
      { name: 'legacy', description: null }
    ]),
    {
      builder: { description: 'Personal project developer' },
      empty: { description: '' },
      legacy: {}
    }
  )
})

test('machine-synthesized remote display names are omitted so the viewer’s connection label wins', () => {
  assert.deepEqual(
    profileMetadataFromApiProfiles([
      { name: 'default', display_name: 'Spark', display_name_from_machine: true },
      { name: 'named', display_name: 'Atlas', display_name_from_machine: false },
      { name: 'explicit', display_name: 'Concierge' }
    ]),
    {
      default: {},
      named: { display_name: 'Atlas' },
      explicit: { display_name: 'Concierge' }
    }
  )
})
