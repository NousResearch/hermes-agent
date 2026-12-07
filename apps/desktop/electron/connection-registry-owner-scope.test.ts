/**
 * A row someone saved for themselves on a gateway's shared Webapp (`savedBy`) stays theirs through
 * Desktop's own registry operations: Desktop acts for the rows everyone shares (ownerScope).
 */

import assert from 'node:assert/strict'

import { test } from 'vitest'

import { normalizeRegistry, reconcileAppliedGlobalConnection } from './connection-registry'

test('Apply never adopts a row someone saved for themselves on the gateway Webapp', () => {
  const mine = {
    id: 'alice-cloud',
    kind: 'cloud' as const,
    label: 'Alice cloud',
    url: 'https://c.example',
    authMode: 'oauth' as const,
    savedBy: 'basic||alice'
  }

  const registry = { ...normalizeRegistry(null), connections: [...normalizeRegistry(null).connections, mine] }

  const applied = reconcileAppliedGlobalConnection(registry, {
    mode: 'cloud',
    remote: { url: 'https://c.example', authMode: 'oauth', name: 'i1' }
  })

  assert.deepEqual(applied.connections.find(c => c.id === mine.id), mine)
  const desktops = applied.connections.find(c => c.id === applied.primary)
  assert.ok(desktops && desktops.id !== mine.id && desktops.savedBy === undefined)
  assert.equal(desktops.url, 'https://c.example')
})
