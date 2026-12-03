/**
 * Per-owner SSH reuse tokens on a registry entry (#142454): every Desktop
 * profile on one SSH connection runs its own remote serve with its own lock
 * fingerprint, so each must keep and present its own adopted token.
 */

import assert from 'node:assert/strict'

import { test } from 'vitest'

import {
  adoptSshOwnerToken,
  normalizeConnectionInput,
  normalizeRegistry,
  sshReuseTokenEnvelope,
  upsertConnection
} from './connection-registry'
import { rebaseRegistry } from './gateway-connections-store'

test('two profiles on one ssh connection keep their own reuse tokens through reload and edit (#142454)', () => {
  const ownerA = 'a'.repeat(32)
  const ownerB = 'b'.repeat(32)

  let registry = normalizeRegistry({
    version: 2,
    connections: [{ id: 'box', kind: 'ssh', label: 'Box', host: 'box.lan', token: { encoding: 'plain', value: 'old' } }]
  })

  // Profile A bootstraps, then profile B: B's adoption must not overwrite A's.
  registry = adoptSshOwnerToken(registry, 'box', ownerA, { encoding: 'plain', value: 'tok-a' })!
  registry = adoptSshOwnerToken(registry, 'box', ownerB, { encoding: 'plain', value: 'tok-b' })!
  // A cold read from disk, then a label rename from the editor (no tokens in the payload).
  registry = normalizeRegistry(JSON.parse(JSON.stringify(registry)))
  const box = registry.connections.find(c => c.id === 'box')!
  registry = upsertConnection(registry, normalizeConnectionInput({ ...box, label: 'Box renamed' }, registry))

  const entry = registry.connections.find(c => c.id === 'box')
  assert.deepEqual(sshReuseTokenEnvelope(entry, ownerA), { encoding: 'plain', value: 'tok-a' })
  assert.deepEqual(sshReuseTokenEnvelope(entry, ownerB), { encoding: 'plain', value: 'tok-b' })
  // An owner that never adopted on this build presents the legacy shared token.
  assert.deepEqual(sshReuseTokenEnvelope(entry, 'c'.repeat(32)), { encoding: 'plain', value: 'tok-b' })
  assert.equal(adoptSshOwnerToken(registry, 'local', ownerA, 'x'), null)
})

test('two writers adopting different owners from one revision keep both reuse tokens (#142454)', () => {
  const ownerA = 'a'.repeat(32)
  const ownerB = 'b'.repeat(32)

  const base = normalizeRegistry({
    version: 2,
    connections: [{ id: 'box', kind: 'ssh', label: 'Box', host: 'box.lan' }]
  })

  // Writer 1 lands first; writer 2 read the same base and rebases onto disk.
  const disk = adoptSshOwnerToken(base, 'box', ownerA, { encoding: 'plain', value: 'tok-a' })!
  const next = adoptSshOwnerToken(base, 'box', ownerB, { encoding: 'plain', value: 'tok-b' })!

  const entry = rebaseRegistry(base, next, disk).connections.find(c => c.id === 'box')

  assert.deepEqual(sshReuseTokenEnvelope(entry, ownerA), { encoding: 'plain', value: 'tok-a' })
  assert.deepEqual(sshReuseTokenEnvelope(entry, ownerB), { encoding: 'plain', value: 'tok-b' })
})
