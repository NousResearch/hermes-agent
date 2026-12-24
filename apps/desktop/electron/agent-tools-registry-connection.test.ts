import assert from 'node:assert/strict'

import { test } from 'vitest'

import {
  connectionDialFieldsChanged,
  mergeConnectionInput,
  normalizeConnectionInput,
  normalizeRegistry,
  setLastUsedConnection,
  setPrimaryConnection,
  updateEligibility
} from './connection-registry'

test('tool-only annotation is normalized, inherited on same-host edits, and cleared on re-point', () => {
  const registry = normalizeRegistry({
    connections: [
      { id: 'local', kind: 'local', label: 'This device' },
      {
        id: 'hass',
        kind: 'ssh',
        label: 'Hass',
        host: 'hass.lan',
        agentExec: true,
        agentToolsOnly: true
      }
    ]
  })
  const existing = registry.connections[1]
  assert.equal(existing.agentToolsOnly, true)

  const renamed = normalizeConnectionInput(
    mergeConnectionInput({ id: 'hass', kind: 'ssh', label: 'Home Assistant' }, existing),
    registry
  )
  assert.equal(renamed.agentToolsOnly, true)

  // A payload that spells the stored host in the editor's full form is the same host.
  const composite = normalizeConnectionInput(
    mergeConnectionInput({ id: 'hass', kind: 'ssh', label: 'Home Assistant', host: 'hass.lan:22' }, existing),
    registry
  )
  assert.equal(composite.agentToolsOnly, true)

  const rekeyed = normalizeConnectionInput(
    mergeConnectionInput({ id: 'hass', kind: 'ssh', label: 'Home Assistant', keyPath: '/keys/new' }, existing),
    registry
  )
  assert.equal(rekeyed.agentToolsOnly, undefined)

  const moved = normalizeConnectionInput(
    mergeConnectionInput({ id: 'hass', kind: 'ssh', label: 'Home Assistant', host: 'other.lan' }, existing),
    registry
  )
  assert.equal(moved.agentToolsOnly, undefined)
})

test('tool-only annotation: explicit marker cannot survive re-point, and primary/last-used/update are refused', () => {
  const registry = normalizeRegistry({
    connections: [
      { id: 'local', kind: 'local', label: 'This device' },
      {
        id: 'hass',
        kind: 'ssh',
        label: 'Hass',
        host: 'hass.lan',
        agentExec: true,
        agentToolsOnly: true
      }
    ]
  })
  const existing = registry.connections[1]

  const moved = normalizeConnectionInput(
    mergeConnectionInput(
      { id: 'hass', kind: 'ssh', label: 'Hass', host: 'other.lan', agentToolsOnly: true },
      existing
    ),
    registry
  )

  assert.equal(moved.agentToolsOnly, undefined)
  assert.throws(() => setPrimaryConnection(registry, 'hass'), /agent tools only/)
  assert.throws(() => setLastUsedConnection(registry, 'hass'), /agent tools only/)
  assert.deepEqual(updateEligibility(existing), { eligible: false, reason: 'agent-tools-only' })

  const cleared = { ...existing }
  delete cleared.agentToolsOnly
  assert.equal(connectionDialFieldsChanged(existing, cleared), true)
})
