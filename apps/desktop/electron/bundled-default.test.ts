/**
 * Tests for electron/bundled-default.ts.
 *
 * The seeded row is what a brand-new install opens with, so these pin two things: it must
 * only appear when the user has no saved target of their own, and "恢复默认" must put the
 * exact same row back without touching anything else.
 */

import assert from 'node:assert/strict'

import { test, vi } from 'vitest'

// A delivery that ships a default sets this env var; pin an example address for the test build.
vi.hoisted(() => {
  process.env.HERMES_BUNDLED_DEFAULT_URL = 'http://10.0.0.5:9119'
})

import {
  BUNDLED_DEFAULT_ID,
  bundledDefaultEntry,
  needsBundledDefault,
  resetToBundledDefault,
  withBundledDefault
} from './bundled-default'
import { LOCAL_CONNECTION_ID, normalizeRegistry, REGISTRY_VERSION } from './connection-registry'

const localOnly = () =>
  normalizeRegistry({
    version: REGISTRY_VERSION,
    primary: LOCAL_CONNECTION_ID,
    connections: [{ id: LOCAL_CONNECTION_ID, kind: 'local', label: 'This device' }]
  })

test('the configured default is an ordinary editable connection', () => {
  const entry = bundledDefaultEntry()

  assert.ok(entry)

  assert.equal(entry.id, BUNDLED_DEFAULT_ID)
  assert.equal(entry.url, 'http://10.0.0.5:9119')
  assert.equal(entry.kind, 'remote')
  assert.equal(entry.authMode, 'token')
})

test('a local-only registry needs the default; a registry with a real target does not', () => {
  assert.equal(needsBundledDefault(localOnly()), true)
  assert.equal(needsBundledDefault(null), true)

  const withRemote = normalizeRegistry({
    version: REGISTRY_VERSION,
    primary: 'gw',
    connections: [
      { id: LOCAL_CONNECTION_ID, kind: 'local', label: 'This device' },
      { id: 'gw', kind: 'remote', label: '网关', url: 'http://10.0.0.5:9119', authMode: 'token' }
    ]
  })

  assert.equal(needsBundledDefault(withRemote), false)
})

test('seeding makes the bundled default the primary so a fresh install actually dials it', () => {
  const seeded = withBundledDefault(localOnly())

  assert.equal(seeded.primary, BUNDLED_DEFAULT_ID)
  assert.equal(seeded.launchMode, 'primary')
  assert.deepEqual(
    seeded.connections.map(entry => entry.id),
    [LOCAL_CONNECTION_ID, BUNDLED_DEFAULT_ID]
  )
})

test('seeding never runs twice and never overrides a configured user', () => {
  const once = withBundledDefault(localOnly())
  const twice = withBundledDefault(once)

  assert.equal(twice.connections.length, once.connections.length)

  const configured = normalizeRegistry({
    version: REGISTRY_VERSION,
    primary: 'gw',
    launchMode: 'last-used',
    connections: [
      { id: LOCAL_CONNECTION_ID, kind: 'local', label: 'This device' },
      { id: 'gw', kind: 'remote', label: '网关', url: 'http://10.0.0.5:9119', authMode: 'token' }
    ]
  })

  assert.deepEqual(withBundledDefault(configured), configured)
})

test('reset restores exactly the bundled row and keeps the user’s other connections', () => {
  const registry = normalizeRegistry({
    version: REGISTRY_VERSION,
    primary: 'gw',
    launchMode: 'last-used',
    connections: [
      { id: LOCAL_CONNECTION_ID, kind: 'local', label: 'This device' },
      { id: 'gw', kind: 'remote', label: '网关', url: 'http://10.0.0.5:9119', authMode: 'token' }
    ]
  })

  const reset = resetToBundledDefault(registry)

  assert.equal(reset.primary, BUNDLED_DEFAULT_ID)
  assert.equal(reset.launchMode, 'primary')
  assert.deepEqual(
    reset.connections.map(entry => entry.id),
    [LOCAL_CONNECTION_ID, BUNDLED_DEFAULT_ID, 'gw']
  )

  // Resetting twice must not duplicate the row.
  const again = resetToBundledDefault(reset)

  assert.equal(again.connections.filter(entry => entry.id === BUNDLED_DEFAULT_ID).length, 1)
  assert.equal(again.connections.filter(entry => entry.kind === 'local').length, 1)
})
