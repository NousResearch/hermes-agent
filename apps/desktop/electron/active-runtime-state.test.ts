import assert from 'node:assert/strict'

import { test } from 'vitest'

import { classifyActiveRuntime, hasValidBootstrapMarker } from './active-runtime-state'

const VALID_MARKER = {
  pinnedCommit: '1234567890abcdef1234567890abcdef12345678',
  schemaVersion: 1
}

test('hasValidBootstrapMarker accepts the current schema with a real-looking commit', () => {
  assert.equal(hasValidBootstrapMarker(VALID_MARKER, 1), true)
})

test('hasValidBootstrapMarker rejects missing, wrong-schema, and too-short markers', () => {
  assert.equal(hasValidBootstrapMarker(null, 1), false)
  assert.equal(hasValidBootstrapMarker({ schemaVersion: 2, pinnedCommit: VALID_MARKER.pinnedCommit }, 1), false)
  assert.equal(hasValidBootstrapMarker({ schemaVersion: 1, pinnedCommit: 'abc123' }, 1), false)
})

test('hasValidBootstrapMarker rejects non-hex or whitespace-padded commit ids', () => {
  // A captured `git rev-parse` failure or a padded id used to pass the old length
  // check and made a bogus bootstrap look like valid provenance.
  for (const pinnedCommit of ['unknown', 'fatal: err', 'abcdef1\r\n', 'abcdefg', '  abcdef1']) {
    assert.equal(hasValidBootstrapMarker({ schemaVersion: 1, pinnedCommit }, 1), false, pinnedCommit)
  }
  // Real ids: short and full-length hex both pass.
  assert.equal(hasValidBootstrapMarker({ schemaVersion: 1, pinnedCommit: '5a98ebb' }, 1), true)
  assert.equal(hasValidBootstrapMarker({ schemaVersion: 1, pinnedCommit: '5A98EBB198'.toLowerCase() }, 1), true)
})

test('classifyActiveRuntime uses a healthy active runtime even when the bootstrap marker is missing', () => {
  assert.deepEqual(classifyActiveRuntime(null, 1, true), {
    hasValidMarker: false,
    shouldUseActiveRuntime: true,
    usabilityReason: 'usable'
  })
})

test('classifyActiveRuntime uses a healthy active runtime even when the marker is stale or malformed', () => {
  assert.deepEqual(classifyActiveRuntime({ schemaVersion: 999, pinnedCommit: 'abc1234' }, 1, true), {
    hasValidMarker: false,
    shouldUseActiveRuntime: true,
    usabilityReason: 'usable'
  })
})

test('classifyActiveRuntime refuses an unusable runtime even if a valid marker exists', () => {
  assert.deepEqual(classifyActiveRuntime(VALID_MARKER, 1, false), {
    hasValidMarker: true,
    shouldUseActiveRuntime: false,
    usabilityReason: 'unusable'
  })
})

test('a CLI-installed runtime with no marker launches instead of re-running bootstrap', () => {
  // The reported symptom (#60721): install.sh / install.ps1 produced a healthy
  // repo+venv, no desktop-managed marker was ever written, and every launch
  // dropped the user back into the first-run installer.
  const state = classifyActiveRuntime(null, 1, true)

  assert.equal(state.shouldUseActiveRuntime, true, 'a usable runtime must launch')
  assert.equal(state.hasValidMarker, false, 'marker provenance stays honest')
})

test('a repair that deleted the marker does not strand a healthy install', () => {
  // #72166: the repair handler clears the marker unconditionally. Runtime
  // usability, not marker presence, must decide the next boot.
  assert.equal(classifyActiveRuntime(null, 1, true).shouldUseActiveRuntime, true)
})
