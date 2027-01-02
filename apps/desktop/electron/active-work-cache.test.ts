import assert from 'node:assert/strict'

import { test } from 'vitest'

import { createActiveWorkCache } from './active-work-cache'
import { mergeActiveWork } from './quit-guard'

const ACTIVE = { count: 1, titles: ['Fix login'] }
const IDLE = { count: 0, titles: [] }

test('an idle second window does not erase an active window', () => {
  const cache = createActiveWorkCache()

  cache.record(1, ACTIVE)
  cache.record(2, IDLE)

  assert.deepEqual(cache.current(), ACTIVE)
})

test('the active window keeps guarding the quit after it is forgotten', () => {
  // Window A reloads/crashes mid-turn: its map entry disappears, but the quit
  // guard must still see the turn it was running (#177494).
  const cache = createActiveWorkCache()

  cache.record(1, ACTIVE)
  cache.record(2, IDLE)
  cache.forget(1)

  assert.deepEqual(cache.current(), ACTIVE)

  // The idle window publishing again says nothing about A's turn.
  cache.record(2, IDLE)
  assert.deepEqual(cache.current(), ACTIVE)
})

test('a single window going idle clears the fallback', () => {
  const cache = createActiveWorkCache()

  cache.record(1, ACTIVE)
  cache.record(1, IDLE)

  assert.deepEqual(cache.current(), IDLE)
})

test('every window reporting idle clears the merged fallback', () => {
  const cache = createActiveWorkCache()

  cache.record(1, ACTIVE)
  cache.record(2, ACTIVE)
  assert.equal(cache.current().count, 1, 'two windows on the same session are one turn')

  cache.record(1, IDLE)
  cache.record(2, IDLE)

  assert.deepEqual(cache.current(), IDLE)
})

test('the quit fallback finds the turn when the live map reads empty', () => {
  // The exact failure from #177494: Window A's entry is gone at quit time and
  // Window B's idle report is all the map has left.
  const cache = createActiveWorkCache()

  cache.record(1, ACTIVE)
  cache.record(2, IDLE)
  cache.forget(1)

  const liveMapWork = mergeActiveWork([])

  assert.deepEqual(mergeActiveWork([liveMapWork, cache.current()]), ACTIVE)
})

test('forgetting an idle window leaves another active window alone', () => {
  const cache = createActiveWorkCache()

  cache.record(1, ACTIVE)
  cache.record(2, IDLE)
  cache.forget(2)

  assert.deepEqual(cache.current(), ACTIVE)
})

test('silence after a crash does not clear the last published turn', () => {
  // Window B reported idle first, then Window A started a turn and crashed.
  // Nothing newer superseded A's report, so the quit guard must keep warning.
  let nowMs = 0
  const cache = createActiveWorkCache({ now: () => nowMs })

  cache.record(2, IDLE)
  cache.record(1, ACTIVE)
  cache.forget(1)

  nowMs = 61_000
  assert.equal(cache.current().count, 1)

  // The window coming back idle is a real report, and clears it.
  cache.record(1, IDLE)
  assert.deepEqual(cache.current(), IDLE)
})

test('a superseded forgotten report expires after the grace window', () => {
  let nowMs = 0
  const cache = createActiveWorkCache({ now: () => nowMs, graceMs: 1_000 })

  cache.record(1, ACTIVE)
  cache.forget(1)
  cache.record(2, IDLE)

  nowMs = 999
  assert.equal(cache.current().count, 1)

  nowMs = 1_000
  assert.deepEqual(cache.current(), IDLE)
})

test('a reloaded window re-reporting its turn keeps counting', () => {
  let nowMs = 0
  const cache = createActiveWorkCache({ now: () => nowMs, graceMs: 1_000 })

  cache.record(1, ACTIVE)
  cache.forget(1)

  // The replacement renderer gets a new webContents id and re-reports.
  nowMs = 900
  cache.record(2, ACTIVE)

  nowMs = 5_000
  assert.deepEqual(cache.current(), ACTIVE)
})

test('the fallback keeps turns only, never a closed window unsaved files', () => {
  const cache = createActiveWorkCache()

  cache.record(1, { count: 0, titles: [], unsavedFiles: ['notes.md'] })

  assert.equal(cache.current().unsavedFiles, undefined)
})
