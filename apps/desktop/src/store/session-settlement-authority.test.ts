import { afterEach, expect, it } from 'vitest'

import type { SessionInfo } from '@/types/hermes'

import {
  clearSettlementListAuthority,
  hasSettlementListAuthority,
  recordSettlementListAuthority
} from './session-settlement-authority'

const row = (patch: Partial<SessionInfo> = {}) =>
  ({
    id: 'same-id',
    profile: 'default',
    connection_id: 'local',
    started_at: 100,
    last_active: 100,
    message_count: 4,
    settled_at: null,
    settlement_active_at: 200,
    ...patch
  }) as SessionInfo

afterEach(clearSettlementListAuthority)

it('qualifies exact owners and observed values, never a same-id foreign or older cached copy', () => {
  const live = row()
  recordSettlementListAuthority('recents', { rows: [live], connectionId: 'local' })
  expect(hasSettlementListAuthority(live)).toBe(true)
  expect(hasSettlementListAuthority(row({ connection_id: 'remote' }))).toBe(false)
  expect(hasSettlementListAuthority(row({ profile: 'work' }))).toBe(false)
  expect(hasSettlementListAuthority(row({ settlement_active_at: null }))).toBe(false)
  expect(hasSettlementListAuthority(row({ message_count: 3 }))).toBe(false)
})

it('excludes failed profiles and uncovered connections, and revokes rows missing from a newer answer', () => {
  const healthy = row()
  const failed = row({ profile: 'failed' })
  const uncovered = row({ connection_id: 'uncovered' })
  recordSettlementListAuthority('recents', {
    rows: [healthy, failed, uncovered],
    connectionId: 'local',
    excludedConnections: ['uncovered'],
    excludedProfiles: ['failed']
  })
  expect(hasSettlementListAuthority(healthy)).toBe(true)
  expect(hasSettlementListAuthority(failed)).toBe(false)
  expect(hasSettlementListAuthority(uncovered)).toBe(false)
  recordSettlementListAuthority('recents', { rows: [], connectionId: 'local' })
  expect(hasSettlementListAuthority(healthy)).toBe(false)
})

it('keeps live list slices independent and clears them together on invalidation', () => {
  const recent = row()
  const message = row({ id: 'message' })
  recordSettlementListAuthority('recents', { rows: [recent], connectionId: 'local' })
  recordSettlementListAuthority('messaging', { rows: [message], connectionId: 'local' })
  expect(hasSettlementListAuthority(recent)).toBe(true)
  expect(hasSettlementListAuthority(message)).toBe(true)
  clearSettlementListAuthority()
  expect(hasSettlementListAuthority(recent)).toBe(false)
  expect(hasSettlementListAuthority(message)).toBe(false)
})
