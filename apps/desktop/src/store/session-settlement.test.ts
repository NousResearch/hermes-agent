import { describe, expect, it } from 'vitest'

import type { SessionInfo } from '@/types/hermes'

import type { SessionDotState } from './session-dot-state'
import { canSettleSession, inactivitySettlementDue, isSessionSettled } from './session-settlement-policy'

const row = (patch: Partial<SessionInfo> = {}): SessionInfo =>
  ({
    id: 'synthetic-chat',
    source: 'desktop',
    started_at: 100,
    last_active: 100,
    settled_at: 200,
    ...patch
  }) as SessionInfo

describe('session attention receipt', () => {
  it('keeps a read settled session folded until explicit restore or a new message', () => {
    expect(isSessionSettled(row(), 'idle')).toBe(true)
    expect(isSessionSettled(row({ settled_at: null }), 'idle')).toBe(false)
    expect(isSessionSettled(row({ archived: true }), 'idle')).toBe(false)
  })

  it.each<SessionDotState>(['working', 'background', 'delegating', 'stalled', 'needs-input', 'unread'])(
    'never buries %s',
    state => {
      expect(isSessionSettled(row(), state)).toBe(false)
      expect(canSettleSession(row({ settled_at: null }), state)).toBe(false)
    }
  )

  it('refuses unread, queued and errored rows even without a live status', () => {
    for (const patch of [{ unread: true }, { handoff_error: 'failure' }]) {
      expect(canSettleSession(row(patch), 'idle')).toBe(false)
      expect(isSessionSettled(row(patch), 'idle')).toBe(false)
    }
  })

  it('uses live status rather than the backend recency window to refuse settlement', () => {
    expect(canSettleSession(row({ settled_at: null, is_active: true }), 'idle')).toBe(true)
  })

  it('leaves archive precedence and pin identity intact for opt-in inactivity', () => {
    const day = 86400
    const old = row({ settled_at: null, last_active: 1, pinned: false })
    expect(inactivitySettlementDue(old, 'idle', 4 * day, 3, 7)).toBe(true)
    expect(old.pinned).toBe(false)
    expect(inactivitySettlementDue(old, 'idle', 8 * day, 3, 7)).toBe(false)
    expect(inactivitySettlementDue(old, 'idle', 4 * day, 0, 7)).toBe(false)
    expect(inactivitySettlementDue(old, 'unread', 4 * day, 3, 7)).toBe(false)
  })
})

it('does not immediately auto-settle a twenty-day-old chat explicitly returned to Active', () => {
  const now = 30 * 86400
  const restored = row({ settled_at: null, last_active: now - 20 * 86400, settlement_active_at: now })
  expect(inactivitySettlementDue(restored, 'idle', now, 3, 0)).toBe(false)
  expect(inactivitySettlementDue(restored, 'idle', now + 2 * 86400, 3, 0)).toBe(false)
  expect(inactivitySettlementDue(restored, 'idle', now + 3 * 86400, 3, 0)).toBe(true)
})

it('never auto-settles pins, provisional chats or unsent draft states', () => {
  const old = row({ settled_at: null, last_active: 1 })
  expect(inactivitySettlementDue({ ...old, pinned: true }, 'idle', 30 * 86400, 3, 0)).toBe(false)
  expect(inactivitySettlementDue({ ...old, provisional: true }, 'idle', 30 * 86400, 3, 0)).toBe(false)
  expect(inactivitySettlementDue(old, 'draft', 30 * 86400, 3, 0)).toBe(false)
})
