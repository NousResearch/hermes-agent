import { expect, it } from 'vitest'

import { isSettlementEligibilityConflict } from './session-settlement-conflict'

it.each(['session_busy', 'session_unread', 'revision_conflict', 'stale_generation', 'unknown_execution'])(
  'recognizes only an expected %s conflict in actual REST and Electron IPC messages',
  reason => {
    const wire = `409: ${JSON.stringify({ detail: reason })}`
    expect(isSettlementEligibilityConflict(new Error(wire))).toBe(true)
    expect(
      isSettlementEligibilityConflict(new Error(`Error invoking remote method 'hermes:api': Error: ${wire}`))
    ).toBe(true)
  }
)

it('recognizes the local eligibility revalidation refusal', () => {
  expect(isSettlementEligibilityConflict(new Error('session_busy: automatic settlement eligibility changed'))).toBe(
    true
  )
})

it.each([
  '503: {"detail":"session_busy"}',
  '409: {"detail":"permission_denied"}',
  '409: {"detail":"owner_unavailable"}',
  '409: {"detail":{"reason":"session_busy"}}',
  '409: not JSON',
  'network timeout while reading session_busy',
  'Error invoking remote method \'hermes:api\': Error: 500: {"detail":"session_busy"}'
])('does not hide unexpected/transport failure %s', message => {
  expect(isSettlementEligibilityConflict(new Error(message))).toBe(false)
})

it('respects explicit transport status even when the message is a bare domain code', () => {
  expect(isSettlementEligibilityConflict(Object.assign(new Error('session_busy'), { statusCode: 503 }))).toBe(false)
  expect(
    isSettlementEligibilityConflict(Object.assign(new Error('409: {"detail":"session_busy"}'), { status: 409 }))
  ).toBe(true)
})
