import { expect, test } from 'vitest'

import { CanonicalDesktopProtocol } from './canonical-protocol'

test('start fresh reuses reset and retains the original fences across a lost reply and resume', () => {
  const protocol = new CanonicalDesktopProtocol()
  const owner = { session_id: 's', profile: 'work' }
  protocol.result('session.resume', owner, { session_id: 's', revision: 7, execution_generation: 3 })
  const first = protocol.prepare('session.start_fresh', owner)
  expect(protocol.wire('session.start_fresh', first)).toBe('session.mutate')
  expect(first).toMatchObject({
    ...owner,
    operation: 'reset',
    payload: { preserve_place: true },
    expected_revision: 7,
    expected_generation: 3
  })
  protocol.failure(first, new Error('lost reply'))
  protocol.result('session.resume', owner, { session_id: 's', revision: 8, execution_generation: 4 })
  expect(protocol.prepare('session.start_fresh', owner)).toEqual(first)
  protocol.result('session.start_fresh', first, {
    session_id: 's',
    operation: 'reset',
    revision: 8,
    execution_generation: 4,
    target_session_id: 'fresh'
  })
  expect(protocol.prepare('session.start_fresh', owner).request_id).not.toBe(first.request_id)
})

test('a definitive busy refusal retires only the refused start-fresh request', () => {
  const protocol = new CanonicalDesktopProtocol()
  const owner = { session_id: 's' }
  protocol.result('session.resume', owner, { session_id: 's', revision: 7, execution_generation: 3 })
  const first = protocol.prepare('session.start_fresh', owner)
  protocol.failure(first, { data: { reason: 'session_busy' } })
  expect(protocol.prepare('session.start_fresh', owner).request_id).not.toBe(first.request_id)
})
