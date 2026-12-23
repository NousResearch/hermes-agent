import { expect, test } from 'vitest'

import { CanonicalDesktopProtocol } from './canonical-protocol'

// C20: a delayed generation-1 session.info replay (session.events.since) with `pending: []` must not
// delete the unknown admission a live generation-2 frame published; a current empty frame still does.
test('a stale session.info replay leaves the live Discard action usable', () => {
  const protocol = new CanonicalDesktopProtocol()
  const discard = { session_id: 's', admission_id: 'lost' }
  protocol.event({
    type: 'session.info',
    session_id: 's',
    payload: {
      execution_generation: 2,
      pending: [{ admission_id: 'lost', status: 'unknown', execution_generation: 2 }]
    }
  })
  protocol.event({ type: 'session.info', session_id: 's', payload: { execution_generation: 1, pending: [] } })
  expect(protocol.prepare('prompt.resolve_unknown', discard)).toEqual({ ...discard, execution_generation: 2 })
  protocol.event({ type: 'session.info', session_id: 's', payload: { execution_generation: 2, pending: [] } })
  expect(() => protocol.prepare('prompt.resolve_unknown', discard)).toThrow('unknown')
})

test('a delayed held snapshot cannot undo the release of an unknown turn at the same generation', () => {
  const protocol = new CanonicalDesktopProtocol()
  const target = { session_id: 's', admission_id: 'turn' }
  const lost = { admission_id: 'turn', status: 'unknown', execution_generation: 2 }
  const held = { ...lost, detached_hold: { first_detected_at: 10, check_deadline_at: 40, remaining_s: 0 } }
  const snapshot = {
    session_id: 's',
    execution_generation: 2,
    revision: 1,
    replay_epoch: 'owner',
    last_sequence: 5,
    pending: [held]
  }
  const resume = () => protocol.result('session.resume', { session_id: 's' }, snapshot)

  resume()
  expect(() => protocol.prepare('prompt.resolve_unknown', target)).toThrow()
  expect(protocol.prepare('prompt.recheck_detached_hold', target)).toEqual({ ...target, execution_generation: 2 })
  const live = {
    type: 'session.info',
    session_id: 's',
    replay_epoch: 'owner',
    seq: 6,
    payload: { execution_generation: 2, pending: [lost] }
  }
  protocol.event(live)
  resume()
  expect(protocol.prepare('prompt.resolve_unknown', target)).toEqual({ ...target, execution_generation: 2 })
  const replay = { ...live, seq: 5, payload: { ...live.payload, pending: [held] } }
  protocol.event(replay)
  expect(() => protocol.prepare('prompt.recheck_detached_hold', target)).toThrow()
})
