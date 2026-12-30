import { expect, test } from 'vitest'

import { CanonicalDesktopProtocol } from './canonical-protocol'

// N91: viewer B learns the CAS revision viewer A's rename committed from the session.updated
// receipt fanout, and a replayed older receipt never rewinds it.
test('a second viewer adopts the revision from session.updated, monotonically', () => {
  const a = new CanonicalDesktopProtocol()
  const b = new CanonicalDesktopProtocol()

  for (const v of [a, b]) { v.result('session.resume', { session_id: 's' }, { session_id: 's', revision: 7, execution_generation: 3 }) }
  const receipt = { session_id: 's', revision: 8, title: 'A' }
  a.result('session.title', a.prepare('session.title', { session_id: 's', title: 'A' }), receipt)
  b.event({ type: 'session.updated', session_id: 's', payload: receipt })
  expect(b.prepare('session.branch', { session_id: 's' }).expected_revision).toBe(8)
  b.event({ type: 'session.updated', session_id: 's', payload: { session_id: 's', revision: 6 } })
  expect(b.prepare('session.compress', { session_id: 's' }).expected_revision).toBe(8)
  b.event({ type: 'session.updated', session_id: 's', payload: { session_id: 'other', revision: 20 } })
  expect(b.prepare('session.archive', { session_id: 's', archived: true }).expected_revision).toBe(8)
})

// Opening an unread chat attaches to it and marks it read at the same moment. The owner takes the attach
// snapshot first and answers it last, so the read receipt's newer revision reaches the client in between.
test('an attach answered after a newer event keeps the newer revision', () => {
  const protocol = new CanonicalDesktopProtocol()
  const snapshot = { session_id: 's', revision: 3, execution_generation: 2, replay_epoch: 'e', last_sequence: 65 }
  protocol.event({ type: 'session.info', session_id: 's', replay_epoch: 'e', seq: 65, payload: { revision: 3 } })
  protocol.event({ type: 'session.updated', session_id: 's', replay_epoch: 'e', seq: 66, payload: { session_id: 's', revision: 4, operation: 'sidebar' } })
  protocol.result('session.resume', { session_id: 's' }, snapshot)
  expect(protocol.prepare('session.rewind', { session_id: 's', target_message_id: 7 }).expected_revision).toBe(4)

  // The same for a session.info frame from before that event.
  protocol.event({ type: 'session.info', session_id: 's', replay_epoch: 'e', seq: 65, payload: { revision: 3 } })
  expect(protocol.prepare('session.rewind', { session_id: 's', target_message_id: 6 }).expected_revision).toBe(4)

  // Only an older number is ignored: the snapshot may hold a commit whose event is still on its way.
  protocol.result('session.resume', { session_id: 's' }, { ...snapshot, revision: 5 })
  expect(protocol.prepare('session.rewind', { session_id: 's', target_message_id: 8 }).expected_revision).toBe(5)

  // A later snapshot is the owner's word again, and so is any snapshot of a restarted gateway.
  protocol.result('session.resume', { session_id: 's' }, { ...snapshot, revision: 2, last_sequence: 70 })
  expect(protocol.prepare('session.rewind', { session_id: 's', target_message_id: 9 }).expected_revision).toBe(2)
  protocol.result('session.resume', { session_id: 's' }, { ...snapshot, revision: 1, replay_epoch: 'restarted', last_sequence: 0 })
  expect(protocol.prepare('session.rewind', { session_id: 's', target_message_id: 10 }).expected_revision).toBe(1)
})
