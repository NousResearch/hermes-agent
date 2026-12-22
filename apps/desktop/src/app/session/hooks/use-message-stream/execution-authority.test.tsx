import type { GatewayEventName } from '@hermes/shared'
import { act, cleanup } from '@testing-library/react'
import { afterEach, expect, it } from 'vitest'

import { getQueuedPrompts } from '@/store/composer-queue'
import { receiveApprovalRequest, sessionApprovalRequests } from '@/store/prompts'

import { renderMessageStream } from './test-harness'

it('refreshes an idle shared queue and does not let a queued cancellation end a running turn', () => {
  const stream = renderMessageStream('queue-session')
  const send = (event: Record<string, unknown>) => act(() => stream.handleEvent({ session_id: 'queue-session', ...event } as never))
  send({ type: 'message.start', authority_epoch: 2, execution_generation: 4 })
  send({ type: 'message.complete', authority_epoch: 2, execution_generation: 4, payload: { text: 'done' } })
  const snapshot = { authority_epoch: 2, execution_generation: 4, stored_session_id: 'queue-session', running: false }
  send({ type: 'session.info', payload: { ...snapshot, pending_submissions: [{ admission_id: 'queued', user: 'later', status: 'queued' }] } })
  expect(getQueuedPrompts('queue-session').map(row => row.id)).toEqual(['queued'])
  send({ type: 'session.info', payload: { ...snapshot, pending_submissions: [] } })
  expect(getQueuedPrompts('queue-session')).toEqual([])
  send({ type: 'message.start', authority_epoch: 2, execution_generation: 5 })
  send({ type: 'message.complete', authority_epoch: 2, admission_id: 'queued', payload: { admission_id: 'queued', outcome: 'cancelled' } })
  expect(stream.state().busy).toBe(true)
})

afterEach(cleanup)

it.each(['live', 'restored'])('withdraws the owner’s %s child card after its parent completes', async delivery => {
  const sessionId = `child-settlement-${delivery}`
  const stream = renderMessageStream(sessionId)
  const send = (type: GatewayEventName, epoch: number, generation: number, payload = {}) => act(() =>
    stream.handleEvent({ type, session_id: sessionId, authority_epoch: epoch, execution_generation: generation, payload }))
  send('message.start', 2, 4)
  if (delivery === 'live') {
    act(() => { stream.handleRequest('approval', { session_id: sessionId, command: 'pwd', request_id: 'child', lifetime: 'dispatch' }, 'child') })
  } else {
    await receiveApprovalRequest(null, { sessionId, command: 'pwd', description: '', requestId: 'child', lifetime: 'dispatch' })
  }
  send('message.complete', 2, 4, { text: 'done' })
  if (delivery === 'restored') { send('message.start', 2, 5) }
  const settled = { prompt_id: 'child', execution_generation: 4, lifetime: 'dispatch' }
  send('approval.settled', 1, 4, settled)
  expect(sessionApprovalRequests(sessionId).get()).toHaveLength(1)
  send('approval.settled', 2, 4, settled)
  expect(sessionApprovalRequests(sessionId).get()).toHaveLength(0)
})

it('rejects stale snapshots and terminal frames across generations and owner epochs', () => {
  const stream = renderMessageStream('authority-session')

  const send = (type: GatewayEventName, authority_epoch: number | undefined, execution_generation: number | undefined, running?: boolean) =>
    act(() => stream.handleEvent({ type, session_id: 'authority-session', authority_epoch, execution_generation, payload: { running } }))

  send('message.start', 1, 9)
  send('session.info', 1, 8, false)
  expect(stream.state().busy).toBe(true)
  send('message.complete', undefined, undefined)
  expect(stream.state().busy).toBe(true)
  send('session.info', 2, 1, true)
  send('message.complete', 1, 10)
  expect(stream.state().busy).toBe(true)
  send('session.info', 2, 1, false)
  expect(stream.state().busy).toBe(false)
  send('session.info', 2, 1, true)
  expect(stream.state().busy).toBe(false)
})

it('accepts a versioned terminal snapshot before optimistic pre-start grace expires', () => {
  const stream = renderMessageStream('early-terminal')
  stream.states.set('early-terminal', { ...stream.state(), busy: true, awaitingResponse: true, turnLive: false, turnStartedAt: Date.now() })
  act(() => stream.handleEvent({ type: 'session.info', session_id: 'early-terminal', authority_epoch: 1, execution_generation: 1, payload: { execution_state: 'error', running: false } }))
  expect(stream.state().busy).toBe(false)
  expect(stream.state().awaitingResponse).toBe(false)
})
