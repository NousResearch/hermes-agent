/**
 * The relay failure ledger (incident 8939 follow-up).
 *
 * A relay RPC that fails is not one event: a JSON-RPC -32601 means the backend
 * predates the RPC (old-backend skip — today's legitimate heuristic), a typed
 * refusal (4001 `invalid_params` / `profile_mismatch`, …) means a CURRENT
 * backend is saying no, and everything else is transport. Only the middle
 * class was invisible in the incident: a 93%-error-rate `bot_relay.roster.sync`
 * ran for a day because its refusals read identical to an old backend's
 * missing method. These tests pin the classification apart and bound the
 * noise: first sighting once, STANDING after a run, repeats throttled.
 */

import { describe, expect, it, vi } from 'vitest'

import {
  classifyRelayFailure,
  createRelayFailureLedger,
  RELAY_REFUSAL_ESCALATE_AFTER,
  RELAY_REFUSAL_REPEAT_EVERY
} from './relay-refusals'

/** The frame `@hermes/shared`'s JsonRpcGatewayError carries, duck-typed the
 *  way the rest of this plugin reads it (the plugin must not `instanceof` a
 *  class that may live behind a bundle boundary). */
const rpcError = (message: string, code?: number, data?: unknown) =>
  Object.assign(new Error(message), code === undefined ? {} : { code }, data === undefined ? {} : { data })

describe('classifyRelayFailure', () => {
  it.each([
    ['frame code -32601', rpcError('Method not found', -32601)],
    ['message-only method-not-found across the IPC bridge', new Error('Method not found: bot_relay.roster.sync')],
    ['message-only unknown method', new Error('unknown method')]
  ])('%s is the older backend', (_label, error) => {
    expect(classifyRelayFailure(error)).toEqual({ kind: 'method-missing' })
  })

  it.each([
    ['invalid_params', rpcError('invalid_params', 4001, { reason: 'invalid_params' }), 'invalid_params'],
    ['profile_mismatch', rpcError('profile_mismatch', 4001, { reason: 'profile_mismatch' }), 'profile_mismatch'],
    ['a refusal whose data frame was lost keeps the message', rpcError('profile_mismatch', 4001), 'profile_mismatch'],
    ['a non-refusal code on a live backend is still the backend answering', rpcError('boom', 5000), 'boom'],
    ['a structured reason without a surviving code', rpcError('Gateway refused', undefined, { reason: 'invalid_params' }), 'invalid_params']
  ])('4001/%s is a refusal by a current backend', (_label, error, reason) => {
    expect(classifyRelayFailure(error)).toEqual({ kind: 'refused', reason })
  })

  it('trusts the frame code over the message when they disagree', () => {
    // A 4001 whose copy happens to contain 'method not found' must not be
    // filed under the old-backend skip — the code is the frame's answer.
    expect(classifyRelayFailure(rpcError('session method not found on profile', 4001))).toEqual({
      kind: 'refused',
      reason: 'session method not found on profile'
    })
  })

  it.each([
    ['the not-connected message', new Error('Hermes gateway is not connected')],
    ['a bare socket loss', new Error('socket lost after commit')],
    ['a non-object throw', 'connection reset'],
    ['undefined', undefined]
  ])('%s is transport, not a refusal', (_label, error) => {
    expect(classifyRelayFailure(error)).toEqual({ kind: 'transport' })
  })
})

describe('the refusal ledger', () => {
  const refused = (reason: string) => rpcError(reason, 4001, { reason })

  const lines = (trace: ReturnType<typeof vi.fn>) =>
    trace.mock.calls.map(call => ({ key: String(call[0]), value: String(call[1]) }))

  it('writes one line naming the reason on the first refusal, and stays quiet while it repeats', () => {
    const trace = vi.fn()
    const ledger = createRelayFailureLedger(trace)

    ledger.noteFailure('conn-a', 'bot_relay.roster.sync', refused('invalid_params'))

    expect(lines(trace)).toEqual([
      { key: 'conn-a bot_relay.roster.sync', value: 'class=refused reason=invalid_params count=1' }
    ])

    ledger.noteFailure('conn-a', 'bot_relay.roster.sync', refused('invalid_params'))

    expect(trace).toHaveBeenCalledTimes(1)
  })

  it('escalates to a STANDING REFUSAL after a run of identical refusals, then repeats on the throttle', () => {
    const trace = vi.fn()
    const ledger = createRelayFailureLedger(trace)

    for (let i = 0; i < RELAY_REFUSAL_ESCALATE_AFTER - 1; i += 1) {
      ledger.noteFailure('conn-a', 'bot_relay.roster.sync', refused('invalid_params'))
    }

    expect(trace).toHaveBeenCalledTimes(1)

    ledger.noteFailure('conn-a', 'bot_relay.roster.sync', refused('invalid_params'))

    const standing = lines(trace).at(-1)!
    expect(standing.key).toBe('conn-a bot_relay.roster.sync')
    expect(standing.value).toContain('count=10')
    expect(standing.value).toContain('STANDING REFUSAL')

    // Between the escalation and the next repeat: silence, not one line a tick.
    for (let i = 0; i < RELAY_REFUSAL_REPEAT_EVERY - 1; i += 1) {
      ledger.noteFailure('conn-a', 'bot_relay.roster.sync', refused('invalid_params'))
    }

    expect(trace).toHaveBeenCalledTimes(2)

    ledger.noteFailure('conn-a', 'bot_relay.roster.sync', refused('invalid_params'))
    expect(lines(trace).at(-1)!.value).toContain(`count=${RELAY_REFUSAL_ESCALATE_AFTER + RELAY_REFUSAL_REPEAT_EVERY}`)
  })

  it('counts a changed refusal reason as a new standing problem', () => {
    const trace = vi.fn()
    const ledger = createRelayFailureLedger(trace)

    ledger.noteFailure('conn-a', 'bot_relay.roster.sync', refused('invalid_params'))
    ledger.noteFailure('conn-a', 'bot_relay.roster.sync', refused('profile_mismatch'))

    const values = lines(trace).map(line => line.value)
    expect(values).toEqual([
      'class=refused reason=invalid_params count=1',
      'class=refused reason=profile_mismatch count=1'
    ])
  })

  it('reports recovery once a refused method answers again', () => {
    const trace = vi.fn()
    const ledger = createRelayFailureLedger(trace)

    ledger.noteFailure('conn-a', 'bot_relay.roster.sync', refused('invalid_params'))
    ledger.noteFailure('conn-a', 'bot_relay.roster.sync', refused('invalid_params'))
    ledger.noteSuccess('conn-a', 'bot_relay.roster.sync')

    expect(lines(trace).at(-1)).toEqual({
      key: 'conn-a bot_relay.roster.sync',
      value: 'resolved refused:invalid_params after 2 refusals'
    })

    // A lone blip that never escalated says nothing on recovery either.
    ledger.noteFailure('conn-b', 'bot_relay.roster.sync', refused('profile_mismatch'))
    ledger.noteSuccess('conn-b', 'bot_relay.roster.sync')
    expect(trace).toHaveBeenCalledTimes(3)
  })

  it('notes an older backend once and never escalates it', () => {
    const trace = vi.fn()
    const ledger = createRelayFailureLedger(trace)

    for (let i = 0; i < RELAY_REFUSAL_ESCALATE_AFTER + 5; i += 1) {
      ledger.noteFailure('conn-old', 'bot_relay.outbox.drain', rpcError('Method not found', -32601))
    }

    expect(lines(trace)).toEqual([
      {
        key: 'conn-old bot_relay.outbox.drain',
        value: 'class=method-missing note=backend predates the bot_relay RPCs; relay skips this connection'
      }
    ])
  })

  it('keeps transport blips quiet until a run of them, then escalates and resolves', () => {
    const trace = vi.fn()
    const ledger = createRelayFailureLedger(trace)

    for (let i = 0; i < RELAY_REFUSAL_ESCALATE_AFTER - 1; i += 1) {
      ledger.noteFailure('conn-a', 'bot_relay.reply', new Error('Hermes gateway is not connected'))
    }

    expect(trace).not.toHaveBeenCalled()

    ledger.noteFailure('conn-a', 'bot_relay.reply', new Error('Hermes gateway is not connected'))
    expect(lines(trace).at(-1)!.value).toContain('class=transport count=10')

    ledger.noteSuccess('conn-a', 'bot_relay.reply')
    expect(lines(trace).at(-1)!.value).toBe('resolved transport after 10 failures')
  })

  it('tracks each connection and method on its own line', () => {
    const trace = vi.fn()
    const ledger = createRelayFailureLedger(trace)

    ledger.noteFailure('conn-a', 'bot_relay.roster.sync', refused('invalid_params'))
    ledger.noteFailure('conn-b', 'bot_relay.roster.sync', refused('invalid_params'))
    ledger.noteFailure('conn-a', 'bot_relay.outbox.drain', refused('profile_mismatch'))

    expect(lines(trace).map(line => line.key)).toEqual([
      'conn-a bot_relay.roster.sync',
      'conn-b bot_relay.roster.sync',
      'conn-a bot_relay.outbox.drain'
    ])
  })

  it('a success with nothing owed writes nothing', () => {
    const trace = vi.fn()
    createRelayFailureLedger(trace).noteSuccess('conn-a', 'bot_relay.roster.sync')
    expect(trace).not.toHaveBeenCalled()
  })
})
