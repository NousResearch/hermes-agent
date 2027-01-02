import { describe, expect, it } from 'vitest'

import { busyChangedDuringResume, isSessionGoneError } from './resume-verdicts'

describe('isSessionGoneError (#181254)', () => {
  it.each([
    'Request failed 404',
    'Request failed with status code 404',
    'HTTP 404: Not Found',
    '404 Not Found',
    '404: {"detail":"Not Found"}',
    'Error invoking remote method \'hermes:api\': Error: 404: {"detail":"Not Found"}',
    'Session not found',
    'resume failed: SESSION NOT FOUND'
  ])('is true for %j', message => {
    expect(isSessionGoneError(new Error(message))).toBe(true)
    expect(isSessionGoneError(message)).toBe(true)
  })

  it.each([
    'connect ECONNREFUSED 127.0.0.1:4040',
    'timeout after 4041 ms',
    'request for session abc404def timed out',
    'HTTP 500: failed after 404ms',
    'port 404 refused',
    '502: upstream returned HTTP 404',
    '404 ms elapsed',
    '404.1 ms',
    '404-abc timed out',
    "Error invoking remote method 'hermes:api': Error: connect ECONNREFUSED 127.0.0.1:4040"
  ])('is false for %j', message => {
    expect(isSessionGoneError(new Error(message))).toBe(false)
    expect(isSessionGoneError(message)).toBe(false)
  })

  it('trusts a structured HTTP status over digits in the message', () => {
    expect(isSessionGoneError({ message: 'nope', status: 404 })).toBe(true)
    expect(isSessionGoneError(Object.assign(new Error('nope'), { status: 404 }))).toBe(true)
    expect(isSessionGoneError(Object.assign(new Error('nope'), { statusCode: 404 }))).toBe(true)
    expect(isSessionGoneError(Object.assign(new Error('404 Not Found'), { status: 500 }))).toBe(false)
    expect(isSessionGoneError(Object.assign(new Error('404 Not Found'), { statusCode: 408 }))).toBe(false)
    expect(isSessionGoneError(Object.assign(new Error('Session not found'), { status: 500 }))).toBe(true)
    expect(isSessionGoneError({ message: 'Session not found', status: 500 })).toBe(true)
  })

  it.each([null, undefined, '', {}])('is false for the shapeless input %j', err => {
    expect(isSessionGoneError(err)).toBe(false)
  })
})

describe('busyChangedDuringResume (#70449 / #159809)', () => {
  it('distinguishes a new turn started mid-RPC from a stale pre-disconnect busy state', () => {
    // Stale pre-disconnect busy: baseline was already busy with the same turnStartedAt/turnLive.
    expect(
      busyChangedDuringResume(
        { busy: true, turnLive: true, turnStartedAt: 10_000 },
        { busy: true, turnLive: true, turnStartedAt: 10_000 }
      )
    ).toBe(false)

    // New turn started while RPC was in flight (baseline idle -> latest busy).
    expect(
      busyChangedDuringResume(
        { busy: true, turnLive: true, turnStartedAt: 20_000 },
        { busy: false, turnLive: false, turnStartedAt: null }
      )
    ).toBe(true)

    // New turn started while RPC was in flight (turnStartedAt advanced).
    expect(
      busyChangedDuringResume(
        { busy: true, turnLive: true, turnStartedAt: 20_000 },
        { busy: true, turnLive: true, turnStartedAt: 10_000 }
      )
    ).toBe(true)

    // Turn transitioned from pre-live to live while RPC was in flight.
    expect(
      busyChangedDuringResume(
        { busy: true, turnLive: true, turnStartedAt: 10_000 },
        { busy: true, turnLive: false, turnStartedAt: 10_000 }
      )
    ).toBe(true)

    // New turn started mid-RPC on top of a stale-busy state (same turnStartedAt, new streamTurnId/streamId).
    expect(
      busyChangedDuringResume(
        { busy: true, turnLive: true, turnStartedAt: 10_000, streamTurnId: 'turn-new', streamId: 's-new' },
        { busy: true, turnLive: true, turnStartedAt: 10_000, streamTurnId: 'turn-old', streamId: 's-old' }
      )
    ).toBe(true)
  })
})
