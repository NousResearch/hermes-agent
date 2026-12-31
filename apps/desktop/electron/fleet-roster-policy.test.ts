import { beforeEach, describe, expect, it, vi } from 'vitest'

import { evictConnectionCaches, rosterSourceCooldowns } from './connection-caches'
import {
  enumerateHttpRosterSource,
  isRosterOverloadFailure,
  parseApiProfilesResponse,
  ROSTER_FAIL_COOLDOWN_CAP_MS,
  ROSTER_FAIL_COOLDOWN_MS,
  rosterFailCooldownMs
} from './fleet-roster-policy'

beforeEach(() => {
  rosterSourceCooldowns.clear()
})

describe('parseApiProfilesResponse', () => {
  it('distinguishes an empty profile list from absent profile data', () => {
    expect(parseApiProfilesResponse({ profiles: [] })).toStrictEqual({ profiles: ['default'], profileMetadata: {} })
    expect(parseApiProfilesResponse({})).toStrictEqual({ profiles: ['default'] })
  })

  it('preserves explicit empty title and description so stale values can be cleared', () => {
    expect(parseApiProfilesResponse({ profiles: [{ name: 'atlas', bot_title: '', description: '' }] })).toStrictEqual({
      profiles: ['default', 'atlas'],
      profileMetadata: { atlas: { title: '', description: '' } }
    })
  })
})

describe('fleet roster overload backoff policy', () => {
  it('classifies timeouts and 503/504 as overload, never auth/sign-in or ECONNREFUSED', () => {
    expect(isRosterOverloadFailure(new Error('Request timed out after 8000ms'))).toBe(true)
    expect(isRosterOverloadFailure(Object.assign(new Error('Service Unavailable'), { statusCode: 503 }))).toBe(true)
    expect(isRosterOverloadFailure(Object.assign(new Error('Gateway Timeout'), { statusCode: 504 }))).toBe(true)
    expect(isRosterOverloadFailure(Object.assign(new Error('connect failed'), { code: 'ETIMEDOUT' }))).toBe(true)

    expect(
      isRosterOverloadFailure(Object.assign(new Error('connect ECONNREFUSED 127.0.0.1:9119'), { code: 'ECONNREFUSED' }))
    ).toBe(false)
    expect(isRosterOverloadFailure(Object.assign(new Error('Unauthorized'), { statusCode: 401 }))).toBe(false)
    expect(isRosterOverloadFailure(new Error('Request timed out'), true)).toBe(false)
    expect(isRosterOverloadFailure(Object.assign(new Error('Session timed out'), { statusCode: 403 }))).toBe(false)
    expect(isRosterOverloadFailure(Object.assign(new Error('Cancelled'), { name: 'AbortError' }))).toBe(false)
    expect(isRosterOverloadFailure(new Error('connect ECONNREFUSED 127.0.0.1:503'))).toBe(false)
    const dns = Object.assign(new Error('host not found'), { code: 'ENOTFOUND' })
    expect(isRosterOverloadFailure(new Error('connection timed out or host not found', { cause: dns }))).toBe(false)
    expect(isRosterOverloadFailure(new Error('401: session timed out'))).toBe(false)
    expect(isRosterOverloadFailure(new DOMException('Request expired', 'TimeoutError'))).toBe(true)
    expect(isRosterOverloadFailure(new Error('503: warming up'))).toBe(true)
    expect(isRosterOverloadFailure(new Error('ticket failed', { cause: { statusCode: 504 } }))).toBe(true)
  })

  it('grows cooldown 15s -> 30s -> 60s cap (not 5 minutes)', () => {
    expect(rosterFailCooldownMs(0)).toBe(0)
    expect(rosterFailCooldownMs(1)).toBe(ROSTER_FAIL_COOLDOWN_MS)
    expect(rosterFailCooldownMs(2)).toBe(30_000)
    expect(rosterFailCooldownMs(3)).toBe(ROSTER_FAIL_COOLDOWN_CAP_MS)
    expect(rosterFailCooldownMs(20)).toBe(ROSTER_FAIL_COOLDOWN_CAP_MS)
  })

  it('counts overlapping failures once and repeats the redacted error until forced recovery', async () => {
    const dial = vi.fn().mockRejectedValue(new Error('secret timed out'))
    const read = (force = false) =>
      enumerateHttpRosterSource({
        connection: { id: 'cloud-1' },
        dialAndFetch: dial,
        force,
        needsSignIn: () => false,
        redact: s => s.replace('secret', '[redacted]'),
        sourceKind: 'cloud'
      })

    const [first] = await Promise.all([read(), read(), read()])
    expect(rosterSourceCooldowns.get('cloud-1')?.failCount).toBe(1)
    expect(first.error).toBe('[redacted] timed out')
    const resting = await read()
    expect(resting.profiles).toBeNull()
    expect(resting.error).toBe(first.error)
    // Only the repeat is marked, so callers never log it or read it as a fresh answer.
    expect(resting.resting).toBe(true)
    expect(first.resting).toBeUndefined()
    expect(dial).toHaveBeenCalledTimes(3)

    dial.mockResolvedValueOnce({ body: { profiles: [{ name: 'atlas', bot_title: 'Atlas' }] }, installId: 'inst-1' })
    const forced = await read(true)
    expect(dial).toHaveBeenCalledTimes(4)
    expect(forced.profiles).toEqual(['default', 'atlas'])
    expect(forced.profileMetadata?.atlas.title).toBe('Atlas')
    expect(forced.installId).toBe('inst-1')
    expect(rosterSourceCooldowns.has('cloud-1')).toBe(false)
  })

  it('keeps local boot, healthy remotes and sign-in prompts live while one remote rests', async () => {
    const read = (id: string, sourceKind: string, dialAndFetch: () => Promise<{ body: unknown }>) =>
      enumerateHttpRosterSource({
        connection: { id },
        dialAndFetch,
        needsSignIn: () => id === 'cloud-auth',
        redact: s => s,
        sourceKind
      })

    const local = vi.fn().mockRejectedValue(new Error('Request timed out'))
    const signIn = vi.fn().mockRejectedValue(new Error('Sign in required (timed out)'))
    const remote = vi.fn().mockRejectedValueOnce(Object.assign(new Error('503'), { statusCode: 503 }))
    const healthy = vi.fn().mockResolvedValue({ body: { profiles: [{ name: 'worker' }] } })

    for (let i = 0; i < 2; i += 1) {
      const [, auth, , other] = await Promise.all([
        read('local', 'local', local),
        read('cloud-auth', 'cloud', signIn),
        read('remote-box', 'remote', remote),
        read('other', 'remote', healthy)
      ])
      expect(auth.needsSignIn).toBe(true)
      expect(other.profiles).toEqual(['default', 'worker'])
    }

    expect(remote).toHaveBeenCalledTimes(1)
    expect(local).toHaveBeenCalledTimes(2)
    expect(signIn).toHaveBeenCalledTimes(2)
    expect(healthy).toHaveBeenCalledTimes(2)

    evictConnectionCaches('remote-box')
    remote.mockResolvedValueOnce({ body: { profiles: [] } })
    expect((await read('remote-box', 'remote', remote)).profiles).toEqual(['default'])
    expect(remote).toHaveBeenCalledTimes(2)
  })

  it('does not reinstate a cooldown after eviction, recovery or a sign-in response', async () => {
    const dial = vi.fn().mockRejectedValue(new Error('roster enumeration timed out'))
    const read = (force = false) =>
      enumerateHttpRosterSource({
        connection: { id: 'cloud' },
        dialAndFetch: dial,
        force,
        needsSignIn: error => error instanceof Error && error.message === 'Sign in',
        redact: s => s,
        sourceKind: 'cloud'
      })

    let fail!: (error: Error) => void
    dial.mockReturnValueOnce(new Promise((_resolve, reject) => (fail = reject)))
    const old = read()
    evictConnectionCaches('cloud')
    fail(new Error('old host timed out'))
    await old
    expect(rosterSourceCooldowns.has('cloud')).toBe(false)

    dial.mockReturnValueOnce(new Promise((_resolve, reject) => (fail = reject)))
    const slow = read()
    dial.mockResolvedValueOnce({ body: { profiles: [] } })
    await read(true)
    fail(new Error('timed out'))
    await slow
    expect(rosterSourceCooldowns.has('cloud')).toBe(false)

    await read()
    dial.mockRejectedValueOnce(new Error('Sign in')).mockRejectedValueOnce(new Error('Sign in'))
    expect((await read(true)).needsSignIn).toBe(true)
    expect((await read()).needsSignIn).toBe(true)
  })

  it('limits dials over a ten-minute outage and recovers on the next eligible poll', async () => {
    let now = 0
    const dial = vi.fn().mockRejectedValue(Object.assign(new Error('Gateway Timeout'), { statusCode: 504 }))
    const read = () =>
      enumerateHttpRosterSource({
        connection: { id: 'cloud-slow' },
        dialAndFetch: dial,
        needsSignIn: () => false,
        now: () => now,
        redact: s => s,
        sourceKind: 'cloud'
      })

    for (; now < 600_000; now += 5_000) {
      await read()
    }

    expect(dial).toHaveBeenCalledTimes(12)
    dial.mockResolvedValueOnce({ body: { profiles: [{ name: 'worker' }] } })
    now += 60_000
    expect((await read()).profiles).toEqual(['default', 'worker'])
  })
})
