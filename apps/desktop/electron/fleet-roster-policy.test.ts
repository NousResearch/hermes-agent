import { beforeEach, describe, expect, it, vi } from 'vitest'

import { evictConnectionCaches, rosterSourceCooldowns } from './connection-caches'
import {
  enumerateHttpRosterSource,
  FleetRosterDialGuard,
  isRosterOverloadFailure,
  ROSTER_FAIL_COOLDOWN_CAP_MS,
  ROSTER_FAIL_COOLDOWN_MS,
  rosterFailCooldownMs
} from './fleet-roster-policy'

beforeEach(() => {
  rosterSourceCooldowns.clear()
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
  })

  it('grows cooldown 15s -> 30s -> 60s cap (not 5 minutes)', () => {
    expect(rosterFailCooldownMs(0)).toBe(0)
    expect(rosterFailCooldownMs(1)).toBe(ROSTER_FAIL_COOLDOWN_MS)
    expect(rosterFailCooldownMs(2)).toBe(30_000)
    expect(rosterFailCooldownMs(3)).toBe(ROSTER_FAIL_COOLDOWN_CAP_MS)
    expect(rosterFailCooldownMs(20)).toBe(ROSTER_FAIL_COOLDOWN_CAP_MS)
  })

  it('rests only remote sources on overload, repeats the original error, and counts overlapping failures once', async () => {
    let now = 1_000
    const guard = new FleetRosterDialGuard(rosterSourceCooldowns, () => now)
    const timeoutErr = new Error('Roster enumeration timed out after 8000ms')
    const dial = vi.fn().mockRejectedValue(timeoutErr)

    // Three overlapping reads start together at t=1000 and fail together at t=9000.
    const started = now
    const failDial = async () => {
      now = 9_000
      throw timeoutErr
    }

    await Promise.all([
      enumerateHttpRosterSource({
        connection: { id: 'cloud-1' },
        dialAndFetch: failDial,
        guard,
        needsSignIn: () => false,
        now: () => started,
        redact: s => s,
        sourceKind: 'cloud'
      }),
      enumerateHttpRosterSource({
        connection: { id: 'cloud-1' },
        dialAndFetch: failDial,
        guard,
        needsSignIn: () => false,
        now: () => started,
        redact: s => s,
        sourceKind: 'cloud'
      }),
      enumerateHttpRosterSource({
        connection: { id: 'cloud-1' },
        dialAndFetch: failDial,
        guard,
        needsSignIn: () => false,
        now: () => started,
        redact: s => s,
        sourceKind: 'cloud'
      })
    ])

    // Overlapping failures counted ONCE: cooldown is 15s, not 60s.
    expect(rosterSourceCooldowns.get('cloud-1')?.failCount).toBe(1)

    // Poll during cooldown skips dialing and repeats the original error string.
    const resting = await enumerateHttpRosterSource({
      connection: { id: 'cloud-1' },
      dialAndFetch: dial,
      guard,
      needsSignIn: () => false,
      now: () => now,
      redact: s => s,
      sourceKind: 'cloud'
    })

    expect(dial).not.toHaveBeenCalled()
    expect(resting.profiles).toBeNull()
    expect(resting.error).toBe('Roster enumeration timed out after 8000ms')

    // Explicit { force: true } bypasses cooldown immediately and recovers on success.
    dial.mockResolvedValueOnce({ body: { profiles: [{ name: 'atlas' }] }, installId: 'inst-1' })

    const forced = await enumerateHttpRosterSource({
      connection: { id: 'cloud-1' },
      dialAndFetch: dial,
      force: true,
      guard,
      needsSignIn: () => false,
      now: () => now,
      redact: s => s,
      sourceKind: 'cloud'
    })

    expect(dial).toHaveBeenCalledTimes(1)
    expect(forced.profiles).toEqual(['default', 'atlas'])
    expect(rosterSourceCooldowns.has('cloud-1')).toBe(false)
  })

  it('never cools down local sources or needsSignIn errors, and clears cooldown on evictConnectionCaches', async () => {
    let now = 1_000
    const guard = new FleetRosterDialGuard(rosterSourceCooldowns, () => now)

    // Local source timing out or refusing at boot never enters cooldown.
    const localDial = vi.fn().mockRejectedValue(new Error('Request timed out'))

    await enumerateHttpRosterSource({
      connection: { id: 'local' },
      dialAndFetch: localDial,
      guard,
      needsSignIn: () => false,
      now: () => now,
      redact: s => s,
      sourceKind: 'local'
    })
    await enumerateHttpRosterSource({
      connection: { id: 'local' },
      dialAndFetch: localDial,
      guard,
      needsSignIn: () => false,
      now: () => now,
      redact: s => s,
      sourceKind: 'local'
    })

    expect(localDial).toHaveBeenCalledTimes(2)
    expect(rosterSourceCooldowns.has('local')).toBe(false)

    // Cloud source waiting for sign-in keeps needsSignIn on every poll (#165650).
    const signInDial = vi.fn().mockRejectedValue(new Error('Sign in required (timed out)'))
    const first = await enumerateHttpRosterSource({
      connection: { id: 'cloud-auth' },
      dialAndFetch: signInDial,
      guard,
      needsSignIn: () => true,
      now: () => now,
      redact: s => s,
      sourceKind: 'cloud'
    })
    const second = await enumerateHttpRosterSource({
      connection: { id: 'cloud-auth' },
      dialAndFetch: signInDial,
      guard,
      needsSignIn: () => true,
      now: () => now,
      redact: s => s,
      sourceKind: 'cloud'
    })

    expect(signInDial).toHaveBeenCalledTimes(2)
    expect(first.needsSignIn).toBe(true)
    expect(second.needsSignIn).toBe(true)

    // Editing/fixing a connection's address clears its cooldown via evictConnectionCaches.
    const remoteDial = vi.fn().mockRejectedValueOnce(Object.assign(new Error('503'), { statusCode: 503 }))

    await enumerateHttpRosterSource({
      connection: { id: 'remote-box' },
      dialAndFetch: remoteDial,
      guard,
      needsSignIn: () => false,
      now: () => now,
      redact: s => s,
      sourceKind: 'remote'
    })
    expect(rosterSourceCooldowns.has('remote-box')).toBe(true)

    evictConnectionCaches('remote-box')
    expect(rosterSourceCooldowns.has('remote-box')).toBe(false)

    remoteDial.mockResolvedValueOnce({ body: { profiles: [] } })
    const afterFix = await enumerateHttpRosterSource({
      connection: { id: 'remote-box' },
      dialAndFetch: remoteDial,
      guard,
      needsSignIn: () => false,
      now: () => now,
      redact: s => s,
      sourceKind: 'remote'
    })

    expect(remoteDial).toHaveBeenCalledTimes(2)
    expect(afterFix.profiles).toEqual(['default'])
  })

  it('caps a 10-minute outage to ~12 dials instead of 120 and recovers promptly after', async () => {
    let now = 0
    const guard = new FleetRosterDialGuard(rosterSourceCooldowns, () => now)
    let dials = 0
    let healthy = false

    for (let t = 0; t < 600_000; t += 5_000) {
      now = t
      await enumerateHttpRosterSource({
        connection: { id: 'cloud-slow' },
        dialAndFetch: async () => {
          dials += 1

          if (!healthy) {
            throw Object.assign(new Error('Gateway Timeout'), { statusCode: 504 })
          }

          return { body: { profiles: [{ name: 'worker' }] } }
        },
        guard,
        needsSignIn: () => false,
        now: () => now,
        redact: s => s,
        sourceKind: 'cloud'
      })
    }

    expect(dials).toBeLessThanOrEqual(14)
    expect(dials).toBeGreaterThanOrEqual(10)

    healthy = true
    now += 60_000
    const recovered = await enumerateHttpRosterSource({
      connection: { id: 'cloud-slow' },
      dialAndFetch: async () => ({ body: { profiles: [{ name: 'worker' }] } }),
      guard,
      needsSignIn: () => false,
      now: () => now,
      redact: s => s,
      sourceKind: 'cloud'
    })

    expect(recovered.profiles).toEqual(['default', 'worker'])
  })
})
