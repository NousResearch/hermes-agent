import { describe, expect, it } from 'vitest'

import {
  DEFAULT_POOLED_DISPATCH_FAIL_COOLDOWN_MS,
  isDispatchProbeTimeout,
  pooledDispatchConnectionId,
  pooledDispatchFailCooldownMs,
  pooledDispatchProbeEnabled,
  PooledDispatchProbeGuard,
  skippedPooledDispatchConnectionIds
} from './pooled-dispatch-policy'

describe('pooled dispatch probe policy', () => {
  it('is on by default and honors HERMES_DESKTOP_POOLED_DISPATCH_PROBE=0', () => {
    expect(pooledDispatchProbeEnabled({})).toBe(true)
    expect(pooledDispatchProbeEnabled({ HERMES_DESKTOP_POOLED_DISPATCH_PROBE: '0' })).toBe(false)
    expect(pooledDispatchProbeEnabled({ HERMES_DESKTOP_POOLED_DISPATCH_PROBE: 'off' })).toBe(false)
  })

  it('parses conn:hermes::atlas and skip lists', () => {
    expect(pooledDispatchConnectionId('conn:hermes::atlas')).toBe('hermes')
    expect(pooledDispatchConnectionId('local')).toBe('local')
    expect([
      ...skippedPooledDispatchConnectionIds({ HERMES_DESKTOP_SKIP_POOLED_DISPATCH_CONNECTIONS: 'hermes, ssh-lab' })
    ]).toEqual(['hermes', 'ssh-lab'])
  })

  it('backs off timeouts exponentially', () => {
    expect(pooledDispatchFailCooldownMs(1)).toBe(DEFAULT_POOLED_DISPATCH_FAIL_COOLDOWN_MS)
    expect(pooledDispatchFailCooldownMs(2)).toBe(DEFAULT_POOLED_DISPATCH_FAIL_COOLDOWN_MS * 2)
    expect(pooledDispatchFailCooldownMs(20, { HERMES_DESKTOP_POOLED_DISPATCH_FAIL_COOLDOWN_CAP_MS: '120000' })).toBe(
      120_000
    )
  })

  it('treats Timed out connecting as a dispatch timeout', () => {
    expect(isDispatchProbeTimeout(new Error('Timed out connecting to Hermes backend after 10000ms'))).toBe(true)
    expect(isDispatchProbeTimeout(new Error('connect ECONNREFUSED 127.0.0.1:9'))).toBe(false)
  })

  it('skips listed connection ids and cools down after failure', () => {
    const guard = new PooledDispatchProbeGuard({ HERMES_DESKTOP_SKIP_POOLED_DISPATCH_CONNECTIONS: 'hermes' })
    expect(guard.skipReason('conn:hermes::atlas')).toBe('skipped-id')
    expect(guard.skipReason('conn:other::atlas')).toBeNull()

    let now = 1_000
    const cooling = new PooledDispatchProbeGuard({}, () => now)
    expect(cooling.recordFailure('conn:hermes::nike')).toBe(DEFAULT_POOLED_DISPATCH_FAIL_COOLDOWN_MS)
    expect(cooling.skipReason('conn:hermes::nike')).toBe('cooldown')
    now += DEFAULT_POOLED_DISPATCH_FAIL_COOLDOWN_MS + 1
    expect(cooling.skipReason('conn:hermes::nike')).toBeNull()
  })
})
