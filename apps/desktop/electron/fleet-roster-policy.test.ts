import { describe, expect, it } from 'vitest'

import {
  DEFAULT_ROSTER_FAIL_COOLDOWN_MS,
  FleetRosterDialGuard,
  fleetRosterEnumerationEnabled,
  rosterFailCooldownMs,
  skippedRosterConnectionIds
} from './fleet-roster-policy'

describe('fleet roster dial policy', () => {
  it('is on by default and honors HERMES_DESKTOP_FLEET_ROSTER=0', () => {
    expect(fleetRosterEnumerationEnabled({})).toBe(true)
    expect(fleetRosterEnumerationEnabled({ HERMES_DESKTOP_FLEET_ROSTER: '0' })).toBe(false)
    expect(fleetRosterEnumerationEnabled({ HERMES_DESKTOP_FLEET_ROSTER: 'off' })).toBe(false)
    expect(fleetRosterEnumerationEnabled({ HERMES_DESKTOP_FLEET_ROSTER: '1' })).toBe(true)
  })

  it('parses comma-separated skip ids', () => {
    expect([...skippedRosterConnectionIds({ HERMES_DESKTOP_SKIP_ROSTER_CONNECTIONS: 'hermes, hermes-2' })]).toEqual([
      'hermes',
      'hermes-2'
    ])
  })

  it('backs off timeouts exponentially up to the cap', () => {
    expect(rosterFailCooldownMs(0)).toBe(0)
    expect(rosterFailCooldownMs(1)).toBe(DEFAULT_ROSTER_FAIL_COOLDOWN_MS)
    expect(rosterFailCooldownMs(2)).toBe(DEFAULT_ROSTER_FAIL_COOLDOWN_MS * 2)
    expect(rosterFailCooldownMs(3)).toBe(DEFAULT_ROSTER_FAIL_COOLDOWN_MS * 4)
    expect(rosterFailCooldownMs(20, { HERMES_DESKTOP_ROSTER_FAIL_COOLDOWN_CAP_MS: '120000' })).toBe(120_000)
  })

  it('skips a connection during cooldown and clears on success', () => {
    let now = 1_000
    const guard = new FleetRosterDialGuard({}, () => now)

    expect(guard.skipReason('hermes')).toBeNull()
    expect(guard.recordFailure('hermes')).toBe(DEFAULT_ROSTER_FAIL_COOLDOWN_MS)
    expect(guard.skipReason('hermes')).toBe('cooldown')

    now += DEFAULT_ROSTER_FAIL_COOLDOWN_MS - 1
    expect(guard.skipReason('hermes')).toBe('cooldown')
    now += 2
    expect(guard.skipReason('hermes')).toBeNull()

    guard.recordFailure('hermes')
    guard.recordSuccess('hermes')
    expect(guard.skipReason('hermes')).toBeNull()
  })

  it('skips listed ids and a globally disabled roster without dialing', () => {
    expect(new FleetRosterDialGuard({ HERMES_DESKTOP_FLEET_ROSTER: '0' }).skipReason('hermes')).toBe('disabled')
    expect(
      new FleetRosterDialGuard({ HERMES_DESKTOP_SKIP_ROSTER_CONNECTIONS: 'hermes' }).skipReason('hermes')
    ).toBe('skipped-id')
    expect(
      new FleetRosterDialGuard({ HERMES_DESKTOP_SKIP_ROSTER_CONNECTIONS: 'hermes' }).skipReason('local')
    ).toBeNull()
  })
})
