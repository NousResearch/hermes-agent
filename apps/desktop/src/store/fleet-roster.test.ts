import { afterEach, describe, expect, it, vi } from 'vitest'

import type { DesktopAgentRoster } from '@/global'

import { $fleetRoster, _resetFleetRosterForTests, refreshFleetRoster } from './fleet-roster'

afterEach(() => {
  _resetFleetRosterForTests()
  vi.unstubAllGlobals()
  vi.useRealTimers()
})

const unreachable: DesktopAgentRoster = {
  agents: [],
  sources: [{ connectionId: 'lab', label: 'Lab', kind: 'remote', reachable: false, error: 'timed out' }]
}

const recovered: DesktopAgentRoster = {
  agents: [
    { connectionId: 'lab', connectionLabel: 'Lab', connectionKind: 'remote', profile: 'default', handle: 'default' }
  ],
  sources: [{ connectionId: 'lab', label: 'Lab', kind: 'remote', reachable: true }]
}

describe('fleet roster recovery', () => {
  it('queues one fresh enumeration when recovery overlaps an older request', async () => {
    let finish!: (roster: DesktopAgentRoster) => void

    const pending = new Promise<DesktopAgentRoster>(resolve => {
      finish = resolve
    })

    const getAgentRoster = vi.fn().mockReturnValueOnce(pending).mockResolvedValue(recovered)
    vi.stubGlobal('window', { hermesDesktop: { getAgentRoster } })

    const initial = refreshFleetRoster()
    const recovery = refreshFleetRoster({ force: true })
    const repeated = refreshFleetRoster({ force: true })
    expect(getAgentRoster).toHaveBeenCalledTimes(1)
    finish(unreachable)
    await Promise.all([initial, recovery, repeated])
    expect(getAgentRoster).toHaveBeenCalledTimes(2)
    expect($fleetRoster.get()).toBe(recovered)
  })
  it('keeps on-demand sources cached but lets explicit recovery bypass the cooldown', async () => {
    vi.useFakeTimers()

    const onDemand: DesktopAgentRoster = {
      agents: [],
      sources: [{ connectionId: 'ssh', label: 'Box', kind: 'ssh', reachable: false, error: 'connect-on-demand' }]
    }

    const getAgentRoster = vi.fn().mockResolvedValueOnce(onDemand).mockResolvedValue(recovered)
    vi.stubGlobal('window', { hermesDesktop: { getAgentRoster } })

    await refreshFleetRoster()
    await vi.advanceTimersByTimeAsync(5_000)
    await refreshFleetRoster()
    expect(getAgentRoster).toHaveBeenCalledTimes(1)

    await refreshFleetRoster({ force: true })
    expect(getAgentRoster).toHaveBeenCalledTimes(2)
    expect($fleetRoster.get()).toBe(recovered)
  })

  it('retries incomplete rosters before the normal stale window without a focus-event hot loop', async () => {
    vi.useFakeTimers()
    const getAgentRoster = vi.fn().mockResolvedValueOnce(unreachable).mockResolvedValue(recovered)
    vi.stubGlobal('window', { hermesDesktop: { getAgentRoster } })

    await refreshFleetRoster()
    await refreshFleetRoster()
    expect(getAgentRoster).toHaveBeenCalledTimes(1)
    expect($fleetRoster.get()).toBe(unreachable)

    await vi.advanceTimersByTimeAsync(5_000)
    await Promise.all([refreshFleetRoster(), refreshFleetRoster()])
    expect(getAgentRoster).toHaveBeenCalledTimes(2)
    expect($fleetRoster.get()).toBe(recovered)

    await vi.advanceTimersByTimeAsync(5_000)
    await refreshFleetRoster()
    expect(getAgentRoster).toHaveBeenCalledTimes(2)
  })

  it('HADESK-439: preserves settled machine agents across a transient source failure and drops them when removed or reachable-empty', async () => {
    vi.useFakeTimers()

    const settled: DesktopAgentRoster = {
      agents: [
        {
          connectionId: 'local',
          connectionKind: 'local',
          connectionLabel: 'This device',
          handle: 'default',
          profile: 'default'
        },
        {
          connectionId: 'local',
          connectionKind: 'local',
          connectionLabel: 'This device',
          handle: 'ops',
          profile: 'ops'
        },
        {
          connectionId: 'lab',
          connectionKind: 'remote',
          connectionLabel: 'Lab',
          handle: 'default',
          profile: 'default'
        }
      ],
      primaryConnectionId: 'lab',
      sources: [
        { connectionId: 'local', kind: 'local', label: 'This device', reachable: true },
        { connectionId: 'lab', kind: 'remote', label: 'Lab', reachable: true }
      ]
    }

    const transientLocalTimeout: DesktopAgentRoster = {
      agents: [
        {
          connectionId: 'lab',
          connectionKind: 'remote',
          connectionLabel: 'Lab',
          handle: 'default',
          profile: 'default'
        }
      ],
      primaryConnectionId: 'lab',
      sources: [
        {
          connectionId: 'local',
          error: 'roster enumeration timed out',
          kind: 'local',
          label: 'This device',
          reachable: false
        },
        { connectionId: 'lab', kind: 'remote', label: 'Lab', reachable: true }
      ]
    }

    const labRemoved: DesktopAgentRoster = {
      agents: [
        {
          connectionId: 'local',
          connectionKind: 'local',
          connectionLabel: 'This device',
          handle: 'default',
          profile: 'default'
        }
      ],
      primaryConnectionId: 'local',
      sources: [{ connectionId: 'local', kind: 'local', label: 'This device', reachable: true }]
    }

    const getAgentRoster = vi
      .fn()
      .mockResolvedValueOnce(settled)
      .mockResolvedValueOnce(transientLocalTimeout)
      .mockResolvedValueOnce(labRemoved)
    vi.stubGlobal('window', { hermesDesktop: { getAgentRoster } })

    await refreshFleetRoster()
    expect($fleetRoster.get()?.agents.map(a => `${a.connectionId}:${a.profile}`)).toEqual([
      'local:default',
      'local:ops',
      'lab:default'
    ])

    await refreshFleetRoster({ force: true })
    expect($fleetRoster.get()?.agents.map(a => `${a.connectionId}:${a.profile}`)).toEqual([
      'lab:default',
      'local:default',
      'local:ops'
    ])
    expect($fleetRoster.get()?.sources.find(s => s.connectionId === 'local')?.reachable).toBe(false)

    // Removed source & authoritative reachable update still drop stale agents.
    await refreshFleetRoster({ force: true })
    expect($fleetRoster.get()?.agents.map(a => `${a.connectionId}:${a.profile}`)).toEqual(['local:default'])
  })

  it('HADESK-439: keeps reference identity on structurally identical roster refreshes', async () => {
    vi.useFakeTimers()

    const makeFresh = (): DesktopAgentRoster => ({
      agents: [
        {
          connectionId: 'lab',
          connectionKind: 'remote',
          connectionLabel: 'Lab',
          handle: 'default',
          profile: 'default'
        }
      ],
      primaryConnectionId: 'lab',
      sources: [{ connectionId: 'lab', kind: 'remote', label: 'Lab', reachable: true }]
    })

    const getAgentRoster = vi.fn().mockResolvedValueOnce(makeFresh()).mockResolvedValueOnce(makeFresh())
    vi.stubGlobal('window', { hermesDesktop: { getAgentRoster } })

    await refreshFleetRoster()
    const before = $fleetRoster.get()
    const notifications = vi.fn()
    const off = $fleetRoster.listen(notifications)

    try {
      await vi.advanceTimersByTimeAsync(60_000)
      await refreshFleetRoster()
      expect(getAgentRoster).toHaveBeenCalledTimes(2)
      expect($fleetRoster.get()).toBe(before)
      expect(notifications).not.toHaveBeenCalled()
    } finally {
      off()
    }
  })
})
