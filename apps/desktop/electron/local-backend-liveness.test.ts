import path from 'node:path'

import { describe, expect, it, vi } from 'vitest'

import { LOCAL_GATEWAY_HEARTBEAT_STALE_MS, probeLocalBackendLiveness } from './local-backend-liveness'

const NOW = Date.parse('2026-12-05T16:08:50.000Z')
const HERMES_HOME = '/home/test/.hermes'

function fakeFs(files: Record<string, string>) {
  return (filePath: string) => {
    const normalized = filePath.replace(/\\/g, '/')

    if (normalized in files) {
      return files[normalized]!
    }

    const err = new Error(`ENOENT: ${filePath}`) as NodeJS.ErrnoException
    err.code = 'ENOENT'
    throw err
  }
}

describe('probeLocalBackendLiveness', () => {
  it('reports alive immediately when an owned child process is still running', () => {
    const readFileSync = vi.fn()
    const result = probeLocalBackendLiveness({
      hermesHome: HERMES_HOME,
      ownedProcess: { exitCode: null, pid: 4242, signalCode: null },
      readFileSync
    })

    expect(result).toEqual({ pid: 4242, state: 'alive' })
    expect(readFileSync).not.toHaveBeenCalled()
  })

  it('reports alive on Windows when gateway_state.json has a live PID and fresh heartbeat (even with UTF-8 BOM)', () => {
    const statePath = path.join(HERMES_HOME, 'gateway_state.json').replace(/\\/g, '/')

    const result = probeLocalBackendLiveness({
      hermesHome: HERMES_HOME,
      isHermesProcess: () => false, // POSIX-only helper returns false on Windows
      isPidAlive: pid => pid === 6468,
      now: () => NOW,
      platform: 'win32',
      readFileSync: fakeFs({
        [statePath]: `\uFEFF${JSON.stringify({
          gateway_state: 'running',
          pid: 6468,
          updated_at: '2026-12-05T16:08:35.000Z'
        })}`
      })
    })

    expect(result).toEqual({
      gatewayState: 'running',
      heartbeatAgeSeconds: 15,
      pid: 6468,
      state: 'alive'
    })
  })

  it('returns unknown on Windows when the PID exists but the heartbeat is stale (PID-reuse guard)', () => {
    const statePath = path.join(HERMES_HOME, 'gateway_state.json').replace(/\\/g, '/')
    const staleAt = new Date(NOW - LOCAL_GATEWAY_HEARTBEAT_STALE_MS - 10_000).toISOString()

    const result = probeLocalBackendLiveness({
      hermesHome: HERMES_HOME,
      isPidAlive: () => true,
      now: () => NOW,
      platform: 'win32',
      readFileSync: fakeFs({
        [statePath]: JSON.stringify({
          gateway_state: 'running',
          pid: 6468,
          updated_at: staleAt
        })
      })
    })

    expect(result.state).toBe('unknown')
    expect(result.pid).toBe(6468)
    expect(result.heartbeatAgeSeconds).toBe(130)
  })

  it('reports stopped when the recorded PID is dead on any platform', () => {
    const statePath = path.join(HERMES_HOME, 'gateway_state.json').replace(/\\/g, '/')

    const result = probeLocalBackendLiveness({
      hermesHome: HERMES_HOME,
      isPidAlive: () => false,
      now: () => NOW,
      platform: 'win32',
      readFileSync: fakeFs({
        [statePath]: JSON.stringify({
          gateway_state: 'running',
          pid: 6468,
          updated_at: '2026-12-05T16:08:45.000Z'
        })
      })
    })

    expect(result.state).toBe('stopped')
    expect(result.pid).toBe(6468)
  })

  it('reports stopped when gateway_state.json explicitly recorded stopped or startup_failed', () => {
    const statePath = path.join(HERMES_HOME, 'gateway_state.json').replace(/\\/g, '/')
    const isPidAlive = vi.fn(() => true)

    const stopped = probeLocalBackendLiveness({
      hermesHome: HERMES_HOME,
      isPidAlive,
      now: () => NOW,
      platform: 'linux',
      readFileSync: fakeFs({
        [statePath]: JSON.stringify({
          gateway_state: 'stopped',
          pid: 6468,
          updated_at: '2026-12-05T16:08:45.000Z'
        })
      })
    })

    expect(stopped.state).toBe('stopped')
    expect(isPidAlive).not.toHaveBeenCalled()
  })

  it('guards against PID reuse on POSIX via isHermesProcess even when heartbeat is older', () => {
    const statePath = path.join(HERMES_HOME, 'gateway_state.json').replace(/\\/g, '/')
    const olderAt = new Date(NOW - 300_000).toISOString()

    const realHermes = probeLocalBackendLiveness({
      hermesHome: HERMES_HOME,
      isHermesProcess: pid => pid === 7001,
      isPidAlive: () => true,
      now: () => NOW,
      platform: 'linux',
      readFileSync: fakeFs({
        [statePath]: JSON.stringify({ gateway_state: 'running', pid: 7001, updated_at: olderAt })
      })
    })

    expect(realHermes.state).toBe('alive')

    const recycledPid = probeLocalBackendLiveness({
      hermesHome: HERMES_HOME,
      isHermesProcess: () => false,
      isPidAlive: () => true,
      now: () => NOW,
      platform: 'linux',
      readFileSync: fakeFs({
        [statePath]: JSON.stringify({ gateway_state: 'running', pid: 7001, updated_at: olderAt })
      })
    })

    expect(recycledPid.state).toBe('stopped')
  })

  it('checks a named profile home first and falls back to the multiplexed host record when served', () => {
    const rootStatePath = path.join(HERMES_HOME, 'gateway_state.json').replace(/\\/g, '/')

    const served = probeLocalBackendLiveness({
      hermesHome: HERMES_HOME,
      isHermesProcess: pid => pid === 9001,
      isPidAlive: pid => pid === 9001,
      now: () => NOW,
      platform: 'linux',
      profile: 'coder',
      readFileSync: fakeFs({
        [rootStatePath]: JSON.stringify({
          gateway_state: 'running',
          pid: 9001,
          served_profiles: ['default', 'coder'],
          updated_at: '2026-12-05T16:08:45.000Z'
        })
      })
    })

    expect(served.state).toBe('alive')
    expect(served.pid).toBe(9001)

    const unserved = probeLocalBackendLiveness({
      hermesHome: HERMES_HOME,
      isHermesProcess: pid => pid === 9001,
      isPidAlive: pid => pid === 9001,
      now: () => NOW,
      platform: 'linux',
      profile: 'other',
      readFileSync: fakeFs({
        [rootStatePath]: JSON.stringify({
          gateway_state: 'running',
          pid: 9001,
          served_profiles: ['default', 'coder'],
          updated_at: '2026-12-05T16:08:45.000Z'
        })
      })
    })

    expect(unserved.state).toBe('unknown')
  })

  it('returns unknown when no state file exists or the profile name is invalid', () => {
    expect(
      probeLocalBackendLiveness({
        hermesHome: HERMES_HOME,
        profile: '../../etc',
        readFileSync: fakeFs({})
      })
    ).toEqual({ state: 'unknown' })
  })
})
