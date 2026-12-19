// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import type { DesktopConnectionsRegistry } from '@/global'

import { $connectionsRegistry } from './connection-registry-state'
import {
  activateConnectionScope,
  CONNECTION_METRICS_KEY,
  connectionInventory,
  flushConnectionDays,
  noteConnectionInUse,
  noteConnectionSwitch,
  purgeConnectionMetrics,
  releaseConnectionScope,
  renameConnectionMetricsScope,
  resetConnectionMetricsForTests,
  setConnectionMetricsPermit
} from './desktop-connection-metrics'
import type { SharedMetricsRequester } from './shared-metrics'

// Real dates: unsent days older than a week are pruned on every write.
const DAY2 = Date.now()
const DAY1 = DAY2 - 86_400_000

const registry: DesktopConnectionsRegistry = {
  connections: [
    { id: 'local', kind: 'local', label: 'This Mac', tokenPreview: null, tokenSet: false },
    { host: 'homelab.example.com', id: 'c-ssh', kind: 'ssh', label: 'Homelab', tokenPreview: null, tokenSet: false, user: 'alice' },
    {
      authMode: 'token',
      headerNames: ['CF-Access-Client-Id'],
      id: 'c-url',
      installId: 'same-box',
      kind: 'remote',
      label: 'Work box',
      tokenPreview: 'abcd',
      tokenSet: true,
      url: 'https://agent.example.com'
    },
    { autoDiscovered: true, authMode: 'oauth', id: 'c-cloud', installId: 'same-box', kind: 'cloud', label: 'Cloud 1', tokenPreview: null, tokenSet: false }
  ],
  launchMode: 'last-used',
  primary: 'c-ssh',
  secureTokenStorage: true,
  version: 2
}

function recorder(recorded = true) {
  const calls: { method: string; params: Record<string, unknown> }[] = []

  const request = (async (method: string, params: Record<string, unknown> = {}) => {
    calls.push({ method, params })

    if (!recorded) {
      throw new Error('reply lost')
    }

    return { recorded: true }
  }) as SharedMetricsRequester

  return { calls, request }
}

beforeEach(() => {
  localStorage.clear()
  resetConnectionMetricsForTests()
  $connectionsRegistry.set(registry)
})

afterEach(() => {
  $connectionsRegistry.set(null)
})

describe('desktop connection metrics', () => {
  it('reports each finished day once, through one backend, as counts and types only', async () => {
    await noteConnectionInUse('scope-local', null, DAY1)
    noteConnectionSwitch('ssh', false, 'failed_dial', DAY1)
    // A switch that lands before the new profile's collection switch is read waits for it, and
    // keeps its own day when that read lands after midnight.
    releaseConnectionScope('hold')
    noteConnectionSwitch('ssh', false, 'ok', DAY1)
    await activateConnectionScope('scope-ssh')
    await noteConnectionInUse('scope-ssh', 'c-ssh', DAY1)

    const lost = recorder(false)
    const other = recorder()
    const { calls, request } = recorder()

    await flushConnectionDays(request, 'scope-ssh', DAY1)
    expect(calls).toEqual([]) // today is still open

    // The first backend may have recorded it before the reply was lost: no other backend gets it.
    await flushConnectionDays(lost.request, 'scope-ssh', DAY2)
    await flushConnectionDays(other.request, 'scope-local', DAY2)
    expect(other.calls).toEqual([])

    await flushConnectionDays(request, 'scope-ssh', DAY2)
    await flushConnectionDays(request, 'scope-ssh', DAY2)

    expect(lost.calls).toHaveLength(1)
    expect(calls).toHaveLength(1)
    expect(calls[0].method).toBe('shared_metrics.desktop_connections')
    expect(calls[0].params).toEqual({
      day: new Date(DAY1).toISOString().slice(0, 10),
      inventory: {
        access_headers: 1,
        cloud_manual: 0,
        cloud_synced: 1,
        distinct_backends: 3,
        launch_mode: 'last_used',
        oauth_auth: 1,
        primary_kind: 'ssh',
        saved_cloud: 1,
        saved_remote: 1,
        saved_ssh: 1,
        token_auth: 1
      },
      switches: expect.arrayContaining([
        { count: 1, kind: 'ssh', outcome: 'failed_dial', trigger: 'switch' },
        { count: 1, kind: 'ssh', outcome: 'ok', trigger: 'switch' }
      ]),
      used_count: 2,
      used_kinds: ['local', 'ssh']
    })

    const sent = JSON.stringify(calls)

    for (const secret of ['homelab', 'example.com', 'alice', 'Homelab', 'Work box', 'abcd', 'c-ssh', 'CF-Access']) {
      expect(sent).not.toContain(secret)
    }

    expect(localStorage.getItem(CONNECTION_METRICS_KEY)).toBeNull()
  })

  it('groups auth-proxy remotes with interactive (oauth) auth in the inventory', () => {
    const proxyRegistry: DesktopConnectionsRegistry = {
      ...registry,
      connections: [
        ...registry.connections,
        {
          authMode: 'proxy',
          id: 'c-proxy',
          kind: 'remote',
          label: 'Proxy box',
          tokenPreview: null,
          tokenSet: false,
          url: 'https://proxy.example.com'
        }
      ]
    }

    expect(connectionInventory(proxyRegistry)).toMatchObject({
      oauth_auth: 2,
      saved_remote: 2,
      token_auth: 1
    })
  })

  it('drops pending outcomes when another profile is published before consent resolves', async () => {
    releaseConnectionScope('hold')
    noteConnectionSwitch('ssh', false, 'ok', DAY1)
    releaseConnectionScope('hold')
    noteConnectionSwitch('remote', false, 'ok', DAY1)
    await activateConnectionScope('scope-remote')
    await purgeConnectionMetrics('scope-ssh') // The first profile's off result arrives late.

    const { calls, request } = recorder()

    await flushConnectionDays(request, 'scope-remote', DAY2)

    expect(calls).toHaveLength(1)
    expect(calls[0].params.switches).toEqual([{ count: 1, kind: 'remote', outcome: 'ok', trigger: 'switch' }])
  })

  it('a profile that is off keeps nothing: what it contributed, under any name, and what it saw', async () => {
    await noteConnectionInUse('scope-local', null, DAY1)
    await noteConnectionInUse('scope-old-name', 'c-ssh', DAY1)
    noteConnectionSwitch('ssh', true, 'timed_out', DAY1)
    // Renamed, then turned off under the new name.
    await renameConnectionMetricsScope('scope-old-name', 'scope-new-name')
    await purgeConnectionMetrics('scope-new-name')
    // Still bound to the off profile: a failed pick there is not held for the next profile.
    noteConnectionSwitch('remote', false, 'failed_dial', DAY1)
    await noteConnectionInUse('scope-local', null, DAY1)
    // A window whose cached gate outlived a withdrawal in another window records nothing.
    setConnectionMetricsPermit(() => false)
    await noteConnectionInUse('scope-stale', 'c-url', DAY1)
    noteConnectionSwitch('cloud', false, 'ok', DAY1)
    setConnectionMetricsPermit(() => true)

    const { calls, request } = recorder()

    await flushConnectionDays(request, 'scope-local', DAY2)

    expect(calls).toHaveLength(1)
    expect(calls[0].params).toMatchObject({ switches: [], used_count: 1, used_kinds: ['local'] })
  })
})
