// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import type { DesktopConnectionsRegistry } from '@/global'

import { $connectionsRegistry } from './connection-registry-state'
import {
  CONNECTION_METRICS_KEY,
  flushConnectionDays,
  noteConnectionInUse,
  noteConnectionSwitch,
  purgeConnectionMetrics,
  releaseConnectionScope,
  resetConnectionMetricsForTests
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

function recorder() {
  const calls: { method: string; params: Record<string, unknown> }[] = []

  const request = (async (method: string, params: Record<string, unknown> = {}) => {
    calls.push({ method, params })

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
  it('reports each finished day once, as counts and types only', async () => {
    noteConnectionInUse('scope-local', null, DAY1)
    noteConnectionSwitch('ssh', 'switch', 'failed_dial', DAY1)
    // A switch that lands before the new profile's collection switch is read waits for it.
    releaseConnectionScope()
    noteConnectionSwitch('ssh', 'switch', 'ok', DAY1)
    noteConnectionInUse('scope-ssh', 'c-ssh', DAY1)

    const { calls, request } = recorder()

    await flushConnectionDays(request, DAY1)
    expect(calls).toEqual([]) // today is still open

    await flushConnectionDays(request, DAY2)
    await flushConnectionDays(request, DAY2)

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

  it('a profile that turns collection off takes back only what it contributed', async () => {
    noteConnectionInUse('scope-local', null, DAY1)
    noteConnectionInUse('scope-ssh', 'c-ssh', DAY1)
    noteConnectionSwitch('ssh', 'launch', 'timed_out', DAY1)
    purgeConnectionMetrics('scope-ssh')

    const { calls, request } = recorder()

    await flushConnectionDays(request, DAY2)

    expect(calls).toHaveLength(1)
    expect(calls[0].params).toMatchObject({ switches: [], used_count: 1, used_kinds: ['local'] })
  })
})
