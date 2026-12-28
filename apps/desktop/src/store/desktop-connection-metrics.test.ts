// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { observeDesktopAppearance } from '@/app/contrib/hooks/use-desktop-metrics'
import type { DesktopConnectionsRegistry } from '@/global'

import { $connectionsRegistry } from './connection-registry-state'
import {
  activateConnectionScope,
  CONNECTION_METRICS_KEY,
  flushConnectionDays,
  noteConnectionInUse,
  noteConnectionSwitch,
  purgeConnectionMetrics,
  releaseConnectionScope,
  renameConnectionMetricsScope,
  resetConnectionMetricsForTests,
  setConnectionMetricsPermit
} from './desktop-connection-metrics'
import { setPortalDensity } from './portal-density'
import { setPortalSidebarStyle } from './portal-sidebar-style'
import { setSessionListDensity } from './session-list-density'
import type { SharedMetricsRequester } from './shared-metrics'
import { $shellChoice } from './shell-variant'

// Real dates: unsent days older than a week are pruned on every write.
const DAY2 = Date.now()
const DAY1 = DAY2 - 86_400_000

const registry: DesktopConnectionsRegistry = {
  connections: [
    { id: 'local', kind: 'local', label: 'This Mac', tokenPreview: null, tokenSet: false },
    {
      host: 'homelab.example.com',
      id: 'c-ssh',
      kind: 'ssh',
      label: 'Homelab',
      tokenPreview: null,
      tokenSet: false,
      user: 'alice'
    },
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
    {
      autoDiscovered: true,
      authMode: 'oauth',
      id: 'c-cloud',
      installId: 'same-box',
      kind: 'cloud',
      label: 'Cloud 1',
      tokenPreview: null,
      tokenSet: false
    }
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
  setPortalDensity('comfortable')
  setPortalSidebarStyle('cards')
  setSessionListDensity('compact')
  $shellChoice.set(null)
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

    expect(lost.calls).toEqual(calls)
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
        portal_density: 'comfortable',
        primary_kind: 'ssh',
        saved_cloud: 1,
        saved_remote: 1,
        saved_ssh: 1,
        session_list_density: 'compact',
        shell: 'redesign',
        sidebar_style: 'cards',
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

  it('keeps the last consented interaction, not a later change or a withdrawn scope', async () => {
    const day = Date.parse(new Date(DAY1).toISOString().slice(0, 10))

    await noteConnectionInUse('older', 'c-ssh', day)
    await noteConnectionInUse('local', null, day + 1)
    setPortalSidebarStyle('slim')
    setPortalDensity('compact')
    setSessionListDensity('detailed')
    $shellChoice.set(false)
    const pending = noteConnectionInUse('local', null, day + 2)

    setPortalSidebarStyle('rows')
    $shellChoice.set(true)
    await pending
    await renameConnectionMetricsScope('local', 'new')
    await noteConnectionInUse('older', 'c-ssh', day + 3)
    await purgeConnectionMetrics('older')
    setConnectionMetricsPermit(() => false)
    await noteConnectionInUse('new', null, day + 4)
    setConnectionMetricsPermit(() => true)

    const { calls, request } = recorder()

    await flushConnectionDays(request, 'new', DAY2)
    expect(calls[0].params.inventory).toMatchObject({
      portal_density: 'compact',
      session_list_density: 'detailed',
      shell: 'classic',
      sidebar_style: 'slim'
    })
  })

  it('updates the last press when the picker commits, never from activation or a peer alone', async () => {
    const button = document.createElement('button')

    document.body.append(button)
    button.focus()
    const stop = observeDesktopAppearance()

    try {
      await activateConnectionScope('local')
      setPortalSidebarStyle('slim')
      // Drain serialized writes without adding an interaction to this scope.
      await purgeConnectionMetrics('unused')
      expect(localStorage.getItem(CONNECTION_METRICS_KEY)).toBeNull()
      await noteConnectionInUse('local', null)
      button.onclick = () => setPortalSidebarStyle('rows')
      button.click()
      button.blur()
      setPortalSidebarStyle('cards')
      button.focus()
      await activateConnectionScope('local')
      setPortalSidebarStyle('slim')
      await purgeConnectionMetrics('unused')
      expect(localStorage.getItem(CONNECTION_METRICS_KEY)).toContain('"rows"')
    } finally {
      stop()
      button.remove()
    }
  })

  it('does not let a fresh opt-in authorize a queued layout from the previous permit', async () => {
    localStorage.setItem('first-permit', '1')
    setConnectionMetricsPermit(() => 'first-permit')
    const pending = noteConnectionInUse('local', null)

    localStorage.removeItem('first-permit')
    localStorage.setItem('new-permit', '1')
    setConnectionMetricsPermit(() => 'new-permit')
    await pending
    expect(localStorage.getItem(CONNECTION_METRICS_KEY)).toBeNull()
    await activateConnectionScope('local')
    await noteConnectionInUse('local', null)
    expect(localStorage.getItem(CONNECTION_METRICS_KEY)).toContain('"cards"')
  })

  it('refreshes an unchanged window after a peer replaced its sample', async () => {
    const day = Date.parse(new Date(DAY1).toISOString().slice(0, 10))

    await noteConnectionInUse('local', null, day)
    const initial = localStorage.getItem(CONNECTION_METRICS_KEY) ?? ''

    expect(initial).toContain('"cards"')
    const changed = initial.replace('"cards"', '"rows"')

    localStorage.setItem(CONNECTION_METRICS_KEY, changed)
    window.dispatchEvent(new StorageEvent('storage', { key: CONNECTION_METRICS_KEY, newValue: changed }))
    await noteConnectionInUse('local', null, day + 1)
    expect(localStorage.getItem(CONNECTION_METRICS_KEY)).toContain('"cards"')
  })

  it('follows a delayed withdrawal through rename without deleting a reused name', async () => {
    localStorage.setItem('old-permit', '1')
    setConnectionMetricsPermit(() => 'old-permit')
    setPortalSidebarStyle('rows')
    await noteConnectionInUse('old', 'c-ssh', DAY1)
    await renameConnectionMetricsScope('old', 'renamed')
    localStorage.setItem('fresh-permit', '1')
    setConnectionMetricsPermit(() => 'fresh-permit')
    setPortalSidebarStyle('slim')
    await noteConnectionInUse('old', null, DAY1)
    localStorage.removeItem('old-permit')
    await purgeConnectionMetrics('old', 'old-permit')
    expect(localStorage.getItem(CONNECTION_METRICS_KEY)).not.toContain('"rows"')
    const { calls, request } = recorder()

    await flushConnectionDays(request, 'old', DAY2)
    expect(calls[0].params).toMatchObject({ inventory: { sidebar_style: 'slim' }, used_kinds: ['local'] })
    expect(JSON.stringify(calls)).not.toContain('permit')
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
    expect(calls[0].params.inventory).not.toHaveProperty('sidebar_style')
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
