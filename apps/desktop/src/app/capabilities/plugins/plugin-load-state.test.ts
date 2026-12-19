// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import { en } from '@/i18n/en'
import {
  $agentPlugins,
  $agentPluginsOwnerKey,
  $agentPluginsProfile,
  type AgentPluginRow,
  type GatewayRequest,
  mergeRefreshedRow
} from '@/store/agent-plugins'
import { $notifications } from '@/store/notifications'

import { pluginLoadView, runPluginReload } from './plugin-load-state'

const p = en.skills.plugins

const row = (partial: Partial<AgentPluginRow>): AgentPluginRow =>
  ({ name: 'probe', key: 'probe', version: '1.0.0', status: 'enabled', source: 'user', ...partial }) as AgentPluginRow

const staleRow = row({ load_state: 'stale', loaded_version: '1.0.0', loaded_digest: '2a26bf5b0fde5fdc', disk_digest: 'dcab41432bc1fb43' })

afterEach(() => {
  $agentPlugins.set([])
  $agentPluginsProfile.set(undefined)
  $agentPluginsOwnerKey.set(undefined)
  $notifications.set([])
})

describe('pluginLoadView', () => {
  it('names the running and on-disk revisions of a same-version change, and says nothing for a held pin', () => {
    expect(pluginLoadView(staleRow)).toEqual({
      kind: 'stale',
      running: 'v1.0.0 · 2a26bf5b',
      onDisk: 'v1.0.0 · dcab4143'
    })
    // A `--ref` hold that runs the files on disk is a choice, not breakage; older backends send no field.
    expect(pluginLoadView(row({ pinned_sha: 'a'.repeat(40), load_state: 'current' }))).toEqual({ kind: 'none' })
    expect(pluginLoadView(row({}))).toEqual({ kind: 'none' })
  })
})

describe('runPluginReload', () => {
  it('clears the badge only from the row the backend read back after the load', async () => {
    $agentPlugins.set([staleRow])
    $agentPluginsProfile.set(null)
    const reloaded = { ...staleRow, load_state: 'current', loaded_digest: 'dcab41432bc1fb43' }
    const request = vi.fn(async () => ({ ok: true, name: 'probe', plugin: reloaded })) as unknown as GatewayRequest

    await runPluginReload(request, staleRow, null, p)

    expect(request).toHaveBeenCalledWith('plugins.manage', { action: 'reload', key: 'probe' })
    expect(pluginLoadView($agentPlugins.get()[0])).toEqual({ kind: 'none' })
    expect($notifications.get().at(-1)?.message).toBe(p.reloaded('probe'))
  })

  it('keeps the warning when the reload did not take', async () => {
    $agentPlugins.set([staleRow])
    $agentPluginsProfile.set(null)
    const request = vi.fn(async () => ({
      ok: true,
      name: 'probe',
      plugin: { ...staleRow, load_state: 'failed', load_error: 'RuntimeError: bad build' }
    })) as unknown as GatewayRequest

    await runPluginReload(request, staleRow, null, p)

    expect(pluginLoadView($agentPlugins.get()[0])).toEqual({ kind: 'failed', error: 'RuntimeError: bad build' })
    expect($notifications.get().at(-1)?.message).toBe(p.loadFailedTip('probe', 'RuntimeError: bad build'))
  })

  it('never reads a row without load state as success, and says when the gateway still owes a restart', async () => {
    // Switched off: the backend's refreshed row carries no load fields, so the old warning goes with them.
    const { load_state: _s, loaded_version: _v, loaded_digest: _l, disk_digest: _d, ...plain } = staleRow
    expect(pluginLoadView(mergeRefreshedRow(staleRow, { ...plain, status: 'disabled' }))).toEqual({ kind: 'none' })

    $agentPlugins.set([staleRow])
    $agentPluginsProfile.set(null)
    const notRunning = vi.fn(async () => ({ ok: true, name: 'probe', plugin: plain })) as unknown as GatewayRequest
    await runPluginReload(notRunning, staleRow, null, p)
    expect($notifications.get().at(-1)?.message).toBe(p.reloadUnverified('probe'))

    $notifications.set([])
    const reloaded = { ...staleRow, load_state: 'current' }
    const noGateway = vi.fn(async () => ({ ok: true, plugin: reloaded, restart_required: true })) as unknown as GatewayRequest
    await runPluginReload(noGateway, staleRow, null, p)
    expect($notifications.get().at(-1)?.message).toBe(p.reloadRestartRequired('probe'))
  })
})
