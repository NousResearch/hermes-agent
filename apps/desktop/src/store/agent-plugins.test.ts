import { JsonRpcGatewayError } from '@hermes/shared'
import { afterEach, describe, expect, it, vi } from 'vitest'

import {
  $agentPlugins,
  $agentPluginsOwnerKey,
  $agentPluginsProfile,
  type AgentPluginRow,
  type GatewayRequest,
  inspectAgentPlugin,
  installAgentPlugin,
  isDesktopRelevantPlugin,
  loadAgentPlugins,
  normalizeAgentPluginRow,
  saveAgentPluginSettings,
  toggleAgentPlugin,
  updateAgentPlugin
} from './agent-plugins'

const row = (partial: Partial<AgentPluginRow>): AgentPluginRow =>
  ({ name: partial.key ?? 'x', status: 'enabled', ...partial }) as AgentPluginRow

afterEach(() => {
  vi.useRealTimers()
  $agentPluginsProfile.set(undefined)
  $agentPluginsOwnerKey.set(undefined)
})

describe('installAgentPlugin', () => {
  it.each(['install', 'update'])('waits for a slow successful %s instead of reporting a 30s failure', async action => {
    vi.useFakeTimers()

    const request = vi.fn(
      <T>(_method: string, _params?: Record<string, unknown>, timeoutMs = 30_000): Promise<T> =>
        new Promise((resolve, reject) => {
          if (_params?.action === 'list') {
            resolve({ ok: true, plugins: [] } as T)

            return
          }

          const deadline = setTimeout(
            () => reject(new Error(`request timed out after ${timeoutMs / 1000}s: plugins.manage`)),
            timeoutMs
          )

          setTimeout(() => {
            clearTimeout(deadline)
            resolve({ ok: true, plugin_name: 'demo', plugins: [] } as T)
          }, 45_000)
        })
    )

    const install =
      action === 'install'
        ? installAgentPlugin(request as never, { identifier: 'demo', profile: 'research' })
        : updateAgentPlugin(request as never, 'demo', 'failed', 'research')

    await vi.advanceTimersByTimeAsync(45_000)

    expect(await install).toMatchObject(action === 'install' ? { ok: true, pluginName: 'demo' } : { kind: 'applied' })
    expect(request).toHaveBeenCalledWith(
      'plugins.manage',
      expect.objectContaining({ action, profile: 'research' }),
      expect.any(Number)
    )
  })

  it.each(['install', 'update'])('marks a client timeout as an unknown %s outcome', async action => {
    const request = vi.fn(async () => {
      throw new Error('request timed out after 120s: plugins.manage')
    })

    const result =
      action === 'install'
        ? await installAgentPlugin(request as never, { identifier: 'demo' })
        : await updateAgentPlugin(request as never, 'demo', 'failed')

    expect(result).toMatchObject(action === 'install' ? { ok: false, timedOut: true } : { kind: 'unknown' })
  })

  const reviewed = 'e404b6816b20237a82f6fbe2749b5a576cf75dba'

  it('never resends without the inspected commit on its own when a backend predates inspected_sha', async () => {
    // The admission refusal an origin/main backend gives the field (validate_params, handler never ran).
    // Installing there without it takes whatever the branch holds now: only the user may choose that.
    const request = vi.fn(async (_method: string, params: Record<string, unknown>) => {
      if ('inspected_sha' in params) {
        throw new JsonRpcGatewayError(
          'invalid params for plugins.manage: inspected_sha: Extra inputs are not permitted — the client and the ' +
            'Hermes backend are out of sync (different versions); run `hermes update` and restart both',
          { code: 4000 }
        )
      }

      return { ok: true, plugin_name: 'unreviewed-tip', enabled: true }
    })

    expect(
      await installAgentPlugin(request as never, {
        identifier: 'https://github.com/example/pkg',
        inspectedSha: reviewed,
        profile: 'research'
      })
    ).toMatchObject({ ok: false, inspectedShaUnsupported: true })
    expect(request).toHaveBeenCalledTimes(1)

    // The user's explicit "Install anyway" is an ordinary legacy install, still on the originating profile.
    expect(
      await installAgentPlugin(request as never, { identifier: 'https://github.com/example/pkg', profile: 'research' })
    ).toMatchObject({ ok: true, pluginName: 'unreviewed-tip' })
    expect(request.mock.calls[1][1]).toMatchObject({ action: 'install', profile: 'research' })
    expect(request.mock.calls[1][1]).not.toHaveProperty('inspected_sha')
  })

  it('never drops the inspected commit for an install failure that merely quotes the admission refusal', async () => {
    // A git server controls its clone error's text; the backend forwards it as a 5026 install failure.
    // Only a code-4000 refusal OPENING with the admission prefix means "this backend predates the field".
    const quoted =
      'Git clone failed: remote: invalid params for plugins.manage: inspected_sha: Extra inputs are not permitted'

    for (const error of [
      new JsonRpcGatewayError('invalid params for plugins.manage: inspected_sha: Extra inputs are not permitted', {
        code: 5026
      }),
      new JsonRpcGatewayError(quoted, { code: 4000 }),
      new Error('invalid params for plugins.manage: inspected_sha: Extra inputs are not permitted')
    ]) {
      const request = vi.fn(async () => {
        throw error
      })

      expect(
        await installAgentPlugin(request as never, {
          identifier: 'https://github.com/example/pkg',
          inspectedSha: reviewed
        })
      ).toMatchObject({ ok: false, inspectedShaUnsupported: false })
      expect(request).toHaveBeenCalledTimes(1)
    }
  })

  it('reports a refusal carrying the backend source-moved marker as sourceMoved, and only that one', async () => {
    const refusing = (data?: unknown) =>
      vi.fn(async () => {
        throw new JsonRpcGatewayError('The source changed since you reviewed it.', { code: 5026, data })
      })

    const install = (request: ReturnType<typeof refusing>) =>
      installAgentPlugin(request as never, { identifier: 'https://github.com/example/pkg', inspectedSha: reviewed })

    expect(await install(refusing({ reason: 'source_moved' }))).toMatchObject({ ok: false, sourceMoved: true })
    expect(await install(refusing())).toMatchObject({ ok: false, sourceMoved: false })
  })

  it('holds a current backend to the inspected commit and never resends a refusal of the moved branch', async () => {
    const request = vi.fn(async () => {
      throw new JsonRpcGatewayError(
        'The source changed since you reviewed it: it is now at commit 0a415bc5c1d2, not e404b6816b20.',
        { code: 5026 }
      )
    })

    expect(
      await installAgentPlugin(request as never, {
        identifier: 'https://github.com/example/pkg',
        inspectedSha: reviewed
      })
    ).toMatchObject({ ok: false })
    expect(request).toHaveBeenCalledTimes(1)
    expect(request.mock.calls[0]).toEqual([
      'plugins.manage',
      expect.objectContaining({ inspected_sha: reviewed }),
      120_000
    ])
  })
})

describe('inspectAgentPlugin', () => {
  const answering = (sha: unknown) =>
    vi.fn(async () => ({ ok: true, agent: true, agent_name: 'demo', desktop: false, warnings: [], sha }))

  it('carries the commit the backend read, lower-cased, so the install can be held to it', async () => {
    const sha = 'ABCDEF0123456789abcdef0123456789abcdef01'
    const request = answering(sha)

    expect(await inspectAgentPlugin(request as never, { identifier: 'owner/repo', profile: 'research' })).toMatchObject(
      {
        ok: true,
        agentName: 'demo',
        sha: sha.toLowerCase()
      }
    )
    expect(request).toHaveBeenCalledWith(
      'plugins.manage',
      { action: 'inspect', identifier: 'owner/repo', profile: 'research' },
      expect.any(Number)
    )
  })

  it('drops a commit that is not a full SHA', async () => {
    for (const sha of ['main', 'abcdef0', null, undefined]) {
      expect(await inspectAgentPlugin(answering(sha) as never, { identifier: 'owner/repo' })).not.toHaveProperty('sha')
    }
  })

  it('marks a backend without the inspect action unavailable, and a transport failure retryable', async () => {
    const refusing = vi.fn(async () => {
      throw new JsonRpcGatewayError('unknown plugins action: inspect', { code: 4017 })
    })

    const timingOut = vi.fn(async () => {
      throw new Error('request timed out after 120s: plugins.manage')
    })

    expect(await inspectAgentPlugin(refusing as never, { identifier: 'owner/repo' })).toMatchObject({
      ok: false,
      unavailable: true
    })
    expect(await inspectAgentPlugin(timingOut as never, { identifier: 'owner/repo' })).toMatchObject({
      ok: false,
      unavailable: false
    })
  })
})

describe('normalizeAgentPluginRow', () => {
  it('treats an absent servers field as an empty full snapshot', () => {
    const previous = normalizeAgentPluginRow(
      row({
        key: 'example-plugin',
        servers: [{ name: 'example-server', sentence: '', state: 'connected' }],
        source: 'user'
      })
    )

    const next = normalizeAgentPluginRow(row({ key: 'example-plugin', source: 'user' }))

    expect(previous.servers).toHaveLength(1)
    expect(next.servers).toEqual([])
  })
})

describe('isDesktopRelevantPlugin (#98861)', () => {
  it('hides ordinary built-ins but always lists user installs', () => {
    expect(isDesktopRelevantPlugin(row({ key: 'platforms/discord', source: 'bundled' }))).toBe(false)

    // User installs are unaffected either way.
    expect(isDesktopRelevantPlugin(row({ key: 'my-plugin', source: 'user' }))).toBe(true)
  })
})

describe('saveAgentPluginSettings (#46600, #87934)', () => {
  it('writes values through plugins.manage settings and secrets ONLY through the credential writer', async () => {
    $agentPlugins.set([row({ key: 'demo', source: 'user' })])
    $agentPluginsProfile.set('workbot')
    const refreshed = row({ key: 'demo', settings_schema: [], source: 'user' })
    const request = vi.fn(async () => ({ ok: true, plugin: refreshed }))
    const writeSecret = vi.fn(async () => ({ ok: true }))

    const ok = await saveAgentPluginSettings(request as never, {
      failMessage: 'fail',
      key: 'demo',
      profile: 'workbot',
      secrets: { DEMO_API_KEY: 'sk-1', DEMO_OTHER: '' },
      values: { retries: 2 },
      writeSecret
    })

    expect(ok).toBe(true)
    expect(request).toHaveBeenCalledWith('plugins.manage', {
      action: 'settings',
      key: 'demo',
      profile: 'workbot',
      values: { retries: 2 }
    })
    // Blank secret = keep; the secret value never appears in any RPC payload.
    expect(writeSecret).toHaveBeenCalledTimes(1)
    expect(writeSecret).toHaveBeenCalledWith('DEMO_API_KEY', 'sk-1')
    expect(JSON.stringify(request.mock.calls)).not.toContain('sk-1')
    expect($agentPlugins.get()[0].settings_schema).toEqual([])
  })

  // The backend's settings save is what announces `plugin.<id>.settings.changed`; a new API key alone
  // is the change a plugin's Desktop half most needs to hear about.
  it('still makes the settings call when only a secret changed', async () => {
    $agentPluginsProfile.set('workbot')
    const request = vi.fn(async () => ({ ok: true, plugin: row({ key: 'demo', source: 'user' }) }))

    await saveAgentPluginSettings(request as never, {
      failMessage: 'fail',
      key: 'demo',
      profile: 'workbot',
      secrets: { DEMO_API_KEY: 'sk-2' },
      values: {},
      writeSecret: vi.fn(async () => ({ ok: true }))
    })

    expect(request).toHaveBeenCalledWith('plugins.manage', {
      action: 'settings',
      key: 'demo',
      profile: 'workbot',
      values: {}
    })
    expect(JSON.stringify(request.mock.calls)).not.toContain('sk-2')
  })

  // The list is shared across profiles: a save that lands after the list moved
  // to another profile must neither patch that list nor refetch over it.
  it('leaves a list loaded for another profile alone', async () => {
    const other = row({ key: 'demo', source: 'user' })

    $agentPlugins.set([other])
    $agentPluginsProfile.set('other')
    const request = vi.fn(async () => ({ ok: true, plugin: row({ key: 'demo', settings_schema: [], source: 'user' }) }))

    const ok = await saveAgentPluginSettings(request as never, {
      failMessage: 'fail',
      key: 'demo',
      profile: 'workbot',
      secrets: {},
      values: { retries: 2 },
      writeSecret: vi.fn(async () => ({ ok: true }))
    })

    expect(ok).toBe(true)
    expect(request).toHaveBeenCalledTimes(1)
    expect($agentPlugins.get()).toEqual([other])
    expect($agentPluginsProfile.get()).toBe('other')
  })
})

describe('explicit plugin gateway owners', () => {
  it('does not coalesce same-profile reads across gateways or publish a late result over the new owner', async () => {
    const a = Promise.withResolvers<{ plugins: AgentPluginRow[] }>()
    const first = Object.assign(vi.fn().mockReturnValue(a.promise), { ownerKey: 'gateway-a/research' })

    const second = Object.assign(
      vi.fn().mockResolvedValue({ plugins: [row({ key: 'demo', description: 'gateway-b' })] }),
      { ownerKey: 'gateway-b/research' }
    )

    const pending = loadAgentPlugins(first as GatewayRequest, 'research')
    await loadAgentPlugins(second as GatewayRequest, 'research')
    expect(second).toHaveBeenCalledTimes(1)
    a.resolve({ plugins: [row({ key: 'demo', description: 'gateway-a' })] })
    await pending
    expect($agentPlugins.get()[0].description).toBe('gateway-b')
    expect($agentPluginsOwnerKey.get()).toBe('gateway-b/research')
  })

  it('keeps a late toggle from patching the same plugin key on another gateway', async () => {
    const a = Promise.withResolvers<{ ok: boolean; plugin: AgentPluginRow }>()

    const first = Object.assign(
      vi
        .fn()
        .mockResolvedValueOnce({ plugins: [row({ key: 'demo', status: 'enabled' })] })
        .mockReturnValueOnce(a.promise),
      { ownerKey: 'gateway-a/research' }
    )

    const second = Object.assign(
      vi.fn().mockResolvedValue({ plugins: [row({ key: 'demo', status: 'enabled', description: 'gateway-b' })] }),
      { ownerKey: 'gateway-b/research' }
    )

    await loadAgentPlugins(first as GatewayRequest, 'research')
    const pending = toggleAgentPlugin(first as GatewayRequest, 'demo', false, 'Failed', 'research')
    await loadAgentPlugins(second as GatewayRequest, 'research')
    a.resolve({ ok: true, plugin: row({ key: 'demo', status: 'disabled', description: 'gateway-a' }) })
    expect(await pending).toBe(true)
    expect($agentPlugins.get()[0]).toMatchObject({ status: 'enabled', description: 'gateway-b' })
    expect(first).toHaveBeenCalledTimes(2)
  })
})
