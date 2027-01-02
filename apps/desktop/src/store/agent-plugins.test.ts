// @vitest-environment jsdom
import { JsonRpcGatewayError } from '@hermes/shared'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { setApiRequestProfile } from '@/api/client'

import {
  $agentPluginsPendingRestart,
  agentPluginRestartTarget,
  clearAgentPluginRestartAfterGatewayRestart,
  clearAgentPluginRestartRequired,
  clearAgentPluginRestartsForConnectionSwitch,
  isAgentPluginRestartRequired,
  pendingRestartKeysInScope
} from './agent-plugin-restart'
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
  removeAgentPlugin,
  saveAgentPluginSettings,
  toggleAgentPlugin
} from './agent-plugins'
import { $gatewayState } from './session'

const row = (partial: Partial<AgentPluginRow>): AgentPluginRow =>
  ({ name: partial.key ?? 'x', status: 'enabled', ...partial }) as AgentPluginRow

afterEach(() => {
  vi.useRealTimers()
  $agentPluginsProfile.set(undefined)
  $agentPluginsOwnerKey.set(undefined)
  clearAgentPluginRestartRequired()
  $gatewayState.set('idle')
})

describe('installAgentPlugin', () => {
  it('waits for a slow successful install instead of reporting the generic 30s timeout', async () => {
    vi.useFakeTimers()

    const request = vi.fn(
      <T>(_method: string, _params?: Record<string, unknown>, timeoutMs = 30_000): Promise<T> =>
        new Promise((resolve, reject) => {
          const deadline = setTimeout(
            () => reject(new Error(`request timed out after ${timeoutMs / 1000}s: plugins.manage`)),
            timeoutMs
          )

          setTimeout(() => {
            clearTimeout(deadline)
            resolve({ ok: true, plugin_name: 'demo' } as T)
          }, 45_000)
        })
    )

    const install = installAgentPlugin(request as never, { identifier: 'demo', profile: 'research' })

    await vi.advanceTimersByTimeAsync(45_000)

    expect(await install).toMatchObject({ ok: true, pluginName: 'demo' })
    expect(request).toHaveBeenCalledWith(
      'plugins.manage',
      expect.objectContaining({ action: 'install', profile: 'research' }),
      expect.any(Number)
    )
  })

  it('marks a client timeout as an unknown install outcome', async () => {
    const request = vi.fn(async () => {
      throw new Error('request timed out after 120s: plugins.manage')
    })

    expect(await installAgentPlugin(request as never, { identifier: 'demo' })).toMatchObject({
      ok: false,
      timedOut: true
    })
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

  it('carries a 64-character SHA-256 commit, lower-cased, so SHA-256 repos stay pinned to review', async () => {
    const sha = 'ABCDEF0123456789abcdef0123456789abcdef0123456789abcdef0123456789'
    const request = answering(sha)

    expect(await inspectAgentPlugin(request as never, { identifier: 'owner/repo', profile: 'research' })).toMatchObject(
      {
        ok: true,
        agentName: 'demo',
        sha: sha.toLowerCase()
      }
    )
  })

  it('drops a commit that is not a full SHA', async () => {
    for (const sha of [
      'main',
      'abcdef0',
      'a'.repeat(39),
      'a'.repeat(41),
      'a'.repeat(63),
      'a'.repeat(65),
      'g'.repeat(64),
      null,
      undefined
    ]) {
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

describe('isDesktopRelevantPlugin (#164936)', () => {
  it('lists user installs whose key sits under a hidden-prefix category dir', () => {
    // A model-provider plugin the user placed under
    // `$HERMES_HOME/plugins/model-providers/<name>/` arrives as source 'user'
    // with key 'model-providers/<name>': the backend's `source` classifies the
    // row, so the legacy prefix fallback must not swallow it.
    expect(isDesktopRelevantPlugin(row({ key: 'model-providers/acme', source: 'user' }))).toBe(true)
    expect(isDesktopRelevantPlugin(row({ key: 'platforms/acme', source: 'user' }))).toBe(true)
    expect(isDesktopRelevantPlugin(row({ key: 'dashboard_auth/acme', source: 'user' }))).toBe(true)
    // A git checkout under the user dir is a user install too (the backend tags it 'git').
    expect(isDesktopRelevantPlugin(row({ key: 'model-providers/acme', source: 'git' }))).toBe(true)
  })

  it('still hides hidden-prefix rows from a backend that predates the source field', () => {
    // No `source` at all = an older backend: the prefix list is its documented fallback.
    expect(isDesktopRelevantPlugin(row({ key: 'model-providers/deepinfra' }))).toBe(false)
    expect(isDesktopRelevantPlugin(row({ key: 'platforms/discord' }))).toBe(false)
    expect(isDesktopRelevantPlugin(row({ key: 'dashboard_auth/native' }))).toBe(false)
    expect(isDesktopRelevantPlugin(row({ key: 'my-plugin' }))).toBe(true)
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
    expect(await pending).toMatchObject({ ok: true, restartRequired: false })
    expect($agentPlugins.get()[0]).toMatchObject({ status: 'enabled', description: 'gateway-b' })
    expect(first).toHaveBeenCalledTimes(2)
  })
})

describe('toggleAgentPlugin restart-required outcome (HADESK-215)', () => {
  it('reports restartRequired: true when enabling returns restart_required: true and preserves missingDependencies', async () => {
    const request = Object.assign(
      vi.fn(async (_method: string, params?: Record<string, unknown>) =>
        params?.action === 'toggle'
          ? {
              ok: true,
              unchanged: false,
              restart_required: true,
              gateway_reloaded: false,
              activation: {
                name: 'demo',
                key: 'demo',
                missing_dependencies: ['httpx'],
                missing_in: ['gateway']
              },
              plugin: row({ key: 'demo', status: 'enabled' })
            }
          : { plugins: [row({ key: 'demo', status: 'disabled' })] }
      ),
      { ownerKey: 'local/workbot' }
    )

    await loadAgentPlugins(request as GatewayRequest, 'workbot')

    const outcome = await toggleAgentPlugin(request as GatewayRequest, 'demo', true, 'Failed', 'workbot')

    expect(outcome).toMatchObject({
      ok: true,
      restartRequired: true,
      gatewayReloaded: false,
      unchanged: false,
      missingDependencies: ['httpx'],
      missingIn: ['gateway']
    })
  })

  it('reports restartRequired: false when restart_required is false or omitted by an older backend', async () => {
    for (const reply of [
      { ok: true, unchanged: false, restart_required: false, gateway_reloaded: true, plugin: row({ key: 'demo' }) },
      { ok: true, plugin: row({ key: 'demo' }) }
    ]) {
      const request = vi.fn(async (_method: string, params?: Record<string, unknown>) =>
        params?.action === 'toggle' ? reply : { plugins: [row({ key: 'demo', status: 'disabled' })] }
      )

      await loadAgentPlugins(request as GatewayRequest, null)

      const outcome = await toggleAgentPlugin(request as GatewayRequest, 'demo', true, 'Failed', null)

      expect(outcome).toMatchObject({ ok: true, restartRequired: false })
      expect(isAgentPluginRestartRequired($agentPluginsPendingRestart.get(), 'demo', null, undefined)).toBe(false)
    }
  })

  it('scopes pending-restart state by (ownerKey, profile, key) and clears it on toggle-off, remove, and reconnect', async () => {
    $gatewayState.set('open')

    const ownerA = Object.assign(
      vi.fn(async (_method: string, params?: Record<string, unknown>) => {
        if (params?.action === 'toggle') {
          return {
            ok: true,
            unchanged: false,
            restart_required: true,
            gateway_reloaded: false,
            plugin: row({ key: String(params.key), status: params.enable ? 'enabled' : 'disabled' })
          }
        }

        if (params?.action === 'remove') {
          return { ok: true }
        }

        return {
          plugins: [row({ key: 'demo', status: 'disabled' }), row({ key: 'other', status: 'disabled' })]
        }
      }),
      { ownerKey: JSON.stringify(['conn-a', 'workbot']) }
    )

    const ownerB = Object.assign(vi.fn(), { ownerKey: JSON.stringify(['conn-b', 'workbot']) })

    await loadAgentPlugins(ownerA as GatewayRequest, 'workbot')
    await toggleAgentPlugin(ownerA as GatewayRequest, 'demo', true, 'Failed', 'workbot')
    await toggleAgentPlugin(ownerA as GatewayRequest, 'other', true, 'Failed', 'workbot')

    expect(isAgentPluginRestartRequired($agentPluginsPendingRestart.get(), 'demo', 'workbot', ownerA.ownerKey)).toBe(true)
    expect(isAgentPluginRestartRequired($agentPluginsPendingRestart.get(), 'demo', 'default', ownerA.ownerKey)).toBe(false)
    expect(isAgentPluginRestartRequired($agentPluginsPendingRestart.get(), 'demo', null, ownerA.ownerKey)).toBe(false)
    expect(isAgentPluginRestartRequired($agentPluginsPendingRestart.get(), 'demo', 'workbot', ownerB.ownerKey)).toBe(false)
    expect(pendingRestartKeysInScope($agentPluginsPendingRestart.get(), 'workbot', ownerA.ownerKey)).toEqual([
      'demo',
      'other'
    ])

    // Toggling demo back OFF clears only demo even though backend returns restart_required: true on disable.
    await toggleAgentPlugin(ownerA as GatewayRequest, 'demo', false, 'Failed', 'workbot')
    expect(isAgentPluginRestartRequired($agentPluginsPendingRestart.get(), 'demo', 'workbot', ownerA.ownerKey)).toBe(false)
    expect(isAgentPluginRestartRequired($agentPluginsPendingRestart.get(), 'other', 'workbot', ownerA.ownerKey)).toBe(true)

    // Uninstalling other clears its pending-restart entry.
    await removeAgentPlugin(ownerA as GatewayRequest, 'other', 'Failed', 'workbot')
    expect(isAgentPluginRestartRequired($agentPluginsPendingRestart.get(), 'other', 'workbot', ownerA.ownerKey)).toBe(false)

    // Re-enabling demo and loading a list where demo is still enabled preserves pending state,
    // while a list where demo was externally disabled prunes it.
    await toggleAgentPlugin(ownerA as GatewayRequest, 'demo', true, 'Failed', 'workbot')
    ownerA.mockResolvedValueOnce({ plugins: [row({ key: 'demo', status: 'enabled' })] })
    await loadAgentPlugins(ownerA as GatewayRequest, 'workbot')
    expect(isAgentPluginRestartRequired($agentPluginsPendingRestart.get(), 'demo', 'workbot', ownerA.ownerKey)).toBe(true)

    ownerA.mockResolvedValueOnce({ plugins: [row({ key: 'demo', status: 'disabled' })] })
    await loadAgentPlugins(ownerA as GatewayRequest, 'workbot')
    expect(isAgentPluginRestartRequired($agentPluginsPendingRestart.get(), 'demo', 'workbot', ownerA.ownerKey)).toBe(false)

    // Connection-scoped clearing clears conn-a without touching conn-b, and gateway disconnect->open clears all.
    await toggleAgentPlugin(ownerA as GatewayRequest, 'demo', true, 'Failed', 'workbot')
    ownerB.mockResolvedValueOnce({
      ok: true,
      restart_required: true,
      plugin: row({ key: 'demo', status: 'enabled' })
    })
    await toggleAgentPlugin(ownerB as GatewayRequest, 'demo', true, 'Failed', 'workbot')

    clearAgentPluginRestartAfterGatewayRestart(agentPluginRestartTarget({ connectionId: 'conn-a', profile: 'workbot' }))
    expect(isAgentPluginRestartRequired($agentPluginsPendingRestart.get(), 'demo', 'workbot', ownerA.ownerKey)).toBe(false)
    expect(isAgentPluginRestartRequired($agentPluginsPendingRestart.get(), 'demo', 'workbot', ownerB.ownerKey)).toBe(true)

    $gatewayState.set('closed')
    $gatewayState.set('open')
    expect($agentPluginsPendingRestart.get().size).toBe(0)
  })
})

describe('a pending restart belongs to the gateway its toggle was sent to', () => {
  const demo = row({ key: 'demo', status: 'enabled' })

  // A toggle whose reply waits for `reply()`; lists answer at once with demo enabled.
  const deferredToggle = () => {
    let answer: (value: unknown) => void = () => undefined

    const request = vi.fn((_method: string, params?: Record<string, unknown>) =>
      params?.action === 'toggle'
        ? new Promise(resolve => {
            answer = resolve
          })
        : Promise.resolve({ plugins: [demo] })
    )

    return {
      request: request as unknown as GatewayRequest,
      reply: () => answer({ ok: true, restart_required: true, plugin: demo })
    }
  }

  const pending = () => isAgentPluginRestartRequired($agentPluginsPendingRestart.get(), 'demo', null, undefined)

  it('keeps the profile that was active when the toggle was sent', async () => {
    const { request, reply } = deferredToggle()
    const toggled = toggleAgentPlugin(request, 'demo', true, 'Failed', null)

    setApiRequestProfile('research')

    try {
      reply()
      await expect(toggled).resolves.toMatchObject({ ok: true, restartRequired: true })
      clearAgentPluginRestartAfterGatewayRestart(agentPluginRestartTarget('research'))
      expect(pending()).toBe(true)
      clearAgentPluginRestartAfterGatewayRestart(agentPluginRestartTarget('default'))
      expect(pending()).toBe(false)
    } finally {
      setApiRequestProfile(null)
    }
  })

  it.each([true, false])(
    'leaves a newer toggle’s pending restart alone when a reply from before the teardown lands (stale enable=%s)',
    async staleEnable => {
      let answerStale: (value: unknown) => void = () => undefined
      let toggles = 0

      const request = vi.fn((_method: string, params?: Record<string, unknown>) => {
        if (params?.action !== 'toggle') {
          return Promise.resolve({ plugins: [demo] })
        }

        toggles += 1

        return toggles === 1
          ? new Promise(resolve => {
              answerStale = resolve
            })
          : Promise.resolve({ ok: true, restart_required: true, plugin: demo })
      }) as unknown as GatewayRequest

      const stale = toggleAgentPlugin(request, 'demo', staleEnable, 'Failed', null)

      clearAgentPluginRestartsForConnectionSwitch()
      await toggleAgentPlugin(request, 'demo', true, 'Failed', null)
      expect(pending()).toBe(true)

      answerStale({ ok: true, restart_required: true, plugin: demo })
      await stale
      expect(pending()).toBe(true)
    }
  )

  it('marks a toggle that requestGateway re-sent on the recovered socket after a reconnect', async () => {
    const { request, reply } = deferredToggle()
    const toggled = toggleAgentPlugin(request, 'demo', true, 'Failed', null)

    // The socket dropped and came back on the same route; the reply below is the re-sent request's.
    $gatewayState.set('closed')
    $gatewayState.set('open')
    reply()

    await expect(toggled).resolves.toMatchObject({ restartPending: true })
    expect(pending()).toBe(true)
  })

  it('records nothing for a reply that lands after the gateway connection was torn down', async () => {
    const { request, reply } = deferredToggle()
    const toggled = toggleAgentPlugin(request, 'demo', true, 'Failed', null)

    clearAgentPluginRestartsForConnectionSwitch()
    reply()
    await toggled

    expect(pending()).toBe(false)
  })
})

describe('uninstall clears the restart of the row it removed', () => {
  it('reads the canonical key before the remove RPC, not from the list loaded when it answers', async () => {
    const fal = row({ key: 'image_gen/fal', name: 'fal', status: 'enabled' })
    let answer: (value: unknown) => void = () => undefined

    const request = vi.fn((_method: string, params?: Record<string, unknown>) => {
      if (params?.action === 'remove') {
        return new Promise(resolve => {
          answer = resolve
        })
      }

      return Promise.resolve(
        params?.action === 'toggle' ? { ok: true, restart_required: true, plugin: fal } : { plugins: [fal] }
      )
    }) as unknown as GatewayRequest

    const pending = () =>
      isAgentPluginRestartRequired($agentPluginsPendingRestart.get(), 'image_gen/fal', 'workbot', undefined)

    await loadAgentPlugins(request, 'workbot')
    await toggleAgentPlugin(request, 'image_gen/fal', true, 'Failed', 'workbot')
    expect(pending()).toBe(true)

    const removed = removeAgentPlugin(request, 'fal', 'Failed', 'workbot')

    // Another owner's inventory loads while the removal is in flight.
    $agentPlugins.set([row({ key: 'other', name: 'other' })])
    answer({ ok: true })

    await expect(removed).resolves.toBe(true)
    expect(pending()).toBe(false)
  })
})
