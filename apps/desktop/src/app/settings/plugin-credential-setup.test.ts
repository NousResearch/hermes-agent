import { describe, expect, it, vi } from 'vitest'

import type { AgentPluginRow, GatewayRequest } from '@/store/agent-plugins'

import { openPluginCredentialSettings, pluginCredentialRoute } from './plugin-credential-setup'

type Row = Pick<AgentPluginRow, 'key' | 'name' | 'settings_schema'>

const secret = (env: string) => ({
  description: '',
  env,
  has_value: false,
  key: 'api_key',
  label: 'Key',
  required: true,
  type: 'secret' as const
})
const plugin: Row = { name: 'example', key: 'memory/example', settings_schema: [secret('EXAMPLE_API_KEY')] }
const keys = ['EXAMPLE_API_KEY']
const keyRoute = async (key: string) => `/settings?tab=keys&key=${encodeURIComponent(key)}`

describe('plugin credential setup', () => {
  it('deep-links to the plugin schema using its canonical key and the install profile', () => {
    expect(pluginCredentialRoute([plugin], 'example', keys, 'research bot')).toBe(
      '/settings?tab=plugins&agent=memory%2Fexample&profile=research+bot'
    )
    expect(pluginCredentialRoute([plugin], 'memory/example', keys, 'default')).toBe(
      '/settings?tab=plugins&agent=memory%2Fexample&profile=default'
    )
  })

  it('retains the existing route for legacy, unrelated, non-secret, incomplete or ambiguous schemas', () => {
    expect(pluginCredentialRoute([], 'example', keys, 'default')).toBeUndefined()
    expect(pluginCredentialRoute([plugin], 'other', keys, 'default')).toBeUndefined()
    expect(pluginCredentialRoute([{ ...plugin, key: undefined }], 'example', keys, 'default')).toBeUndefined()
    expect(
      pluginCredentialRoute(
        [{ ...plugin, settings_schema: [{ ...secret('EXAMPLE_API_KEY'), type: 'string' }] }],
        'example',
        keys,
        'default'
      )
    ).toBeUndefined()
    expect(pluginCredentialRoute([plugin], 'example', [...keys, 'OTHER_KEY'], 'default')).toBeUndefined()
    expect(pluginCredentialRoute([plugin, { ...plugin, key: 'other/example' }], 'example', keys, 'default')).toBeUndefined()
    expect(pluginCredentialRoute([plugin], 'example', [], 'default')).toBeUndefined()
  })

  it('reads the original install profile and navigates only after the inventory resolves', async () => {
    const request = vi.fn(async () => ({ plugins: [plugin] }))
    const navigate = vi.fn()
    await openPluginCredentialSettings('example', keys, 'research', {
      navigate,
      fallbackRoute: keyRoute,
      onMachine: () => true,
      requestGateway: request as unknown as GatewayRequest
    })
    expect(request).toHaveBeenCalledWith('plugins.manage', { action: 'list', profile: 'research' })
    expect(navigate).toHaveBeenCalledWith('/settings?tab=plugins&agent=memory%2Fexample&profile=research')
  })

  it('does not use a different machine and preserves the legacy route on lookup failure', async () => {
    const navigate = vi.fn()
    let sameMachine = true
    const request = vi.fn(async () => {
      sameMachine = false
      return { plugins: [plugin] }
    })
    await openPluginCredentialSettings('example', keys, 'research', {
      navigate,
      fallbackRoute: keyRoute,
      onMachine: () => sameMachine,
      requestGateway: request as unknown as GatewayRequest
    })
    expect(navigate).not.toHaveBeenCalled()
    await openPluginCredentialSettings('example', keys, 'research', {
      navigate,
      fallbackRoute: keyRoute,
      onMachine: () => false,
      requestGateway: request as unknown as GatewayRequest
    })
    expect(request).toHaveBeenCalledTimes(1)

    const failure = vi.fn(async () => {
      throw new Error('legacy backend')
    })
    await openPluginCredentialSettings('example', keys, 'research', {
      navigate,
      fallbackRoute: keyRoute,
      onMachine: () => true,
      requestGateway: failure as unknown as GatewayRequest
    })
    expect(navigate).toHaveBeenCalledWith('/settings?tab=keys&key=EXAMPLE_API_KEY')
  })

  it('uses the existing messaging route when no complete plugin schema owns the key', async () => {
    const navigate = vi.fn()
    const fallbackRoute = vi.fn(async () => '/connections?tab=messaging&platform=example&agentProfile=ops')
    const requestGateway = vi.fn(async () => ({ plugins: [] })) as unknown as GatewayRequest

    await openPluginCredentialSettings('example', keys, 'ops', {
      navigate,
      onMachine: () => true,
      requestGateway,
      fallbackRoute
    })

    expect(fallbackRoute).toHaveBeenCalledWith('EXAMPLE_API_KEY', 'ops')
    expect(navigate).toHaveBeenCalledWith('/connections?tab=messaging&platform=example&agentProfile=ops')
  })

  it('does not perform the fallback lookup after the machine or route changes', async () => {
    const navigate = vi.fn()
    const fallbackRoute = vi.fn(keyRoute)
    let current = true
    const requestGateway = vi.fn(async () => {
      current = false
      return { plugins: [] }
    }) as unknown as GatewayRequest

    await openPluginCredentialSettings('example', keys, 'ops', {
      navigate,
      onMachine: () => current,
      requestGateway,
      fallbackRoute
    })

    expect(fallbackRoute).not.toHaveBeenCalled()
    expect(navigate).not.toHaveBeenCalled()
  })
})
