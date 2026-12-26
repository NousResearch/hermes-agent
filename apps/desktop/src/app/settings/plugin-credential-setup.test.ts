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
    const fallback = '/settings?tab=keys&key=EXAMPLE_API_KEY'
    expect(pluginCredentialRoute([], 'example', keys, 'default')).toBe(fallback)
    expect(pluginCredentialRoute([plugin], 'other', keys, 'default')).toBe(fallback)
    expect(pluginCredentialRoute([{ ...plugin, key: undefined }], 'example', keys, 'default')).toBe(fallback)
    expect(
      pluginCredentialRoute(
        [{ ...plugin, settings_schema: [{ ...secret('EXAMPLE_API_KEY'), type: 'string' }] }],
        'example',
        keys,
        'default'
      )
    ).toBe(fallback)
    expect(pluginCredentialRoute([plugin], 'example', [...keys, 'OTHER_KEY'], 'default')).toBe(fallback)
    expect(pluginCredentialRoute([plugin, { ...plugin, key: 'other/example' }], 'example', keys, 'default')).toBe(fallback)
    expect(pluginCredentialRoute([plugin], 'example', [], 'default')).toBeUndefined()
  })

  it('reads the original install profile and navigates only after the inventory resolves', async () => {
    const request = vi.fn(async () => ({ plugins: [plugin] }))
    const navigate = vi.fn()
    await openPluginCredentialSettings('example', keys, 'research', {
      navigate,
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
      onMachine: () => sameMachine,
      requestGateway: request as unknown as GatewayRequest
    })
    expect(navigate).not.toHaveBeenCalled()
    await openPluginCredentialSettings('example', keys, 'research', {
      navigate,
      onMachine: () => false,
      requestGateway: request as unknown as GatewayRequest
    })
    expect(request).toHaveBeenCalledTimes(1)

    const failure = vi.fn(async () => {
      throw new Error('legacy backend')
    })
    await openPluginCredentialSettings('example', keys, 'research', {
      navigate,
      onMachine: () => true,
      requestGateway: failure as unknown as GatewayRequest
    })
    expect(navigate).toHaveBeenCalledWith('/settings?tab=keys&key=EXAMPLE_API_KEY')
  })
})
