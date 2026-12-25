// @vitest-environment jsdom
import { atom } from 'nanostores'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { createPluginContext } from '@/contrib/plugin'

import { getApiRequestConnection, getApiRequestProfile, setApiRequestConnection, setApiRequestProfile } from './client'
import { pluginRest, type PluginRestOptions, setPluginRequestOwner } from './plugins'

afterEach(() => {
  setPluginRequestOwner(null)
  setApiRequestConnection(null)
  setApiRequestProfile(null)
  Reflect.deleteProperty(window, 'hermesDesktop')
})

function desktop() {
  const api = vi.fn(async (_request: unknown) => ({ ok: true }))
  Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { api } })
  setApiRequestConnection('ambient')
  setApiRequestProfile('ambient-profile')

  return api
}

const focusOn = (connectionId: string, profile: string) => setPluginRequestOwner(atom({ connectionId, profile }))

describe('plugin REST explicit scope', () => {
  it.each(['local', 'saved-ssh', 'saved-oauth'])('pins %s without changing the ambient scope', async connectionId => {
    const api = desktop()

    await pluginRest('omh', '/runs', { scope: { connectionId, profile: 'default' } })

    expect(api).toHaveBeenCalledWith(
      expect.objectContaining({ path: '/api/plugins/omh/runs', connectionId, profile: 'default' })
    )
    expect(getApiRequestConnection()).toBe('ambient')
    expect(getApiRequestProfile()).toBe('ambient-profile')
  })

  it('keeps the ambient scope, then the focused agent, when no scope is passed', async () => {
    const api = desktop()

    await pluginRest('omh', '/hud')
    focusOn('studio', 'work')
    await pluginRest('omh', '/hud')

    expect(api.mock.calls.map(([request]) => request)).toEqual([
      expect.objectContaining({ connectionId: 'ambient', profile: 'ambient-profile' }),
      expect.objectContaining({ connectionId: 'studio', profile: 'work' })
    ])
  })

  it('puts an explicit scope ahead of the focused agent', async () => {
    const api = desktop()
    focusOn('studio', 'work')

    await pluginRest('omh', '/runs', { scope: { connectionId: 'local', profile: 'research' } })

    expect(api).toHaveBeenCalledWith(expect.objectContaining({ connectionId: 'local', profile: 'research' }))
  })

  it('rejects an incomplete scope instead of falling through to another backend', async () => {
    const api = desktop()
    focusOn('studio', 'work')
    const incomplete = [
      null,
      {},
      { connectionId: 'saved' },
      { profile: 'default' },
      { connectionId: ' ', profile: 'x' }
    ]

    for (const scope of incomplete) {
      await expect(pluginRest('omh', '/runs', { scope } as unknown as PluginRestOptions)).rejects.toThrow(
        'scope needs a non-empty connectionId and profile'
      )
    }

    expect(api).not.toHaveBeenCalled()
  })

  it('keeps the namespace fence for a scoped call', async () => {
    const api = desktop()

    await expect(
      pluginRest('omh', '/../other/runs', { scope: { connectionId: 'saved', profile: 'default' } })
    ).rejects.toThrow('illegal path traversal')
    expect(api).not.toHaveBeenCalled()
  })

  it('advertises the scope option on the plugin context and routes ctx.rest through it', async () => {
    const api = desktop()
    const ctx = createPluginContext('omh')

    expect(ctx.restFeatures).toEqual({ scope: true })
    expect(Object.isFrozen(ctx.restFeatures)).toBe(true)

    await ctx.rest('/runs', { scope: { connectionId: 'saved-ssh', profile: 'default' } })

    expect(api).toHaveBeenCalledWith(
      expect.objectContaining({ path: '/api/plugins/omh/runs', connectionId: 'saved-ssh', profile: 'default' })
    )
  })
})
