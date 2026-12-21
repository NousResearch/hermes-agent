import { QueryClient } from '@tanstack/react-query'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { getGlobalModelOptions } from '@/hermes'
import { queryClient } from '@/lib/query-client'

import {
  cachedDeclaredEffortLevels,
  cachedPersistentReasoningSupport,
  catalogProviderMatches,
  customDefaultSupersedesPick,
  moaPickRemoved,
  modelOptionsQueryKey,
  persistentReasoningOffered,
  requestModelOptions
} from './model-options'

const globalOptions = { model: 'hermes-4', provider: 'nous', providers: [] }

vi.mock('@/hermes', () => ({
  getGlobalModelOptions: vi.fn(() => Promise.resolve(globalOptions))
}))

describe('requestModelOptions', () => {
  afterEach(() => {
    vi.clearAllMocks()
  })

  it('uses the connected gateway even before a session exists', async () => {
    const gatewayPayload = {
      model: 'BeastMode',
      provider: 'moa',
      providers: [{ models: ['BeastMode'], name: 'Mixture of Agents', slug: 'moa' }]
    }

    const gateway = {
      request: vi.fn(() => Promise.resolve(gatewayPayload))
    }

    await expect(requestModelOptions({ gateway: gateway as never, sessionId: null })).resolves.toBe(gatewayPayload)

    expect(gateway.request).toHaveBeenCalledWith('model.options', { explicit_only: true })
    expect(getGlobalModelOptions).not.toHaveBeenCalled()
  })

  it('keeps a gateway catalog with only an expired provider instead of falling back to REST', async () => {
    const payload = { providers: [{ models: [], name: 'Example', reauth_required: true, slug: 'example' }] }
    const gateway = { request: vi.fn().mockResolvedValue(payload) }
    await expect(requestModelOptions({ gateway: gateway as never })).resolves.toBe(payload)
    expect(getGlobalModelOptions).not.toHaveBeenCalled()
  })

  it('recovers an empty gateway catalog through profile-scoped REST without replacing the session selection', async () => {
    const gatewayPayload = { model: 'hermes-local', provider: 'hermes-local' }

    const restPayload = {
      model: 'profile-default',
      provider: 'openai-codex',
      providers: [{ models: ['hermes-local'], name: 'Hermes Local vLLM', slug: 'hermes-local' }]
    }

    const gateway = {
      request: vi.fn(() => Promise.resolve(gatewayPayload))
    }

    vi.mocked(getGlobalModelOptions).mockResolvedValueOnce(restPayload)

    await expect(requestModelOptions({ gateway: gateway as never, sessionId: 'session-1' })).resolves.toEqual({
      ...restPayload,
      model: 'hermes-local',
      provider: 'hermes-local'
    })

    expect(getGlobalModelOptions).toHaveBeenCalledWith({ explicitOnly: true })
  })

  it('never borrows a profile allowance when REST recovers a session catalog', async () => {
    const row = { models: ['m'], name: 'OpenRouter', slug: 'openrouter' }
    const usage = { windows: [{ label: 'quota', used_percent: 92 }] }
    const profile = { model: 'm', provider: 'openrouter', providers: [{ ...row, usage }] }
    const gateway = { request: vi.fn(() => Promise.reject(new Error('offline'))) }

    vi.mocked(getGlobalModelOptions)
      .mockResolvedValueOnce(profile)
      .mockResolvedValueOnce(profile)
      .mockResolvedValueOnce(profile)
    await expect(requestModelOptions({ gateway: gateway as never, sessionId: 'resumed' })).resolves.toEqual({
      ...profile,
      providers: [row]
    })
    await expect(requestModelOptions({ sessionId: 'resumed' })).resolves.toEqual({ ...profile, providers: [row] })
    await expect(requestModelOptions({})).resolves.toEqual(profile)
  })

  it('recovers through profile-scoped REST when the gateway catalog request fails', async () => {
    const restPayload = {
      model: 'hermes-local',
      provider: 'hermes-local',
      providers: [{ models: ['hermes-local'], name: 'Hermes Local vLLM', slug: 'hermes-local' }]
    }

    const gateway = {
      request: vi.fn(() => Promise.reject(new Error('gateway request unavailable')))
    }

    vi.mocked(getGlobalModelOptions).mockResolvedValueOnce(restPayload)

    await expect(requestModelOptions({ gateway: gateway as never, sessionId: 'session-1' })).resolves.toEqual(
      restPayload
    )
    expect(getGlobalModelOptions).toHaveBeenCalledWith({ explicitOnly: true })
  })

  it('preserves the gateway error when its REST recovery path also fails', async () => {
    const gatewayError = new Error('gateway request unavailable')

    const gateway = {
      request: vi.fn(() => Promise.reject(gatewayError))
    }

    vi.mocked(getGlobalModelOptions).mockRejectedValueOnce(new Error('REST request unavailable'))

    await expect(requestModelOptions({ gateway: gateway as never })).rejects.toBe(gatewayError)
  })

  it('keeps the gateway result when both catalog paths have no selectable models', async () => {
    const gatewayPayload = { model: 'hermes-local', provider: 'hermes-local', providers: [] }

    const gateway = {
      request: vi.fn(() => Promise.resolve(gatewayPayload))
    }

    await expect(requestModelOptions({ gateway: gateway as never })).resolves.toBe(gatewayPayload)
  })

  it('passes the active session id and refresh flag through the gateway', async () => {
    const gateway = {
      request: vi.fn(() => Promise.resolve(globalOptions))
    }

    await requestModelOptions({ gateway: gateway as never, refresh: true, sessionId: 'session-1' })

    expect(gateway.request).toHaveBeenCalledWith('model.options', {
      explicit_only: true,
      refresh: true,
      session_id: 'session-1'
    })
    expect(getGlobalModelOptions).toHaveBeenCalledWith({ explicitOnly: true, refresh: true })
  })

  it('passes the catalog owner profile through the shared gateway RPC', async () => {
    const gateway = {
      request: vi.fn(() => Promise.resolve(globalOptions))
    }

    await requestModelOptions({ gateway: gateway as never, profile: 'fred-work' })

    expect(gateway.request).toHaveBeenCalledWith('model.options', {
      explicit_only: true,
      profile: 'fred-work'
    })
  })

  it('falls back to REST when no gateway is connected', async () => {
    await requestModelOptions({ refresh: true })

    expect(getGlobalModelOptions).toHaveBeenCalledWith({ explicitOnly: true, refresh: true })
  })

  it('prefers an owner-routed request over the ambient gateway socket', async () => {
    const gatewayPayload = {
      model: 'chrome-model',
      provider: 'nous',
      providers: [{ models: ['chrome-model'], name: 'Nous', slug: 'nous' }]
    }

    const routedPayload = {
      model: 'berry-model',
      provider: 'openai',
      providers: [{ models: ['berry-model'], name: 'OpenAI', slug: 'openai' }]
    }

    const gateway = {
      request: vi.fn(() => Promise.resolve(gatewayPayload))
    }

    const request = vi.fn(() => Promise.resolve(routedPayload)) as unknown as <T>(
      method: string,
      params?: Record<string, unknown>
    ) => Promise<T>

    // The window's ambient profile must not ride along: the backend lets an
    // explicit profile override the session the owner already resolves.
    await expect(
      requestModelOptions({ gateway: gateway as never, profile: 'default', request, sessionId: 'tile-1' })
    ).resolves.toBe(routedPayload)

    expect(request).toHaveBeenCalledWith('model.options', { explicit_only: true, session_id: 'tile-1' })
    expect(gateway.request).not.toHaveBeenCalled()
  })

  it('does not recover an owner-routed failure through the ambient REST connection', async () => {
    const ownerError = new Error('owner gateway unavailable')
    const request = vi.fn(() => Promise.reject(ownerError))

    await expect(requestModelOptions({ profile: 'berry', request, sessionId: 'tile-1' })).rejects.toBe(ownerError)
    expect(getGlobalModelOptions).not.toHaveBeenCalled()
  })

  it('keeps an empty owner-routed catalog instead of replacing it from ambient REST', async () => {
    const ownerPayload = { model: 'berry-local', provider: 'hermes-local', providers: [] }

    const request = vi.fn(() => Promise.resolve(ownerPayload)) as unknown as <T>(
      method: string,
      params?: Record<string, unknown>
    ) => Promise<T>

    await expect(requestModelOptions({ profile: 'berry', request, sessionId: 'tile-1' })).resolves.toBe(ownerPayload)
    expect(getGlobalModelOptions).not.toHaveBeenCalled()
  })
})

describe('modelOptionsQueryKey', () => {
  it('isolates new-chat catalogs by active gateway profile', () => {
    expect(modelOptionsQueryKey('default')).not.toEqual(modelOptionsQueryKey('compass'))
  })

  it('keeps session catalogs inside the owning profile namespace', () => {
    expect(modelOptionsQueryKey(' compass ', 'session-1')).toEqual(modelOptionsQueryKey('compass', 'session-1'))
    expect(modelOptionsQueryKey('compass', 'session-1')).not.toEqual(modelOptionsQueryKey('default', 'session-1'))
  })

  it('isolates identical profile and session names across registry connections', () => {
    const sourceAKey = modelOptionsQueryKey('default', 'session-1', 'source-a')
    const sourceBKey = modelOptionsQueryKey('default', 'session-1', 'source-b')
    const queryClient = new QueryClient()

    expect(sourceAKey).not.toEqual(sourceBKey)
    queryClient.setQueryData(sourceAKey, { providers: [{ models: ['a/model'], slug: 'a' }] })
    queryClient.setQueryData(sourceBKey, { providers: [{ models: ['b/model'], slug: 'b' }] })

    expect(queryClient.getQueryData(sourceAKey)).toMatchObject({ providers: [{ models: ['a/model'] }] })
    expect(queryClient.getQueryData(sourceBKey)).toMatchObject({ providers: [{ models: ['b/model'] }] })
  })
})

describe('cachedDeclaredEffortLevels', () => {
  const catalog = (levels: string[]) => ({
    providers: [{ capabilities: { m: { reasoning_efforts: levels } }, models: ['m'], name: 'Local', slug: 'local' }]
  })

  afterEach(() => queryClient.clear())

  it("reads only the owner's own catalog (#164122), never another profile's", () => {
    queryClient.setQueryData(modelOptionsQueryKey('other', null), catalog(['low', 'high']))
    expect(cachedDeclaredEffortLevels({ profile: 'work', sessionId: 's1' }, 'local', 'm')).toBeUndefined()

    queryClient.setQueryData(modelOptionsQueryKey('work', null), catalog(['medium', 'high']))
    expect(cachedDeclaredEffortLevels({ profile: 'work', sessionId: 's1' }, 'local', 'm')).toEqual(['medium', 'high'])

    queryClient.setQueryData(modelOptionsQueryKey('work', 's1'), catalog(['xhigh']))
    expect(cachedDeclaredEffortLevels({ profile: 'work', sessionId: 's1' }, 'local', 'm')).toEqual(['xhigh'])
  })
})

describe('catalogProviderMatches', () => {
  const cloudflare = {
    aliases: ['custom:cloudflare', 'cloudflare'],
    models: ['@cf/meta/llama-3.3-70b-instruct-fp8-fast'],
    name: 'Cloudflare',
    slug: 'cloudflare'
  }

  it('matches slug, display name, and custom-provider aliases', () => {
    expect(catalogProviderMatches(cloudflare, 'cloudflare')).toBe(true)
    expect(catalogProviderMatches(cloudflare, 'Cloudflare')).toBe(true)
    expect(catalogProviderMatches(cloudflare, 'custom:cloudflare')).toBe(true)
    expect(catalogProviderMatches(cloudflare, 'openrouter')).toBe(false)
  })
})

describe('moaPickRemoved', () => {
  const providers = [
    { models: ['deepseek-v4-pro'], name: 'DeepSeek', slug: 'deepseek' },
    { models: ['default', 'balanced'], name: 'Mixture of Agents', slug: 'moa' }
  ]

  it('flags a manual moa pick when the populated catalog has no moa row (#90244)', () => {
    const noMoa = [providers[0]]
    expect(moaPickRemoved({ providers: noMoa }, 'moa', 'default')).toBe(true)
  })

  it('flags a manual moa pick whose preset the moa row no longer lists', () => {
    expect(moaPickRemoved({ providers }, 'moa', 'retired-preset')).toBe(true)
  })

  it('keeps a manual moa pick while the catalog still offers the preset', () => {
    expect(moaPickRemoved({ providers }, 'moa', 'default')).toBe(false)
    expect(moaPickRemoved({ providers }, 'MOA', 'balanced')).toBe(false)
  })

  it('never clobbers while the catalog is unavailable or loading', () => {
    expect(moaPickRemoved(undefined, 'moa', 'default')).toBe(false)
    expect(moaPickRemoved({ providers: [] }, 'moa', 'default')).toBe(false)
    expect(moaPickRemoved({ providers: undefined }, 'moa', 'default')).toBe(false)
  })

  it('leaves every non-moa provider to the sticky-pick design', () => {
    // A custom slug the catalog lacks is the user's choice, not a removal
    // (d595e636c83: picks are never retargeted from catalog membership).
    expect(moaPickRemoved({ providers: [providers[0]] }, 'deepseek', 'deepseek-v4.1-flash')).toBe(false)
    expect(moaPickRemoved({ providers: [providers[0]] }, 'custom', 'my-own-slug')).toBe(false)
    expect(moaPickRemoved({ providers: [providers[0]] }, '', 'default')).toBe(false)
  })
})

describe('customDefaultSupersedesPick', () => {
  it('flags a bare pick the default has migrated to its custom-provider form (#81922)', () => {
    // The wire payload for `nvidia` builds the NATIVE provider and drops the
    // custom entry's extra_body; `custom:nvidia` is the same endpoint.
    expect(customDefaultSupersedesPick('nvidia', 'custom:nvidia')).toBe(true)
    expect(customDefaultSupersedesPick('  NVIDIA ', 'Custom:NVIDIA')).toBe(true)
  })

  it('keeps a pick that already names the custom entry, or a different provider', () => {
    expect(customDefaultSupersedesPick('custom:nvidia', 'custom:nvidia')).toBe(false)
    expect(customDefaultSupersedesPick('custom:relay', 'custom:nvidia')).toBe(false)
    expect(customDefaultSupersedesPick('anthropic', 'custom:nvidia')).toBe(false)
  })

  it('never fires for a non-custom default or an empty pick', () => {
    expect(customDefaultSupersedesPick('nvidia', 'nvidia')).toBe(false)
    expect(customDefaultSupersedesPick('custom', 'custom')).toBe(false)
    expect(customDefaultSupersedesPick('nvidia', 'openai-codex')).toBe(false)
    expect(customDefaultSupersedesPick('', 'custom:nvidia')).toBe(false)
    expect(customDefaultSupersedesPick('nvidia', 'custom:')).toBe(false)
  })
})

describe('persistentReasoningOffered (GPT-6.3 Astra Persistent)', () => {
  const caps = {
    'gpt-6.3-astra': { fast: false, persistent_reasoning: true, reasoning: true },
    'gpt-6.2-sol': { fast: false, reasoning: true },
    'gpt-6.2-sol-900k': { fast: false, reasoning: true }
  }

  it('answers only from the backend capability', () => {
    expect(persistentReasoningOffered(caps, 'gpt-6.3-astra')).toBe(true)
    expect(persistentReasoningOffered(caps, 'gpt-6.2-sol')).toBe(false)
    expect(persistentReasoningOffered(caps, 'gpt-6.3-astra-unknown')).toBe(false)
    expect(persistentReasoningOffered(undefined, 'gpt-6.3-astra')).toBe(false)
    expect(persistentReasoningOffered(caps, '')).toBe(false)
  })

  it('keeps Persistent on an unlisted -900k pick of an Astra base, never on other -900k ids', () => {
    expect(persistentReasoningOffered(caps, 'gpt-6.3-astra-900k')).toBe(true)
    expect(persistentReasoningOffered(caps, 'gpt-6.2-sol-900k')).toBe(false)
    expect(
      persistentReasoningOffered(
        { ...caps, 'gpt-6.3-astra-900k': { fast: false, reasoning: true } },
        'gpt-6.3-astra-900k'
      )
    ).toBe(false)
  })
})

describe('cachedPersistentReasoningSupport', () => {
  afterEach(() => queryClient.clear())

  it('returns undefined when the owner catalog is cold', () => {
    expect(cachedPersistentReasoningSupport({ profile: 'delphi' }, 'magpie', 'claude/claude-opus-5-5')).toBeUndefined()
  })

  it('reads true/false from the cached catalog and falls back to provider/model', () => {
    queryClient.setQueryData(modelOptionsQueryKey('work', null, 'local'), {
      provider: 'openai-codex',
      model: 'gpt-6.3-astra',
      providers: [
        {
          slug: 'openai-codex',
          name: 'Codex',
          capabilities: {
            'gpt-6.3-astra': { fast: false, persistent_reasoning: true, reasoning: true },
            'gpt-6.2-sol': { fast: false, reasoning: true }
          }
        },
        {
          slug: 'magpie',
          name: 'Magpie',
          capabilities: {
            'claude/claude-opus-5-5': { fast: false, reasoning: true }
          }
        }
      ]
    })

    expect(cachedPersistentReasoningSupport({ ownerConnectionId: 'local', profile: 'work' }, '', '')).toBe(true)
    expect(
      cachedPersistentReasoningSupport({ ownerConnectionId: 'local', profile: 'work' }, 'openai-codex', 'gpt-6.2-sol')
    ).toBe(false)
    expect(
      cachedPersistentReasoningSupport(
        { ownerConnectionId: 'local', profile: 'work' },
        'magpie',
        'claude/claude-opus-5-5'
      )
    ).toBe(false)
    expect(
      cachedPersistentReasoningSupport({ ownerConnectionId: 'local', profile: 'work' }, 'unknown-provider', 'x')
    ).toBeUndefined()
  })
})
