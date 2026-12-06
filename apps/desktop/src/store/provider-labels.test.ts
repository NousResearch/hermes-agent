import { afterEach, describe, expect, it } from 'vitest'

import { providerDisplayName } from '@/lib/model-status-label'

import { $providerLabels, setProviderLabelsFromConfig } from './provider-labels'

describe('display.provider_labels', () => {
  afterEach(() => setProviderLabelsFromConfig(undefined))

  it('a configured label wins over the built-in provider name', () => {
    const builtIn = providerDisplayName('openai-codex')

    setProviderLabelsFromConfig({ ' OpenAI-Codex ': 'Codex Conta', anthropic: ' Claude API ' })

    expect(providerDisplayName('openai-codex')).toBe('Codex Conta')
    expect(providerDisplayName('Anthropic')).toBe('Claude API')
    expect(providerDisplayName('openrouter')).toBe('openrouter')

    setProviderLabelsFromConfig({})

    expect(providerDisplayName('openai-codex')).toBe(builtIn)
  })

  it('drops unusable entries and keeps reference identity on a no-op refresh', () => {
    setProviderLabelsFromConfig({ anthropic: '', nous: 3, openrouter: 'OR API' })
    const first = $providerLabels.get()

    expect(first).toEqual({ openrouter: 'OR API' })

    setProviderLabelsFromConfig({ openrouter: 'OR API' })

    expect($providerLabels.get()).toBe(first)

    setProviderLabelsFromConfig(['openrouter'])

    expect($providerLabels.get()).toEqual({})
  })

  it('an explicit label map overrides the store for render-time callers', () => {
    setProviderLabelsFromConfig({ anthropic: 'Claude API' })

    expect(providerDisplayName('anthropic', { anthropic: 'Claude Conta' })).toBe('Claude Conta')
  })
})
