import type { ModelOptionProvider } from '@hermes/shared/gateway-events'
import { describe, expect, it } from 'vitest'

import { providerIndexAfterClearingFilter, reanchorCursor } from '../components/modelPickerCatalog.js'

const provider = (slug: string, name = slug, models: string[] = []): ModelOptionProvider => ({ models, name, slug })

describe('ModelPicker provider filtering', () => {
  it('keeps the selected provider when clearing the provider filter', () => {
    const nous = provider('nous', 'Nous Portal')
    const ollama = provider('ollama-cloud', 'Ollama Cloud')

    const rows = [
      { name: nous.name, provider: nous },
      { name: ollama.name, provider: ollama }
    ]

    // With a provider-stage filter like "ollama", the selected row is index 0
    // in the filtered list, but index 1 in the full list after setFilter('').
    expect(providerIndexAfterClearingFilter(rows, ollama)).toBe(1)
  })

  it('returns -1 when provider is undefined', () => {
    const rows = [{ name: 'A', provider: provider('a') }]

    expect(providerIndexAfterClearingFilter(rows, undefined)).toBe(-1)
  })

  it('returns -1 when provider slug is not in rows', () => {
    const rows = [
      { name: 'A', provider: provider('a') },
      { name: 'B', provider: provider('b') }
    ]

    expect(providerIndexAfterClearingFilter(rows, provider('missing'))).toBe(-1)
  })

  it('finds the first match when multiple rows share a slug', () => {
    const p = provider('dup')

    const rows = [
      { name: 'First', provider: p },
      { name: 'Second', provider: p }
    ]

    expect(providerIndexAfterClearingFilter(rows, p)).toBe(0)
  })
})

describe('ModelPicker list replaced while open', () => {
  it('keeps the cursor on the same model when rows are inserted above it and reordered', () => {
    const next = [
      provider('anthropic', 'Anthropic', ['claude-new']),
      provider('openrouter', 'OpenRouter', ['vendor/new', 'vendor/y', 'vendor/x']),
      provider('nous', 'Nous Portal', ['hermes-4'])
    ]

    expect(
      reanchorCursor(next, { filter: '', modelId: 'vendor/x', providerSlug: 'openrouter', stage: 'model' })
    ).toEqual({ modelIdx: 2, providerIdx: 1 })
  })

  it('keeps the cursor on the same provider inside a filtered provider list', () => {
    const next = [
      provider('openrouter', 'OpenRouter', ['vendor/x']),
      provider('ollama-cloud', 'Ollama Cloud', ['qwen']),
      provider('nous', 'Nous Portal', ['hermes-4'])
    ]

    const at = reanchorCursor(next, { filter: 'ollama', modelId: '', providerSlug: 'ollama-cloud', stage: 'provider' })

    expect(at.providerIdx).toBe(0)
  })
})
