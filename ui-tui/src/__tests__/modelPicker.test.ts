import { EventEmitter } from 'events'
import { PassThrough } from 'stream'

import { renderSync } from '@hermes/ink'
import type { ModelOptionProvider, ModelOptionsResult } from '@hermes/shared/gateway-events'
import React from 'react'
import { describe, expect, it } from 'vitest'

import {
  providerIndexAfterClearingFilter,
  reanchorCursor,
  useCatalogChanges
} from '../components/modelPickerCatalog.js'
import type { GatewayClient } from '../gatewayClient.js'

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

describe('ModelPicker catalog re-reads', () => {
  it('drops a reply that started before the list was changed locally', async () => {
    const gw = new EventEmitter()
    const replies: ((r: ModelOptionsResult) => void)[] = []
    Object.assign(gw, { request: () => new Promise<ModelOptionsResult>(resolve => replies.push(resolve)) })
    const applied: string[][] = []
    let supersede = () => {}

    const Harness = () => {
      supersede = useCatalogChanges(gw as unknown as GatewayClient, null, r =>
        applied.push((r.providers ?? []).map(p => p.slug))
      )

      return null
    }

    const stream = () => Object.assign(new PassThrough(), { columns: 80, isTTY: false, rows: 24 })
    const ink = renderSync(React.createElement(Harness), {
      patchConsole: false,
      stderr: stream() as unknown as NodeJS.WriteStream,
      stdin: stream() as unknown as NodeJS.ReadStream,
      stdout: stream() as unknown as NodeJS.WriteStream
    })
    const changed = async (providers: ModelOptionProvider[]) => {
      gw.emit('event', { type: 'model_catalog.changed', payload: {} })
      replies.shift()?.({ providers })
      await new Promise(resolve => setTimeout(resolve, 0))
    }

    gw.emit('event', { type: 'model_catalog.changed', payload: {} })
    supersede()
    replies.shift()?.({ providers: [provider('before-save')] })
    await new Promise(resolve => setTimeout(resolve, 0))
    await changed([provider('after-save')])
    ink.unmount()

    expect(applied).toEqual([['after-save']])
  })
})
