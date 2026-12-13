import { PassThrough } from 'stream'

import { renderSync } from '@hermes/ink'
import type { ModelOptionProvider, ModelOptionsResult } from '@hermes/shared/gateway-events'
import React from 'react'
import { describe, expect, it, vi } from 'vitest'

import { ModelPicker } from '../components/modelPicker.js'
import { providerIndexAfterClearingFilter, reanchorCursor, useModelOptions } from '../components/modelPickerCatalog.js'
import { GatewayClient } from '../gatewayClient.js'
import { DEFAULT_THEME } from '../theme.js'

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
      reanchorCursor(next, { modelFilter: '', modelId: 'vendor/x', providerFilter: '', providerSlug: 'openrouter' })
    ).toEqual({ modelIdx: 2, providerIdx: 1 })
  })

  it('keeps the cursor on the same provider inside a filtered provider list', () => {
    const next = [
      provider('openrouter', 'OpenRouter', ['vendor/x']),
      provider('ollama-cloud', 'Ollama Cloud', ['qwen']),
      provider('nous', 'Nous Portal', ['hermes-4'])
    ]

    const at = reanchorCursor(next, {
      modelFilter: '',
      modelId: '',
      providerFilter: 'ollama',
      providerSlug: 'ollama-cloud'
    })

    expect(at.providerIdx).toBe(0)
  })
})

describe('ModelPicker catalog re-reads', () => {
  function mount(element: React.ReactElement) {
    const stream = () => Object.assign(new PassThrough(), { columns: 80, isTTY: false, rows: 24 })
    const stdin = Object.assign(stream(), { isTTY: true, ref: vi.fn(), setRawMode: vi.fn(), unref: vi.fn() })
    const stdout = stream()
    const frames: string[] = []
    stdout.on('data', chunk => frames.push(chunk.toString()))
    const ink = renderSync(element, {
      patchConsole: false,
      stderr: stream() as unknown as NodeJS.WriteStream,
      stdin: stdin as unknown as NodeJS.ReadStream,
      stdout: stdout as unknown as NodeJS.WriteStream
    })

    return { frames, ink }
  }

  it('shows the updated rows when the catalog changes before the opening reply', async () => {
    const gw = new GatewayClient()
    const request = vi
      .spyOn(gw, 'request')
      .mockImplementationOnce(async () => {
        await new Promise(resolve => setImmediate(resolve))

        return { providers: [provider('old-provider')] }
      })
      .mockResolvedValue({ providers: [provider('new-provider')] })
    const { frames, ink } = mount(
      React.createElement(ModelPicker, {
        gw,
        onCancel: vi.fn(),
        onSelect: vi.fn(),
        sessionId: null,
        t: DEFAULT_THEME
      })
    )

    try {
      gw.emit('event', { type: 'model_catalog.changed', payload: {} })
      gw.emit('event', { type: 'model_catalog.changed', payload: {} })
      await vi.waitFor(() => expect(frames.join('')).toContain('new-provider'))
      expect(request).toHaveBeenCalledTimes(2)
    } finally {
      ink.unmount()
      ink.cleanup()
    }
  })

  it('drops a reply that started before the list was changed locally', async () => {
    const gw = new GatewayClient()
    const replies: ((r: ModelOptionsResult) => void)[] = []
    vi.spyOn(gw, 'request').mockImplementation(() => new Promise<ModelOptionsResult>(resolve => replies.push(resolve)))
    const applied: string[][] = []
    const state = React.createRef<ReturnType<typeof useModelOptions>>()

    const Harness = () => {
      const options = useModelOptions({
        gw,
        sessionId: null,
        initialRefresh: false,
        blocked: false,
        apply: (r, opening) => {
          if (!opening) {
            applied.push((r.providers ?? []).map(p => p.slug))
          }
        }
      })
      React.useImperativeHandle(state, () => options)

      return null
    }

    const { ink } = mount(React.createElement(Harness))
    const changed = async (providers: ModelOptionProvider[]) => {
      gw.emit('event', { type: 'model_catalog.changed', payload: {} })
      replies.shift()?.({ providers })
      await new Promise(resolve => setTimeout(resolve, 0))
    }

    replies.shift()?.({ providers: [] })
    await vi.waitFor(() => expect(state.current?.loading).toBe(false))
    gw.emit('event', { type: 'model_catalog.changed', payload: {} })
    state.current?.supersede()
    replies.shift()?.({ providers: [provider('before-save')] })
    await new Promise(resolve => setTimeout(resolve, 0))
    await changed([provider('after-save')])
    ink.unmount()
    ink.cleanup()

    expect(applied).toEqual([['after-save']])
  })
})
