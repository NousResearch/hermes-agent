import { PassThrough } from 'stream'

import { renderSync } from '@hermes/ink'
import type { ModelOptionProvider } from '@hermes/shared/gateway-events'
import React from 'react'
import { describe, expect, it, onTestFinished, vi } from 'vitest'

import { ModelPicker } from '../components/modelPicker.js'
import { providerIndexAfterClearingFilter, useModelOptions } from '../components/modelPickerCatalog.js'
import { GatewayClient } from '../gatewayClient.js'
import { DEFAULT_THEME } from '../theme.js'

const provider = (slug: string, name = slug): ModelOptionProvider => ({ name, slug })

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

    onTestFinished(() => {
      ink.unmount()
      ink.cleanup()
    })

    const waitForText = (text: string) => vi.waitFor(() => expect(frames.join('')).toContain(text))

    return { stdin, waitForText }
  }

  it('shows the updated rows when the catalog changes before the opening reply', async () => {
    const gw = new GatewayClient()
    const onSelect = vi.fn()
    const openrouter = {
      ...provider('openrouter', 'OpenRouter'),
      models: ['vendor/x'],
      capabilities: { 'vendor/x': { fast: false, reasoning: false } }
    }
    const request = vi
      .spyOn(gw, 'request')
      .mockResolvedValueOnce({ providers: [provider('old-provider')] })
      .mockResolvedValueOnce({ providers: [openrouter] })
      .mockResolvedValue({ providers: [provider('other'), { ...openrouter, models: ['vendor/new', 'vendor/x'] }] })
    const { stdin, waitForText } = mount(
      React.createElement(ModelPicker, { gw, onCancel: vi.fn(), onSelect, sessionId: null, t: DEFAULT_THEME })
    )

    gw.emit('event', { type: 'model_catalog.changed', payload: {} })
    gw.emit('event', { type: 'model_catalog.changed', payload: {} })
    await waitForText('OpenRouter')
    expect(request).toHaveBeenCalledTimes(2)

    stdin.write('\r')
    await waitForText('vendor/x')
    gw.emit('event', { type: 'model_catalog.changed', payload: {} })
    await waitForText('vendor/new')
    stdin.write('\r')
    await vi.waitFor(() => expect(onSelect).toHaveBeenCalledWith('vendor/x --provider openrouter --tui-session'))
  })

  it('drops a reply that started before the list was changed locally', async () => {
    const gw = new GatewayClient()
    vi.spyOn(gw, 'request')
      .mockResolvedValueOnce({ providers: [] })
      .mockResolvedValueOnce({ providers: [provider('before-save')] })
      .mockResolvedValue({ providers: [provider('after-save')] })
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

    mount(React.createElement(Harness))
    await vi.waitFor(() => expect(state.current?.loading).toBe(false))
    gw.emit('event', { type: 'model_catalog.changed', payload: {} })
    state.current?.supersede()
    await new Promise(resolve => setImmediate(resolve))
    gw.emit('event', { type: 'model_catalog.changed', payload: {} })
    await new Promise(resolve => setImmediate(resolve))

    expect(applied).toEqual([['after-save']])
  })
})
