import { PassThrough } from 'stream'

import { renderSync } from '@hermes/ink'
import React from 'react'
import { afterEach, expect, it, onTestFinished, vi } from 'vitest'

import { patchUiState } from '../app/uiStore.js'
import { ModelPicker } from '../components/modelPicker.js'
import { GatewayClient } from '../gatewayClient.js'
import { DEFAULT_THEME } from '../theme.js'

// Before a pick, the model step says what moving to the cursor's model re-reads uncached: read from
// the last session.usage frame and the catalog already loaded (the only request is model.options).

const catalog = {
  model: 'route-a',
  providers: [
    {
      name: 'Custom endpoint',
      slug: 'custom',
      models: ['route-a', 'route-b', 'route-c'],
      pricing: { 'route-c': { input: '$3.00', output: '$15.00', free: false } }
    }
  ]
}

function mount() {
  const stream = () => Object.assign(new PassThrough(), { columns: 100, isTTY: false, rows: 30 })
  const stdin = Object.assign(stream(), { isTTY: true, ref: vi.fn(), setRawMode: vi.fn(), unref: vi.fn() })
  const stdout = stream()
  const frames: string[] = []
  stdout.on('data', chunk => frames.push(chunk.toString()))
  const gw = new GatewayClient()
  const request = vi.spyOn(gw, 'request').mockResolvedValue(catalog)
  const ink = renderSync(
    React.createElement(ModelPicker, { gw, onCancel: vi.fn(), onSelect: vi.fn(), sessionId: 'sid', t: DEFAULT_THEME }),
    {
      patchConsole: false,
      stderr: stream() as unknown as NodeJS.WriteStream,
      stdin: stdin as unknown as NodeJS.ReadStream,
      stdout: stdout as unknown as NodeJS.WriteStream
    }
  )

  onTestFinished(() => {
    ink.unmount()
    ink.cleanup()
  })

  const text = () => frames.join('')

  return { request, stdin, text, waitForText: (needle: string) => vi.waitFor(() => expect(text()).toContain(needle)) }
}

const usage = (model: string, extra: object = {}) =>
  patchUiState(state => ({
    ...state,
    usage: { ...state.usage, context_source: 'provider_usage', context_used: 4096, model, ...extra }
  }))

afterEach(() => usage('', { context_used: 0 }))

it('shows the re-read before the pick, priced only when the cursor model lists a rate', async () => {
  usage('route-a')
  const { request, stdin, text, waitForText } = mount()
  await waitForText('Custom endpoint')
  stdin.write('\r')
  await waitForText('route-b')
  stdin.write('\u001B[B') // cursor to route-b (unpriced)
  await waitForText('switching to route-b re-reads ~4,096 tokens of context uncached')
  stdin.write('\u001B[B') // route-c lists $3.00/Mtok input
  await waitForText('switching to route-c re-reads ~4,096 tokens of context uncached (~$0.01)')
  expect(text()).not.toContain('route-b re-reads ~4,096 tokens of context uncached (')
  expect(request.mock.calls.map(([method]) => method)).toEqual(['model.options'])
})

it('says nothing once the measurement is stale (another route, or a compacted estimate)', async () => {
  usage('route-z')
  const { stdin, text, waitForText } = mount()
  await waitForText('Custom endpoint')
  stdin.write('\r')
  await waitForText('route-b')
  stdin.write('\u001B[B')
  await new Promise(resolve => setTimeout(resolve, 300))
  expect(text()).not.toContain('re-reads')
  usage('route-a', { context_estimated: true, context_source: 'compacted' })
  await new Promise(resolve => setTimeout(resolve, 300))
  expect(text()).not.toContain('re-reads')
})
