import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import type * as Hermes from '@/hermes'

// Radix Select calls scrollIntoView / pointer-capture APIs jsdom lacks.
beforeAll(() => {
  Element.prototype.scrollIntoView = vi.fn()
  Element.prototype.hasPointerCapture = vi.fn(() => false)
  Element.prototype.releasePointerCapture = vi.fn()
})

const getGlobalModelOptions = vi.fn()

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<typeof Hermes>()),
  getGlobalModelOptions: () => getGlobalModelOptions()
}))

// Load once at module scope so no test's 15s budget pays the heavy transform
// + import (the first-test timeout flake under CI load).
const { FallbackModelsField } = await import('./fallback-models-field')

beforeEach(() => {
  getGlobalModelOptions.mockResolvedValue({
    providers: [
      { name: 'GitHub Copilot', slug: 'copilot', models: ['gpt-5-mini', 'gpt-5.4-mini'] },
      { name: 'OpenAI Codex', slug: 'openai-codex', models: ['gpt-5.4-mini'] },
      { name: 'Nous', slug: 'nous', models: ['hermes-4'] }
    ]
  })
})

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
})

function renderField(value: unknown, onChange = vi.fn()) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

  render(
    <QueryClientProvider client={client}>
      <FallbackModelsField onChange={onChange} value={value} />
    </QueryClientProvider>
  )

  return onChange
}

function renderFieldWithRerender(value: unknown, onChange = vi.fn()) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

  const view = render(
    <QueryClientProvider client={client}>
      <FallbackModelsField onChange={onChange} value={value} />
    </QueryClientProvider>
  )

  return (next: unknown) =>
    view.rerender(
      <QueryClientProvider client={client}>
        <FallbackModelsField onChange={onChange} value={next} />
      </QueryClientProvider>
    )
}

const CHAIN = [
  { provider: 'copilot', model: 'gpt-5-mini' },
  { provider: 'openai-codex', model: 'gpt-5.4-mini' }
]

describe('FallbackModelsField', () => {
  it('renders each {provider, model} entry as its own row (never "[object Object]")', async () => {
    await renderField(CHAIN)

    // One Remove control per entry proves the object list became rows — the old
    // generic `list` input stringified the array to "[object Object]".
    expect(screen.getAllByLabelText('Remove')).toHaveLength(2)
    expect(screen.getByText('Add fallback')).toBeTruthy()
    expect(screen.queryByText(/\[object Object\]/)).toBeNull()
    await waitFor(() => expect(getGlobalModelOptions).toHaveBeenCalled())
  })

  it('shows a saved provider the catalog lacks, and a model change keeps its endpoint and key', async () => {
    // An inline `custom` endpoint kept out of the pickers is still a working fallback.
    const inline = {
      provider: 'custom',
      model: 'backup-1',
      base_url: 'https://backup.example/v1',
      key_env: 'BACKUP_API_KEY',
      api_mode: 'chat_completions'
    }

    const onChange = renderField([inline, CHAIN[1]])
    // The second row's name comes from the catalog, so it has loaded.
    await screen.findByText('OpenAI Codex')

    expect(screen.getByRole('combobox', { name: 'Fallback 1 Provider' }).textContent).toBe('custom')

    fireEvent.click(screen.getByRole('combobox', { name: 'Fallback 1 Model' }))
    fireEvent.click(await screen.findByRole('option', { name: 'Custom model…' }))
    fireEvent.change(screen.getByRole('textbox', { name: 'Fallback 1 Model' }), { target: { value: 'backup-2' } })

    expect(onChange.mock.calls.at(-1)?.[0]).toEqual([{ ...inline, model: 'backup-2' }, CHAIN[1]])
  })

  it('removing a row emits the remaining entries with their routing keys intact', async () => {
    // #89184: a hand-written local-gateway chain carries base_url/api_key per
    // entry; the editor only owns provider/model and must not strip the rest.
    const routed = { provider: 'custom', model: 'glm-5.08', base_url: 'http://gw:8080/v1', api_key: '${GW_KEY}' }
    const onChange = await renderField([...CHAIN, routed])

    fireEvent.click(screen.getAllByLabelText('Remove')[0])

    expect(onChange.mock.calls.at(-1)?.[0]).toEqual([{ provider: 'openai-codex', model: 'gpt-5.4-mini' }, routed])
  })

  it('adding a blank row does not persist a partial entry', async () => {
    const onChange = await renderField(CHAIN)

    fireEvent.click(screen.getByText('Add fallback'))

    // The new empty row stays in the UI but only complete pairs are emitted.
    expect(onChange.mock.calls.at(-1)?.[0]).toEqual(CHAIN)
    expect(screen.getAllByLabelText('Remove')).toHaveLength(3)
  })

  it('resyncs rows when persisted config changes', async () => {
    const rerender = await renderFieldWithRerender(CHAIN)
    expect(screen.getAllByLabelText('Remove')).toHaveLength(2)

    rerender([{ provider: 'nous', model: 'hermes-4' }])

    await waitFor(() => expect(screen.getAllByLabelText('Remove')).toHaveLength(1))
  })

  it('keeps a draft row visible after autosave re-renders the same persisted chain', async () => {
    const onChange = vi.fn()
    const rerender = await renderFieldWithRerender([], onChange)

    fireEvent.click(screen.getByText('Add fallback'))

    expect(onChange.mock.calls.at(-1)?.[0]).toEqual([])
    expect(screen.getAllByLabelText('Remove')).toHaveLength(1)

    // Parent autosave echo — same complete chain, new array identity.
    rerender([])

    await waitFor(() => expect(screen.getAllByLabelText('Remove')).toHaveLength(1))
  })

  it('reorders rows via stacked up/down buttons and disables boundary controls', async () => {
    const onChange = await renderField(CHAIN)
    const up1 = screen.getByRole('button', { name: 'Move fallback 1 up' }) as HTMLButtonElement
    const down1 = screen.getByRole('button', { name: 'Move fallback 1 down' }) as HTMLButtonElement
    const up2 = screen.getByRole('button', { name: 'Move fallback 2 up' }) as HTMLButtonElement
    const down2 = screen.getByRole('button', { name: 'Move fallback 2 down' }) as HTMLButtonElement

    expect(up1.disabled).toBe(true)
    expect(down1.disabled).toBe(false)
    expect(up2.disabled).toBe(false)
    expect(down2.disabled).toBe(true)

    fireEvent.click(up2)
    expect(onChange.mock.calls.at(-1)?.[0]).toEqual([CHAIN[1], CHAIN[0]])
    // Stable row keys move the original row 1 DOM node into slot 2 (now disabled for down).
    expect(down1.disabled).toBe(true)

    fireEvent.click(screen.getByRole('button', { name: 'Move fallback 1 down' }))
    expect(onChange.mock.calls.at(-1)?.[0]).toEqual(CHAIN)
  })
})
