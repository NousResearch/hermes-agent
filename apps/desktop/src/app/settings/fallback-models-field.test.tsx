import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import type * as Hermes from '@/hermes'
import { $customModels, withCustomModels } from '@/store/custom-models'
import { $visibleModels } from '@/store/model-visibility'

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
      { name: 'Anthropic', slug: 'anthropic', models: ['claude-test-fixture'] },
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

  it('offers the catalog models of a provider saved under its alias', async () => {
    getGlobalModelOptions.mockResolvedValue({
      providers: [{ name: 'Office', slug: 'custom:office', aliases: ['office'], models: ['office-1', 'office-2'] }]
    })

    renderField([{ provider: 'office', model: 'office-1' }])
    await waitFor(() => expect(screen.getByLabelText('Fallback 1 Provider').textContent).toBe('Office'))

    fireEvent.click(screen.getByLabelText('Fallback 1 Model'))

    expect(await screen.findByRole('option', { name: 'office-2' })).toBeTruthy()
  })

  it('remembers a custom model typed under an alias on the catalog row it resolves to', async () => {
    const office = { name: 'Office', slug: 'custom:office', aliases: ['office'], models: ['office-1', 'office-2'] }
    getGlobalModelOptions.mockResolvedValue({ providers: [office] })
    $customModels.set([])

    renderField([{ provider: 'office', model: 'office-1' }])
    await waitFor(() => expect(screen.getByLabelText('Fallback 1 Provider').textContent).toBe('Office'))

    fireEvent.click(screen.getByLabelText('Fallback 1 Model'))
    fireEvent.click(await screen.findByRole('option', { name: 'Custom model…' }))
    const input = screen.getByRole('textbox', { name: 'Fallback 1 Model' })
    fireEvent.change(input, { target: { value: 'office-new' } })
    fireEvent.blur(input)

    expect(withCustomModels([office], $customModels.get())[0]?.models).toContain('office-new')
    expect($visibleModels.get()?.has('custom:office::office-new')).toBe(true)
  })

  it('keeps a custom model being typed under an alias open when the catalog arrives', async () => {
    const office = { name: 'Office', slug: 'custom:office', aliases: ['office'], models: ['office-1', 'office-2'] }
    let loadCatalog = () => {}
    getGlobalModelOptions.mockReturnValue(new Promise(resolve => (loadCatalog = () => resolve({ providers: [office] }))))

    const onChange = renderField([{ provider: 'office', model: 'office-1' }])

    fireEvent.click(screen.getByLabelText('Fallback 1 Model'))
    fireEvent.click(await screen.findByRole('option', { name: 'Custom model…' }))
    fireEvent.change(screen.getByRole('textbox', { name: 'Fallback 1 Model' }), { target: { value: 'off' } })

    loadCatalog()
    await waitFor(() => expect(screen.getByLabelText('Fallback 1 Provider').textContent).toBe('Office'))

    expect(screen.getByRole('textbox', { name: 'Fallback 1 Model' })).toBeTruthy()
    expect(onChange.mock.calls.at(-1)?.[0]).toEqual([{ provider: 'office', model: 'off' }])
  })

  it('does not emit a row whose custom model is only spaces, and reports it incomplete', async () => {
    const onChange = vi.fn()
    const onIncompleteChange = vi.fn()
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

    render(
      <QueryClientProvider client={client}>
        <FallbackModelsField onChange={onChange} onIncompleteChange={onIncompleteChange} value={CHAIN} />
      </QueryClientProvider>
    )
    await screen.findByText('OpenAI Codex')

    fireEvent.click(screen.getByLabelText('Fallback 1 Model'))
    fireEvent.click(await screen.findByRole('option', { name: 'Custom model…' }))
    fireEvent.change(screen.getByRole('textbox', { name: 'Fallback 1 Model' }), { target: { value: '  ' } })

    expect(onChange.mock.calls.at(-1)?.[0]).toEqual([CHAIN[1]])
    expect(onIncompleteChange.mock.calls.at(-1)?.[0]).toBe(true)
  })

  it('removing a row emits the remaining entries with their routing keys intact', async () => {
    // #89184: a hand-written local-gateway chain carries base_url/api_key per
    // entry; the editor only owns provider/model and must not strip the rest.
    const routed = { provider: 'custom', model: 'glm-5.08', base_url: 'http://gw:8080/v1', api_key: '${GW_KEY}' }
    const onChange = await renderField([...CHAIN, routed])

    fireEvent.click(screen.getAllByLabelText('Remove')[0])

    expect(onChange.mock.calls.at(-1)?.[0]).toEqual([{ provider: 'openai-codex', model: 'gpt-5.4-mini' }, routed])
  })

  it('keeps same-provider routing but does not carry it across a provider switch', async () => {
    const routed = {
      ...CHAIN[0],
      api_mode: 'chat_completions',
      transport: 'chat_completions',
      base_url: 'https://fallback-fixture.invalid/v1',
      key_env: 'FALLBACK_FIXTURE_KEY',
      api_key_env: 'FALLBACK_FIXTURE_KEY',
      api_key: 'fixture-row-key',
      api: 'fixture-row-key',
      reasoning_echo: true
    }
    const onChange = renderField([routed, CHAIN[1]])

    await waitFor(() => expect(getGlobalModelOptions).toHaveBeenCalled())
    fireEvent.click(screen.getByLabelText('Fallback 1 Model'))
    fireEvent.click(await screen.findByRole('option', { name: 'gpt-5.4-mini' }))
    expect(onChange.mock.calls.at(-1)?.[0]).toEqual([{ ...routed, model: 'gpt-5.4-mini' }, CHAIN[1]])

    fireEvent.click(screen.getByLabelText('Fallback 1 Provider'))
    fireEvent.click(await screen.findByRole('option', { name: 'Anthropic' }))
    expect(onChange.mock.calls.at(-1)?.[0]).toEqual([CHAIN[1]])

    fireEvent.click(screen.getByLabelText('Fallback 1 Model'))
    fireEvent.click(await screen.findByRole('option', { name: 'claude-test-fixture' }))
    expect(onChange.mock.calls.at(-1)?.[0]).toEqual([{ provider: 'anthropic', model: 'claude-test-fixture' }, CHAIN[1]])
  })

  it('keeps hand-written routing when a row without a provider gets its first one', async () => {
    // A hand-written row that lacks `provider` has no previous endpoint to leave:
    // completing it in the editor keeps what the user wrote.
    const routed = { model: 'draft', base_url: 'https://fallback-fixture.invalid/v1', key_env: 'FALLBACK_FIXTURE_KEY' }
    const onChange = renderField([routed, CHAIN[1]])

    await waitFor(() => expect(getGlobalModelOptions).toHaveBeenCalled())
    fireEvent.click(screen.getByLabelText('Fallback 1 Provider'))
    fireEvent.click(await screen.findByRole('option', { name: 'Anthropic' }))
    fireEvent.click(screen.getByLabelText('Fallback 1 Model'))
    fireEvent.click(await screen.findByRole('option', { name: 'claude-test-fixture' }))

    expect(onChange.mock.calls.at(-1)?.[0]).toEqual([
      { ...routed, provider: 'anthropic', model: 'claude-test-fixture' },
      CHAIN[1]
    ])

    // The row now belongs to that provider, so the next switch leaves its endpoint behind.
    fireEvent.click(screen.getByLabelText('Fallback 1 Provider'))
    fireEvent.click(await screen.findByRole('option', { name: 'Nous' }))
    fireEvent.click(screen.getByLabelText('Fallback 1 Model'))
    fireEvent.click(await screen.findByRole('option', { name: 'hermes-4' }))
    expect(onChange.mock.calls.at(-1)?.[0]).toEqual([{ provider: 'nous', model: 'hermes-4' }, CHAIN[1]])
  })

  it('keeps routing when the same provider is picked again under its catalog name', async () => {
    // A row saved as `custom:<key>` (or in another letter case) names the catalog row `<key>`:
    // re-picking that row is not a switch to another provider.
    getGlobalModelOptions.mockResolvedValue({
      providers: [
        { name: 'Local Gateway', slug: 'gateway', aliases: ['custom:gateway'], models: ['gateway-fixture'] },
        { name: 'Nous', slug: 'nous', models: ['hermes-4'] }
      ]
    })

    const routing = { base_url: 'https://fallback-fixture.invalid/v1', key_env: 'FALLBACK_FIXTURE_KEY' }
    const onChange = renderField([
      { provider: 'custom:Gateway', model: 'gateway-fixture', ...routing },
      { provider: 'NOUS', model: 'hermes-4', ...routing }
    ])

    await waitFor(() => expect(getGlobalModelOptions).toHaveBeenCalled())

    for (const [row, providerName, modelName] of [
      [1, 'Local Gateway', 'gateway-fixture'],
      [2, 'Nous', 'hermes-4']
    ] as const) {
      fireEvent.click(screen.getByLabelText(`Fallback ${row} Provider`))
      fireEvent.click(await screen.findByRole('option', { name: providerName }))
      fireEvent.click(screen.getByLabelText(`Fallback ${row} Model`))
      fireEvent.click(await screen.findByRole('option', { name: modelName }))
    }

    expect(onChange.mock.calls.at(-1)?.[0]).toEqual([
      { provider: 'gateway', model: 'gateway-fixture', ...routing },
      { provider: 'nous', model: 'hermes-4', ...routing }
    ])
  })

  it('resets a row switched to another provider whose display name is the saved provider id', async () => {
    getGlobalModelOptions.mockResolvedValue({
      providers: [
        { name: 'OpenRouter', slug: 'openrouter', models: ['openrouter-fixture'] },
        { name: 'openrouter', slug: 'or-proxy', models: ['proxy-fixture'] }
      ]
    })

    const onChange = renderField([
      { provider: 'openrouter', model: 'openrouter-fixture', base_url: 'https://fallback-fixture.invalid/v1' }
    ])

    await waitFor(() => expect(getGlobalModelOptions).toHaveBeenCalled())
    fireEvent.click(screen.getByLabelText('Fallback 1 Provider'))
    fireEvent.click(await screen.findByRole('option', { name: 'openrouter' }))
    fireEvent.click(screen.getByLabelText('Fallback 1 Model'))
    fireEvent.click(await screen.findByRole('option', { name: 'proxy-fixture' }))

    expect(onChange.mock.calls.at(-1)?.[0]).toEqual([{ provider: 'or-proxy', model: 'proxy-fixture' }])
  })

  it('keeps routing when a row saved under an unlisted name is given the provider of its own endpoint', async () => {
    // `hermes fallback add` saves a keyless endpoint as bare `custom` plus `base_url`, and a
    // provider grouped into another's catalog row has no name of its own there. The endpoint
    // on the row identifies the provider: picking the row that serves it is not a switch.
    getGlobalModelOptions.mockResolvedValue({
      providers: [
        { name: 'Custom', slug: 'custom', api_url: 'https://main-fixture.invalid/v1', models: ['main-fixture'] },
        { name: 'Box', slug: 'custom:box', api_url: 'https://box-fixture.invalid/v1/', models: ['box-fixture'] },
        { name: 'Other', slug: 'other', api_url: 'https://other-fixture.invalid/v1', models: ['other-fixture'] }
      ]
    })

    const bare = { base_url: 'https://Box-fixture.invalid/v1', key_env: 'FALLBACK_FIXTURE_KEY', api_mode: 'chat' }
    const grouped = { base_url: 'https://box-fixture.invalid/v1', key_env: 'FALLBACK_FIXTURE_KEY' }

    const onChange = renderField([
      { provider: 'custom', model: 'box-fixture', ...bare },
      { provider: 'custom:box_b', model: 'box-fixture', ...grouped },
      { provider: 'custom', model: 'box-fixture', ...bare },
      { provider: 'custom:box_b', model: 'box-fixture', ...grouped }
    ])

    await waitFor(() => expect(getGlobalModelOptions).toHaveBeenCalled())

    for (const [row, providerName, modelName] of [
      [1, 'Box', 'box-fixture'],
      [2, 'Box', 'box-fixture'],
      [3, 'Other', 'other-fixture'],
      [4, 'Other', 'other-fixture']
    ] as const) {
      fireEvent.click(screen.getByLabelText(`Fallback ${row} Provider`))
      fireEvent.click(await screen.findByRole('option', { name: providerName }))
      fireEvent.click(screen.getByLabelText(`Fallback ${row} Model`))
      fireEvent.click(await screen.findByRole('option', { name: modelName }))
    }

    expect(onChange.mock.calls.at(-1)?.[0]).toEqual([
      { provider: 'custom:box', model: 'box-fixture', ...bare },
      { provider: 'custom:box', model: 'box-fixture', ...grouped },
      { provider: 'other', model: 'other-fixture' },
      { provider: 'other', model: 'other-fixture' }
    ])
  })

  it('resets a row moved between two catalog providers that share one endpoint', async () => {
    // Both names are listed, so this is a pick of another provider: its key and protocol
    // overrides were written for the first one.
    getGlobalModelOptions.mockResolvedValue({
      providers: [
        { name: 'Box A', slug: 'box-a', api_url: 'https://box-fixture.invalid/v1', models: ['a-fixture'] },
        { name: 'Box B', slug: 'box-b', api_url: 'https://box-fixture.invalid/v1', models: ['b-fixture'] }
      ]
    })

    const onChange = renderField([
      { provider: 'box-a', model: 'a-fixture', base_url: 'https://box-fixture.invalid/v1', key_env: 'BOX_A_KEY' }
    ])

    await waitFor(() => expect(getGlobalModelOptions).toHaveBeenCalled())
    fireEvent.click(screen.getByLabelText('Fallback 1 Provider'))
    fireEvent.click(await screen.findByRole('option', { name: 'Box B' }))
    fireEvent.click(screen.getByLabelText('Fallback 1 Model'))
    fireEvent.click(await screen.findByRole('option', { name: 'b-fixture' }))

    expect(onChange.mock.calls.at(-1)?.[0]).toEqual([{ provider: 'box-b', model: 'b-fixture' }])
  })

  it('resets a row saved under an unlisted name when two catalog providers serve its endpoint', async () => {
    // The endpoint identifies the row's provider only when one catalog row serves it. With two,
    // the key and protocol on the row may belong to either, so a pick resets them.
    getGlobalModelOptions.mockResolvedValue({
      providers: [
        { name: 'Tenant A', slug: 'tenant-a', api_url: 'https://box-fixture.invalid/v1', models: ['a-fixture'] },
        { name: 'Tenant B', slug: 'tenant-b', api_url: 'https://box-fixture.invalid/v1/', models: ['b-fixture'] }
      ]
    })

    const routing = { base_url: 'https://box-fixture.invalid/v1', key_env: 'TENANT_A_KEY', api_mode: 'chat' }

    const onChange = renderField([
      { provider: 'custom', model: 'a-fixture', ...routing },
      { provider: 'custom:unlisted', model: 'a-fixture', ...routing }
    ])

    await waitFor(() => expect(getGlobalModelOptions).toHaveBeenCalled())

    for (const row of [1, 2]) {
      fireEvent.click(screen.getByLabelText(`Fallback ${row} Provider`))
      fireEvent.click(await screen.findByRole('option', { name: 'Tenant B' }))
      fireEvent.click(screen.getByLabelText(`Fallback ${row} Model`))
      fireEvent.click(await screen.findByRole('option', { name: 'b-fixture' }))
    }

    expect(onChange.mock.calls.at(-1)?.[0]).toEqual([
      { provider: 'tenant-b', model: 'b-fixture' },
      { provider: 'tenant-b', model: 'b-fixture' }
    ])
  })

  it('keeps routing when a provider pick is undone before a model is chosen', async () => {
    // A pick of another provider is only a draft until a model completes it: going back to the
    // row's own provider, also after the row was moved, saves the row as it was.
    const routed = {
      provider: 'nous',
      model: 'hermes-4',
      base_url: 'https://fallback-fixture.invalid/v1',
      key_env: 'FALLBACK_FIXTURE_KEY',
      api_mode: 'chat'
    }

    const onChange = renderField([routed, CHAIN[1]])

    await waitFor(() => expect(getGlobalModelOptions).toHaveBeenCalled())
    fireEvent.click(screen.getByLabelText('Fallback 1 Provider'))
    fireEvent.click(await screen.findByRole('option', { name: 'Anthropic' }))
    expect(onChange.mock.calls.at(-1)?.[0]).toEqual([CHAIN[1]])

    fireEvent.click(screen.getByRole('button', { name: 'Move fallback 1 down' }))
    fireEvent.click(screen.getByLabelText('Fallback 2 Provider'))
    fireEvent.click(await screen.findByRole('option', { name: 'Nous' }))
    fireEvent.click(screen.getByLabelText('Fallback 2 Model'))
    fireEvent.click(await screen.findByRole('option', { name: 'hermes-4' }))
    expect(onChange.mock.calls.at(-1)?.[0]).toEqual([CHAIN[1], routed])

    // A completed switch still resets, and going back afterwards starts from the clean row.
    fireEvent.click(screen.getByLabelText('Fallback 2 Provider'))
    fireEvent.click(await screen.findByRole('option', { name: 'GitHub Copilot' }))
    fireEvent.click(screen.getByLabelText('Fallback 2 Provider'))
    fireEvent.click(await screen.findByRole('option', { name: 'Anthropic' }))
    fireEvent.click(screen.getByLabelText('Fallback 2 Model'))
    fireEvent.click(await screen.findByRole('option', { name: 'claude-test-fixture' }))
    expect(onChange.mock.calls.at(-1)?.[0]).toEqual([CHAIN[1], { provider: 'anthropic', model: 'claude-test-fixture' }])

    fireEvent.click(screen.getByLabelText('Fallback 2 Provider'))
    fireEvent.click(await screen.findByRole('option', { name: 'Nous' }))
    fireEvent.click(screen.getByLabelText('Fallback 2 Model'))
    fireEvent.click(await screen.findByRole('option', { name: 'hermes-4' }))
    expect(onChange.mock.calls.at(-1)?.[0]).toEqual([CHAIN[1], { provider: 'nous', model: 'hermes-4' }])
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
