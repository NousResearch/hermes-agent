import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeAll, beforeEach, expect, it, vi } from 'vitest'

import { DropdownMenu, DropdownMenuContent } from '@/components/ui/dropdown-menu'
import { $localModelsEnabled } from '@/store/local-models-flag'
import { setFullModelNamesFromConfig } from '@/store/model-name-display'
import { $visibleModels } from '@/store/model-visibility'

import { ModelCatalogMenu, type ModelMenuController } from './model-catalog-menu'

// Radix calls these on open; jsdom doesn't implement them.
beforeAll(() => {
  Element.prototype.scrollIntoView = vi.fn()
  Element.prototype.hasPointerCapture = vi.fn(() => false)
  Element.prototype.releasePointerCapture = vi.fn()
})

const getGlobalModelOptions = vi.fn()

vi.mock('@/hermes', () => ({
  getGlobalModelOptions: (...args: unknown[]) => getGlobalModelOptions(...args),
  getLocalModelsJobs: vi.fn(async () => ({ jobs: [] })),
  getLocalModelsStatus: vi.fn().mockResolvedValue({ loading: {} }),
  setApiRequestProfile: vi.fn()
}))

beforeEach(() => {
  $visibleModels.set(null)
  $localModelsEnabled.set(false)
  getGlobalModelOptions.mockResolvedValue({
    providers: [{ models: ['qwen3.8-flash', 'gpt-5.1'], name: 'OpenRouter', slug: 'openrouter' }]
  })
})

afterEach(() => {
  cleanup()
  setFullModelNamesFromConfig(false)
  vi.clearAllMocks()
})

it('shows distinct raw IDs when enabled and keeps matching raw routes in either mode', async () => {
  const [first, second] = ['lab-east/claude-max', 'lab/east/claude-max']
  getGlobalModelOptions.mockResolvedValue({
    providers: [{ models: [first, second], name: 'Custom', slug: 'custom' }]
  })
  renderMenu()
  expect(await screen.findAllByText('Max', { exact: true })).toHaveLength(2)

  act(() => setFullModelNamesFromConfig(true))
  expect(screen.getByText(first, { exact: true })).toBeTruthy()
  expect(screen.getByText(second, { exact: true })).toBeTruthy()

  fireEvent.change(screen.getByRole('textbox', { name: 'Search models' }), {
    target: { value: first }
  })
  expect(await screen.findByText(first, { selector: 'mark' })).toBeTruthy()
  expect(screen.queryByText(second, { exact: true })).toBeNull()

  act(() => setFullModelNamesFromConfig(false))
  expect(screen.getAllByText('Max', { exact: true })).toHaveLength(1)
})

function renderMenu() {
  const controller: ModelMenuController = {
    applyPreset: vi.fn(),
    current: { effort: '', fast: false, model: '', provider: '' },
    presetFor: () => ({}),
    select: vi.fn(async () => true),
    setOptions: vi.fn()
  }

  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

  render(
    <QueryClientProvider client={client}>
      <DropdownMenu open>
        <DropdownMenuContent>
          <ModelCatalogMenu controller={controller} />
        </DropdownMenuContent>
      </DropdownMenu>
    </QueryClientProvider>
  )
}

it('matches and highlights separator-equivalent queries without revealing unrelated models', async () => {
  renderMenu()
  await screen.findByText('Qwen3.8')

  // The `-flash` suffix renders as the row's variant tag, so an id-style
  // query still finds the row through the id fold even though the label no
  // longer spells the word — nothing is marked, the row stays visible.
  fireEvent.change(screen.getByRole('textbox', { name: 'Search models' }), { target: { value: 'qwen3.8-flash' } })
  await vi.waitFor(() => {
    expect(screen.getByText('Qwen3.8')).toBeDefined()
    expect(screen.queryByText(/GPT-5\.1/i)).toBeNull()
  })

  // A separator-folded query highlights the name span itself.
  fireEvent.change(screen.getByRole('textbox', { name: 'Search models' }), { target: { value: 'qwen3 8' } })
  await vi.waitFor(() => {
    expect(screen.getByText('Qwen3.8', { selector: 'mark' })).not.toBeNull()
    expect(screen.queryByText(/GPT-5\.1/i)).toBeNull()
  })
})

it('words a no-match search as a custom model id, and offers none for text that cannot be one', async () => {
  renderMenu()
  await screen.findByText('Qwen3.8')
  const search = screen.getByRole('textbox', { name: 'Search models' })

  fireEvent.change(search, { target: { value: 'acme/model-x' } })
  expect(
    await screen.findByRole('menuitem', { name: 'Use “acme/model-x” as a custom model on OpenRouter' })
  ).toBeTruthy()

  for (const text of ['สวัสดี', '!!!']) {
    fireEvent.change(search, { target: { value: text } })
    await vi.waitFor(() => expect(screen.queryByText(/OpenRouter/)).toBeNull())
  }
})
