// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { createRef } from 'react'
import { MemoryRouter, useLocation } from 'react-router'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import type * as Hermes from '@/hermes'
import { $shellChoice } from '@/store/shell-variant'
import type { ConfigFieldSchema, HermesConfigRecord } from '@/types/hermes'

import { CONFIG_SUBPAGES } from './config-subpages'

beforeAll(() => {
  Element.prototype.scrollIntoView = vi.fn()
  Element.prototype.hasPointerCapture = vi.fn(() => false)
  Element.prototype.releasePointerCapture = vi.fn()
})

const configRecord: HermesConfigRecord = {
  agent: { reasoning_effort: 'medium' },
  delegation: { model: 'claude-haiku-4-5', provider: 'anthropic' },
  fallback_providers: [
    { model: 'claude-sonnet-4-6', provider: 'anthropic' },
    { model: 'gpt-5.4', provider: 'openai' }
  ],
  model: { default: 'google/gemini-4-neon', provider: 'nous' },
  model_context_length: 0
}

const schemaFields: Record<string, ConfigFieldSchema> = {
  fallback_providers: { description: 'Backup provider and model pairs', type: 'list' },
  model_context_length: {
    description: 'Overrides the detected context window of the main chat model only (tokens).',
    type: 'number'
  }
}

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<typeof Hermes>()),
  getAuxiliaryModels: vi.fn(async () => ({
    main: { model: 'google/gemini-4-neon', provider: 'nous' },
    tasks: [
      { key: 'vision', model: '', provider: 'auto', task: 'vision' },
      { key: 'compression', model: '', provider: 'auto', task: 'compression' }
    ]
  })),
  getElevenLabsVoices: vi.fn(async () => ({ available: false })),
  getGlobalModelInfo: vi.fn(async () => ({ model: 'google/gemini-4-neon', provider: 'nous' })),
  getGlobalModelOptions: vi.fn(async () => ({
    providers: [
      { authenticated: true, models: ['google/gemini-4-neon'], name: 'Nous Portal', slug: 'nous' },
      { authenticated: true, models: ['claude-sonnet-4-6'], name: 'Anthropic', slug: 'anthropic' },
      { authenticated: true, models: ['gpt-5.4'], name: 'OpenAI', slug: 'openai' }
    ]
  })),
  getHermesConfigRecord: vi.fn(async () => structuredClone(configRecord)),
  getHermesConfigSchema: vi.fn(async () => ({ fields: schemaFields })),
  getMoaModels: vi.fn(async () => ({ active_preset: '', default_preset: 'default', presets: {} })),
  saveHermesConfig: vi.fn(async () => ({ ok: true }))
}))

vi.mock('../hooks/use-on-profile-switch', () => ({ useOnProfileSwitch: () => {} }))

const { ConfigSettings } = await import('./config-settings')

function LocationProbe() {
  const { pathname, search } = useLocation()

  return <output data-testid="location">{`${pathname}${search}`}</output>
}

beforeEach(() => {
  $shellChoice.set(true)
})

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
  vi.clearAllMocks()
})

describe('Unified Settings › Models page (HADESK-623)', () => {
  it('merges fallback_providers into main so Settings search has no duplicate Fallback models subpage', () => {
    expect(CONFIG_SUBPAGES.model.map(page => page.id)).toEqual(['main', 'auxiliary', 'delegation', 'moa'])
  })

  it('renders Main model, Fallback models with live count, Defaults with context window, and More model settings links', async () => {
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

    render(
      <QueryClientProvider client={client}>
        <MemoryRouter initialEntries={['/settings?tab=config:model&page=main']}>
          <ConfigSettings activeSectionId="model" importInputRef={createRef()} subpage="main" />
          <LocationProbe />
        </MemoryRouter>
      </QueryClientProvider>
    )

    expect(await screen.findByText('2 configured')).toBeTruthy()
    expect(screen.getByText('Main model')).toBeTruthy()
    expect(screen.getByText('Fallback models')).toBeTruthy()
    expect(screen.getByText('Defaults')).toBeTruthy()
    expect(screen.getByText('Reasoning')).toBeTruthy()
    expect(globalThis.document.getElementById('setting-field-model_context_length')).toBeTruthy()
    expect(screen.getByText('More model settings')).toBeTruthy()

    // Subagents, Auxiliary models, and Mixture of Agents are directly reachable from Models.
    const auxBtn = screen.getByRole('button', { name: /Auxiliary models/ })
    const delegationBtn = screen.getByRole('button', { name: /Subagents/ })
    const moaBtn = screen.getByRole('button', { name: /Mixture of Agents/ })

    expect(auxBtn.textContent).toContain('Auto')
    expect(delegationBtn.textContent).toContain('claude-haiku-4-5')
    expect(moaBtn.textContent).toContain('Off')

    fireEvent.click(delegationBtn)
    await waitFor(() => expect(screen.getByTestId('location').textContent).toContain('page=delegation'))
  })

  it('surfaces sibling subpage tabs on redesigned global config sections beyond Advanced', async () => {
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

    render(
      <QueryClientProvider client={client}>
        <MemoryRouter initialEntries={['/settings?tab=config:chat&page=behavior']}>
          <ConfigSettings activeSectionId="chat" importInputRef={createRef()} subpage="behavior" />
          <LocationProbe />
        </MemoryRouter>
      </QueryClientProvider>
    )

    const attachmentsTab = await screen.findByRole('tab', { name: 'Attachments' })
    fireEvent.click(attachmentsTab)
    await waitFor(() => expect(screen.getByTestId('location').textContent).toContain('page=attachments'))
  })
})
