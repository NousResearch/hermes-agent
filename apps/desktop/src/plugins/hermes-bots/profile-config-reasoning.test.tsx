/**
 * The bot editor offers the reasoning level next to the model, and saves it.
 *
 * Before this, Edit → Model let a user pin a bot's provider and model but not how hard it
 * thinks: the profile's `agent.reasoning_effort` could only be changed by hand in config.yaml.
 * The level select must follow the picked model's `model.options` capabilities (hidden for a
 * model that cannot reason, only declared levels for one that declares them), stay hidden on
 * a gateway whose `profiles.describe` predates the field, and write through
 * `profiles.configure` only when the user changed it.
 */

import type * as HermesSdk from '@hermes/plugin-sdk'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { useState } from 'react'
import { afterEach, beforeAll, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { registerPluginLocales } from '@/i18n/plugin-i18n'

import { BOTS_LOCALES } from './i18n'
import { AdvancedProfileConfig, applyAdvancedConfig, emptyAdvancedState } from './profile-config'

// Radix calls these on open; jsdom doesn't implement them.
beforeAll(() => {
  Element.prototype.scrollIntoView = vi.fn()
  Element.prototype.hasPointerCapture = vi.fn(() => false)
  Element.prototype.releasePointerCapture = vi.fn()
})

const mocks = vi.hoisted(() => ({
  describe: {} as Record<string, unknown>,
  request: vi.fn()
}))

vi.mock('@hermes/plugin-sdk', async importOriginal => {
  const sdk = await importOriginal<typeof HermesSdk>()

  return {
    ...sdk,
    CapabilitiesView: undefined,
    ConnectorsTab: undefined,
    ToolsetConfigPanel: undefined,
    host: { ...sdk.host, request: mocks.request }
  }
})

const CATALOG = {
  providers: [
    {
      slug: 'cliproxy',
      name: 'CLI Proxy',
      models: ['gpt-6-sol', 'plain-model', 'two-level-model'],
      capabilities: {
        'gpt-6-sol': { reasoning: true },
        'plain-model': { reasoning: false },
        'two-level-model': { reasoning: true, reasoning_efforts: ['low', 'high'], can_disable_reasoning: false }
      }
    }
  ]
}

function answer(method: string) {
  if (method === 'profiles.describe') {
    return { soul: '', skills: [], toolsets: [], mcp_servers: [], ...mocks.describe }
  }

  if (method === 'model.options') {
    return CATALOG
  }

  return { applied: { reasoning_effort: true } }
}

const bot = { name: 'writer' }

function Editor() {
  const [state, setState] = useState(emptyAdvancedState)

  return (
    <>
      <AdvancedProfileConfig bot={bot} setState={setState} state={state} />
      <button onClick={() => void applyAdvancedConfig(bot, state)}>Persist fixture</button>
    </>
  )
}

let dispose: () => void = () => undefined

function mount(describe: Record<string, unknown>) {
  mocks.describe = describe
  mocks.request.mockImplementation(async (method: string) => answer(method))
  dispose = registerPluginLocales('hermes-bots', BOTS_LOCALES)

  return render(
    <I18nProvider configClient={null} initialLocale="en">
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <Editor />
      </QueryClientProvider>
    </I18nProvider>
  )
}

const reasoningSelect = () => screen.findByRole('combobox', { name: 'Reasoning' })
const configureCalls = () => mocks.request.mock.calls.filter(([method]) => method === 'profiles.configure')

afterEach(() => {
  cleanup()
  dispose()
  vi.clearAllMocks()
})

it('shows the profile level for a reasoning model and saves a new pick', async () => {
  mount({ model: { provider: 'cliproxy', default: 'gpt-6-sol' }, reasoning_effort: 'high' })

  const select = await reasoningSelect()
  expect(select.textContent).toContain('High')

  fireEvent.click(select)
  fireEvent.click(await screen.findByRole('option', { name: 'Max' }))
  fireEvent.click(screen.getByRole('button', { name: 'Persist fixture' }))

  await waitFor(() => expect(configureCalls()).toHaveLength(1))
  expect(configureCalls()[0][1]).toEqual({ name: 'writer', reasoning_effort: 'max' })
})

it('reads an unset level as the default and offers Off', async () => {
  mount({ model: { provider: 'cliproxy', default: 'gpt-6-sol' }, reasoning_effort: '' })

  const select = await reasoningSelect()
  expect(select.textContent).toContain('Medium')

  fireEvent.click(select)
  expect(await screen.findByRole('option', { name: 'Off' })).toBeTruthy()
})

it('offers only the levels a model declares', async () => {
  mount({ model: { provider: 'cliproxy', default: 'two-level-model' }, reasoning_effort: 'low' })

  fireEvent.click(await reasoningSelect())
  await screen.findByRole('option', { name: 'High' })

  expect(screen.getAllByRole('option').map(option => option.textContent)).toEqual(['Low', 'High'])
})

it('hides the level for a model that cannot reason', async () => {
  mount({ model: { provider: 'cliproxy', default: 'plain-model' }, reasoning_effort: 'high' })

  // The model dropdown paints from the same catalog read the level select gates on.
  expect(await screen.findByText('plain-model')).toBeTruthy()
  expect(screen.queryByRole('combobox', { name: 'Reasoning' })).toBeNull()
})

it('stays hidden, and never writes the level, on a gateway that does not report it', async () => {
  mount({ model: { provider: 'cliproxy', default: 'gpt-6-sol' } })

  expect(await screen.findByText('gpt-6-sol')).toBeTruthy()
  expect(screen.queryByRole('combobox', { name: 'Reasoning' })).toBeNull()

  fireEvent.click(screen.getByRole('button', { name: 'Persist fixture' }))
  await new Promise(resolve => setTimeout(resolve, 0))
  expect(configureCalls()).toHaveLength(0)
})
