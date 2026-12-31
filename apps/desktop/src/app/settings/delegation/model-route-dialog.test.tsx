import type { ModelOptionProvider } from '@hermes/shared'
import { QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { DelegationModelRoute } from '@/api/delegation'
import type { HermesApiRequest } from '@/global'
import { queryClient } from '@/lib/query-client'
import { $customModels, withCustomModels } from '@/store/custom-models'
import { $visibleModels } from '@/store/model-visibility'
import { stubMenuDomApis, stubResizeObserver } from '@/test/jsdom'

import { ModelRouteDialog } from './model-route-dialog'

// The owner's catalog as /api/model/options reports it: Daybreak listed for gpt-6-sol only.
const CATALOG = {
  providers: [
    {
      slug: 'openai-codex',
      name: 'OpenAI Codex',
      models: ['gpt-6-sol', 'gpt-6.1-sol', 'gpt-6.2-sol', 'gpt-6.2-sol-900k', 'gpt-6.2-sol-fast'],
      capabilities: {
        'gpt-6-sol': { fast: true, reasoning: true, daybreak: true },
        'gpt-6.1-sol': { fast: true, reasoning: true },
        'gpt-6.2-sol': { fast: true, reasoning: true },
        'gpt-6.2-sol-900k': { fast: true, reasoning: true, context_window: 872_000 }
      }
    }
  ]
}

let activeProviders: readonly ModelOptionProvider[] = CATALOG.providers
let catalogFetches = 0

beforeEach(() => {
  stubMenuDomApis()
  stubResizeObserver()
  queryClient.clear()
  activeProviders = CATALOG.providers
  catalogFetches = 0
  window.hermesDesktop = {
    ...window.hermesDesktop,
    api: async (request: HermesApiRequest) => {
      if (request.path.startsWith('/api/model/options')) {
        catalogFetches += 1

        return { providers: structuredClone(activeProviders) }
      }

      throw new Error('404: Not Found')
    }
  } as typeof window.hermesDesktop
})

afterEach(cleanup)

function mount(route: DelegationModelRoute, routeKeys: readonly string[] = ['daybreak']) {
  const onSave = vi.fn(async (_route: DelegationModelRoute) => true)

  render(
    <QueryClientProvider client={queryClient}>
      <ModelRouteDialog
        onClose={() => {}}
        onSave={onSave}
        route={route}
        routeKeys={routeKeys}
        scope="work"
        taken={[]}
      />
    </QueryClientProvider>
  )

  return onSave
}

const daybreakField = () => screen.queryByRole('combobox', { name: /Daybreak/ })

describe('model route dialog: Daybreak', () => {
  it('offers Daybreak only for a model the catalog lists it for, and saves the opt-in', async () => {
    const onSave = mount({ name: 'daybreak', description: 'Sol', provider: 'openai-codex', model: 'gpt-6-sol' })

    await waitFor(() => expect(daybreakField()).not.toBeNull())
    expect(screen.getByText('OpenAI trusted access with reduced guardrails, for this route only.')).toBeTruthy()

    fireEvent.click(daybreakField()!)
    fireEvent.click(await screen.findByRole('option', { name: 'On' }))
    fireEvent.click(screen.getByRole('button', { name: 'Save route' }))

    await waitFor(() => expect(onSave).toHaveBeenCalledTimes(1))
    expect(onSave.mock.calls[0][0]).toMatchObject({ model: 'gpt-6-sol', daybreak: true })
  })

  it('shows no Daybreak control on a model the catalog does not list', async () => {
    mount({ name: 'sol', description: 'Sol', provider: 'openai-codex', model: 'gpt-6.1-sol' })

    await screen.findByText('OpenAI Codex')
    expect(daybreakField()).toBeNull()
  })

  it('shows no Daybreak control when the installed plugin does not declare it, even on a listed model', async () => {
    mount({ name: 'daybreak', description: 'Sol', provider: 'openai-codex', model: 'gpt-6-sol' }, [])

    await screen.findByText('OpenAI Codex')
    expect(daybreakField()).toBeNull()
  })

  it('keeps a stored opt-in the plugin cannot run visible with a warning, so it can be turned off', async () => {
    mount({ name: 'old', description: 'Sol', provider: 'openai-codex', model: 'gpt-6-sol', daybreak: true }, [])

    await screen.findByText(/does not run Daybreak routes yet/)
    expect(daybreakField()).not.toBeNull()
  })

  it('keeps a stored opt-in visible with a warning when its model is not listed, so it can be turned off', async () => {
    const onSave = mount({
      name: 'old',
      description: 'Sol',
      provider: 'openai-codex',
      model: 'gpt-6.1-sol',
      daybreak: true
    })

    await screen.findByText(/not listed for Daybreak on your account/)
    fireEvent.click(daybreakField()!)
    fireEvent.click(await screen.findByRole('option', { name: 'Off' }))
    fireEvent.click(screen.getByRole('button', { name: 'Save route' }))

    await waitFor(() => expect(onSave).toHaveBeenCalledTimes(1))
    expect('daybreak' in onSave.mock.calls[0][0]).toBe(false)
  })

  it.each([
    ['a route that follows an alias', { model_alias: 'lab' }],
    ['a route whose model is not listed', { provider: 'openai-codex', model: 'gpt-6.1-sol' }]
  ])('keeps the control of a stored opt-in after it is turned off, on %s', async (_label, target) => {
    const onSave = mount({ name: 'old', description: 'Sol', daybreak: true, ...target })

    await waitFor(() => expect(daybreakField()).not.toBeNull())
    fireEvent.click(daybreakField()!)
    fireEvent.click(await screen.findByRole('option', { name: 'Off' }))
    await waitFor(() => expect(daybreakField()?.textContent).toBe('Off'))

    fireEvent.click(daybreakField()!)
    fireEvent.click(await screen.findByRole('option', { name: 'On' }))
    fireEvent.click(screen.getByRole('button', { name: 'Save route' }))

    await waitFor(() => expect(onSave).toHaveBeenCalledTimes(1))
    expect(onSave.mock.calls[0][0]).toMatchObject({ daybreak: true })
  })
})

describe('model route dialog: model alias', () => {
  it('saves an edit of a route that follows a model alias without asking for a provider or model', async () => {
    const onSave = mount({ name: 'coder', description: 'Code', model_alias: 'lab' })

    await screen.findByText('model alias lab')
    fireEvent.change(screen.getByLabelText('When to use it'), { target: { value: 'Writes code' } })
    fireEvent.click(screen.getByRole('button', { name: 'Save route' }))

    await waitFor(() => expect(onSave).toHaveBeenCalledTimes(1))
    expect(onSave.mock.calls[0][0]).toEqual({
      name: 'coder',
      original_name: 'coder',
      description: 'Writes code',
      model_alias: 'lab'
    })
  })
})

const contextField = () => screen.queryByRole('combobox', { name: /Context/ })
const modelField = () => screen.getByRole('combobox', { name: 'Model' })

// The main picker's collapse + toggle, in the route editor: `X-900k` is not its own
// Model row; a model with that sibling gets a Context choice that stores the sibling id.
describe('model route dialog: Context', () => {
  it('shows no Context choice for a model without a large-context sibling', async () => {
    mount({ name: 'plain', description: 'Sol', provider: 'openai-codex', model: 'gpt-6.1-sol' })

    await waitFor(() => expect(modelField().textContent).toContain('gpt-6.1-sol'))
    expect(contextField()).toBeNull()
  })

  it('folds X-900k into X and saves Extended as the -900k id', async () => {
    const onSave = mount({ name: 'big', description: 'Sol', provider: 'openai-codex', model: 'gpt-6.2-sol' })

    await waitFor(() => expect(contextField()).not.toBeNull())
    fireEvent.click(modelField())
    await screen.findByRole('option', { name: 'gpt-6.2-sol' })
    expect(screen.queryByRole('option', { name: 'gpt-6.2-sol-900k' })).toBeNull()
    // Only the context sibling folds: a `-fast` id is its own model a route may name.
    expect(screen.getByRole('option', { name: 'gpt-6.2-sol-fast' })).toBeTruthy()
    fireEvent.click(screen.getByRole('option', { name: 'gpt-6.2-sol' }))

    fireEvent.click(contextField()!)
    fireEvent.click(await screen.findByRole('option', { name: 'Extended (872K)' }))
    fireEvent.click(screen.getByRole('button', { name: 'Save route' }))

    await waitFor(() => expect(onSave).toHaveBeenCalledTimes(1))
    expect(onSave.mock.calls[0][0]).toMatchObject({ model: 'gpt-6.2-sol-900k' })
  })

  it('loads a saved -900k route as its base model with Extended selected', async () => {
    const onSave = mount({ name: 'old', description: 'Sol', provider: 'openai-codex', model: 'gpt-6.2-sol-900k' })

    await waitFor(() => expect(contextField()?.textContent).toContain('Extended (872K)'))
    await waitFor(() => expect(modelField().textContent).toContain('gpt-6.2-sol'))
    expect(modelField().textContent).not.toContain('900k')

    fireEvent.click(screen.getByRole('button', { name: 'Save route' }))

    await waitFor(() => expect(onSave).toHaveBeenCalledTimes(1))
    expect(onSave.mock.calls[0][0]).toMatchObject({ model: 'gpt-6.2-sol-900k' })
  })
})

function setCatalog(providers: readonly ModelOptionProvider[]) {
  activeProviders = providers

  return () => catalogFetches
}

describe('model route dialog: provider identity', () => {
  it('prefers exact and case-insensitive slugs over an earlier provider display name when offering and remembering models', async () => {
    const proxy = { slug: 'proxy', name: 'nous', models: ['proxy-1'] }
    const proxyUpper = { slug: 'proxy-upper', name: 'NOUS', models: ['proxy-upper-1'] }
    const nous = { slug: 'nous', name: 'Nous', models: ['hermes-4', 'hermes-5'] }
    setCatalog([proxy, proxyUpper, nous])
    $customModels.set([])

    mount({ name: 'exact', description: 'Exact slug', provider: 'nous', model: 'hermes-4' })

    await waitFor(() => expect(screen.getByRole('combobox', { name: 'Provider' }).textContent).toBe('Nous'))
    fireEvent.click(modelField())
    expect(await screen.findByRole('option', { name: 'hermes-5' })).toBeTruthy()
    expect(screen.queryByRole('option', { name: 'proxy-1' })).toBeNull()
    fireEvent.click(screen.getByRole('option', { name: 'Custom model…' }))
    const input = screen.getByRole('textbox', { name: 'Model' })
    fireEvent.change(input, { target: { value: 'hermes-exact' } })
    fireEvent.blur(input)

    expect(withCustomModels([proxy, proxyUpper, nous], $customModels.get())[0]?.models).not.toContain('hermes-exact')
    expect(withCustomModels([proxy, proxyUpper, nous], $customModels.get())[2]?.models).toContain('hermes-exact')
    expect($visibleModels.get()?.has('nous::hermes-exact')).toBe(true)
    expect($visibleModels.get()?.has('proxy::hermes-exact')).toBe(false)

    cleanup()
    queryClient.clear()
    $customModels.set([])

    mount({ name: 'upper', description: 'Mixed case', provider: 'NOUS', model: 'hermes-4' })

    await waitFor(() => expect(screen.getByRole('combobox', { name: 'Provider' }).textContent).toBe('Nous'))
    fireEvent.click(modelField())
    expect(await screen.findByRole('option', { name: 'hermes-5' })).toBeTruthy()
    expect(screen.queryByRole('option', { name: 'proxy-upper-1' })).toBeNull()
    fireEvent.click(screen.getByRole('option', { name: 'Custom model…' }))
    const upperInput = screen.getByRole('textbox', { name: 'Model' })
    fireEvent.change(upperInput, { target: { value: 'hermes-ci' } })
    fireEvent.blur(upperInput)

    expect(withCustomModels([proxy, proxyUpper, nous], $customModels.get())[1]?.models).not.toContain('hermes-ci')
    expect(withCustomModels([proxy, proxyUpper, nous], $customModels.get())[2]?.models).toContain('hermes-ci')
  })

  it('disambiguates duplicate display names via route base_url and refuses to guess without one', async () => {
    const officeA = {
      slug: 'custom:office-a',
      name: 'Office',
      api_url: 'https://office-a.example/v1',
      models: ['office-a-1']
    }
    const officeB = {
      slug: 'custom:office-b',
      name: 'Office',
      api_url: 'https://office-b.example/v1/',
      models: ['office-b-1', 'office-b-2']
    }
    const fetches = setCatalog([officeA, officeB])
    $customModels.set([])

    mount({
      name: 'office-b',
      description: 'Second office',
      provider: 'Office',
      model: 'office-b-1',
      base_url: 'https://office-b.example/v1'
    })

    await waitFor(() => expect(fetches()).toBeGreaterThan(0))
    await waitFor(() => expect(queryClient.isFetching()).toBe(0))
    fireEvent.click(modelField())
    expect(await screen.findByRole('option', { name: 'office-b-2' })).toBeTruthy()
    expect(screen.queryByRole('option', { name: 'office-a-1' })).toBeNull()
    fireEvent.click(screen.getByRole('option', { name: 'Custom model…' }))
    const input = screen.getByRole('textbox', { name: 'Model' })
    fireEvent.change(input, { target: { value: 'office-b-custom' } })
    fireEvent.blur(input)

    expect(withCustomModels([officeA, officeB], $customModels.get())[0]?.models).not.toContain('office-b-custom')
    expect(withCustomModels([officeA, officeB], $customModels.get())[1]?.models).toContain('office-b-custom')

    cleanup()
    queryClient.clear()
    $customModels.set([])

    const beforeAmbig = fetches()
    mount({ name: 'office-ambig', description: 'Ambiguous office', provider: 'Office', model: 'mystery-1' })

    await waitFor(() => expect(fetches()).toBeGreaterThan(beforeAmbig))
    await waitFor(() => expect(queryClient.isFetching()).toBe(0))
    fireEvent.click(modelField())
    expect(await screen.findByRole('option', { name: 'mystery-1' })).toBeTruthy()
    expect(screen.queryByRole('option', { name: 'office-a-1' })).toBeNull()
    expect(screen.queryByRole('option', { name: 'office-b-1' })).toBeNull()
    fireEvent.click(screen.getByRole('option', { name: 'Custom model…' }))
    const ambigInput = screen.getByRole('textbox', { name: 'Model' })
    fireEvent.change(ambigInput, { target: { value: 'office-ambig-custom' } })
    fireEvent.blur(ambigInput)

    expect(withCustomModels([officeA, officeB], $customModels.get())[0]?.models).not.toContain('office-ambig-custom')
    expect(withCustomModels([officeA, officeB], $customModels.get())[1]?.models).not.toContain('office-ambig-custom')
  })

  it('keeps stored fallback provider spelling on keyed same-provider reselection and clears on genuine switch', async () => {
    setCatalog([
      {
        slug: 'custom:my-box',
        name: 'My Box',
        aliases: ['my-box'],
        api_url: 'https://box.example/v1',
        models: ['box-1', 'box-2']
      },
      { slug: 'openai-codex', name: 'OpenAI Codex', models: ['gpt-6-sol'] }
    ])

    const keyedFallback = {
      provider: 'My Box',
      model: 'box-1',
      base_url: 'https://box.example/v1',
      api_key: 'sk-***1234',
      _fallback_key_id: 'tok-box'
    }
    const onSave = mount({
      name: 'box-route',
      description: 'Route with keyed display-name fallback',
      provider: 'openai-codex',
      model: 'gpt-6-sol',
      fallback_providers: [keyedFallback]
    })

    await waitFor(() =>
      expect(screen.getByRole('combobox', { name: 'Fallback 1 Provider' }).textContent).toBe('My Box')
    )

    fireEvent.click(screen.getByRole('combobox', { name: 'Fallback 1 Provider' }))
    fireEvent.click(await screen.findByRole('option', { name: 'My Box', selected: false }))
    fireEvent.click(screen.getByRole('combobox', { name: 'Fallback 1 Model' }))
    fireEvent.click(await screen.findByRole('option', { name: 'box-2' }))
    fireEvent.click(screen.getByRole('button', { name: 'Save route' }))

    await waitFor(() => expect(onSave).toHaveBeenCalledTimes(1))
    expect(onSave.mock.calls[0][0].fallback_providers).toEqual([{ ...keyedFallback, model: 'box-2' }])

    // Now switch that fallback to another provider: endpoint overrides and key token must clear.
    fireEvent.click(screen.getByRole('combobox', { name: 'Fallback 1 Provider' }))
    fireEvent.click(await screen.findByRole('option', { name: 'OpenAI Codex' }))
    fireEvent.click(screen.getByRole('combobox', { name: 'Fallback 1 Model' }))
    fireEvent.click(await screen.findByRole('option', { name: 'gpt-6-sol' }))
    fireEvent.click(screen.getByRole('button', { name: 'Save route' }))

    await waitFor(() => expect(onSave).toHaveBeenCalledTimes(2))
    expect(onSave.mock.calls[1][0].fallback_providers).toEqual([{ provider: 'openai-codex', model: 'gpt-6-sol' }])
  })
})
