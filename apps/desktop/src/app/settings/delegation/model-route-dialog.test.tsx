import { QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { DelegationModelRoute } from '@/api/delegation'
import type { HermesApiRequest } from '@/global'
import { queryClient } from '@/lib/query-client'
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

beforeEach(() => {
  stubMenuDomApis()
  stubResizeObserver()
  queryClient.clear()
  window.hermesDesktop = {
    ...window.hermesDesktop,
    api: async (request: HermesApiRequest) => {
      if (request.path.startsWith('/api/model/options')) {
        return structuredClone(CATALOG)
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
