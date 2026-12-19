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
      models: ['gpt-6-sol', 'gpt-6.1-sol'],
      capabilities: {
        'gpt-6-sol': { fast: true, reasoning: true, daybreak: true },
        'gpt-6.1-sol': { fast: true, reasoning: true }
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

function mount(
  route: DelegationModelRoute,
  routeKeys: readonly string[] = ['daybreak'],
  forwardedKeys: readonly string[] = []
) {
  const onSave = vi.fn(async (_route: DelegationModelRoute) => true)

  render(
    <QueryClientProvider client={queryClient}>
      <ModelRouteDialog
        forwardedKeys={forwardedKeys}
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

const WORKER = ['requires', 'result_chars', 'usage_label']
const BROWSER = { name: 'browser', description: 'Browse', provider: 'openai-codex', model: 'gpt-6-sol' }

describe('model route dialog: worker terms', () => {
  it('saves vision, a result limit and a usage label where the backend forwards them', async () => {
    const onSave = mount(BROWSER, [], WORKER)

    await screen.findByText('OpenAI Codex')
    fireEvent.click(screen.getByRole('combobox', { name: /Vision/ }))
    fireEvent.click(await screen.findByRole('option', { name: 'Required' }))
    fireEvent.change(screen.getByLabelText(/Result limit/), { target: { value: '150' } })
    fireEvent.click(screen.getByRole('button', { name: 'Save route' }))
    await screen.findByText('A whole number of at least 200')
    expect(onSave).not.toHaveBeenCalled()

    fireEvent.change(screen.getByLabelText(/Result limit/), { target: { value: '1200' } })
    fireEvent.change(screen.getByLabelText(/Usage label/), { target: { value: 'browser' } })
    fireEvent.click(screen.getByRole('button', { name: 'Save route' }))

    await waitFor(() => expect(onSave).toHaveBeenCalledTimes(1))
    expect(onSave.mock.calls[0][0]).toMatchObject({ requires: ['vision'], result_chars: 1200, usage_label: 'browser' })
  })

  it('turns the controls off with the reason when the backend does not apply them, and never saves a stored one', async () => {
    const onSave = mount({ ...BROWSER, usage_label: 'browser' }, [], ['requires'])

    await screen.findByText('OpenAI Codex')
    expect((screen.getByLabelText(/Result limit/) as HTMLInputElement).disabled).toBe(true)
    expect(screen.getAllByText(/does not apply this yet/)).toHaveLength(1)
    expect(screen.getAllByText(/cannot be saved with it/)).toHaveLength(1)

    fireEvent.click(screen.getByRole('button', { name: 'Save route' }))
    await new Promise(resolve => setTimeout(resolve, 50))
    expect(onSave).not.toHaveBeenCalled()

    fireEvent.change(screen.getByLabelText(/Usage label/), { target: { value: '' } })
    fireEvent.click(screen.getByRole('button', { name: 'Save route' }))
    await waitFor(() => expect(onSave).toHaveBeenCalledTimes(1))
    expect('usage_label' in onSave.mock.calls[0][0]).toBe(false)
  })
})
