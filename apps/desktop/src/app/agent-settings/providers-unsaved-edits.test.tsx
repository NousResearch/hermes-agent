import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $routeRequest } from '@/store/recovery-requests'
import { $shellChoice } from '@/store/shell-variant'

import { AgentSettingsEditor } from './settings-editor'

const env = {
  OPENROUTER_API_KEY: {
    advanced: false,
    category: 'provider',
    description: 'OpenRouter key',
    is_password: true,
    is_set: false,
    provider: 'openrouter',
    provider_label: 'OpenRouter',
    redacted_value: null,
    tools: [],
    url: null
  }
}

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  getCustomEndpoints: vi.fn(async () => ({ endpoints: [] })),
  getEnvVars: vi.fn(async () => env),
  listOAuthProviders: vi.fn(async () => ({
    providers: [
      {
        cli_command: 'hermes auth add minimax-oauth',
        disconnectable: false,
        docs_url: '',
        flow: 'device_code',
        id: 'minimax-oauth',
        name: 'MiniMax',
        status: { inherited: true, logged_in: true }
      }
    ]
  }))
}))

beforeEach(() => {
  $shellChoice.set(true)
  $routeRequest.set(null)
  Element.prototype.scrollIntoView = vi.fn()
})

afterEach(() => {
  cleanup()
  $routeRequest.set(null)
})

async function openPage() {
  await act(async () => {
    render(
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <MemoryRouter
          initialEntries={['/settings?agentProfile=scout&panel=settings&tab=providers&pview=custom-endpoints']}
        >
          <AgentSettingsEditor
            chrome={false}
            onClose={vi.fn()}
            onConfigSaved={vi.fn()}
            onMainModelChanged={vi.fn()}
            onProfileRenamed={vi.fn()}
            owner={{ connectionId: 'studio', profile: 'scout' }}
          />
        </MemoryRouter>
      </QueryClientProvider>
    )
  })

  return screen.findByRole('button', { name: /^Open the default (agent|profile)’s accounts$/ })
}

const typeKey = async () => {
  fireEvent.click(await screen.findByRole('button', { name: 'Add key' }))
  const field = await screen.findByPlaceholderText<HTMLInputElement>(/^Paste/)
  fireEvent.focus(field)
  fireEvent.change(field, { target: { value: 'typed-key' } })

  return field
}

const typeEndpoint = async () => {
  const field = await screen.findByPlaceholderText<HTMLInputElement>(/^https?:\/\//)
  fireEvent.change(field, { target: { value: 'http://studio.local/v1' } })

  return field
}

it.each([
  ['a key', typeKey],
  ['a custom endpoint', typeEndpoint]
])('asks before the way to the default agent drops %s typed on the same page', async (_what, type) => {
  const open = await openPage()
  const field = await type()
  const typed = field.value

  fireEvent.click(open)
  expect($routeRequest.get()).toBeNull()

  const question = await screen.findByRole('dialog')
  fireEvent.click(within(question).getByRole('button', { name: 'Cancel' }))
  await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
  expect(field.isConnected).toBe(true)
  expect(field.value).toBe(typed)
  expect($routeRequest.get()).toBeNull()

  fireEvent.click(open)
  fireEvent.click(within(await screen.findByRole('dialog')).getByRole('button', { name: /^Discard/ }))
  await waitFor(() => expect($routeRequest.get()?.path).toContain('agentProfile=default'))
  expect($routeRequest.get()?.path).not.toContain(typed)
})

it('opens the default agent at once while nothing is unsaved', async () => {
  fireEvent.click(await openPage())
  expect(screen.queryByRole('dialog')).toBeNull()
  expect($routeRequest.get()?.path).toContain('agentProfile=default')
})
