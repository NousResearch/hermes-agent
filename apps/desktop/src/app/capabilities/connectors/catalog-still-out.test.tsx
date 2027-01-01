import { JsonRpcGatewayError } from '@hermes/shared'
import { QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { queryClient } from '@/lib/query-client'
import { setPrimaryGateway, setPrimaryGatewayConnectionId } from '@/store/gateway'
import { $gatewayState } from '@/store/session'

import { ConnectorsTab } from './connectors-tab'

// The account list of a caller who has not signed in: answered on this machine, without the network.
const NO_APPS = { available: true, connectors: [] }
const CHATGPT = { flow: 'external', id: 'openai-codex', name: 'ChatGPT', status: { logged_in: false } }
const SLACK = { categories: [], description: 'Chat', name: 'Slack', slug: 'slack' }

beforeEach(() => $gatewayState.set('open'))
afterEach(() => {
  cleanup()
  queryClient.clear()
  localStorage.clear()
  $gatewayState.set('idle')
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

function openPage(catalog: () => Promise<object>, providers: object[] = []) {
  const request = vi.fn(async (method: string) =>
    method === 'connectors.catalog' ? catalog() : method === 'connectors.list' ? NO_APPS : { accounts: [] }
  )

  // SAFETY: the page's queries call only `request` on the primary socket.
  setPrimaryGateway({ request } as never)
  setPrimaryGatewayConnectionId('connection-1')
  vi.stubGlobal('hermesDesktop', {
    api: async ({ path }: { path: string }) =>
      path.startsWith('/api/providers/oauth') ? { providers } : { mcp_servers: {}, ok: true, servers: [], tools: [] }
  })

  render(
    <MemoryRouter>
      <QueryClientProvider client={queryClient}>
        <I18nProvider>
          <ConnectorsTab gateway={null} profile="default" redesignLayout />
        </I18nProvider>
      </QueryClientProvider>
    </MemoryRouter>
  )
}

const pending = () => new Promise<object>(() => {})
const rejected = () => Promise.reject(new Error('Connector catalog is unavailable.'))
const placeholders = () => window.document.querySelector('[aria-busy="true"]')

async function settled(provider: boolean) {
  await waitFor(() => expect(queryClient.isFetching({ predicate: query => query.queryKey[2] !== 'catalog' })).toBe(0))

  if (provider) {
    await screen.findByText('ChatGPT')
  }
}

const searchFor = (value: string) =>
  fireEvent.change(screen.getByRole('textbox', { name: 'Search for apps and keywords' }), { target: { value } })

function expectNoVerdict() {
  expect(screen.queryByText('No apps available yet')).toBeNull()
  expect(screen.queryByText('No connections match')).toBeNull()
}

const ROWS = [
  ['no other rows', []],
  ['a provider row', [CHATGPT]]
] as const

it.each(ROWS)('with %s, a catalog still on its way reads as loading, also under a search', async (_name, providers) => {
  openPage(pending, [...providers])
  await settled(providers.length > 0)

  await waitFor(() => expect(placeholders()).not.toBeNull())
  expectNoVerdict()

  searchFor('slack')
  await waitFor(() => expect(screen.queryByText('ChatGPT')).toBeNull())
  expect(placeholders()).not.toBeNull()
  expectNoVerdict()
})

it.each(
  ROWS.flatMap(([name, providers]) => [
    [name, 'failed', 'Connections could not load', providers] as const,
    [name, 'offline', 'Hermes is offline', providers] as const
  ])
)('with %s, a catalog that is %s says so with a retry, also under a search', async (_name, how, title, providers) => {
  vi.spyOn(window.navigator, 'onLine', 'get').mockReturnValue(how !== 'offline')
  let answer: () => Promise<object> = rejected
  openPage(() => answer(), [...providers])
  await settled(providers.length > 0)

  expect(await screen.findByText(title)).toBeTruthy()
  expectNoVerdict()

  searchFor('slack')
  await waitFor(() => expect(screen.queryByText('ChatGPT')).toBeNull())
  expect(screen.getByText(title)).toBeTruthy()
  expectNoVerdict()

  answer = async () => ({ connectors: [SLACK] })
  fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
  expect(await screen.findByText('Slack')).toBeTruthy()
  expect(screen.queryByText(title)).toBeNull()
})

it('a backend without the catalog call is an empty catalog, not an error', async () => {
  openPage(() => Promise.reject(new JsonRpcGatewayError('unknown method: connectors.catalog', { code: -32601 })))
  await settled(false)

  expect(await screen.findByText('No apps available yet')).toBeTruthy()
  expect(screen.queryByRole('alert')).toBeNull()
})
