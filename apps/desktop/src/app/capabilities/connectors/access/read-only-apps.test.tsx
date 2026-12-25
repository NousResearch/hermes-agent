import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { setPrimaryGateway, setPrimaryGatewayConnectionId } from '@/store/gateway'
import { $shellChoice } from '@/store/shell-variant'
import { stubMenuDomApis } from '@/test/jsdom'

import { ConnectionsView } from '../../index'

const access_page = 'https://portal.nousresearch.com/agent-access/current'
const previous = $shellChoice.get()
afterEach(() => {
  cleanup()
  setPrimaryGateway(null)
  $shellChoice.set(previous)
  vi.unstubAllGlobals()
})
function mount(limited: boolean) {
  stubMenuDomApis()
  $shellChoice.set(true)
  const connectors = [
    { connector: 'gmail', enabled: true, connected: true, gateway_disabled_tools: [] },
    { connector: 'notion', enabled: true, connected: false, gateway_disabled_tools: [] }
  ]
  const request = vi.fn(
    async (method: string) =>
      ({
        'connectors.list': { available: true, connectors, agent: limited ? { id: 'current', access_page } : null },
        'connectors.catalog': { connectors: [{ slug: 'notion', name: 'Notion' }] },
        'connectors.accounts': { accounts: [] },
        'connectors.policy.get': { effective: { mode: 'unrestricted' }, layers: [] }
      })[method] ?? {}
  )
  setPrimaryGateway({ request } as never)
  setPrimaryGatewayConnectionId('local')
  vi.stubGlobal('hermesDesktop', {})
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter initialEntries={['/connections']}>
        <I18nProvider>
          <ConnectionsView />
        </I18nProvider>
      </MemoryRouter>
    </QueryClientProvider>
  )
}
it('links to the agent access page instead of offering connection actions without a bridge', async () => {
  mount(true)
  const link = await screen.findByRole('link', { name: 'Manage in Nous Portal' }, { timeout: 1800 })
  expect(link.getAttribute('href')).toBe(access_page)
  expect(screen.getByRole('heading', { name: 'Apps this agent can use' })).toBeTruthy()
  expect(screen.getByText('Gmail', { selector: 'span' })).toBeTruthy()
  expect(screen.queryByText('Notion')).toBeNull()
  expect(screen.queryByRole('button', { name: /^(Manage|Rename|Disconnect)$/ })).toBeNull()
  expect(screen.getByRole('button', { name: 'Add MCP server' })).toBeTruthy()
})
it('keeps Manage and Connect when the gateway has no agent', async () => {
  mount(false)
  await screen.findByRole('button', { name: 'Manage' }, { timeout: 2000 })
  expect(screen.getByRole('button', { name: 'Connect' })).toBeTruthy()
  expect(screen.queryByRole('link', { name: 'Manage in Nous Portal' })).toBeNull()
})
