// The Disconnect confirmation against the real account read: useHostedConnectors, ConnectorsTab and the
// drawer on the app's query client, with only the gateway's `request` replaced by a fixture transport.
import { QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { queryClient } from '@/lib/query-client'
import { setPrimaryGateway, setPrimaryGatewayConnectionId } from '@/store/gateway'
import { previewInterfaceMode } from '@/store/interface-mode'
import { stubMenuDomApis } from '@/test/jsdom'

import { ConnectorsTab } from '../connectors-tab'
import { connectorsAccountsQueryKey } from '../data/keys'

vi.mock('../../mcp/use-mcp-servers', () => ({
  useMcpServers: () => ({
    authenticate: async () => undefined,
    configLoading: false,
    editorApi: { current: null },
    probes: {},
    runProbe: async () => undefined,
    servers: {},
    setServerEnabled: async () => undefined,
    setServerTools: async () => true,
    statuses: {}
  })
}))
vi.mock('../data/provider-apps', () => ({
  startProviderAppSignIn: () => undefined,
  useProviderApps: () => ({ cards: [] })
}))
vi.mock('../data/persist', () => ({
  clearPersisted: () => undefined,
  seedLocalServers: () => [],
  seedOptions: () => ({}),
  startConnectorPersistence: () => undefined,
  storeLocalServers: () => undefined
}))
vi.mock('../data/prefetch', () => ({
  prefetchConnectorTools: () => undefined,
  usePrefetchConnectedTools: () => undefined
}))

const account = (connection_id: string, alias: string) => ({
  active: connection_id === 'ca_work',
  alias,
  connection_id,
  connector: 'gmail',
  created_at: '2026-10-01T00:00:00Z',
  disabled: false,
  label: 'Gmail account',
  status: 'active',
  updated_at: '2026-10-01T00:00:00Z'
})

const WORK = account('ca_work', 'Work')
const PERSONAL = account('ca_personal', 'Personal')

// The fixture backend: `accounts` answers each connectors.accounts read in turn (an Error rejects it).
function transport(accounts: (Error | object[])[]) {
  const removed: string[] = []
  const request = vi.fn(async (method: string, params?: { connection_id?: string }) => {
    switch (method) {
      case 'awareness.status':
        return { accounts: [], alerts_today: 0, waiting_for_digest: 0, watchable_apps: [] }

      case 'connectors.accounts': {
        const next = accounts.length > 1 ? accounts.shift() : accounts[0]

        if (next instanceof Error) {
          throw next
        }

        return { accounts: next }
      }

      case 'connectors.accounts.remove':
        removed.push(String(params?.connection_id))

        return {}
      case 'connectors.catalog':
        return { connectors: [{ category: 'mail', description: 'Mail', name: 'Gmail', slug: 'gmail' }] }
      case 'connectors.list':
        return {
          available: true,
          connectors: [{ connected: true, connector: 'gmail', enabled: true, gateway_disabled_tools: [] }]
        }
      case 'connectors.policy.get':
        return { effective: { mode: 'unrestricted' }, layers: [] }
      case 'connectors.tools':
        return { tools: [] }
      default:
        return {}
    }
  })

  // SAFETY: the page's queries call only `request` on the primary socket.
  setPrimaryGateway({ request } as never)
  setPrimaryGatewayConnectionId('connection-1')

  return { removed, request }
}

function mountPage() {
  render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter>
        <I18nProvider>
          <ConnectorsTab gateway={null} profile="default" redesignLayout />
        </I18nProvider>
      </MemoryRouter>
    </QueryClientProvider>
  )
}

async function openDisconnect() {
  fireEvent.click(await screen.findByRole('button', { name: 'Manage' }))
  const drawer = await screen.findByRole('dialog', { name: 'Gmail' })
  fireEvent.pointerDown(within(drawer).getAllByRole('button', { name: 'More options' })[0], {
    button: 0,
    ctrlKey: false,
    pointerType: 'mouse'
  })
  fireEvent.click(await screen.findByRole('menuitem', { name: /^Disconnect/ }))

  return screen.getByRole('alertdialog', { name: 'Disconnect Gmail?' })
}

const confirmButton = (dialog: HTMLElement) =>
  within(dialog).getByRole('button', { name: 'Disconnect' }) as HTMLButtonElement

beforeEach(() => {
  stubMenuDomApis()
  previewInterfaceMode('simple')
  queryClient.clear()
})

afterEach(() => {
  cleanup()
  previewInterfaceMode(null)
  queryClient.clear()
})

describe('Disconnect confirmation on the real account read', () => {
  it('offers Try again after a failed first read, then disconnects only the accounts it then shows', async () => {
    const { removed } = transport([new Error('accounts unreadable'), [WORK, PERSONAL]])
    mountPage()

    const dialog = await openDisconnect()
    await waitFor(() => expect(dialog.textContent).toContain('Couldn’t load the Gmail accounts'))
    expect(dialog.textContent).not.toContain('Loading the accounts')
    expect(confirmButton(dialog).disabled).toBe(true)

    fireEvent.click(within(dialog).getByRole('button', { name: 'Try again' }))
    await waitFor(() => expect(dialog.textContent).toContain('Accounts that stop working: “Work” and “Personal”.'))
    expect(removed).toEqual([])

    fireEvent.click(confirmButton(dialog))
    await waitFor(() => expect(removed).toEqual(['ca_work', 'ca_personal']))
  })

  it('never widens or reports success when a background refresh of a shown list fails', async () => {
    const { removed } = transport([[WORK], new Error('refresh failed')])
    mountPage()

    const dialog = await openDisconnect()
    await waitFor(() => expect(dialog.textContent).toContain('Accounts that stop working: “Work”.'))

    // The refresh fails the shown list and its status stand.
    await act(async () => {
      await queryClient.refetchQueries({ queryKey: connectorsAccountsQueryKey('default') })
    })
    expect(queryClient.getQueryState(connectorsAccountsQueryKey('default'))?.status).toBe('error')
    expect(dialog.textContent).toContain('Accounts that stop working: “Work”.')

    fireEvent.click(confirmButton(dialog))

    // Every removal re-reads first; that read fails too, so nothing is removed and the drawer says so.
    expect((await screen.findByRole('alert')).textContent).toContain('Couldn’t disconnect Gmail')
    expect(removed).toEqual([])
    expect(screen.getByRole('dialog', { name: 'Gmail' })).toBeTruthy()
  })
})
