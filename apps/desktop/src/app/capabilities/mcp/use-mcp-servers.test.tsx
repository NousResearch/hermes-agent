import { QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type * as HermesApi from '@/hermes'
import { queryClient } from '@/lib/query-client'
import type * as GatewayStore from '@/store/gateway'
import { $activeGatewayProfile } from '@/store/profile'
import { $activeSessionId, _resetSessionOwnerHintsForTests, setSessionOwnerHint } from '@/store/session'
import { $sessionStates } from '@/store/session-states'

const api = vi.hoisted(() => ({
  getConfig: vi.fn(),
  getMcpCatalog: vi.fn(),
  getUsage: vi.fn(),
  requestOwner: vi.fn(),
  saveServers: vi.fn(),
  testServer: vi.fn()
}))

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<typeof HermesApi>()),
  getHermesConfigRecord: api.getConfig,
  getMcpCatalog: api.getMcpCatalog,
  getUsageAnalytics: api.getUsage,
  saveMcpServers: api.saveServers,
  testMcpServer: api.testServer
}))
vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<typeof GatewayStore>()),
  requestGatewayForAgent: api.requestOwner
}))

import { useMcpServers } from './use-mcp-servers'

const gateway = { request: vi.fn() }
const wrapper = ({ children }: { children: ReactNode }) => (
  <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
)

beforeEach(() => {
  $activeGatewayProfile.set('default')
  $activeSessionId.set('live')
  $sessionStates.set({ live: { storedSessionId: 'stored' } as never })
  setSessionOwnerHint('stored', { connectionId: 'local', profile: 'research' })
  api.getConfig.mockResolvedValue({ mcp_servers: { example: { command: 'example', enabled: false } } })
  api.getMcpCatalog.mockResolvedValue({ entries: [] })
  api.getUsage.mockResolvedValue({})
  api.saveServers.mockResolvedValue({ ok: true })
  api.testServer.mockResolvedValue({ ok: true, tools: [] })
  api.requestOwner.mockResolvedValue({ session: 'applied', session_servers: [] })
})

afterEach(() => {
  cleanup()
  queryClient.clear()
  $activeSessionId.set(null)
  $activeGatewayProfile.set('default')
  $sessionStates.set({})
  _resetSessionOwnerHintsForTests()
  vi.clearAllMocks()
})

it('saves the selected MCP scope and reloads only the matching focused chat', async () => {
  const scope = { connectionId: 'local', profile: 'default' }
  const view = renderHook(() => useMcpServers({ gateway: gateway as never, profile: scope }), { wrapper })

  await waitFor(() => expect(view.result.current.names).toContain('example'))
  await act(async () => view.result.current.setServerEnabled('example', false))
  expect(api.saveServers).toHaveBeenCalledWith(expect.anything(), scope)
  expect(api.requestOwner).not.toHaveBeenCalled()
  expect(gateway.request).not.toHaveBeenCalled()

  view.unmount()
  queryClient.clear()
  const matching = { connectionId: 'local', profile: 'research' }
  const next = renderHook(() => useMcpServers({ gateway: gateway as never, profile: matching }), { wrapper })

  await waitFor(() => expect(next.result.current.names).toContain('example'))
  await act(async () => next.result.current.setServerEnabled('example', false))
  await waitFor(() => expect(api.requestOwner).toHaveBeenCalledWith('local', 'research', 'reload.mcp', {
    confirm: true,
    session_id: 'live'
  }))
})
