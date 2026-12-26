import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { bindDesktopMetrics, captureDesktopMetricsGate, resetDesktopMetricsForTests } from '@/store/desktop-metrics'
import { setMetricsGate } from '@/store/desktop-metrics-test-locks'
import { setPrimaryGateway, setPrimaryGatewayConnectionId } from '@/store/gateway'
import { stubMenuDomApis } from '@/test/jsdom'

import { changeAccess, type Edit, type Overview } from '../capabilities/connectors/access/model'

import { AgentSettingsView } from './index'

const account = { id: 'a', label: 'Work', mailbox: 'a@example.org', connector: 'gmail', named: true, usable: true }
const data: Overview = {
  kind: 'access',
  accounts: [account, { ...account, id: 'b', label: 'Personal', mailbox: 'b@example.org' }],
  agents: [
    {
      id: 'home',
      name: 'Laptop',
      kind: 'install',
      createdAt: '',
      revoked: false,
      profiles: [
        {
          profile: 'default',
          customized: true,
          accounts: { a: { read: true, write: false, delete: false, watch: false } }
        }
      ]
    }
  ]
}
function mount(answer: Overview | { kind: 'failing' | 'off' | 'signed-out' }) {
  stubMenuDomApis()

  let held = answer
  const bridge = {
    read: async () => (held.kind === 'failing' ? Promise.reject(new Error('down')) : held),
    set: vi.fn(async (edit: Edit) => {
      held = held.kind === 'access' ? changeAccess(held, edit) : held
      return 'now'
    }),
    revokeAgent: vi.fn(async (agentId: string) => {
      held =
        held.kind === 'access'
          ? { ...held, agents: held.agents.map(a => (a.id === agentId ? { ...a, revoked: true } : a)) }
          : held
      return 'now'
    }),
    agentsAt: async () => []
  }
  vi.stubGlobal('hermesDesktop', {
    portalAgentAccess: bridge,
    probeLocalBackend: async () => ({ bootstrapNeeded: false })
  })
  render(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter initialEntries={['/settings?agentProfile=default&connection=local&tab=agent:apps']}>
        <I18nProvider>
          <Routes>
            <Route
              element={<AgentSettingsView onClose={() => {}} owner={{ connectionId: 'local', profile: 'default' }} />}
              path="/settings"
            />
            <Route element={<p>Connections fallback</p>} path="/connections" />
          </Routes>
        </I18nProvider>
      </MemoryRouter>
    </QueryClientProvider>
  )
  return bridge
}
beforeEach(() => {
  setPrimaryGateway({ request: async () => ({ agent: { id: 'home' }, profile_agents: { default: 'home' } }) } as never)
  setPrimaryGatewayConnectionId('local')
})
afterEach(() => {
  cleanup()
  resetDesktopMetricsForTests()
  setPrimaryGateway(null)
  vi.unstubAllGlobals()
})
it('keeps the Connections destination when agent access is off', async () => {
  mount({ kind: 'off' })
  expect(await screen.findByText('Connections fallback', {}, { timeout: 1500 })).toBeTruthy()
})
it('opens the agent apps link, adds a second account, and switches off the agent with confirmation', async () => {
  resetDesktopMetricsForTests()
  const metrics = vi.fn(async (_method: string, _params?: Record<string, unknown>) => ({ ok: true }) as never)
  bindDesktopMetrics(metrics)
  expect(await setMetricsGate(captureDesktopMetricsGate, 'on')).toBe(true)
  const bridge = mount(data)
  const app = within(await screen.findByRole('group', { name: 'Gmail' }, { timeout: 1500 }))
  expect(app.getByText('Work')).toBeTruthy()
  expect(app.queryByText('Personal')).toBeNull()
  fireEvent.click(screen.getByRole('button', { name: '+ Add app' }))
  fireEvent.click(screen.getByRole('button', { name: /Personal/ }))
  fireEvent.click(screen.getByRole('button', { name: 'Give access' }))
  await waitFor(() =>
    expect(bridge.set).toHaveBeenCalledWith({
      accountId: 'b',
      agentId: 'home',
      profile: 'default',
      permissions: { read: true, write: false, delete: false, watch: false }
    })
  )
  expect(await app.findByText('Personal')).toBeTruthy()
  expect(
    metrics.mock.calls.filter(([method]) => method === 'shared_metrics.desktop_feature_use').map(([, params]) => params)
  ).toEqual([{ area: 'desktop.agents.grants.opened:agent:read' }, { area: 'desktop.agents.grants.given:agent:read' }])

  fireEvent.click(screen.getByRole('button', { name: 'Switch off' }))
  expect(screen.getByText('Switch off Laptop? Signs it out and removes all app access.')).toBeTruthy()
  fireEvent.click(screen.getByRole('button', { name: 'Switch off' }))
  await waitFor(() => expect(bridge.revokeAgent).toHaveBeenCalledWith('home'))
})
