import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { bindDesktopMetrics, captureDesktopMetricsGate, resetDesktopMetricsForTests } from '@/store/desktop-metrics'
import { setMetricsGate } from '@/store/desktop-metrics-test-locks'
import { setPrimaryGateway, setPrimaryGatewayConnectionId } from '@/store/gateway'
import { stubMenuDomApis } from '@/test/jsdom'

import { deriveCards } from '../derive'
import { ConnectionsDirectoryRedesign } from '../redesign/connections-directory'
import { EMPTY_CONNECTIONS_FILTER } from '../redesign/filter-logic'

import { AccountAccess } from './account-access'
import type { Overview } from './model'

const account = {
  id: 'portal-7',
  connector: 'gmail',
  label: 'Work',
  mailbox: 'a@example.org',
  named: true,
  usable: true
}
const read = { read: true, write: false, delete: false, watch: false }
const agent: Overview['agents'][number] = {
  id: 'home',
  kind: 'install',
  name: 'PC',
  revoked: false,
  createdAt: '',
  profiles: [
    { profile: 'default', customized: true, accounts: { 'portal-7': read } },
    { profile: 'helper', customized: false, accounts: {} }
  ]
}
const data: Overview = {
  kind: 'access',
  agents: [
    agent,
    {
      ...agent,
      id: 'bot',
      kind: 'hosted',
      name: 'Scout',
      profiles: [{ profile: 'default', customized: true, accounts: {} }]
    }
  ],
  accounts: [account, { ...account, connector: 'calendar', id: 'other', label: 'Private' }]
}
function mount(overview: Overview = data, content = <AccountAccess connector="gmail" />) {
  stubMenuDomApis()

  const bridge = {
    read: async () => overview,
    set: vi.fn(async () => 'now'),
    followDefault: vi.fn(async () => 'now'),
    agentsAt: async () => []
  }
  vi.stubGlobal('hermesDesktop', { portalAgentAccess: bridge })
  render(
    <QueryClientProvider client={new QueryClient()}>
      <I18nProvider>{content}</I18nProvider>
    </QueryClientProvider>
  )
  return bridge
}
beforeEach(() => {
  setPrimaryGateway({ request: async () => ({ agent: { id: 'home' } }) } as never)
  setPrimaryGatewayConnectionId('local')
})
afterEach(() => {
  cleanup()
  resetDesktopMetricsForTests()
  setPrimaryGateway(null)
  vi.unstubAllGlobals()
})
const click = (name: string | RegExp) => fireEvent.click(screen.getByRole('button', { name }))

it('changes followers together, removes just one profile and lets it follow again', async () => {
  resetDesktopMetricsForTests()
  const metrics = vi.fn(async (_method: string, _params?: Record<string, unknown>) => ({ ok: true }) as never)
  bindDesktopMetrics(metrics)
  expect(await setMetricsGate(captureDesktopMetricsGate, 'on')).toBe(true)
  const bridge = mount()
  const group = within(await screen.findByRole('group', { name: /Work.*a@example.org/ }))
  await group.findByText('This device')
  expect(group.queryByText('Scout')).toBeNull()
  expect(screen.queryByText('Private')).toBeNull()
  click(/^Hermes Read/)
  click('Full')
  await group.findByText('Can delete.')
  expect(group.getByRole('button', { name: /helper Same as Hermes Full/ })).toBeTruthy()
  click(/^Hermes Full/)
  click(/helper Same as Hermes Full/)
  click('Remove')
  await waitFor(() =>
    expect(bridge.set).toHaveBeenLastCalledWith({
      accountId: 'portal-7',
      agentId: 'home',
      profile: 'helper',
      permissions: { ...read, read: false }
    })
  )
  click(/same access as Hermes for all apps/i)
  await waitFor(() => expect(bridge.followDefault).toHaveBeenCalledWith('home', 'helper'))
  expect(
    metrics.mock.calls.filter(([method]) => method === 'shared_metrics.desktop_feature_use').map(([, params]) => params)
  ).toEqual([
    { area: 'desktop.agents.grants.opened:sheet:read' },
    { area: 'desktop.agents.grants.changed:sheet:full' },
    { area: 'desktop.agents.grants.taken_away:sheet:full' },
    { area: 'desktop.agents.grants.followed:sheet:full' }
  ])
  expect(group.getByRole('button', { name: /helper Same as Hermes Full/ })).toBeTruthy()
})

it('retries exactly the saved Watch change when it is still applying', async () => {
  const bridge = mount()
  bridge.set.mockResolvedValueOnce('applying')
  await screen.findByText('This device')
  click(/^Hermes Read/)
  click('Watch')
  await screen.findByText(/not in effect/)
  click('Try again')
  const edit = { agentId: 'home', profile: 'default', accountId: account.id, permissions: { ...read, watch: true } }
  await waitFor(() => expect(bridge.set.mock.calls).toEqual([[edit], [edit]]))
})

it('lets the person pick a level and Watch before adding a cloud agent, and returns focus', async () => {
  const bridge = mount()
  const trigger = await screen.findByRole('button', { name: /Let another agent/ })
  fireEvent.click(trigger)
  const dialog = await screen.findByRole('dialog')
  fireEvent.keyDown(dialog, { key: 'Escape' })
  await waitFor(() => expect(trigger.ownerDocument.activeElement).toBe(trigger))
  fireEvent.click(trigger)
  fireEvent.click(within(screen.getByRole('dialog')).getByRole('button', { name: /Scout/ }))
  click('Read + Write')
  click('Watch')
  expect(bridge.set).not.toHaveBeenCalled()
  click('Give access')
  await waitFor(() =>
    expect(bridge.set).toHaveBeenCalledWith({
      accountId: 'portal-7',
      agentId: 'bot',
      profile: 'default',
      permissions: { ...read, write: true, watch: true }
    })
  )
  await waitFor(() => expect(trigger.ownerDocument.activeElement).toBe(trigger))
  expect(screen.queryByRole('dialog')).toBeNull()
})

it('shows each agent once across accounts and excludes agents without access', async () => {
  const cards = deriveCards({ hosted: [{ slug: 'gmail', enabled: true, connected: true }], local: [] })
  mount(
    {
      ...data,
      accounts: [account, { ...account, id: 'second' }],
      agents: data.agents.map(row => ({
        ...row,
        profiles: row.profiles.map(entry =>
          row.id === 'home' && entry.customized ? { ...entry, accounts: { 'portal-7': read, second: read } } : entry
        )
      }))
    },
    <ConnectionsDirectoryRedesign
      cards={cards}
      filter={EMPTY_CONNECTIONS_FILTER}
      mode="simple"
      onCtaClick={() => {}}
      onFilterChange={() => {}}
      onOpenCard={() => {}}
      onSelectCategory={() => {}}
    />
  )
  expect(await screen.findByRole('img', { name: 'Hermes, helper' }, { timeout: 1500 })).toBeTruthy()
})
