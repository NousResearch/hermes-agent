import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { setPrimaryGateway, setPrimaryGatewayConnectionId } from '@/store/gateway'

import { accessLevel, changeAccess, effectiveProfile, listAgents, listedFor, none, type Overview } from './model'
import { useAgentAccess } from './use-agent-access'

const read = { read: true, write: false, delete: false, watch: false }
const full = { read: true, write: true, delete: true, watch: true }
const main = {
  id: 'home',
  kind: 'install',
  name: 'Laptop',
  createdAt: '',
  revoked: false,
  profiles: [{ profile: 'default', customized: false, accounts: {} }]
} satisfies Overview['agents'][number]
const account = { connector: 'gmail', id: 'personal', label: 'Personal', mailbox: null, named: true, usable: true }
const overview: Overview = { kind: 'access', agents: [main], accounts: [account, { ...account, id: 'work' }] }
const change = { agentId: 'home', accountId: 'work', profile: 'default', permissions: read }

it('keeps Watch independent and never rounds partial permissions up', () => {
  expect(
    [read, { ...read, write: true }, full, { ...read, read: false, write: true }, { ...read, delete: true }].map(
      accessLevel
    )
  ).toEqual(['read', 'readWrite', 'full', 'custom', 'custom'])
})

it('copies inherited accounts when customizing and follows later edits only after reset', () => {
  const custom = changeAccess(overview, { ...change, profile: 'triage' })
  const next = changeAccess(custom, { ...change, accountId: 'personal' })
  expect(effectiveProfile(next, next.agents[0], 'triage').accounts).toEqual({ personal: full, work: read })
  const reset = changeAccess(next, { agentId: 'home', profile: 'triage' })
  expect(effectiveProfile(reset, reset.agents[0], 'triage').accounts).toEqual({ personal: read, work: full })
})

it('lists who may use an account, and a profile kept from what its agent may use', () => {
  const other = {
    ...main,
    id: 'away',
    name: 'Office',
    profiles: [{ profile: 'default', customized: true, accounts: {} }]
  }
  const listed = (data: Overview) =>
    listedFor(listAgents(data, 'home', [{ connectionId: 'local', name: 'triage' }], new Map()), 'work').map(
      row => row.name
    )
  const own = changeAccess({ ...overview, agents: [main, other] }, { ...change, permissions: none, profile: 'triage' })
  expect(listed(own)).toEqual(['Hermes', 'triage'])
  expect(listed(changeAccess(own, { ...change, permissions: none }))).toEqual([])
})

it('names an agent elsewhere as the Portal does, whatever its own gateway calls it', () => {
  const others = [
    { ...main, id: 'away', name: 'office.local' },
    { ...main, id: 'gone', revoked: true },
    main,
    { ...main, id: 'bot', kind: 'hosted' as const, name: 'Sandbox' }
  ]
  const agents = listAgents(
    { ...overview, agents: others },
    'home',
    [
      { connectionId: 'local', name: 'default' },
      { connectionId: 'local', name: 'work', display_name: 'Writer' },
      { connectionId: 'box', name: 'default', display_name: 'Billing Bot' },
      { connectionId: 'box', name: 'triage', display_name: 'Hermes' },
      { connectionId: 'remote', name: 'stranger' }
    ],
    new Map([['bot', 'box']])
  )
  expect(agents.map(row => [row.group, row.name, row.follows, row.connectionId])).toEqual([
    ['local', 'Hermes', false, 'local'],
    ['local', 'Writer', true, 'local'],
    ['other', 'office.local', false, undefined],
    ['cloud', 'Sandbox', false, 'box'],
    ['cloud', 'triage', true, 'box']
  ])
})

it('tells two agents of one name apart by when they were added', () => {
  const twin = (id: string, createdAt: string) => ({ ...main, id, name: 'server', createdAt })
  const agents = [main, twin('one', '2026-06-01T00:00:00Z'), twin('two', '2026-07-01T00:00:00Z')]
  expect(listAgents({ ...overview, agents }, 'home', [], new Map()).map(row => row.addedAt)).toEqual([
    null,
    '2026-06-01T00:00:00Z',
    '2026-07-01T00:00:00Z'
  ])
})

afterEach(() => {
  cleanup()
  setPrimaryGateway(null)
  vi.unstubAllGlobals()
})

beforeEach(() => {
  setPrimaryGateway({ request: async () => ({ agent: { id: 'home' } }) } as never)
  setPrimaryGatewayConnectionId('local')
})

function mount(set: () => Promise<'applying' | 'now'>, client = new QueryClient(), read = async () => overview) {
  const bridge = { read: vi.fn(read), set: vi.fn(set), followDefault: vi.fn(), agentsAt: async () => [] }
  vi.stubGlobal('hermesDesktop', { portalAgentAccess: bridge })
  const wrapper = ({ children }: { children: ReactNode }) => (
    <QueryClientProvider client={client}>{children}</QueryClientProvider>
  )
  const { result, unmount } = renderHook(() => useAgentAccess('sheet'), { wrapper })
  const current = () => result.current
  const of = (id: string) => current().agents.find(row => row.profile === 'default')?.accounts[id]
  return { client, current, permissions: () => of('work'), of, bridge, unmount }
}

it('shows both quick edits immediately, sends them in order and rolls back only the refused edit', async () => {
  const first = Promise.withResolvers<'now'>()
  const second = Promise.withResolvers<'now'>()
  const { current, permissions, bridge } = mount(() => first.promise)
  await waitFor(() => expect(permissions()).toEqual(full))
  bridge.set.mockImplementationOnce(() => first.promise).mockImplementationOnce(() => second.promise)
  act(() => current().save(change))
  await waitFor(() => expect(permissions()).toEqual(read))
  const last = { ...read, watch: true }
  act(() => current().save({ ...change, permissions: last }))
  await waitFor(() => expect(permissions()).toEqual(last))
  expect(bridge.set).toHaveBeenCalledTimes(1)
  first.resolve('now')
  await waitFor(() => expect(bridge.set).toHaveBeenLastCalledWith({ ...change, permissions: last }))
  second.reject(new Error('gone'))
  await waitFor(() => expect(current().notices.map(notice => notice.kind)).toEqual(['failed']))
  expect(permissions()).toEqual(read)
})

it.each(['failed', 'applying'] as const)(
  'keeps saying a change %s when a later one to another account succeeds',
  async kind => {
    const first = Promise.withResolvers<'applying'>()
    const { current, of, bridge } = mount(async () => 'now')
    await waitFor(() => expect(of('work')).toEqual(full))
    bridge.set.mockImplementationOnce(() => first.promise)
    act(() => current().save(change))
    act(() => current().save({ ...change, accountId: 'personal' }))
    if (kind === 'failed') {
      first.reject(new Error('gone'))
    } else {
      first.resolve('applying')
    }
    await waitFor(() => expect(bridge.set).toHaveBeenCalledTimes(2))
    await waitFor(() => expect(current().notices.map(notice => notice.kind)).toEqual([kind]))
    expect(of('personal')).toEqual(read)
    // The next change says the person has seen what failed. What is not in force yet still is not.
    act(() => current().save({ ...change, accountId: 'personal', permissions: full }))
    await waitFor(() => expect(bridge.set).toHaveBeenCalledTimes(3))
    expect(current().notices.map(notice => notice.kind)).toEqual(kind === 'applying' ? ['applying'] : [])
  }
)

it('tells the person that a change failed after they left the page and came back', async () => {
  const write = Promise.withResolvers<'now'>()
  const { client, current, permissions, unmount } = mount(() => write.promise)
  await waitFor(() => expect(permissions()).toEqual(full))
  act(() => current().save(change))
  await waitFor(() => expect(permissions()).toEqual(read))
  unmount()
  await new Promise(resolve => setTimeout(resolve, 20)) // The cache may drop what no page shows.
  write.reject(new Error('gone'))
  await waitFor(() => expect(client.isMutating()).toBe(0))
  const again = mount(async () => 'now', client)
  await waitFor(() => expect(again.bridge.read).toHaveBeenCalled())
  await waitFor(() => expect(client.isFetching()).toBe(0))
  expect(again.current().notices.map(notice => notice.kind)).toEqual(['failed'])
  expect(again.permissions()).toEqual(full)
})

it('lists nobody until it knows which agent this device is', async () => {
  const local = Promise.withResolvers<{ agent: { id: string } }>()
  setPrimaryGateway({ request: () => local.promise } as never)
  setPrimaryGatewayConnectionId('local')
  const { bridge, current } = mount(async () => 'now')
  await waitFor(() => expect(bridge.read).toHaveBeenCalled())
  await act(async () => undefined)
  expect([current().agents, current().accounts]).toEqual([[], []])
  local.resolve({ agent: { id: 'home' } })
  await waitFor(() => expect(current().agents.map(row => row.group)).toEqual(['local']))
})

it.each([
  [null, false],
  [{ id: 'home' }, true]
])('reports a failing Portal only to a person with agent access (%j)', async (agent, failed) => {
  const request = vi.fn(async () => ({ agent }))
  setPrimaryGateway({ request } as never)
  setPrimaryGatewayConnectionId('local')
  const { current } = mount(
    async () => 'now',
    new QueryClient(),
    () => Promise.reject(new Error('down'))
  )
  await waitFor(() => expect(request).toHaveBeenCalled())
  await waitFor(() => expect(current().failed).toBe(failed))
})
