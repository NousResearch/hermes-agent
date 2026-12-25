import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { queryClient } from '@/lib/query-client'
import { setPrimaryGateway, setPrimaryGatewayConnectionId } from '@/store/gateway'

import { invalidateConnectors } from '../data/keys'

import {
  accessLevel,
  changeAccess,
  type Edit,
  effectiveProfile,
  listAgents,
  listedFor,
  none,
  type Overview
} from './model'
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
const here = { default: 'home' }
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
    listedFor(listAgents(data, here, [{ connectionId: 'local', name: 'triage' }], new Map()), 'work').map(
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
    here,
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
  expect(listAgents({ ...overview, agents }, here, [], new Map()).map(row => row.addedAt)).toEqual([
    null,
    '2026-06-01T00:00:00Z',
    '2026-07-01T00:00:00Z'
  ])
})

it('puts each profile on this device under the agent its own login speaks for', () => {
  const agents = [
    { ...main, id: 'solo', name: 'Solo', profiles: [{ profile: 'shares', customized: true, accounts: {} }] },
    { ...main, id: 'away', name: 'Office' },
    { ...main, profiles: [...main.profiles, { profile: 'alone', customized: true, accounts: {} }] }
  ]
  const known = ['default', 'shares', 'alone', 'stranger'].map(name => ({ connectionId: 'local', name }))
  const logins = { default: 'home', shares: 'home', alone: 'solo', stranger: 'someone-else' }
  const rows = (map: typeof logins | null) => listAgents({ ...overview, agents }, map, known, new Map())

  expect(rows(logins).map(row => [row.group, row.agentId, row.name, row.connectionId])).toEqual([
    ['local', 'home', 'Hermes', 'local'],
    ['local', 'home', 'shares', 'local'],
    ['local', 'solo', 'Solo', undefined],
    ['local', 'solo', 'alone', 'local'],
    ['other', 'away', 'Office', undefined]
  ])
  expect(rows(null)).toEqual([])
})

afterEach(() => {
  cleanup()
  queryClient.clear()
  setPrimaryGateway(null)
  vi.unstubAllGlobals()
})

function localGateway(request: () => Promise<unknown>) {
  setPrimaryGateway({ request } as never)
  setPrimaryGatewayConnectionId('local')
}

beforeEach(() => localGateway(async () => ({ agent: { id: 'home' }, profile_agents: here })))

/** A Portal that keeps what it is sent. */
function portal() {
  const held = { data: overview }
  const store = (edit: Edit) => {
    held.data = changeAccess(held.data, edit)
  }
  const saved = async (edit: Edit): Promise<'applying' | 'now'> => {
    store(edit)
    return 'now'
  }
  return {
    held,
    store,
    agentsAt: async () => [],
    followDefault: vi.fn((agentId: string, profile: string) => saved({ agentId, profile })),
    read: vi.fn(async () => held.data),
    set: vi.fn(saved)
  }
}

function mount(bridge = portal(), client = new QueryClient(), bootstrapNeeded = false) {
  vi.stubGlobal('hermesDesktop', {
    portalAgentAccess: bridge,
    probeLocalBackend: async () => ({ bootstrapNeeded })
  })
  const wrapper = ({ children }: { children: ReactNode }) => (
    <QueryClientProvider client={client}>{children}</QueryClientProvider>
  )
  const { result, unmount } = renderHook(() => useAgentAccess('sheet'), { wrapper })
  const current = () => result.current
  const of = (id: string) => current().agents.find(row => row.profile === 'default')?.accounts[id]
  const kinds = () => current().notices.map(notice => notice.kind)
  const idle = () => waitFor(() => expect([client.isMutating(), client.isFetching()]).toEqual([0, 0]))
  return { bridge, client, current, idle, kinds, of, permissions: () => of('work'), unmount }
}

it('shows both quick edits immediately, sends them in order and rolls back only the refused edit', async () => {
  const first = Promise.withResolvers<'now'>()
  const second = Promise.withResolvers<'now'>()
  const { bridge, idle, current, kinds, permissions } = mount()
  await waitFor(() => expect(permissions()).toEqual(full))
  bridge.set
    .mockImplementationOnce(edit => first.promise.finally(() => bridge.store(edit)))
    .mockImplementationOnce(() => second.promise)
  act(() => current().save(change))
  await waitFor(() => expect(permissions()).toEqual(read))
  const last = { ...read, watch: true }
  act(() => current().save({ ...change, permissions: last }))
  await waitFor(() => expect(permissions()).toEqual(last))
  expect(bridge.set).toHaveBeenCalledTimes(1)
  first.resolve('now')
  await waitFor(() => expect(bridge.set).toHaveBeenLastCalledWith({ ...change, permissions: last }))
  second.reject(new Error('gone'))
  await waitFor(() => expect(kinds()).toEqual(['failed']))
  await idle()
  expect([permissions(), kinds()]).toEqual([read, ['failed']])
})

it.each(['failed', 'applying'] as const)(
  'keeps saying a change %s when a later one to another account succeeds',
  async kind => {
    const first = Promise.withResolvers<'applying'>()
    const { bridge, current, idle, kinds, of } = mount()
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
    await idle()
    expect([kinds(), of('personal')]).toEqual([[kind], read])
    // The next change says the person has seen what failed. What is not in force yet still is not.
    act(() => current().save({ ...change, accountId: 'personal', permissions: full }))
    await idle()
    expect(kinds()).toEqual(kind === 'applying' ? ['applying'] : [])
  }
)

const reset = { agentId: 'home', profile: 'triage' }
const give = { ...reset, accountId: 'work', permissions: full }
const take = { ...give, permissions: none }

it.each([
  ['a later choice for the account', give, take],
  ['a later reset of the profile', take, reset],
  ['a later choice after a reset', reset, take]
] as const)('never tries an older change again over %s', async (_, older, newer) => {
  const { bridge, current, idle, kinds, permissions } = mount()
  await waitFor(() => expect(permissions()).toEqual(full))
  const answers = [0, 1, 2].map(() => Promise.withResolvers<'applying' | 'now'>())
  const [first, refused, second] = answers
  let sent = 0
  const answer = async (edit: Edit) => {
    const reply = await answers[sent++].promise
    bridge.store(edit)
    return reply
  }
  bridge.set.mockImplementation(answer)
  bridge.followDefault.mockImplementation((agentId, profile) => answer({ agentId, profile }))

  act(() => current().save(older))
  act(() => current().save(newer))
  first.resolve('applying')
  await waitFor(() => expect(sent).toBe(2))
  // Offered now, it would be sent after the newer change and undo it.
  expect(kinds()).toEqual([])
  refused.reject(new Error('gone'))
  await idle()
  expect(kinds()).toEqual(['applying', 'failed'])
  act(() => current().save(newer))
  second.resolve('now')
  await idle()
  expect(kinds()).toEqual([])
  expect(bridge.held.data).toEqual(changeAccess(changeAccess(overview, older), newer))
})

it('builds the next change on the last one when the Portal is read while it is being saved', async () => {
  const write = Promise.withResolvers<'now'>()
  const { bridge, client, current, idle, permissions } = mount()
  await waitFor(() => expect(permissions()).toEqual(full))
  await idle()
  bridge.set.mockImplementationOnce(edit => write.promise.finally(() => bridge.store(edit)))
  act(() => current().save(change))
  await act(() => client.invalidateQueries())
  expect(bridge.read).toHaveBeenCalledTimes(2)
  await waitFor(() => expect(permissions()).toEqual(read))
  write.resolve('now')
  await idle()
  act(() => current().save({ ...change, permissions: { ...permissions()!, watch: true } }))
  await idle()
  expect(bridge.held.data).toEqual(changeAccess(overview, { ...change, permissions: { ...read, watch: true } }))
})

it('drops a read that began before a change was saved, though another change is still waiting', async () => {
  const late = Promise.withResolvers<Overview>()
  const second = Promise.withResolvers<'now'>()
  const { bridge, client, current, idle, of } = mount()
  await waitFor(() => expect(of('work')).toEqual(full))
  await idle()
  bridge.read.mockImplementationOnce(() => late.promise)
  bridge.set.mockImplementationOnce(async edit => {
    bridge.store(edit)
    return 'now'
  })
  bridge.set.mockImplementationOnce(() => second.promise)
  act(() => {
    void client.invalidateQueries()
    current().save(change)
    current().save({ ...change, accountId: 'personal' })
  })
  await waitFor(() => expect(bridge.set).toHaveBeenCalledTimes(2))
  late.resolve(overview)
  await act(async () => new Promise(resolve => setTimeout(resolve, 20)))
  expect([of('work'), of('personal')]).toEqual([read, read])
  second.resolve('now')
  await idle()
})

it('believes the Portal when it saved a change and its answer was lost', async () => {
  const { bridge, current, idle, kinds, permissions } = mount()
  await waitFor(() => expect(permissions()).toEqual(full))
  bridge.set.mockImplementationOnce(async edit => {
    bridge.store(edit)
    throw new Error('502')
  })
  act(() => current().save(change))
  await waitFor(() => expect(bridge.set).toHaveBeenCalled())
  await idle()
  expect([permissions(), kinds()]).toEqual([read, []])
})

it('reads access again after an account comes or goes', async () => {
  const { bridge, current } = mount(portal(), queryClient)
  await waitFor(() => expect(current().accounts).toHaveLength(2))
  bridge.held.data = { ...overview, accounts: [account] }
  act(() => invalidateConnectors('default', 'list', 'accounts'))
  await waitFor(() => expect(current().accounts).toHaveLength(1))
})

it('tells the person that a change failed after they left the page and came back', async () => {
  const write = Promise.withResolvers<'now'>()
  const { bridge, client, current, permissions, unmount } = mount()
  await waitFor(() => expect(permissions()).toEqual(full))
  bridge.set.mockImplementationOnce(() => write.promise)
  act(() => current().save(change))
  await waitFor(() => expect(permissions()).toEqual(read))
  unmount()
  await new Promise(resolve => setTimeout(resolve, 20)) // The cache may drop what no page shows.
  write.reject(new Error('gone'))
  await waitFor(() => expect(client.isMutating()).toBe(0))
  const again = mount(portal(), client)
  await waitFor(() => expect(again.permissions()).toEqual(full))
  await again.idle()
  expect(again.kinds()).toEqual(['failed'])
})

it('lists nobody until it knows which agent this device is', async () => {
  const local = Promise.withResolvers<unknown>()
  localGateway(() => local.promise)
  const { bridge, current } = mount()
  await waitFor(() => expect(bridge.read).toHaveBeenCalled())
  await act(async () => undefined)
  expect([current().agents, current().accounts]).toEqual([[], []])
  local.resolve({ agent: { id: 'home' }, profile_agents: here })
  await waitFor(() => expect(current().agents.map(row => row.group)).toEqual(['local']))
})

it('says so when this device cannot say which agent it is, and lists no machine that could be it', async () => {
  localGateway(() => Promise.reject(new Error('down')))
  const cloud = { ...main, id: 'bot', kind: 'hosted' as const, name: 'Sandbox' }
  const bridge = portal()
  bridge.held.data = { ...overview, agents: [main, cloud] }
  const { current } = mount(bridge)
  await waitFor(() => expect(current().failed).toBe(true))
  expect(current().agents.map(row => row.name)).toEqual(['Sandbox'])
  localGateway(async () => ({ agent: { id: 'home' }, profile_agents: here }))
  await act(() => current().refresh())
  await waitFor(() => expect(current().agents.map(row => row.name)).toEqual(['Hermes', 'Sandbox']))
  expect(current().failed).toBe(false)
})

it('lists every machine as another device where Hermes is not installed', async () => {
  localGateway(() => Promise.reject(new Error('nothing to ask')))
  const { current } = mount(portal(), new QueryClient(), true)
  await waitFor(() => expect(current().agents.map(row => [row.group, row.name])).toEqual([['other', 'Laptop']]))
  expect(current().failed).toBe(false)
})

it.each([
  [null, false],
  [{ id: 'home' }, true]
])('reports a failing Portal only to a person with agent access (%j)', async (agent, failed) => {
  const request = vi.fn(async () => ({ agent }))
  localGateway(request)
  const bridge = portal()
  bridge.read.mockRejectedValue(new Error('down'))
  const { current } = mount(bridge)
  await waitFor(() => expect(request).toHaveBeenCalled())
  await waitFor(() => expect(current().failed).toBe(failed))
})
