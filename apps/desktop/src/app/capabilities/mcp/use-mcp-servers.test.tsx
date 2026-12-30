import { QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { ProfileScope } from '@/hermes'
import type { McpServers } from '@/lib/mcp-servers'
import { queryClient } from '@/lib/query-client'
import { $notifications, clearNotifications } from '@/store/notifications'

import { useMcpServers } from './use-mcp-servers'

const runProbe = vi.fn()

vi.mock('./use-mcp-probes', () => ({ useMcpProbes: () => ({ probes: {}, runProbe, setProbe: vi.fn() }) }))
const completeMcpOAuth = vi.hoisted(() => vi.fn())

vi.mock('@/lib/mcp-oauth-host', () => ({ completeMcpOAuth }))

beforeEach(() => {
  completeMcpOAuth.mockReset().mockRejectedValue(new Error('access_denied'))
})

afterEach(() => {
  cleanup()
  clearNotifications()
  queryClient.clear()
  vi.unstubAllGlobals()
})

/** A gateway holding `servers`; `result` is a page that loaded before anything else wrote to it. `refusal` is what
 *  its single-server routes answer instead of saving. */
async function openPage(servers: McpServers, refusal?: string, profile: ProfileScope = 'ops') {
  const disk = { servers }

  const api = vi.fn(async ({ path, method, body }) => {
    const [name, action] = path.replace('/api/mcp/servers', '').split('/').filter(Boolean).map(decodeURIComponent)

    if (path === '/api/config') {
      return { mcp_servers: structuredClone(disk.servers) }
    }

    if (refusal && name) {
      throw new Error(`Error invoking remote method 'hermes:api': Error: ${refusal}`)
    }

    if (method === 'DELETE') {
      delete disk.servers[name]
    } else if (method === 'PUT' && !name) {
      disk.servers = structuredClone(body.servers)
    } else if (method === 'PUT') {
      disk.servers[name] = { ...disk.servers[name], ...(action === 'tools' ? { tools: body } : body) }
    }

    return { ok: true, tools: [] }
  })

  vi.stubGlobal('hermesDesktop', { api })

  const { result } = renderHook(() => useMcpServers({ gateway: null, profile }), {
    wrapper: ({ children }) => <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
  })

  await waitFor(() => expect(result.current.names).toEqual(Object.keys(servers)))

  return { api, disk, result }
}

it('removes only the selected server when another writer added a server after load', async () => {
  const { api, disk, result } = await openPage({ 'old server': { command: 'old' } })
  disk.servers.newer = { command: 'new' }

  await act(async () => {
    expect(await result.current.removeServer('old server')).toBe(true)
  })

  expect(disk.servers).toEqual({ newer: { command: 'new' } })
  expect(api).toHaveBeenCalledWith(
    expect.objectContaining({ method: 'DELETE', path: '/api/mcp/servers/old%20server', profile: 'ops' })
  )
  await waitFor(() => expect(result.current.names).toEqual(['newer']))
})

type Page = Awaited<ReturnType<typeof openPage>>['result']

it.each<[string, (page: Page) => Promise<unknown>, McpServers]>([
  [
    'a switch',
    page => act(() => page.current.setServerEnabled('mine', false)),
    { mine: { command: 'a', enabled: false } }
  ],
  [
    'a tool filter',
    page => act(() => page.current.setServerTools('mine', ['x'], ['x', 'y'])),
    { mine: { command: 'a', tools: { exclude: ['x'] } } }
  ],
  [
    'Add',
    page => act(() => page.current.addServerEntry('added', { command: 'b' })),
    { added: { command: 'b' }, mine: { command: 'a' } }
  ],
  [
    'the JSON editor',
    async page => {
      act(() => page.current.setDraft(JSON.stringify({ mcpServers: { added: { command: 'b' } } })))
      await act(() => page.current.saveDoc())
    },
    { added: { command: 'b' } }
  ]
])('%s keeps a server another writer added after load', async (_label, save, expected) => {
  const { disk, result } = await openPage({ mine: { command: 'a' } })
  disk.servers.newer = { command: 'new' }

  await save(result)

  expect(disk.servers).toEqual({ ...expected, newer: { command: 'new' } })
})

it.each<[string, (page: Page) => Promise<unknown>, McpServers]>([
  ['Remove', page => act(() => page.current.removeServer('org/mine')), {}],
  [
    'the switch',
    page => act(() => page.current.setServerEnabled('org/mine', false)),
    { 'org/mine': { command: 'a', enabled: false } }
  ],
  [
    'the tool filter',
    page => act(() => page.current.setServerTools('org/mine', ['x'], ['x', 'y'])),
    { 'org/mine': { command: 'a', tools: { exclude: ['x'] } } }
  ]
])('%s works on a gateway whose routes cannot take a slash name, and only there', async (_label, save, expected) => {
  for (const [refusal, saved] of [
    ['405: {"detail":"Method Not Allowed"}', expected],
    ['409: {"detail":"managed install"}', { 'org/mine': { command: 'a' } }]
  ] as const) {
    const { disk, result } = await openPage({ 'org/mine': { command: 'a' } }, refusal)
    disk.servers.newer = { command: 'new' }

    await save(result)

    expect(disk.servers).toEqual({ ...saved, newer: { command: 'new' } })
    cleanup()
    queryClient.clear()
  }
})

it.each([
  ['an earlier sign-in is stored', { stored: true }, true],
  ['there is none', { stored: false }, false],
  // Before this route existed, the gateway deleted the earlier sign-in first.
  ['the gateway cannot say', new Error('405: {"detail":"Method Not Allowed"}'), false]
])('a failed sign-in offers Keep and Sign out only when %s', async (_label, answer, offered) => {
  const { api, result } = await openPage({ srv: { auth: 'oauth', url: 'https://mcp.example' } })
  const plain = api.getMockImplementation()!

  api.mockImplementation(async request => {
    if (request.path === '/api/mcp/servers/srv/auth') {
      if (answer instanceof Error) {
        throw answer
      }

      return { ok: true, tools: [], ...answer }
    }

    return plain(request)
  })

  await act(() => result.current.authenticate('srv'))

  const [toast] = $notifications.get()
  expect(toast.kind).toBe('error')
  expect([toast.action?.label, toast.secondaryAction?.label]).toEqual(
    offered ? ['Keep', 'Sign out'] : [undefined, undefined]
  )
  expect(toast.message.includes('Your previous sign-in to srv is still in use.')).toBe(offered)

  const signOut = expect.objectContaining({
    method: 'POST',
    path: '/api/mcp/servers/srv/sign-out',
    profile: 'ops'
  })

  toast.action?.onClick()
  expect(api).not.toHaveBeenCalledWith(signOut)

  if (offered) {
    act(() => toast.secondaryAction?.onClick())
    await waitFor(() => expect($notifications.get()[0].message).toBe('Signed out of srv.'))
    expect(api).toHaveBeenCalledWith(signOut)
  }
})

it('a retry takes down the earlier notice, whose Sign out would delete the new sign-in', async () => {
  const { api, result } = await openPage({ srv: { auth: 'oauth', url: 'https://mcp.example' } })
  const plain = api.getMockImplementation()!

  api.mockImplementation(async request =>
    request.path === '/api/mcp/servers/srv/auth' ? { ok: true, stored: true, tools: [] } : plain(request)
  )

  const offers = () => $notifications.get().filter(toast => toast.secondaryAction?.label === 'Sign out')

  await act(() => result.current.authenticate('srv'))
  expect(offers()).toHaveLength(1)

  completeMcpOAuth.mockResolvedValue({ tools: [] })
  await act(() => result.current.authenticate('srv'))
  expect(offers()).toHaveLength(0)
})

it('a discovered entry is saved only to its exact consented local owner', async () => {
  const local = { connectionId: 'local', profile: 'ops' } as const
  const { api, disk, result } = await openPage({}, undefined, local)
  const entry = { command: 'uvx', args: ['fixture-package'], tools: { include: [], resources: false, prompts: false }, connect_timeout: 1.5, timeout: 2 }
  await act(async () => {
    expect(await result.current.addServerEntry('fixture', entry, { connectionId: 'local', profile: 'other' })).toBe(false)
  })
  expect(disk.servers).toEqual({})
  expect(api.mock.calls.some(([request]) => request.method === 'PUT')).toBe(false)
  await act(async () => {
    expect(await result.current.addServerEntry('fixture', entry, local)).toBe(true)
  })
  expect(disk.servers).toEqual({ fixture: entry })
  expect(api).toHaveBeenCalledWith(expect.objectContaining({ method: 'PUT', connectionId: 'local', profile: 'ops' }))
})

it('a remote fresh config cannot accept a candidate approved for a local owner', async () => {
  const { api, disk, result } = await openPage({}, undefined, { connectionId: 'remote-fixture', profile: 'ops' })
  await act(async () => {
    expect(await result.current.addServerEntry('fixture', { command: 'uvx' }, { connectionId: 'local', profile: 'ops' })).toBe(false)
  })
  expect(disk.servers).toEqual({})
  expect(api.mock.calls.some(([request]) => request.method === 'PUT')).toBe(false)
})
