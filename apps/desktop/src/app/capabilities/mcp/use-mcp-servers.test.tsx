import { QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import type { McpServers } from '@/lib/mcp-servers'
import { queryClient } from '@/lib/query-client'

import { useMcpServers } from './use-mcp-servers'

vi.mock('./use-mcp-probes', () => ({ useMcpProbes: () => ({ probes: {} }) }))

afterEach(() => {
  cleanup()
  queryClient.clear()
  vi.unstubAllGlobals()
})

/** A gateway holding `servers`; `result` is a page that loaded before anything else wrote to it. `refusal` is what
 *  its single-server routes answer instead of saving. */
async function openPage(servers: McpServers, refusal?: string) {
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

  const { result } = renderHook(() => useMcpServers({ gateway: null, profile: 'ops' }), {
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
