import { QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { queryClient } from '@/lib/query-client'

import { useMcpServers } from './use-mcp-servers'

vi.mock('./use-mcp-probes', () => ({ useMcpProbes: () => ({ probes: {} }) }))

afterEach(() => {
  cleanup()
  queryClient.clear()
  vi.unstubAllGlobals()
})

it('removes only the selected server when another writer added a server after load', async () => {
  let servers: Record<string, unknown> = { 'old server': { command: 'old' } }
  const api = vi.fn(async ({ path, method, body }) => {
    if (path === '/api/config') {
      return { mcp_servers: { ...servers } }
    }
    if (method === 'PUT') {
      servers = body.servers
    } else if (method === 'DELETE' && path === '/api/mcp/servers/old%20server') {
      delete servers['old server']
    }

    return { ok: true }
  })
  vi.stubGlobal('hermesDesktop', { api })
  const { result } = renderHook(() => useMcpServers({ gateway: null, profile: 'ops' }), {
    wrapper: ({ children }) => <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
  })
  await waitFor(() => expect(result.current.names).toEqual(['old server']))
  servers.newer = { command: 'new' }
  await act(async () => {
    expect(await result.current.removeServer('old server')).toBe(true)
  })

  expect(servers).toEqual({ newer: { command: 'new' } })
  expect(api).toHaveBeenCalledWith(
    expect.objectContaining({ method: 'DELETE', path: '/api/mcp/servers/old%20server', profile: 'ops' })
  )
  await waitFor(() => expect(result.current.names).toEqual(['newer']))
})
