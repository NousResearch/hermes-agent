import { QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, renderHook, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import type { McpServers } from '@/lib/mcp-servers'
import { queryClient } from '@/lib/query-client'

import { useMcpServers } from '../mcp/use-mcp-servers'

import { AddServerDialog } from './add-dialog'

const profile = { connectionId: 'test-connection', profile: 'test-profile' } as const

function AddForm() {
  const controller = useMcpServers({ gateway: null, profile })

  return <AddServerDialog controller={controller} onOpenChange={() => {}} open profile={profile} />
}

afterEach(() => {
  cleanup()
  queryClient.clear()
  vi.unstubAllGlobals()
})

describe('adding an MCP server', () => {
  it('does not replace existing servers while configuration is loading, then appends to the loaded map', async () => {
    const existing = { existing: { command: 'fixture-existing' } }
    const firstRead = Promise.withResolvers<{ mcp_servers: McpServers }>()
    const writes: Array<{ connectionId?: string; profile?: string; servers: McpServers }> = []
    const api = vi.fn(
      (req: {
        body?: { servers: McpServers }
        connectionId?: string
        method?: string
        path: string
        profile?: string
      }) => {
        if (req.path === '/api/config') {
          return firstRead.promise
        }

        if (req.method === 'PUT' && req.path === '/api/mcp/servers' && req.body) {
          writes.push({ connectionId: req.connectionId, profile: req.profile, servers: req.body.servers })
          return Promise.resolve({ ok: true })
        }

        return Promise.resolve({ ok: true, servers: [], tools: [] })
      }
    )
    vi.stubGlobal('hermesDesktop', { api })

    render(
      <QueryClientProvider client={queryClient}>
        <I18nProvider>
          <AddForm />
        </I18nProvider>
      </QueryClientProvider>
    )

    fireEvent.change(screen.getByRole('textbox', { name: 'Name' }), { target: { value: 'added' } })
    fireEvent.change(screen.getByRole('textbox', { name: 'Command to launch' }), { target: { value: 'fixture-new' } })
    const save = screen.getByRole<HTMLButtonElement>('button', { name: 'Save' })

    await act(async () => {
      fireEvent.click(save)
    })
    expect(writes).toEqual([])
    expect(save.disabled).toBe(true)

    await act(async () => {
      firstRead.resolve({ mcp_servers: existing })
    })
    await waitFor(() => expect(save.disabled).toBe(false))
    fireEvent.click(save)
    await waitFor(() =>
      expect(writes).toEqual([{ ...profile, servers: { ...existing, added: { command: 'fixture-new' } } }])
    )
  })

  it('refuses other editor writes until it can distinguish configured from plugin servers', async () => {
    const firstRead = Promise.withResolvers<{ mcp_servers: McpServers }>()
    const writes: Array<{ body?: unknown; path: string }> = []
    const api = vi.fn((req: { body?: unknown; method?: string; path: string }) => {
      if (req.path === '/api/config') {
        return firstRead.promise
      }
      if (req.method === 'PUT') {
        writes.push({ body: req.body, path: req.path })
      }

      return Promise.resolve({ ok: true, servers: [], tools: [] })
    })
    vi.stubGlobal('hermesDesktop', { api })
    const { result } = renderHook(() => useMcpServers({ gateway: null, profile }), {
      wrapper: ({ children }) => (
        <QueryClientProvider client={queryClient}>
          <I18nProvider>{children}</I18nProvider>
        </QueryClientProvider>
      )
    })
    act(() => result.current.setDraft(JSON.stringify({ mcpServers: {} })))
    await act(async () => {
      await result.current.removeServer('remove-me')
      await result.current.setServerTools('remove-me', ['a'], ['a'])
      await result.current.saveDoc()
    })
    expect(writes).toEqual([])
    const keep = { command: 'fixture-keep' }
    await act(async () => {
      firstRead.resolve({ mcp_servers: { keep, 'remove-me': { command: 'fixture-removed' } } })
    })
    await waitFor(() => expect(result.current.names).toContain('remove-me'))
    await act(async () => {
      await result.current.removeServer('remove-me')
    })
    await act(async () => {
      await result.current.setServerTools('plugin-only', ['a'], ['a'])
    })
    expect(writes).toEqual([
      { body: { servers: { keep } }, path: '/api/mcp/servers' },
      { body: { exclude: ['a'] }, path: '/api/mcp/servers/plugin-only/tools' }
    ])
  })
})
