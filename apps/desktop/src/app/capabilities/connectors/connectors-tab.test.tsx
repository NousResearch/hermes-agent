import { QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { queryClient } from '@/lib/query-client'

import { ConnectorsTab } from './connectors-tab'
import { storeLocalServers } from './data/persist'

const profile = { connectionId: 'fixture-gateway', profile: 'fixture-profile' } as const

afterEach(() => {
  cleanup()
  queryClient.clear()
  vi.unstubAllGlobals()
})

describe('Connections server switches', () => {
  it('keeps last-known switches read-only until config arrives then saves to the configured server map', async () => {
    localStorage.setItem('hermes.connectors.identity.v4', JSON.stringify('guest'))
    storeLocalServers(profile, [{ enabled: true, name: 'fixture-server', status: 'unknown', target: '' }])

    const entry = { url: 'https://example.invalid/mcp' }
    let config = { mcp_servers: { 'fixture-server': { ...entry, enabled: true } } }
    const firstRead = Promise.withResolvers<typeof config>()
    const api = vi.fn(
      ({ body, method, path }: { body?: { servers: typeof config.mcp_servers }; method?: string; path: string }) => {
        if (path === '/api/config') {
          return firstRead.promise.then(() => config)
        }

        if (method === 'PUT' && path === '/api/mcp/servers' && body) {
          config = { mcp_servers: body.servers }

          return Promise.resolve({ ok: true })
        }

        return Promise.resolve({ ok: true, servers: [], tools: [] })
      }
    )
    vi.stubGlobal('hermesDesktop', { api })

    render(
      <MemoryRouter>
        <QueryClientProvider client={queryClient}>
          <I18nProvider>
            <ConnectorsTab gateway={null} profile={profile} />
          </I18nProvider>
        </QueryClientProvider>
      </MemoryRouter>
    )

    const toggle = screen.getByRole<HTMLButtonElement>('switch')
    expect(toggle.getAttribute('aria-checked')).toBe('true')
    expect(toggle.disabled).toBe(true)
    fireEvent.click(toggle)
    expect(api.mock.calls.some(([request]) => request.method === 'PUT')).toBe(false)

    await act(async () => firstRead.resolve(config))
    await waitFor(() => expect(toggle.disabled).toBe(false))
    fireEvent.click(toggle)

    await waitFor(() => expect(toggle.getAttribute('aria-checked')).toBe('false'))
    expect(api.mock.calls.filter(([request]) => request.method === 'PUT')).toEqual([
      [
        {
          body: { servers: { 'fixture-server': { ...entry, enabled: false } } },
          connectionId: profile.connectionId,
          method: 'PUT',
          path: '/api/mcp/servers',
          priority: 'foreground',
          profile: profile.profile
        }
      ]
    ])
  })
})
