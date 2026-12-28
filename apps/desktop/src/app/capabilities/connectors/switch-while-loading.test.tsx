import { QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { queryClient } from '@/lib/query-client'

import { ConnectorsTab } from './connectors-tab'
import { storeLocalServers } from './data/persist'

const profile = { connectionId: 'fixture-gateway', profile: 'fixture-profile' } as const

afterEach(() => {
  cleanup()
  queryClient.clear()
  localStorage.clear()
  vi.unstubAllGlobals()
})

it.each([
  ['saves', false],
  ['is refused', true]
])(
  'a switch flipped before the config arrives moves at once and shows the saved value when it %s',
  async (_, refused) => {
    localStorage.setItem('hermes.connectors.identity.v4', JSON.stringify('guest'))
    storeLocalServers(profile, [{ enabled: true, name: 'fixture-server', status: 'unknown', target: '' }])

    const disk = { enabled: true }
    const firstRead = Promise.withResolvers<void>()

    const api = vi.fn(async ({ body, method, path }) => {
      if (path === '/api/config') {
        // The first read was answered before the flip.
        const seen = { mcp_servers: { 'fixture-server': { ...disk, url: 'https://example.invalid/mcp' } } }
        await firstRead.promise

        return seen
      }

      if (method === 'PUT') {
        if (refused) {
          throw new Error('409: {"detail":"managed install"}')
        }

        expect(path).toBe('/api/mcp/servers/fixture-server/enabled')
        disk.enabled = body.enabled
      }

      return { ok: true, servers: [], tools: [] }
    })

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

    const shown = () => screen.getByRole('switch').getAttribute('aria-checked')
    expect(shown()).toBe('true')

    fireEvent.click(screen.getByRole('switch'))
    expect(shown()).toBe('false')

    await waitFor(() => expect(api.mock.calls.some(([request]) => request.method === 'PUT')).toBe(true))

    if (!refused) {
      expect(shown()).toBe('false')
    }

    await act(async () => firstRead.resolve())
    await waitFor(() => expect(queryClient.isFetching()).toBe(0))

    expect(disk.enabled).toBe(refused)
    expect(shown()).toBe(String(refused))
  }
)
