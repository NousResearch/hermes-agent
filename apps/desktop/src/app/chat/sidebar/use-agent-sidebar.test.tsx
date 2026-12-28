import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import type { ComponentProps } from 'react'
import { afterEach, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import * as apiClient from '@/api/client'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { _resetConnectionSocketsForTests, reportConnectionSocket } from '@/store/connection-sockets'
import { $fleetRoster } from '@/store/fleet-roster'
import { $profiles } from '@/store/profile'
import { $sessions } from '@/store/session'
import { makeSessionInfo } from '@/test/session-info'

import type { PortalSidebar } from './portal/portal-sidebar'
import { useAgentSidebar } from './use-agent-sidebar'

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  _resetConnectionSocketsForTests()
  $apiRequestScope.set({ connectionId: null, profile: null })
  $connectionsRegistry.set(null)
  $fleetRoster.set(null)
  $profiles.set([])
  $sessions.set([])
})

// Transferring an agent copies its chats, ids included, to a machine with its own install id.
it.each([
  { found: 'its title', title: 'Quokka plan' },
  { found: 'only its text', title: 'Weekend plan' }
])('keeps one row, with its actions, for a transferred chat found by $found', async ({ title }) => {
  const connections = [
    { id: 'local', installId: 'here', kind: 'local', label: 'This device' },
    { id: 'office', installId: 'there', kind: 'ssh', label: 'Office' }
  ].map(connection => ({ ...connection, tokenPreview: null, tokenSet: false }))

  $connectionsRegistry.set({ connections, primary: 'local', secureTokenStorage: true, version: 1 } as never)
  $apiRequestScope.set({ connectionId: 'local', profile: 'default' })
  $profiles.set([{ name: 'default', is_default: true }] as typeof $profiles.value)
  $fleetRoster.set({
    agents: [
      {
        connectionId: 'office',
        connectionKind: 'ssh',
        connectionLabel: 'Office',
        handle: 'default',
        profile: 'default'
      }
    ],
    primaryConnectionId: 'local',
    sources: [{ connectionId: 'office', error: 'connect-on-demand', kind: 'ssh', label: 'Office', reachable: true }]
  })
  reportConnectionSocket({}, 'office', 'open')
  $sessions.set([makeSessionInfo({ connection_id: 'local', id: 'moved', profile: 'default', title })])
  const api = vi
    .spyOn(apiClient, 'hermesApi')
    .mockResolvedValue({ results: [{ profile: 'default', session_id: 'moved', snippet: 'quokka', title }] } as never)

  const { result } = renderHook(
    () => useAgentSidebar({ onLoadMoreSessions: () => {} } as unknown as ComponentProps<typeof PortalSidebar>),
    { wrapper: ({ children }) => <QueryClientProvider client={new QueryClient()}>{children}</QueryClientProvider> }
  )
  act(() => result.current.setQuery('quokka'))
  await waitFor(() => expect(api).toHaveBeenCalledWith(expect.objectContaining({ connectionId: 'office' })))
  await waitFor(() => expect(result.current.search.pending).toBe(false))

  expect(result.current.rows.map(row => [row.connection_id, row.id])).toEqual([['local', 'moved']])
  expect([...result.current.shared.ambiguousIds]).toEqual([])
})
