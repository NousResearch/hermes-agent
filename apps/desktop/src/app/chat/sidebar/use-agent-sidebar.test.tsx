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
import * as botChatRow from './simplified-bot-chat-row'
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

it('opens the Bot Chat of the agent whose text a search found, not as an ordinary chat (#175123)', async () => {
  $connectionsRegistry.set(null)
  $fleetRoster.set(null)
  $sessions.set([])
  $apiRequestScope.set({ connectionId: 'local', profile: 'default' })
  $profiles.set([
    { name: 'default', is_default: true },
    { name: 'research', is_default: false }
  ] as typeof $profiles.value)
  vi.spyOn(apiClient, 'hermesApi').mockImplementation(
    async request =>
      ({
        results: String(request.path).includes('profile=research')
          ? [{ profile: 'research', session_id: 'research-bot', snippet: 'quokka', title: 'Bot Chat' }]
          : []
      }) as never
  )
  const open = vi.spyOn(botChatRow, 'openAgentBotChat').mockReturnValueOnce(true).mockReturnValueOnce(false)
  const onResumeSession = vi.fn()

  const { result } = renderHook(
    () =>
      useAgentSidebar({ onLoadMoreSessions: () => {}, onResumeSession } as unknown as ComponentProps<
        typeof PortalSidebar
      >),
    { wrapper: ({ children }) => <QueryClientProvider client={new QueryClient()}>{children}</QueryClientProvider> }
  )
  expect(result.current.rows).toEqual([])
  act(() => result.current.setQuery('quokka'))
  await waitFor(() => expect(result.current.rows.map(row => row.id)).toEqual(['research-bot']))

  const [row] = result.current.rows
  act(() => result.current.shared.onResumeSession(row.id, row))
  expect(open).toHaveBeenCalledWith(expect.objectContaining({ profile: 'research' }))
  expect(onResumeSession).not.toHaveBeenCalled()

  // Bot Mode is off: the chat itself still opens.
  act(() => result.current.shared.onResumeSession(row.id, row))
  expect(onResumeSession).toHaveBeenCalledWith('research-bot', row)
})
