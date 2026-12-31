import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, renderHook } from '@testing-library/react'
import type { ComponentProps } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import { $agentChatDepths, resetAgentChatPages, setAgentChatPages } from '@/store/agent-chat-pages'
import { agentSidebarKey } from '@/store/agent-sidebar-preferences'
import { $profiles } from '@/store/profile'
import { $messagingSessions, $messagingTruncated } from '@/store/session'
import { makeSessionInfo } from '@/test/session-info'

import type { PortalSidebar } from './portal/portal-sidebar'
import { useAgentSidebar } from './use-agent-sidebar'

afterEach(() => {
  cleanup()
  resetAgentChatPages()
  $messagingSessions.set([])
  $messagingTruncated.set(false)
  $profiles.set([])
})

it.each([
  { depth: undefined, paged: 1, says: 'pages the platforms too when Load more fell back to the shared list' },
  { depth: 105, paged: 0, says: 'leaves the platforms alone when the agent was read by itself' }
])('$says', async ({ depth, paged }) => {
  const key = agentSidebarKey({ connectionId: null, profile: 'default' })
  $profiles.set([{ is_default: true, name: 'default' }] as never)
  $messagingSessions.set([makeSessionInfo({ connection_id: 'local', id: 'tg', source: 'telegram' })])
  $messagingTruncated.set(true)
  setAgentChatPages({ [key]: { loaded: 1, messaging: true, recents: false, total: 3 } })
  const onLoadMoreMessaging = vi.fn(async () => {})
  const onLoadMoreSessions = vi.fn(async () => $agentChatDepths.set(depth ? { [key]: depth } : {}))
  const props = { onLoadMoreMessaging, onLoadMoreSessions } as unknown as ComponentProps<typeof PortalSidebar>

  const { result } = renderHook(() => useAgentSidebar(props), {
    wrapper: ({ children }) => (
      <MemoryRouter>
        <QueryClientProvider client={new QueryClient()}>{children}</QueryClientProvider>
      </MemoryRouter>
    )
  })

  await act(async () => result.current.loadMore(result.current.agents.agents[0]))

  expect(onLoadMoreSessions).toHaveBeenCalledTimes(1)
  expect(onLoadMoreMessaging).toHaveBeenCalledTimes(paged)
})
