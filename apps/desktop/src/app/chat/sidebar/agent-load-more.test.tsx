// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, renderHook, screen, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import * as apiClient from '@/api/client'
import { useSessionListActions } from '@/app/session/hooks/use-session-list-actions'
import { StableNavigateProvider } from '@/app/stable-navigate'
import { SidebarProvider } from '@/components/ui/sidebar'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { resetAgentChatPages } from '@/store/agent-chat-pages'
import { $portalAgentChatExpansion, $sidebarAgentExpanded } from '@/store/agent-sidebar-preferences'
import { $sessionsLimit, resetSessionsLimit } from '@/store/layout'
import { $profiles, ALL_PROFILES } from '@/store/profile'
import { $selectedStoredSessionId, $sessionProfilesTruncated, $sessions } from '@/store/session'
import { setPortalPreferred } from '@/store/shell-variant'
import { makeSessionInfo } from '@/test/session-info'

import { PortalSidebar } from './portal/portal-sidebar'

// Bot Mode's copy hook reads the plugin runtime, which this harness never boots.
vi.mock('@/plugins/hermes-bots/i18n', async original =>
  (await import('@/test/bots-screen-mocks')).botsI18nMock(original)
)

const noop = () => {}

beforeEach(() => {
  setPortalPreferred(true)
  $apiRequestScope.set({ connectionId: null, profile: null })
  $sidebarAgentExpanded.set({})
  $portalAgentChatExpansion.set({})
  $sessionProfilesTruncated.set({})
  $sessions.set([])
  $profiles.set([
    { name: 'default', is_default: true },
    { name: 'research', display_name: 'Research', is_default: false }
  ] as typeof $profiles.value)
})

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  setPortalPreferred(false)
  $portalAgentChatExpansion.set({})
  $selectedStoredSessionId.set(null)
  $sessionProfilesTruncated.set({})
  $sessions.set([])
  resetSessionsLimit()
  resetAgentChatPages()
})

// #169998: with the shared window full of newer chats, a quiet agent showed no Load more, or (once
// flagged) one that raised a window the backend had already capped.
it.each([false, true])('loads a quiet agent’s older chats from its own Load more (server flag: %s)', async flagged => {
  const busy = Array.from({ length: 500 }, (_, i) =>
    makeSessionInfo({ id: `busy-${i}`, last_active: 1_000 - i, profile: 'default' })
  )

  const older = makeSessionInfo({ id: 'old', last_active: 1, profile: 'research', title: 'Older research' })

  const request = vi.spyOn(apiClient, 'hermesApi').mockImplementation(async ({ path }) => {
    if (path.startsWith('/api/profiles/sessions?')) {
      return { profile_totals: { research: 1 }, sessions: [older], total: 1 } as never
    }

    if (path.startsWith('/api/profiles/sessions/sidebar')) {
      return {
        cron: { sessions: [] },
        messaging: { sessions: [] },
        recents: {
          profiles_truncated: { default: true, research: flagged },
          profiles_usage: { research: { cost_usd: 0, sessions: 1, tokens: 0 } },
          sessions: busy
        }
      } as never
    }

    return [] as never
  })

  $sessionsLimit.set(500)
  $selectedStoredSessionId.set('busy-0')
  const { result } = renderHook(() => useSessionListActions({ profileScope: ALL_PROFILES }))
  await act(async () => result.current.refreshSessions())
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter>
        <StableNavigateProvider>
          <RootTooltipProvider>
            <SidebarProvider>
              <PortalSidebar
                currentView="chat"
                onArchiveSession={noop}
                onBranchSession={noop}
                onDeleteSession={noop}
                onLoadMoreSessions={result.current.loadMoreSessions}
                onManageCronJob={noop}
                onNavigate={noop}
                onNewSessionInWorkspace={noop}
                onNewSessionSplit={noop}
                onResumeSession={noop}
                onRetrySessions={noop}
                onTriggerCronJob={async () => {}}
              />
            </SidebarProvider>
          </RootTooltipProvider>
        </StableNavigateProvider>
      </MemoryRouter>
    </QueryClientProvider>
  )
  const research = () => within(screen.getByRole('group', { name: /^Research ·/ }))

  fireEvent.click(await research().findByRole('button', { name: 'Load more' }))
  expect(await research().findByText('Older research')).toBeTruthy()
  expect(research().queryByRole('button', { name: 'Load more' })).toBeNull()

  const pages = request.mock.calls.filter(([call]) => call.path.startsWith('/api/profiles/sessions?'))
  expect(pages.map(([call]) => call.profile)).toEqual(['research'])
  expect($sessions.get().filter(row => row.profile === 'default')).toHaveLength(500)
  expect($selectedStoredSessionId.get()).toBe('busy-0')

  // A relaunch or machine switch starts from the saved positions and still finds the chat.
  await act(async () => {
    $sessions.set([])
    resetSessionsLimit()
    resetAgentChatPages()
    await result.current.refreshSessions()
  })
  expect(await research().findByText('Older research')).toBeTruthy()
})
