import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, render } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { StableNavigateProvider } from '@/app/stable-navigate'
import { SidebarProvider } from '@/components/ui/sidebar'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { createClientSessionState, sessionTitle } from '@/lib/chat-runtime'
import type * as ChatRuntime from '@/lib/chat-runtime'
import { $sidebarAgentExpanded } from '@/store/agent-sidebar-preferences'
import { $pinnedSessionIds, setSidebarOrdering } from '@/store/layout'
import { $profiles } from '@/store/profile'
import { $selectedStoredSessionId, $sessions, $sessionsLoading } from '@/store/session'
import { $sessionTiles, clearAllSessionStates, publishSessionState } from '@/store/session-states'
import { setPortalPreferred } from '@/store/shell-variant'
import { makeSessionInfo } from '@/test/session-info'

import { AGENT_CHAT_CAP } from './portal/agent-chat-cap'
import { PortalSidebar } from './portal/portal-sidebar'

// Every stored row derives its title once per render, so calls per row id are that row's renders.
vi.mock('@/lib/chat-runtime', async importOriginal => {
  const actual = await importOriginal<typeof ChatRuntime>()

  return { ...actual, sessionTitle: vi.fn(actual.sessionTitle) }
})

// The screen-reader region derives titles too, from a store listener and not a render.
vi.mock('./portal/portal-sidebar-live-region', () => ({ PortalSidebarLiveRegion: () => null }))

vi.mock('@/plugins/hermes-bots/i18n', async original =>
  (await import('@/test/bots-screen-mocks')).botsI18nMock(original)
)

const noop = () => {}

function mount() {
  return render(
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
                onLoadMoreSessions={noop}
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
}

/** Row id → renders since the last `mockClear`. */
function rowRenders(): Record<string, number> {
  const counts: Record<string, number> = {}

  for (const [row] of vi.mocked(sessionTitle).mock.calls) {
    counts[row.id] = (counts[row.id] ?? 0) + 1
  }

  return counts
}

const titles = (container: HTMLElement) =>
  Array.from(container.querySelectorAll<HTMLElement>('.portal-session-row [data-slot="row-button"]')).map(
    row => row.getAttribute('aria-label') ?? row.textContent ?? ''
  )

const turn = (id: string, busy: boolean) =>
  act(() => publishSessionState(`rt-${id}`, { ...createClientSessionState(id), busy }))

describe('Portal sidebar render boundary', () => {
  beforeEach(() => {
    setPortalPreferred(true)
    clearAllSessionStates()
    $apiRequestScope.set({ connectionId: null, profile: null })
    $profiles.set([{ name: 'default', is_default: true }] as typeof $profiles.value)
    $sidebarAgentExpanded.set({})
    $pinnedSessionIds.set([])
    $selectedStoredSessionId.set(null)
    $sessionTiles.set([])
    $sessionsLoading.set(false)
    setSidebarOrdering('updated')
  })

  afterEach(async () => {
    cleanup()
    // Radix restores focus on the next task; finish before JSDOM is torn down.
    await new Promise(resolve => setTimeout(resolve, 0))
    clearAllSessionStates()
    setSidebarOrdering('updated')
    setPortalPreferred(false)
    $sessions.set([])
  })

  it("re-renders only the row whose status flipped, in a folded agent list and for a chat it doesn't show", () => {
    // More chats than the cap, so the list's fold reads live status too.
    const ids = Array.from({ length: AGENT_CHAT_CAP + 3 }, (_, i) => `chat-${i}`)

    $sessions.set(ids.map(id => makeSessionInfo({ id, profile: 'default', title: `Chat ${id}` })))

    const { container } = mount()
    const shown = container.querySelectorAll('.portal-session-row').length

    expect(shown).toBe(AGENT_CHAT_CAP)

    vi.mocked(sessionTitle).mockClear()
    turn('chat-1', true)

    expect(container.querySelector('.portal-session-row[data-working="true"]')?.textContent).toContain('Chat chat-1')
    expect(rowRenders()).toEqual({ 'chat-1': expect.any(Number) })

    vi.mocked(sessionTitle).mockClear()
    turn('chat-1', false)

    expect(container.querySelector('.portal-session-row[data-working="true"]')).toBeNull()
    expect(rowRenders()).toEqual({ 'chat-1': expect.any(Number) })

    // A chat no list shows (another window's, a subagent's) re-renders nothing.
    vi.mocked(sessionTitle).mockClear()
    turn('elsewhere', true)

    expect(rowRenders()).toEqual({})
  })

  it('still re-sorts on a status flip while the list is ordered by status', () => {
    $sessions.set(['a', 'b', 'c'].map(id => makeSessionInfo({ id, profile: 'default', title: `Chat ${id}` })))
    setSidebarOrdering('status')

    const { container } = mount()

    expect(titles(container)[0]).toContain('Chat a')

    turn('c', true)

    expect(titles(container)[0]).toContain('Chat c')
  })
})
