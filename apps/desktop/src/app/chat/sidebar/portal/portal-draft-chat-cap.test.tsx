import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { StableNavigateProvider } from '@/app/stable-navigate'
import { SidebarProvider } from '@/components/ui/sidebar'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { $portalAgentChatExpansion } from '@/store/agent-sidebar-preferences'
import { $profiles } from '@/store/profile'
import { $freshDraftReady, $sessions, $sessionsLoading } from '@/store/session'
import { setPortalPreferred } from '@/store/shell-variant'
import { makeSessionInfo } from '@/test/session-info'

import { AGENT_CHAT_CAP } from './agent-chat-cap'
import { PortalSidebar } from './portal-sidebar'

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

beforeEach(() => {
  setPortalPreferred(true)
  $sessionsLoading.set(false)
})

afterEach(() => {
  cleanup()
  setPortalPreferred(false)
  $sessions.set([])
  $portalAgentChatExpansion.set({})
})

it('keeps all three baseline chats visible beside an open provisional draft with no Show more button', () => {
  $profiles.set([{ is_default: true, name: 'default' }] as typeof $profiles.value)
  $sessions.set([
    makeSessionInfo({ id: 'chat-3', last_active: 300, profile: 'default', title: 'Chat three' }),
    makeSessionInfo({ id: 'chat-2', last_active: 200, profile: 'default', title: 'Chat two' }),
    makeSessionInfo({ id: 'chat-1', last_active: 100, profile: 'default', title: 'Chat one' })
  ])
  $freshDraftReady.set(true)

  let view: ReturnType<typeof mount> | undefined

  try {
    view = mount()

    expect(view.container.querySelectorAll('.portal-session-row[data-provisional="true"]')).toHaveLength(1)
    expect(screen.getByText('Chat three')).toBeTruthy()
    expect(screen.getByText('Chat two')).toBeTruthy()
    expect(screen.getByText('Chat one')).toBeTruthy()
    expect(screen.queryByRole('button', { name: /Show more/ })).toBeNull()
  } finally {
    view?.unmount()
    $freshDraftReady.set(false)
  }
})

it('snaps Show more to all remaining stored chats when 12 stay hidden beside an open provisional draft', () => {
  $profiles.set([{ is_default: true, name: 'default' }] as typeof $profiles.value)
  $sessions.set(
    Array.from({ length: AGENT_CHAT_CAP + 12 }, (_, index) =>
      makeSessionInfo({
        id: `stored-${index}`,
        last_active: 1000 - index,
        profile: 'default',
        title: `Stored chat ${index}`
      })
    )
  )
  $freshDraftReady.set(true)

  let view: ReturnType<typeof mount> | undefined

  try {
    view = mount()

    // 3 baseline stored chats + provisional draft visible, 12 stored chats hidden (<= snap threshold).
    expect(view.container.querySelectorAll('.portal-session-row[data-provisional="true"]')).toHaveLength(1)
    expect(screen.getAllByText(/^Stored chat \d+$/)).toHaveLength(AGENT_CHAT_CAP)

    fireEvent.click(screen.getByRole('button', { name: /Show more/ }))

    expect(screen.getAllByText(/^Stored chat \d+$/)).toHaveLength(AGENT_CHAT_CAP + 12)
    expect(screen.queryByRole('button', { name: /Show more/ })).toBeNull()
  } finally {
    view?.unmount()
    $freshDraftReady.set(false)
  }
})
