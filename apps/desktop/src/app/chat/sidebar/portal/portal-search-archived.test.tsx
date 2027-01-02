// HADESK-792: sidebar search keeps finding archived chats (HADESK-247), but with the Archived
// filter off they trail every active match and say they are archived.
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { StableNavigateProvider } from '@/app/stable-navigate'
import { SidebarProvider } from '@/components/ui/sidebar'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { en } from '@/i18n/en'
import { $sidebarOrdering, $sidebarShowArchived, setSidebarOrdering } from '@/store/layout'
import { $profiles } from '@/store/profile'
import { $sessions, $sessionsLoading } from '@/store/session'
import { setPortalPreferred } from '@/store/shell-variant'
import { $archivedSessions } from '@/store/sidebar-archive'
import { makeSessionInfo } from '@/test/session-info'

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

function searchFor(value: string) {
  fireEvent.click(screen.getByRole('button', { name: en.sidebar.searchAria }))
  fireEvent.change(screen.getByRole('textbox', { name: en.sidebar.searchAria }), { target: { value } })
}

/** The chat rows an agent card lists, top to bottom, as their titles. */
const listedTitles = (container: HTMLElement) =>
  [...container.querySelectorAll('.portal-session-row [data-slot="session-title"]')].map(el => el.textContent)

beforeEach(() => {
  setPortalPreferred(true)
  $profiles.set([{ name: 'default', is_default: true }] as typeof $profiles.value)
  // The archived chat is the most recent match, so recency alone would list it first.
  $sessions.set([
    makeSessionInfo({ archived: true, id: 'old', last_active: 900, title: 'Budget archived', profile: 'default' }),
    makeSessionInfo({ id: 'live', last_active: 100, title: 'Budget live', profile: 'default' })
  ])
  $sessionsLoading.set(false)
  $archivedSessions.set([])
  $sidebarShowArchived.set(false)
})

afterEach(() => {
  cleanup()
  setPortalPreferred(false)
  $sessions.set([])
  $archivedSessions.set([])
  $sidebarShowArchived.set(false)
})

describe('sidebar search with the Archived filter off', () => {
  it('still finds an archived chat, lists it after the active matches and marks it archived', () => {
    const { container } = mount()

    searchFor('Budget')

    expect(listedTitles(container)).toEqual(['Budget live', 'Budget archived'])

    const archivedRow = container.querySelector<HTMLElement>('.portal-session-row[data-archived="true"]')!
    expect(within(archivedRow).getByText(en.sidebar.filter.archived)).toBeTruthy()
    expect(within(archivedRow).getByRole('button', { name: /Budget archived.*Archived/ })).toBeTruthy()
    expect(container.querySelectorAll('[data-slot="session-archived-tag"]')).toHaveLength(1)
  })

  it('keeps match order within each group even when the resting list sorts by tokens', () => {
    const previous = $sidebarOrdering.get()
    try {
      setSidebarOrdering('tokens')
      $sessions.set([
        makeSessionInfo({ id: 'old', archived: true, last_active: 900, title: 'Budget old', profile: 'default' }),
        makeSessionInfo({ id: 'recent', last_active: 800, title: 'Budget recent', profile: 'default' }),
        makeSessionInfo({ id: 'large', input_tokens: 9000, last_active: 100, title: 'Budget large', profile: 'default' })
      ])
      const { container } = mount()

      searchFor('Budget')

      expect(listedTitles(container)).toEqual(['Budget recent', 'Budget large', 'Budget old'])
    } finally {
      setSidebarOrdering(previous)
    }
  })

  it('leaves the Archived view as it was: no tag on rows that are all archived', () => {
    $archivedSessions.set([
      makeSessionInfo({ archived: true, id: 'old', last_active: 900, title: 'Budget archived', profile: 'default' })
    ])
    $sidebarShowArchived.set(true)
    const { container } = mount()

    searchFor('Budget')

    expect(listedTitles(container)).toEqual(['Budget archived'])
    expect(container.querySelector('[data-slot="session-archived-tag"]')).toBeNull()
  })
})
