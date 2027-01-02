// Routine runs stay out of the agents' chats until the Routines filter lists them; listed, they are
// sorted and narrowed by status like any other chat.
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { StableNavigateProvider } from '@/app/stable-navigate'
import { SidebarProvider } from '@/components/ui/sidebar'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { en } from '@/i18n/en'
import { $sidebarShowArchived, $sidebarShowRoutines, setSidebarOrdering } from '@/store/layout'
import { $profiles } from '@/store/profile'
import { $cronSessions, $sessions, $sessionsLoading } from '@/store/session'
import { setPortalPreferred } from '@/store/shell-variant'
import { $archivedSessions } from '@/store/sidebar-archive'
import { stubMenuDomApis } from '@/test/jsdom'
import { makeSessionInfo } from '@/test/session-info'

import { resetPortalSidebarFilters } from './portal-filter-menu'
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

const ROUTINES = en.sidebar.nav.cron
const TITLES = ['Old chat', 'Morning report', 'New chat', 'Archived chat']

/** The listed titles, top to bottom. */
const listed = () =>
  screen
    .queryAllByText((text, element) => element?.getAttribute('data-slot') === 'session-title' && TITLES.includes(text))
    .map(title => title.textContent)

async function toggle(name: string) {
  fireEvent.pointerDown(screen.getByRole('button', { name: en.sidebar.filter.filters }), { button: 0, ctrlKey: false })
  const option = await screen.findByRole('menuitemcheckbox', { name })
  fireEvent.click(option)
  fireEvent.keyDown(option, { key: 'Escape' })
}

beforeEach(() => {
  stubMenuDomApis()
  setPortalPreferred(true)
  resetPortalSidebarFilters()
  $profiles.set([{ name: 'default', is_default: true }] as typeof $profiles.value)
  $sessionsLoading.set(false)
  $sessions.set([
    makeSessionInfo({ id: 'old', last_active: 100, profile: 'default', started_at: 90, title: 'Old chat' }),
    makeSessionInfo({ id: 'new', last_active: 300, profile: 'default', started_at: 10, title: 'New chat' })
  ])
  $cronSessions.set([
    makeSessionInfo({
      id: 'report',
      last_active: 200,
      profile: 'default',
      source: 'cron',
      started_at: 200,
      title: 'Morning report',
      unread: true
    })
  ])
  $archivedSessions.set([])
})

afterEach(() => {
  cleanup()
  resetPortalSidebarFilters()
  setPortalPreferred(false)
  $sessions.set([])
  $cronSessions.set([])
  $archivedSessions.set([])
  $profiles.set([])
})

describe('Routines filter', () => {
  it('leaves routine runs out until it is checked, then lists them among the chats', async () => {
    mount()
    expect(listed()).toEqual(['New chat', 'Old chat'])

    await toggle(ROUTINES)
    expect(listed()).toEqual(['New chat', 'Morning report', 'Old chat'])

    await toggle(ROUTINES)
    expect(listed()).toEqual(['New chat', 'Old chat'])
  })

  it('sorts routine runs with the chats', () => {
    $sidebarShowRoutines.set(true)
    mount()
    act(() => setSidebarOrdering('created'))
    expect(listed()).toEqual(['Morning report', 'Old chat', 'New chat'])
  })

  it('narrows routine runs by status', async () => {
    $sidebarShowRoutines.set(true)
    mount()
    await toggle(en.sidebar.filter.unread)
    expect(listed()).toEqual(['Morning report'])
  })

  it('leaves the Archived view to archived chats', () => {
    $sidebarShowRoutines.set(true)
    $sidebarShowArchived.set(true)
    $archivedSessions.set([
      makeSessionInfo({ archived: true, id: 'gone', profile: 'default', title: 'Archived chat' })
    ])
    mount()
    expect(listed()).toEqual(['Archived chat'])
  })

  it('names itself in the filter bar and is cleared by reset', () => {
    $sidebarShowRoutines.set(true)
    mount()
    const reset = screen.getByRole('button', { name: en.sidebar.filter.resetToDefaults })
    expect(reset.closest('[role="status"]')?.textContent).toContain(ROUTINES)
    fireEvent.click(reset)
    expect($sidebarShowRoutines.get()).toBe(false)
    expect(listed()).toEqual(['New chat', 'Old chat'])
  })
})
