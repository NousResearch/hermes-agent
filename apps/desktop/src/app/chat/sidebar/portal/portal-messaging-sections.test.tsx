// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { StableNavigateProvider } from '@/app/stable-navigate'
import { SidebarProvider } from '@/components/ui/sidebar'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { $fleetRoster } from '@/store/fleet-roster'
import {
  $pinnedSessionIds,
  $sidebarHideMessaging,
  $sidebarMessagingOpenIds,
  $sidebarStatusFilter,
  setSidebarHideMessaging
} from '@/store/layout'
import { $activeGatewayProfile } from '@/store/profile'
import {
  $connection,
  $gatewayState,
  $messagingPlatformTotals,
  $messagingSessions,
  $messagingTruncated,
  $selectedStoredSessionId,
  $sessions,
  $sessionsLoading,
  setSelectedStoredSessionId
} from '@/store/session'
import { $removedSessionIds } from '@/store/session-removal'
import { $archivedSessions } from '@/store/sidebar-archive'
import {
  resetSidebarMessagingStateForTests,
  setMessagingGatewayPlatformsEnabled
} from '@/store/sidebar-messaging'
import { stubMenuDomApis } from '@/test/jsdom'
import { makeSessionInfo } from '@/test/session-info'

vi.mock('@/store/projects', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  refreshProjectTree: vi.fn(async () => undefined),
  scanAndRecordRepos: vi.fn(async () => undefined)
}))
vi.mock('@/plugins/hermes-bots/roster-actions', () => ({ openRosterBot: vi.fn(async () => true) }))
vi.mock('@/plugins/hermes-bots/create-dialog', () => ({ CreateGroupChatDialog: () => null }))
vi.mock('@/plugins/hermes-bots/i18n', async original =>
  (await import('@/test/bots-screen-mocks')).botsI18nMock(original)
)

import { PortalSidebar } from './portal-sidebar'

const noop = () => undefined

const TELEGRAM_ROWS = [
  makeSessionInfo({
    connection_id: 'local',
    id: 'tg-1',
    last_active: 50,
    profile: 'default',
    source: 'telegram',
    title: 'Telegram newest'
  }),
  makeSessionInfo({
    connection_id: 'local',
    id: 'tg-2',
    last_active: 40,
    profile: 'default',
    source: 'telegram',
    title: 'Telegram older'
  })
]

const DISCORD_ROWS = [
  makeSessionInfo({
    connection_id: 'local',
    id: 'dc-1',
    last_active: 30,
    profile: 'default',
    source: 'discord',
    title: 'Discord chat'
  })
]

const LOCAL_ROWS = [
  makeSessionInfo({
    connection_id: 'local',
    id: 'local-1',
    last_active: 60,
    profile: 'default',
    source: 'desktop',
    title: 'Local desktop chat'
  })
]

function mount(onLoadMoreMessaging?: (platform: string) => void) {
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
                onLoadMoreMessaging={onLoadMoreMessaging}
                onLoadMoreSessions={noop}
                onManageCronJob={noop}
                onNavigate={noop}
                onNewSessionInWorkspace={noop}
                onNewSessionSplit={noop}
                onResumeSession={id => setSelectedStoredSessionId(id)}
                onRetrySessions={noop}
                onTriggerCronJob={async () => undefined}
              />
            </SidebarProvider>
          </RootTooltipProvider>
        </StableNavigateProvider>
      </MemoryRouter>
    </QueryClientProvider>
  )
}

const sectionFor = (container: HTMLElement, platform: string) =>
  container.querySelector<HTMLElement>(`[data-slot="messaging-section"][data-platform="${platform}"]`)

const sectionTitles = (container: HTMLElement, platform: string) =>
  [...(sectionFor(container, platform)?.querySelectorAll<HTMLElement>('[data-session-key]') ?? [])].map(
    node => node.dataset.sessionKey
  )

const messagingSectionCount = (container: HTMLElement) =>
  container.querySelectorAll('[data-slot="messaging-section"]').length

const expandSection = (container: HTMLElement, label: string) => {
  const section = [...container.querySelectorAll<HTMLElement>('[data-slot="messaging-section"]')].find(node =>
    node.getAttribute('aria-label') === label
  )!
  const button = section.querySelector<HTMLElement>('button.portal-section-title')!

  act(() => {
    fireEvent.click(button)
  })

  return section
}

describe('PortalSidebar messaging sections (HADESK-687)', () => {
  beforeEach(() => {
    stubMenuDomApis()
    window.localStorage.clear()
    $apiRequestScope.set({ connectionId: 'local', profile: 'default' })
    $gatewayState.set('open')
    $connection.set({ connectionId: 'local' } as never)
    $activeGatewayProfile.set('default')
    $fleetRoster.set({
      agents: [{ connectionId: 'local', profile: 'default' }],
      sources: [{ connectionId: 'local', kind: 'local', label: 'This computer', reachable: true }]
    } as never)
    $sessionsLoading.set(false)
    $sessions.set(LOCAL_ROWS)
    $messagingSessions.set([...TELEGRAM_ROWS, ...DISCORD_ROWS])
    $messagingPlatformTotals.set({})
    $messagingTruncated.set(false)
    $archivedSessions.set([])
    $removedSessionIds.set(new Set())
    $pinnedSessionIds.set([])
    $sidebarMessagingOpenIds.set([])
    $sidebarStatusFilter.set([])
    $selectedStoredSessionId.set(null)
  })

  afterEach(() => {
    cleanup()
    resetSidebarMessagingStateForTests()
    $fleetRoster.set(null)
    $gatewayState.set('idle')
    $connection.set(null)
    $sessions.set([])
    $messagingSessions.set([])
    $messagingPlatformTotals.set({})
    $messagingTruncated.set(false)
    $archivedSessions.set([])
    $removedSessionIds.set(new Set())
    $pinnedSessionIds.set([])
    $sidebarMessagingOpenIds.set([])
    $sidebarStatusFilter.set([])
    $selectedStoredSessionId.set(null)
  })

  it('keeps messaging chats out of the resting local lists and renders one collapsed section per platform', () => {
    const { container } = mount()

    // The local chat sits under its agent; the messaging chats do not.
    expect(screen.getByText('Local desktop chat')).toBeTruthy()
    expect(screen.queryByText('Telegram newest')).toBeNull()
    expect(screen.queryByText('Discord chat')).toBeNull()

    const sections = [...container.querySelectorAll<HTMLElement>('[data-slot="messaging-section"]')]
    expect(sections).toHaveLength(2)
    // Newest platform first; each section names its platform and carries the platform's count.
    expect(sections.map(section => section.dataset.platform)).toEqual(['telegram', 'discord'])
    expect(sections[0].getAttribute('aria-label')).toBe('Telegram')
    expect(sections[0].querySelector('.portal-section-count')?.textContent).toBe('2')
    expect(sections[1].getAttribute('aria-label')).toBe('Discord')
    expect(sections[1].querySelector('.portal-section-count')?.textContent).toBe('1')
    // Collapsed by default: no rows mount.
    expect(sectionTitles(container, 'telegram')).toEqual([])
    expect(sections[0].querySelector('button.portal-section-title')?.getAttribute('aria-expanded')).toBe('false')
  })

  it('expands a platform section into its own rows and persists the open state', () => {
    const { container } = mount()

    const telegram = expandSection(container, 'Telegram')

    expect($sidebarMessagingOpenIds.get()).toEqual(['telegram'])
    expect(telegram.getAttribute('data-open')).toBe('true')
    expect(sectionTitles(container, 'telegram')).toEqual([
      expect.stringContaining('tg-1'),
      expect.stringContaining('tg-2')
    ])
    // Rows live in the platform section, never in the agent card above it.
    expect(container.querySelector('[data-slot="agent-section"]')?.textContent).not.toContain('Telegram newest')

    // The persisted open id survives a fresh mount.
    cleanup()
    const remounted = mount()
    expect(sectionTitles(remounted.container, 'telegram')).toEqual([
      expect.stringContaining('tg-1'),
      expect.stringContaining('tg-2')
    ])
    expandSection(remounted.container, 'Telegram')
    expect($sidebarMessagingOpenIds.get()).toEqual([])
    expect(sectionTitles(remounted.container, 'telegram')).toEqual([])
  })

  it('caps a platform at three rows and pages in the platform when Show more runs past the loaded ones', async () => {
    $messagingSessions.set(
      Array.from({ length: 5 }, (_, index) =>
        makeSessionInfo({
          connection_id: 'local',
          id: `tg-${index}`,
          last_active: 50 - index,
          profile: 'default',
          source: 'telegram',
          title: `Telegram ${index}`
        })
      )
    )
    const onLoadMoreMessaging = vi.fn()
    const { container } = mount(onLoadMoreMessaging)

    expandSection(container, 'Telegram')
    expect(sectionTitles(container, 'telegram')).toHaveLength(3)

    // The step reveals the remaining loaded rows, and the platform still holds more on disk.
    act(() => {
      $messagingTruncated.set(true)
    })

    act(() => {
      fireEvent.click(screen.getByRole('button', { name: 'Show more' }))
    })
    expect(sectionTitles(container, 'telegram')).toHaveLength(5)
    expect(onLoadMoreMessaging).not.toHaveBeenCalled()

    act(() => {
      fireEvent.click(screen.getByRole('button', { name: 'Load more' }))
    })
    await waitFor(() => expect(onLoadMoreMessaging).toHaveBeenCalledWith('telegram'))
  })

  it('leaves a pinned messaging chat in Pinned, out of its platform section and in search results', () => {
    $pinnedSessionIds.set(['tg-1'])
    const { container } = mount()

    const pinned = container.querySelector('[data-slot="pinned-section"]')!
    expect(pinned.textContent).toContain('Telegram newest')
    expect(sectionFor(container, 'telegram')?.querySelector('.portal-section-count')?.textContent).toBe('1')

    expandSection(container, 'Telegram')
    expect(sectionTitles(container, 'telegram')).toEqual([expect.stringContaining('tg-2')])
    expect(screen.queryByText('Telegram newest')?.closest('[data-slot="messaging-section"]')).toBeNull()

    // Search still answers from every loaded row, pinned or not.
    act(() => {
      window.dispatchEvent(new Event('hermes:focus-session-search'))
    })
    act(() => {
      fireEvent.change(container.querySelector<HTMLInputElement>('input[type="search"], input[aria-label]')!, {
        target: { value: 'Telegram' }
      })
    })

    expect(messagingSectionCount(container)).toBe(0)
    expect(screen.getAllByText('Telegram newest').length).toBeGreaterThan(0)
    expect(screen.getByText('Telegram older')).toBeTruthy()
  })

  it('keeps a pinned chat hidden by a status filter out of its platform section', () => {
    $pinnedSessionIds.set(['tg-1'])
    $sidebarStatusFilter.set(['unread'])

    const { container } = mount()

    // The idle pin is filtered out of Pinned, so it must not reappear under Telegram.
    expect(container.querySelector('[data-slot="pinned-section"]')).toBeNull()
    expect(sectionFor(container, 'telegram')?.querySelector('.portal-section-count')?.textContent).toBe('1')
    expandSection(container, 'Telegram')
    expect(sectionTitles(container, 'telegram')).toEqual([expect.stringContaining('tg-2')])
  })

  it('hides the platform sections while Hide messaging chats is on, keeping pinned and search consistent', () => {
    setMessagingGatewayPlatformsEnabled(true)
    setSidebarHideMessaging(true)
    $pinnedSessionIds.set(['tg-1'])

    const { container } = mount()

    expect($sidebarHideMessaging.get()).toBe(true)
    expect(messagingSectionCount(container)).toBe(0)
    expect(screen.queryByText('Telegram newest')).toBeNull()
    expect(screen.getByText('Local desktop chat')).toBeTruthy()

    // Unchecking it brings the platform sections straight back.
    act(() => {
      setSidebarHideMessaging(false)
    })
    expect(messagingSectionCount(container)).toBe(2)
    expect(screen.getByRole('button', { name: 'Telegram' })).toBeTruthy()

    act(() => {
      setSidebarHideMessaging(true)
      window.dispatchEvent(new Event('hermes:focus-session-search'))
    })
    act(() => {
      fireEvent.change(container.querySelector<HTMLInputElement>('input[type="search"], input[aria-label]')!, {
        target: { value: 'Telegram' }
      })
    })
    expect(screen.queryByText('Telegram newest')).toBeNull()
    expect(screen.queryByText('Telegram older')).toBeNull()
    expect(screen.queryByText('Local desktop chat')).toBeNull()
  })
})
