// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { sampleSidebarMessagingState } from '@/app/contrib/hooks/use-desktop-metrics'
import { StableNavigateProvider } from '@/app/stable-navigate'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import type { SessionInfo } from '@/hermes'
import { en } from '@/i18n/en'
import { MESSAGING_SESSION_SOURCE_IDS, messagingSessionSource, sessionSourceLabel } from '@/lib/session-source'
import {
  bindDesktopMetrics,
  captureDesktopMetricsGate,
  resetDesktopMetricsForTests
} from '@/store/desktop-metrics'
import {
  immediateMetricsLocks,
  setMetricsGate,
  settleMetrics,
  storedMetricsAggregate
} from '@/store/desktop-metrics-test-locks'
import {
  $sidebarHideMessaging,
  setSidebarHideMessaging,
  setSidebarOpen,
  setSidebarOrdering,
  setSidebarShowArchived
} from '@/store/layout'
import { $activeGatewayProfile } from '@/store/profile'
import { $messagingPlatformTotals, $messagingSessions, $sessions, $unreadFinishedSessionIds } from '@/store/session'
import type { SessionDotState } from '@/store/session-dot-state'
import { $removedSessionIds } from '@/store/session-removal'
import { $shellChoice } from '@/store/shell-variant'
import { $archivedSessions } from '@/store/sidebar-archive'
import {
  $sidebarHasMessagingHistory,
  $sidebarMessagingEligible,
  applySidebarHideMessagingChange,
  hasMessagingGatewayPlatform,
  recordSidebarMessagingView,
  resetSidebarMessagingStateForTests,
  resolveSidebarMessagingScopeKey,
  setMessagingConfiguredPlatformsEnabled,
  setMessagingConfiguredPlatformsEnabledForKey,
  setMessagingGatewayPlatformsEnabled
} from '@/store/sidebar-messaging'
import { stubMenuDomApis } from '@/test/jsdom'
import { makeSessionInfo } from '@/test/session-info'

import { SidebarFilterMenu } from '../filter-menu'
import { SimplifiedSessionList } from '../simplified-session-list'

import { PortalActiveFilterBar, PortalFilterMenu, resetPortalSidebarFilters } from './portal-filter-menu'
import { filterPortalSessions } from './portal-session-filter'

const noop = () => {}

function renderSessionList(
  sessions: SessionInfo[],
  overrides: Partial<{ onResumeSession: (id: string, row?: SessionInfo) => void }> = {}
) {
  return render(
    <MemoryRouter>
      <StableNavigateProvider>
        <RootTooltipProvider>
          <SimplifiedSessionList
            activeSessionId={null}
            ambiguousIds={new Set()}
            onArchiveSession={noop}
            onBranchSession={noop}
            onDeleteSession={noop}
            onResumeSession={overrides.onResumeSession ?? noop}
            onUpdate={noop}
            pinnedIds={new Set()}
            sessions={sessions}
          />
        </RootTooltipProvider>
      </StableNavigateProvider>
    </MemoryRouter>
  )
}

function openFilterMenu() {
  fireEvent.pointerDown(screen.getByRole('button', { name: en.sidebar.filter.filters }), {
    button: 0,
    ctrlKey: false
  })
}

beforeEach(() => {
  stubMenuDomApis()
  immediateMetricsLocks()
  window.localStorage.clear()
  resetDesktopMetricsForTests()
  $apiRequestScope.set({ connectionId: 'local', profile: 'default' })
  bindDesktopMetrics(null, 'local|default')
  $shellChoice.set(true)
  $activeGatewayProfile.set('default')
  $sessions.set([])
  $messagingSessions.set([])
  $messagingPlatformTotals.set({})
  $archivedSessions.set([])
  $removedSessionIds.set(new Set())
  $unreadFinishedSessionIds.set([])
  resetSidebarMessagingStateForTests()
  resetPortalSidebarFilters()
})

afterEach(() => {
  cleanup()
  resetSidebarMessagingStateForTests()
  resetPortalSidebarFilters()
  resetDesktopMetricsForTests()
  $sessions.set([])
  $messagingSessions.set([])
  $messagingPlatformTotals.set({})
  $archivedSessions.set([])
  $removedSessionIds.set(new Set())
  $unreadFinishedSessionIds.set([])
  vi.unstubAllGlobals()
})

describe('HADESK-611: sidebar row platform icons & tooltips', () => {
  it('renders a platform icon immediately before the timestamp for messaging chats and none for local chats', () => {
    const telegram = makeSessionInfo({ id: 'tg-1', source: 'telegram', title: 'Weekend train times' })
    const slack = makeSessionInfo({ id: 'sl-1', source: 'slack', title: 'Launch checklist' })
    const discord = makeSessionInfo({ id: 'dc-1', source: 'discord', title: 'Community triage' })
    const whatsapp = makeSessionInfo({ id: 'wa-1', source: 'whatsapp', title: 'Family dinner' })
    const local = makeSessionInfo({ id: 'loc-1', source: 'desktop', title: 'Draft release notes' })
    const cli = makeSessionInfo({ id: 'cli-1', source: 'cli', title: 'Local shell chat' })

    const { container } = renderSessionList([telegram, slack, discord, whatsapp, local, cli])

    for (const [id, source, label] of [
      ['tg-1', 'telegram', 'Telegram'],
      ['sl-1', 'slack', 'Slack'],
      ['dc-1', 'discord', 'Discord'],
      ['wa-1', 'whatsapp', 'WhatsApp']
    ] as const) {
      const row = container.querySelector<HTMLElement>(`[data-session-key*="${id}"]`)!
      const meta = row.querySelector<HTMLElement>('[data-slot="session-meta"]')!
      const badge = meta.querySelector<HTMLElement>('[data-slot="session-source-badge"]')!
      const time = meta.querySelector<HTMLElement>('time')!

      expect(badge).toBeTruthy()
      expect(badge.dataset.messagingSource).toBe(source)
      expect(badge.getAttribute('aria-label')).toBe(label)
      expect(badge.getAttribute('role')).toBe('img')
      expect(badge.getAttribute('tabindex')).toBe('0')
      // Immediately before the timestamp inside session-meta.
      expect(badge.nextElementSibling).toBe(time)
      // Must never nest interactive controls inside <button>.
      expect(badge.closest('button')).toBeNull()
      // Row button accessible name also surfaces the platform name.
      const rowBtn = row.querySelector<HTMLButtonElement>('[data-slot="row-button"]')!
      expect(rowBtn.getAttribute('aria-label')).toContain(label)
    }

    for (const id of ['loc-1', 'cli-1']) {
      const row = container.querySelector<HTMLElement>(`[data-session-key*="${id}"]`)!
      expect(row.querySelector('[data-slot="session-source-badge"]')).toBeNull()
    }
  })

  it('supports every registered messaging platform source with a display name and icon', () => {
    const rows = MESSAGING_SESSION_SOURCE_IDS.map((source, index) =>
      makeSessionInfo({ id: `m-${index}`, source, title: `Chat ${source}` })
    )
    const { container } = renderSessionList(rows)
    const badges = container.querySelectorAll<HTMLElement>('[data-slot="session-source-badge"]')

    expect(badges.length).toBe(MESSAGING_SESSION_SOURCE_IDS.length)

    for (const source of MESSAGING_SESSION_SOURCE_IDS) {
      const badge = container.querySelector<HTMLElement>(`[data-messaging-source="${source}"]`)!
      expect(badge).toBeTruthy()
      expect(badge.getAttribute('aria-label')).toBe(sessionSourceLabel(source))
    }
  })

  it('keeps the platform icon visible after reading clears the unread dot', () => {
    const telegram = makeSessionInfo({ id: 'tg-unread', source: 'telegram', title: 'Train times', unread: true })
    $unreadFinishedSessionIds.set(['tg-unread'])

    const { container, rerender } = renderSessionList([telegram])
    expect(container.querySelector('[data-slot="session-status"]')?.getAttribute('data-state')).toBe('unread')
    expect(container.querySelector('[data-messaging-source="telegram"]')).toBeTruthy()

    // Reading the chat clears unread, NOT the platform icon.
    $unreadFinishedSessionIds.set([])
    const readTelegram = { ...telegram, unread: false }
    rerender(
      <MemoryRouter>
        <StableNavigateProvider>
          <RootTooltipProvider>
            <SimplifiedSessionList
              activeSessionId="tg-unread"
              ambiguousIds={new Set()}
              onArchiveSession={noop}
              onBranchSession={noop}
              onDeleteSession={noop}
              onResumeSession={noop}
              onUpdate={noop}
              pinnedIds={new Set()}
              sessions={[readTelegram]}
            />
          </RootTooltipProvider>
        </StableNavigateProvider>
      </MemoryRouter>
    )

    expect(container.querySelector('[data-slot="session-status"]')?.getAttribute('data-state')).toBe('idle')
    expect(container.querySelector('[data-messaging-source="telegram"]')).toBeTruthy()
  })

  it('opens the app name tooltip on hover and keyboard focus, and clicking the icon still opens the chat', async () => {
    const onResume = vi.fn()
    const telegram = makeSessionInfo({ id: 'tg-tip', source: 'telegram', title: 'Weekend train times' })
    const { container } = renderSessionList([telegram], { onResumeSession: onResume })
    const badge = container.querySelector<HTMLElement>('[data-messaging-source="telegram"]')!

    // Keyboard focus reveals the tooltip.
    fireEvent.keyDown(window.document, { key: 'Tab' })
    act(() => {
      badge.focus()
    })
    await waitFor(() => {
      expect(screen.getByRole('tooltip').textContent).toBe('Telegram')
    })

    // Clicking the badge still navigates to the chat row.
    fireEvent.click(badge)
    expect(onResume).toHaveBeenCalledWith('tg-tip', telegram)
  })
})

describe('HADESK-611: conditional Source -> Hide messaging chats filter', () => {
  it('omits the Source section when neither messaging is enabled nor messaging history exists', async () => {
    render(
      <RootTooltipProvider>
        <PortalFilterMenu />
        <PortalActiveFilterBar />
      </RootTooltipProvider>
    )

    expect($sidebarMessagingEligible.get()).toBe(false)
    openFilterMenu()
    expect(await screen.findByText(en.sidebar.filter.ordering)).toBeTruthy()
    expect(screen.queryByText(en.sidebar.filter.source)).toBeNull()
    expect(screen.queryByRole('menuitemcheckbox', { name: en.sidebar.filter.hideMessagingChats })).toBeNull()
  })

  it('shows Source -> Hide messaging chats when messaging is enabled even with no history yet', async () => {
    setMessagingGatewayPlatformsEnabled(true)

    render(
      <RootTooltipProvider>
        <PortalFilterMenu />
        <PortalActiveFilterBar />
      </RootTooltipProvider>
    )

    expect($sidebarMessagingEligible.get()).toBe(true)
    openFilterMenu()
    expect(await screen.findByText(en.sidebar.filter.source)).toBeTruthy()
    expect(screen.getByRole('menuitemcheckbox', { name: en.sidebar.filter.hideMessagingChats })).toBeTruthy()
  })

  it('keeps Source -> Hide messaging chats visible when messaging history exists after disconnecting', async () => {
    setMessagingGatewayPlatformsEnabled(false)
    setMessagingConfiguredPlatformsEnabled(false)
    $messagingSessions.set([makeSessionInfo({ id: 'tg-hist', source: 'telegram', title: 'Old Telegram chat' })])

    render(
      <RootTooltipProvider>
        <PortalFilterMenu />
        <PortalActiveFilterBar />
      </RootTooltipProvider>
    )

    expect($sidebarMessagingEligible.get()).toBe(true)
    openFilterMenu()
    const checkbox = await screen.findByRole('menuitemcheckbox', { name: en.sidebar.filter.hideMessagingChats })
    expect(checkbox.getAttribute('aria-checked')).toBe('false')

    // Checking Hide messaging chats shows "Messaging chats hidden" summary and keeps the menu item visible.
    fireEvent.click(checkbox)
    expect($sidebarHideMessaging.get()).toBe(true)
    expect(screen.getByRole('menuitemcheckbox', { name: en.sidebar.filter.hideMessagingChats }).getAttribute('aria-checked')).toBe('true')
    fireEvent.keyDown(window.document.activeElement ?? window.document.body, { key: 'Escape' })

    const bar = screen.getByRole('status')
    expect(bar.textContent).toContain(en.sidebar.filter.messagingChatsHidden)
    expect(screen.getByRole('button', { name: en.sidebar.filter.filters }).getAttribute('data-active')).toBe('true')

    // Reset restores messaging chats cleanly.
    fireEvent.click(screen.getByRole('button', { name: en.sidebar.filter.resetToDefaults }))
    expect($sidebarHideMessaging.get()).toBe(false)
    expect(screen.queryByRole('status')).toBeNull()
  })

  it('hides all messaging chats while keeping local chats, composing with status/archived without mutating rows', () => {
    const tg = makeSessionInfo({ archived: false, id: 'tg-1', source: 'telegram', title: 'Telegram', unread: true })
    const sl = makeSessionInfo({ archived: false, id: 'sl-1', source: 'slack', title: 'Slack', unread: false })
    const locUnread = makeSessionInfo({ archived: false, id: 'loc-1', source: 'desktop', title: 'Local unread', unread: true })
    const locIdle = makeSessionInfo({ archived: false, id: 'loc-2', source: 'cli', title: 'Local idle', unread: false })
    const dots: Record<string, SessionDotState> = {
      'loc-1': 'unread',
      'loc-2': 'idle',
      'sl-1': 'idle',
      'tg-1': 'unread'
    }

    const hiddenAll = filterPortalSessions([tg, sl, locUnread, locIdle], [], dots, true)
    expect(hiddenAll.map(r => r.id)).toEqual(['loc-1', 'loc-2'])

    const hiddenAndUnread = filterPortalSessions([tg, sl, locUnread, locIdle], ['unread'], dots, true)
    expect(hiddenAndUnread.map(r => r.id)).toEqual(['loc-1'])

    // Original rows are never mutated (archived/unread untouched).
    expect(tg.archived).toBe(false)
    expect(tg.unread).toBe(true)
    expect(sl.archived).toBe(false)
  })
})

describe('HADESK-611: consent-gated product analytics', () => {
  it('emits nothing without consent and excludes ineligible users from the denominator', async () => {
    const calls: [string, Record<string, unknown>][] = []
    const request = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      calls.push([method, params ?? {}])

      return { ok: true, recorded: true } as never
    })
    bindDesktopMetrics(request, 'local|default')

    // No consent yet: eligible view, toggles, and tooltips must emit nothing.
    setMessagingGatewayPlatformsEnabled(true)
    recordSidebarMessagingView(true, true)
    render(
      <RootTooltipProvider>
        <PortalFilterMenu />
      </RootTooltipProvider>
    )
    openFilterMenu()
    fireEvent.click(await screen.findByRole('menuitemcheckbox', { name: en.sidebar.filter.hideMessagingChats }))
    await settleMetrics()
    expect(calls).toEqual([])
    expect(storedMetricsAggregate()).toBe('')

    // Turn consent ON, then test an INELIGIBLE sidebar -> must not record eligible denominator!
    cleanup()
    resetSidebarMessagingStateForTests()
    await setMetricsGate(captureDesktopMetricsGate, 'on')
    recordSidebarMessagingView(false, false)
    recordSidebarMessagingView(false, true)
    await settleMetrics()
    expect(calls.filter(([method]) => method === 'shared_metrics.desktop_feature_use')).toEqual([])
  })

  it('records eligible view & saved hidden state once per day, explicit toggles + Reset-when-changed only, and tooltip open without pointermove spam or PII', async () => {
    const calls: [string, Record<string, unknown>][] = []
    const request = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      calls.push([method, params ?? {}])

      return { ok: true, recorded: true } as never
    })
    bindDesktopMetrics(request, 'local|default')
    await setMetricsGate(captureDesktopMetricsGate, 'on')

    // Pre-hydrated saved preference (true) before mounting UI -> NO toggle action should be emitted on hydration!
    setMessagingGatewayPlatformsEnabled(true)
    setSidebarHideMessaging(true)

    // Repeated eligible views with saved hidden state -> each area recorded ONCE per day!
    recordSidebarMessagingView(true, true)
    recordSidebarMessagingView(true, true)
    recordSidebarMessagingView(true, true)
    await settleMetrics()

    const featureCalls = () =>
      calls
        .filter(([method]) => method === 'shared_metrics.desktop_feature_use')
        .map(([, params]) => params.area)

    expect(featureCalls()).toEqual(['sidebar_messaging_eligible', 'sidebar_messaging_hidden'])
    expect(storedMetricsAggregate()).not.toContain('ia.messaging_filter.hidden')
    expect(storedMetricsAggregate()).not.toContain('ia.messaging_filter.shown')

    // Explicit Reset when hideMessaging was true -> records ia.messaging_filter.shown!
    render(
      <RootTooltipProvider>
        <PortalFilterMenu />
        <PortalActiveFilterBar />
      </RootTooltipProvider>
    )
    fireEvent.click(screen.getByRole('button', { name: en.sidebar.filter.resetToDefaults }))
    await settleMetrics()
    expect(storedMetricsAggregate()).toContain('"ia.messaging_filter.shown|click":1')

    // Reset again when hideMessaging is ALREADY false (only ordering changed) -> must NOT record another shown!
    act(() => {
      setSidebarOrdering('created')
      setSidebarShowArchived(false)
    })
    fireEvent.click(screen.getByRole('button', { name: en.sidebar.filter.resetToDefaults }))
    await settleMetrics()
    expect(storedMetricsAggregate()).toContain('"ia.messaging_filter.shown|click":1')

    // Explicit menu toggle false -> true records ia.messaging_filter.hidden|menu.
    openFilterMenu()
    fireEvent.click(await screen.findByRole('menuitemcheckbox', { name: en.sidebar.filter.hideMessagingChats }))
    await settleMetrics()
    expect(storedMetricsAggregate()).toContain('"ia.messaging_filter.hidden|menu":1')

    // Tooltip open on keyboard focus records tooltip_shown once, and pointermove while open does not spam.
    cleanup()
    const secretChat = makeSessionInfo({
      id: 'chat-secret-id-999',
      source: 'telegram',
      title: 'Super Secret Payroll Discussion @alice_tg'
    })
    const { container } = renderSessionList([secretChat])
    const badge = container.querySelector<HTMLElement>('[data-messaging-source="telegram"]')!
    fireEvent.keyDown(window.document, { key: 'Tab' })
    act(() => {
      badge.focus()
    })
    await waitFor(() => {
      expect(screen.getByRole('tooltip').textContent).toBe('Telegram')
    })
    // Repeated pointer moves while tooltip is already open emit zero extra events.
    fireEvent.pointerMove(badge)
    fireEvent.pointerMove(badge)
    fireEvent.pointerMove(badge)
    await settleMetrics()

    expect(featureCalls()).toContain('sidebar_messaging_tooltip_shown')
    expect(storedMetricsAggregate()).toContain('"ia.messaging_filter.tooltip_shown|state":1')

    // Zero PII: no chat title, session ID, or handle anywhere in metrics storage or RPC calls.
    const serialized = `${storedMetricsAggregate()}${JSON.stringify(calls)}`
    expect(serialized).not.toContain('Super Secret Payroll')
    expect(serialized).not.toContain('chat-secret-id-999')
    expect(serialized).not.toContain('alice_tg')
  })

  it('ignores non-messaging gateway platforms like push and <profile>:push while accepting prefixed messaging platforms', async () => {
    const calls: [string, Record<string, unknown>][] = []
    const request = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      calls.push([method, params ?? {}])

      return { ok: true, recorded: true } as never
    })
    bindDesktopMetrics(request, 'local|default')
    await setMetricsGate(captureDesktopMetricsGate, 'on')

    expect(hasMessagingGatewayPlatform({ push: { state: 'connected' }, 'work:push': { state: 'connected' } })).toBe(
      false
    )
    setMessagingGatewayPlatformsEnabled(
      hasMessagingGatewayPlatform({ push: { state: 'connected' }, 'work:push': { state: 'connected' } })
    )
    expect($sidebarMessagingEligible.get()).toBe(false)
    setSidebarOpen(true)
    sampleSidebarMessagingState()
    await settleMetrics()
    expect(calls.filter(([method]) => method === 'shared_metrics.desktop_feature_use')).toEqual([])

    const workStatus = { push: { state: 'connected' }, 'work:telegram': { state: 'connected' } }
    // Another profile's prefixed gateway platform must NOT qualify a history-free default sidebar.
    expect(hasMessagingGatewayPlatform(workStatus)).toBe(false)
    expect(hasMessagingGatewayPlatform({ telegram: { state: 'connected' } })).toBe(true)

    // Unified ('__all__') and matching ('work') scopes DO accept 'work:telegram'.
    $apiRequestScope.set({ connectionId: 'local', profile: '__all__' })
    expect(hasMessagingGatewayPlatform(workStatus)).toBe(true)

    $apiRequestScope.set({ connectionId: 'local', profile: 'work' })
    expect(hasMessagingGatewayPlatform(workStatus)).toBe(true)
    setMessagingGatewayPlatformsEnabled(hasMessagingGatewayPlatform(workStatus))
    expect($sidebarMessagingEligible.get()).toBe(true)
  })

  it('recognizes bundled plugin platforms (teams, irc, line, simplex, buzz, ntfy) with icons and hide-messaging filtering', () => {
    const bundled = [
      ['teams', 'Microsoft Teams'],
      ['irc', 'IRC'],
      ['line', 'LINE'],
      ['simplex', 'SimpleX Chat'],
      ['buzz', 'Buzz'],
      ['ntfy', 'ntfy']
    ] as const

    const rows = [
      ...bundled.map(([source], index) =>
        makeSessionInfo({ id: `bundled-${index}`, source, title: `Bundled ${source}` })
      ),
      makeSessionInfo({ id: 'local-keep', source: 'desktop', title: 'Local chat' })
    ]

    const { container } = renderSessionList(rows)

    for (const [source, label] of bundled) {
      expect(messagingSessionSource(source)).toBe(source)
      const badge = container.querySelector<HTMLElement>(`[data-messaging-source="${source}"]`)
      expect(badge).toBeTruthy()
      expect(badge?.getAttribute('aria-label')).toBe(label)
    }

    const filtered = filterPortalSessions(rows, [], {}, true)
    expect(filtered.map(r => r.id)).toEqual(['local-keep'])
  })

  it('re-records daily-unique eligible & hidden state across a UTC midnight rollover without same-day spam', async () => {
    vi.useFakeTimers({ toFake: ['Date'] })
    try {
      const day1 = Date.UTC(2026, 8, 27, 23, 55, 0)
      const day2 = Date.UTC(2026, 8, 28, 0, 5, 0)
      vi.setSystemTime(day1)

      const calls: [string, Record<string, unknown>][] = []
      const request = vi.fn(async (method: string, params?: Record<string, unknown>) => {
        calls.push([method, params ?? {}])

        return { ok: true, recorded: true } as never
      })
      bindDesktopMetrics(request, 'local|default')
      await setMetricsGate(captureDesktopMetricsGate, 'on')

      setMessagingGatewayPlatformsEnabled(true)
      setSidebarHideMessaging(true)
      setSidebarOpen(true)

      // Multiple samples on Day 1 count once each.
      sampleSidebarMessagingState(day1)
      sampleSidebarMessagingState(day1 + 60_000)
      await settleMetrics()

      const areas = () =>
        calls
          .filter(([method]) => method === 'shared_metrics.desktop_feature_use')
          .map(([, params]) => params.area)

      expect(areas()).toEqual(['sidebar_messaging_eligible', 'sidebar_messaging_hidden'])

      // Advancing past UTC midnight re-records once for Day 2.
      vi.setSystemTime(day2)
      sampleSidebarMessagingState(day2)
      sampleSidebarMessagingState(day2 + 60_000)
      await settleMetrics()

      expect(areas()).toEqual([
        'sidebar_messaging_eligible',
        'sidebar_messaging_hidden',
        'sidebar_messaging_eligible',
        'sidebar_messaging_hidden'
      ])
    } finally {
      vi.useRealTimers()
    }
  })

  it('does not emit ia.messaging_filter.shown when Reset clears a stale hide flag on an ineligible sidebar', async () => {
    const request = vi.fn(async () => ({ ok: true, recorded: true }) as never)
    bindDesktopMetrics(request, 'local|default')
    await setMetricsGate(captureDesktopMetricsGate, 'on')

    // Ineligible sidebar with a stale persisted hide flag.
    expect($sidebarMessagingEligible.get()).toBe(false)
    setSidebarHideMessaging(true)

    resetPortalSidebarFilters('click')
    await settleMetrics()
    expect($sidebarHideMessaging.get()).toBe(false)
    expect(storedMetricsAggregate()).not.toContain('ia.messaging_filter.shown')

    // Also verify direct applySidebarHideMessagingChange when ineligible.
    setSidebarHideMessaging(true)
    applySidebarHideMessagingChange(false, 'menu')
    await settleMetrics()
    expect($sidebarHideMessaging.get()).toBe(false)
    expect(storedMetricsAggregate()).not.toContain('ia.messaging_filter.shown')
  })

  it('supports Classic filter menu Source -> Hide messaging chats toggle and Reset telemetry parity', async () => {
    const request = vi.fn(async () => ({ ok: true, recorded: true }) as never)
    bindDesktopMetrics(request, 'local|default')
    await setMetricsGate(captureDesktopMetricsGate, 'on')
    $shellChoice.set(false)
    setMessagingGatewayPlatformsEnabled(true)

    render(
      <RootTooltipProvider>
        <SidebarFilterMenu />
      </RootTooltipProvider>
    )

    fireEvent.pointerDown(screen.getByRole('button', { name: en.sidebar.filter.filters }), {
      button: 0,
      ctrlKey: false
    })
    expect(await screen.findByText(en.sidebar.filter.source)).toBeTruthy()
    fireEvent.click(screen.getByRole('menuitemcheckbox', { name: en.sidebar.filter.hideMessagingChats }))
    await settleMetrics()
    expect($sidebarHideMessaging.get()).toBe(true)
    expect(storedMetricsAggregate()).toContain('"ia.messaging_filter.hidden|menu":1')

    fireEvent.click(screen.getByRole('menuitem', { name: en.sidebar.filter.resetToDefaults }))
    await settleMetrics()
    expect($sidebarHideMessaging.get()).toBe(false)
    expect(storedMetricsAggregate()).toContain('"ia.messaging_filter.shown|menu":1')
  })

  it('scopes configured messaging eligibility per profile so a delayed settings response for another profile never leaks onto the active sidebar', () => {
    $apiRequestScope.set({ connectionId: 'local', profile: 'default' })
    expect($sidebarMessagingEligible.get()).toBe(false)

    // Messaging Settings edits profile 'other' without activating it.
    const otherScopeKey = resolveSidebarMessagingScopeKey('other')
    setMessagingConfiguredPlatformsEnabledForKey(otherScopeKey, true)
    expect($sidebarMessagingEligible.get()).toBe(false)

    // Explicit object scope for another connection/profile also stays isolated.
    setMessagingConfiguredPlatformsEnabled(true, { connectionId: 'remote-1', profile: 'default' })
    expect($sidebarMessagingEligible.get()).toBe(false)

    // Activating 'other' reads 'other's recorded eligibility; switching back to 'default' returns false.
    $apiRequestScope.set({ connectionId: 'local', profile: 'other' })
    expect($sidebarMessagingEligible.get()).toBe(true)

    $apiRequestScope.set({ connectionId: 'local', profile: 'default' })
    expect($sidebarMessagingEligible.get()).toBe(false)
  })

  it('supports raft and dynamically discovered plugin messaging sources with the generic icon fallback while rejecting non-messaging ids', () => {
    expect(messagingSessionSource('raft')).toBe('raft')
    expect(sessionSourceLabel('raft')).toBe('Raft')

    // Non-messaging ids must never be discovered as messaging platforms.
    expect(
      hasMessagingGatewayPlatform({
        a2a: { state: 'connected' },
        cli: { state: 'connected' },
        'plugin:custom': { state: 'connected' },
        push: { state: 'connected' },
        web: { state: 'connected' }
      })
    ).toBe(false)
    expect(messagingSessionSource('push')).toBeNull()
    expect(messagingSessionSource('a2a')).toBeNull()
    expect(messagingSessionSource('plugin:custom')).toBeNull()

    // Discovering a third-party plugin messaging platform makes it recognized, eligible, icon-rendered
    // with the generic MessageSquareText fallback, and filtered by Hide messaging chats.
    expect(hasMessagingGatewayPlatform({ customchat: { state: 'connected' } })).toBe(true)
    expect(messagingSessionSource('customchat')).toBe('customchat')
    expect(sessionSourceLabel('customchat')).toBe('Customchat')

    setMessagingGatewayPlatformsEnabled(true)
    expect($sidebarMessagingEligible.get()).toBe(true)

    const pluginRow = makeSessionInfo({ id: 'plug-1', source: 'customchat', title: 'Plugin chat' })
    const raftRow = makeSessionInfo({ id: 'raft-1', source: 'raft', title: 'Raft chat' })
    const localRow = makeSessionInfo({ id: 'loc-keep', source: 'desktop', title: 'Local chat' })
    const { container } = renderSessionList([pluginRow, raftRow, localRow])

    const pluginBadge = container.querySelector<HTMLElement>('[data-messaging-source="customchat"]')!
    expect(pluginBadge).toBeTruthy()
    expect(pluginBadge.getAttribute('aria-label')).toBe('Customchat')
    expect(pluginBadge.querySelector('svg.portal-session-source-svg')).toBeTruthy()

    const raftBadge = container.querySelector<HTMLElement>('[data-messaging-source="raft"]')!
    expect(raftBadge).toBeTruthy()
    expect(raftBadge.getAttribute('aria-label')).toBe('Raft')

    expect(filterPortalSessions([pluginRow, raftRow, localRow], [], {}, true).map(r => r.id)).toEqual(['loc-keep'])
  })

  it('registers plugin platforms prefixed by another profile without marking the active profile eligible', () => {
    $apiRequestScope.set({ connectionId: 'local', profile: 'default' })

    expect(hasMessagingGatewayPlatform({ 'work:otherplugin': { state: 'connected' } })).toBe(false)
    expect($sidebarMessagingEligible.get()).toBe(false)
    expect(messagingSessionSource('otherplugin')).toBe('otherplugin')

    const filtered = filterPortalSessions(
      [
        makeSessionInfo({ id: 'op-1', source: 'otherplugin' }),
        makeSessionInfo({ id: 'loc-1', source: 'desktop' })
      ],
      [],
      {},
      true
    )

    expect(filtered.map(r => r.id)).toEqual(['loc-1'])
  })

  it('drops messaging history eligibility once a disconnected platform has its last chat deleted even if cached platform totals remain stale', () => {
    const tg = makeSessionInfo({ id: 'tg-last', source: 'telegram', title: 'Last telegram chat' })
    $messagingSessions.set([tg])
    $messagingPlatformTotals.set({ 'default:telegram': 1 })
    expect($sidebarHasMessagingHistory.get()).toBe(true)
    expect($sidebarMessagingEligible.get()).toBe(true)

    // Deleting the last chat removes it from live rows without decrementing cached Load More totals.
    $removedSessionIds.set(new Set(['tg-last']))
    expect($sidebarHasMessagingHistory.get()).toBe(false)
    expect($sidebarMessagingEligible.get()).toBe(false)

    // A fresh empty refresh still must not treat the stale cached total as active history.
    $removedSessionIds.set(new Set())
    $messagingSessions.set([])
    expect($sidebarHasMessagingHistory.get()).toBe(false)
    expect($sidebarMessagingEligible.get()).toBe(false)
  })
})
