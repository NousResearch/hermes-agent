// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import * as api from '@/api/client'
import { StableNavigateProvider } from '@/app/stable-navigate'
import { SidebarProvider } from '@/components/ui/sidebar'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { registry } from '@/contrib/registry'
import type { SessionInfo } from '@/hermes'
import { migrateAgentSidebarPreferences, onSidebarOwnerChange } from '@/store/agent-sidebar-preferences'
import { $fleetRoster } from '@/store/fleet-roster'
import { $activeGatewayProfile } from '@/store/profile'
import {
  $activeSessionId,
  $connection,
  $gatewayState,
  $selectedStoredSessionId,
  $sessions,
  setSelectedStoredSessionId
} from '@/store/session'
import { recordSessionEventScope } from '@/store/session-states'
import { stubMenuDomApis } from '@/test/jsdom'

import type { SidebarSessionView } from '../session-view'

import type * as RowIndicator from './portal-row-indicator'
import type * as SidebarMotion from './portal-sidebar-motion'

// Hooks every chat row and every agent card call once per render: counting them counts renders,
// whatever the compiler memoizes around them.
const renders = vi.hoisted(() => ({ cards: 0, rows: 0 }))

vi.mock('./portal-row-indicator', async importOriginal => {
  const actual = await importOriginal<typeof RowIndicator>()

  return {
    ...actual,
    useTitleRevealMask: () => {
      renders.rows += 1

      return actual.useTitleRevealMask()
    }
  }
})

vi.mock('./portal-sidebar-motion', async importOriginal => {
  const actual = await importOriginal<typeof SidebarMotion>()

  return {
    ...actual,
    useAgentOutline: (...args: Parameters<typeof actual.useAgentOutline>) => {
      renders.cards += 1

      return actual.useAgentOutline(...args)
    }
  }
})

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

const MACHINES = ['m0', 'm1', 'm2', 'm3']
const AGENTS = MACHINES.flatMap(connectionId => [{ connectionId, profile: 'default' }]).concat([
  { connectionId: 'm0', profile: 'coder' },
  { connectionId: 'm1', profile: 'ops' }
])
const CHATS_PER_AGENT = 3

const now = Date.now() / 1000

const SESSIONS = AGENTS.flatMap(({ connectionId, profile }, a) =>
  Array.from({ length: CHATS_PER_AGENT }, (_, i) => {
    const n = a * CHATS_PER_AGENT + i

    return {
      connection_id: connectionId,
      id: `chat-${connectionId}-${profile}-${i}`,
      last_active: now - n * 60,
      message_count: 2,
      profile,
      source: 'desktop',
      started_at: now - n * 60 - 30,
      title: `Chat ${n}`
    } as unknown as SessionInfo
  })
)

const noop = () => undefined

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

const rowOf = (container: HTMLElement, id: string) =>
  [...container.querySelectorAll<HTMLElement>('.portal-session-item')]
    .find(item => item.dataset.sessionKey?.includes(id))
    ?.querySelector<HTMLElement>('.portal-session-row') ?? null

describe('PortalSidebar session click', () => {
  beforeEach(() => {
    stubMenuDomApis()
    $gatewayState.set('open')
    $connection.set({ connectionId: 'm0' } as never)
    $activeGatewayProfile.set('default')
    $fleetRoster.set({
      agents: AGENTS,
      sources: MACHINES.map(connectionId => ({ connectionId, kind: 'remote', label: connectionId, reachable: true }))
    } as never)
    $sessions.set(SESSIONS)
    $selectedStoredSessionId.set(null)
    $activeSessionId.set(null)
  })

  afterEach(() => {
    cleanup()
    $fleetRoster.set(null)
    $sessions.set([])
    $selectedStoredSessionId.set(null)
    $connection.set(null)
    $gatewayState.set('idle')
  })

  it('paints Mark as unread before the remote write and rolls back a rejected write', async () => {
    const pending = Promise.withResolvers<never>()
    const request = vi.spyOn(api, 'hermesApi').mockReturnValue(pending.promise)
    const { container } = mount()
    const mark = () => rowOf(container, SESSIONS[0].id)?.querySelector('[data-slot="session-status"]')?.getAttribute('data-state')

    try {
      fireEvent.keyDown(screen.getByRole('button', { name: 'Session actions: Chat 0' }), { key: 'Enter' })
      fireEvent.click(await screen.findByRole('menuitem', { name: /Mark as unread/ }))
      expect(mark()).toBe('unread')
      expect(request).toHaveBeenCalledWith(expect.objectContaining({ connectionId: 'm0', profile: 'default' }))
    } finally {
      pending.reject(new Error('offline'))
      request.mockRestore()
      await waitFor(() => expect(mark()).toBe('idle'))
    }
  })

  it('re-renders only the agents a click leaves and lands on, not every agent and chat', () => {
    const { container } = mount()
    const from = SESSIONS[0].id
    const to = SESSIONS[SESSIONS.length - 1].id

    expect(container.querySelectorAll('.portal-session-row')).toHaveLength(SESSIONS.length)
    act(() => {
      fireEvent.click(rowOf(container, from)!)
    })
    expect(rowOf(container, from)?.getAttribute('aria-current')).toBe('page')

    renders.rows = 0
    renders.cards = 0
    act(() => {
      fireEvent.click(rowOf(container, to)!)
    })
    // The resume then binds the target agent's runtime, which moves the focused chat's owner.
    act(() => {
      recordSessionEventScope({ connectionId: 'm1', profile: 'ops', session_id: 'runtime-to' })
      $activeSessionId.set('runtime-to')
    })

    // The selection moved: the old row let go of it, the new one holds it.
    expect(rowOf(container, from)?.getAttribute('aria-current')).toBeNull()
    expect(rowOf(container, to)?.getAttribute('aria-current')).toBe('page')
    // Two agent cards and their two chat lists, whatever the fleet's size.
    expect(renders.cards).toBeLessThanOrEqual(2)
    expect(renders.rows).toBeLessThanOrEqual(2 * CHATS_PER_AGENT)
  })

  it('matches local filter owners, grouped rows and details to the same rename identity', () => {
    const local = { connectionId: null, profile: 'coder' }
    const renamed = { ...local, profile: 'renamed' }
    const change = vi.fn()
    const unsubscribe = onSidebarOwnerChange(change)
    $sessions.set([{ ...SESSIONS[0], connection_id: 'local', profile: local.profile }])
    const roster = vi.fn(() => 'Local')
    const group = vi.fn(() => 'all')
    const detail = vi.fn<NonNullable<SidebarSessionView['renderDetail']>>(() => null)
    const view = atom<SidebarSessionView>({
      includeOwner: owner => owner.connectionId === local.connectionId && owner.profile === local.profile,
      filterLabel: roster,
      group,
      render: ({ sections }) => sections.get('all')?.rows,
      renderDetail: detail
    })
    const dispose = registry.register({ area: 'sidebar.sessions', data: view, id: 'local' })
    try {
      mount()
      act(() => migrateAgentSidebarPreferences({ ...local, connectionId: 'local' }, renamed.profile))
      expect(change).toHaveBeenCalledWith(local, renamed)
      expect(roster).toHaveBeenCalledWith(
        expect.objectContaining({ agents: expect.arrayContaining([expect.objectContaining(local)]) })
      )
      expect(group).toHaveBeenCalledWith(expect.objectContaining(local))
      expect(detail.mock.calls[0]?.[0]).toMatchObject({ agent: local })
    } finally {
      unsubscribe()
      dispose()
    }
  })

  it('partitions native rows, keeps clicks local and returns them to agents on disposal', () => {
    const view = atom<SidebarSessionView>({
      group: () => 'all',
      render: ({ pinned, sections }) => (
        <>
          {pinned}
          <section data-list="all">{sections.get('all')?.rows}</section>
        </>
      )
    })
    const dispose = registry.register({ area: 'sidebar.sessions', data: view, id: 'all' })
    try {
      const { container } = mount()
      const rows = () => container.querySelectorAll('[data-list="all"] .portal-session-row')
      expect(rows()).toHaveLength(SESSIONS.length)
      expect(container.querySelectorAll('.portal-session-row')).toHaveLength(SESSIONS.length)
      fireEvent.click(rows()[0])
      renders.rows = 0
      fireEvent.click(rows()[1])
      expect(rows()[1].getAttribute('aria-current')).toBe('page')
      expect(renders.rows).toBeLessThanOrEqual(2)
      act(() => view.set({ ...view.get(), includeOwner: owner => owner.connectionId === 'm1' }))
      expect(rows()).toHaveLength(SESSIONS.filter(row => row.connection_id === 'm1').length)
      act(dispose)
      expect(rows()).toHaveLength(0)
      expect(container.querySelectorAll('.portal-session-row')).toHaveLength(SESSIONS.length)
    } finally {
      dispose()
    }
  })

  it('keeps a click inside search results to the lists it leaves and lands on', () => {
    const { container } = mount()
    const from = SESSIONS[0].id
    const to = SESSIONS[SESSIONS.length - 1].id

    act(() => {
      window.dispatchEvent(new Event('hermes:focus-session-search'))
    })
    act(() => {
      fireEvent.change(container.querySelector<HTMLInputElement>('input[type="search"], input[aria-label]')!, {
        target: { value: 'Chat' }
      })
    })
    act(() => {
      fireEvent.click(rowOf(container, from)!)
    })

    renders.rows = 0
    renders.cards = 0
    act(() => {
      fireEvent.click(rowOf(container, to)!)
    })

    expect(rowOf(container, to)?.getAttribute('aria-current')).toBe('page')
    expect(renders.rows).toBeLessThanOrEqual(2 * CHATS_PER_AGENT)
  })
})
