// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { StableNavigateProvider } from '@/app/stable-navigate'
import { SidebarProvider } from '@/components/ui/sidebar'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import type { SessionInfo } from '@/hermes'
import { createClientSessionState } from '@/lib/chat-runtime'
import { $portalAttentionSections } from '@/store/agent-sidebar-preferences'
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
import { $sessionStates, clearAllSessionStates, recordSessionEventScope } from '@/store/session-states'
import { stubMenuDomApis } from '@/test/jsdom'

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
    clearAllSessionStates()
    $portalAttentionSections.set(false)
    $fleetRoster.set(null)
    $sessions.set([])
    $selectedStoredSessionId.set(null)
    $connection.set(null)
    $gatewayState.set('idle')
  })

  it.each(['agent', 'active', 'working', 'earlier'])('bounds click and resume renders in %s', section => {
    $portalAttentionSections.set(section !== 'agent')
    if (section === 'working') {
      $sessionStates.set(
        Object.fromEntries(SESSIONS.map(({ id }) => [id, { ...createClientSessionState(id), busy: true }]))
      )
    }

    if (section === 'earlier') {
      $sessions.set(SESSIONS.map(row => ({ ...row, last_active: 1 })))
    }
    const { container } = mount()
    if (section === 'earlier') {
      expect(container.querySelectorAll('.portal-session-row')).toHaveLength(0)
      fireEvent.click(screen.getByRole('button', { name: 'Earlier' }))
    }
    const from = SESSIONS[0].id
    const to = SESSIONS[SESSIONS.length - 1].id

    expect(container.querySelectorAll('.portal-session-row')).toHaveLength(SESSIONS.length)
    const slot = section === 'earlier' ? 'active' : section
    expect(rowOf(container, from)?.closest(`[data-slot="${slot}-section"]`)).toBeTruthy()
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
    // At most two agent lists, or just the changing rows of a shared section.
    expect(renders.cards).toBeLessThanOrEqual(2)
    expect(renders.rows).toBeLessThanOrEqual(section === 'agent' ? 2 * CHATS_PER_AGENT : 2)
  })

  it('does not repaint the fleet for an unpinned chat on two routes when the sections are off', () => {
    const twin = SESSIONS[0]
    $sessions.set(SESSIONS.map((row, index) => (index === CHATS_PER_AGENT ? { ...twin, connection_id: 'm1' } : row)))
    $selectedStoredSessionId.set(SESSIONS[1].id)
    const { container } = mount()

    expect(container.querySelectorAll(`[data-session-key*="${twin.id}"]`)).toHaveLength(2)
    expect(rowOf(container, SESSIONS[1].id)?.getAttribute('aria-current')).toBe('page')
    renders.cards = 0
    act(() => setSelectedStoredSessionId(twin.id))

    expect(rowOf(container, SESSIONS[1].id)?.getAttribute('aria-current')).toBeNull()
    expect(renders.cards).toBeLessThanOrEqual(2)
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
