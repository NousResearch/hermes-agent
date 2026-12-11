import { cleanup, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { StableNavigateProvider } from '@/app/stable-navigate'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import type { SessionInfo } from '@/hermes'
import { setInterfaceMode } from '@/store/interface-mode'
import { setPortalDensity } from '@/store/portal-density'
import { setPortalSidebarStyle } from '@/store/portal-sidebar-style'
import { $activeGatewayProfile } from '@/store/profile'
import { $activeSessionId, $selectedStoredSessionId, $sessions } from '@/store/session'
import { $sessionTiles, clearAllSessionStates } from '@/store/session-states'
import { makeCwdSession } from '@/test/session-info'

import { SimplifiedSessionList } from '../simplified-session-list'

const noop = () => {}

function makeChat(id: string, overrides: Partial<SessionInfo> = {}): SessionInfo {
  return makeCwdSession('/www/app', {
    connection_id: 'local',
    id,
    profile: 'default',
    source: 'desktop',
    title: id,
    ...overrides
  })
}

function mount(sessions: SessionInfo[]) {
  $sessions.set(sessions)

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
            onResumeSession={noop}
            onUpdate={noop}
            pinnedIds={new Set()}
            sessions={sessions}
          />
        </RootTooltipProvider>
      </StableNavigateProvider>
    </MemoryRouter>
  )
}

function countText(scope: ParentNode): string | null {
  return scope.querySelector('[data-slot="session-counts"]')?.textContent ?? null
}

beforeEach(() => {
  clearThisState()
  setPortalDensity('comfortable')
  setPortalSidebarStyle('cards')
})

afterEach(() => {
  cleanup()
  clearThisState()
  setPortalDensity('comfortable')
  setPortalSidebarStyle('cards')
})

function clearThisState(): void {
  clearAllSessionStates()
  $apiRequestScope.set({ connectionId: 'local', profile: 'default' })
  $activeGatewayProfile.set('default')
  $selectedStoredSessionId.set(null)
  $activeSessionId.set(null)
  $sessions.set([])
  $sessionTiles.set([])
  setInterfaceMode('simple')
}

describe('Portal session row counts (HADESK-473)', () => {
  it('renders the localized message and tool-call counts under the title', () => {
    const session = makeChat('counted', {
      message_count: 26,
      title: 'Counted chat',
      tool_call_count: 8
    })

    const { container } = mount([session])

    expect(countText(container)).toBe('26 messages · 8 tool calls')
    // The counts ride inside the title button, so its full-row click target never shrinks
    // (HADESK-322's 24px floor).
    expect(
      screen.getByRole('button', { name: 'Counted chat' }).querySelector('[data-slot="session-counts"]')
    ).not.toBeNull()
  })

  it('uses singular labels and shows the half that exists', () => {
    const singular = makeChat('singular', { message_count: 1, tool_call_count: 1 })
    const messagesOnly = makeChat('messages-only', { message_count: 3 })

    const { container } = mount([singular, messagesOnly])
    const rows = container.querySelectorAll('[data-slot="session-counts"]')

    expect(rows).toHaveLength(2)
    expect(rows[0]?.textContent).toBe('1 message · 1 tool call')
    expect(rows[1]?.textContent).toBe('3 messages')
  })

  it('omits zero counts so the row keeps its one-line shape', () => {
    const empty = makeChat('empty', { message_count: 0, tool_call_count: 0 })

    const { container } = mount([empty])

    expect(countText(container)).toBeNull()
  })

  it.each(['slim', 'rows'] as const)('hides the counts in the %s sidebar look', style => {
    setPortalSidebarStyle(style)
    const session = makeChat('counted', { message_count: 26, tool_call_count: 8 })

    const { container } = mount([session])

    expect(countText(container)).toBeNull()
  })

  it('hides the counts under Compact spacing', () => {
    setPortalDensity('compact')
    const session = makeChat('counted', { message_count: 26, tool_call_count: 8 })

    const { container } = mount([session])

    expect(countText(container)).toBeNull()
  })

  it('keeps branch rows on their 32px pitch while the parent keeps its counts', () => {
    const parent = makeChat('parent', { message_count: 12, title: 'Parent chat', tool_call_count: 2 })
    const branch = makeChat('branch', {
      _branched_from: 'parent',
      message_count: 4,
      parent_session_id: 'parent',
      title: 'Branch chat',
      tool_call_count: 1
    })

    const { container } = mount([parent, branch])
    const branchRow = container.querySelector('[data-branch-row="true"]')

    expect(branchRow).not.toBeNull()
    expect(countText(branchRow!)).toBeNull()
    expect(countText(screen.getByRole('button', { name: 'Parent chat' }).closest('.portal-session-item')!)).toBe(
      '12 messages · 2 tool calls'
    )
  })
})
