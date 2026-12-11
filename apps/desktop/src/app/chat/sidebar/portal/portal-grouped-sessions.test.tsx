// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { StableNavigateContext } from '@/app/stable-navigate'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { en } from '@/i18n/en'
import { DAY, HOUR, SECOND } from '@/lib/time'
import type { SessionDotState } from '@/store/session-dot-state'
import { makeSessionInfo } from '@/test/session-info'

import { PortalGroupedSessions } from './portal-grouped-sessions'

afterEach(() => {
  cleanup()
})

const sharedListProps = {
  activeSessionId: null,
  ambiguousIds: new Set<string>(),
  onArchiveSession: vi.fn(),
  onBranchSession: vi.fn(),
  onDeleteSession: vi.fn(),
  onRenameSession: vi.fn(),
  onResumeSession: vi.fn(),
  onUpdate: vi.fn(),
  pinnedIds: new Set<string>()
}

const noopNavigate = vi.fn()

function renderWithProviders(ui: React.ReactElement) {
  return render(
    <StableNavigateContext.Provider value={noopNavigate}>
      <RootTooltipProvider>{ui}</RootTooltipProvider>
    </StableNavigateContext.Provider>
  )
}

describe('PortalGroupedSessions', () => {
  it('renders collapsible date groups with counts and toggles rows on header click', () => {
    const nowMs = Date.now()
    const today = makeSessionInfo({ id: 's-today', last_active: (nowMs - HOUR) / SECOND, title: 'Today chat' })
    const yesterday = makeSessionInfo({
      id: 's-yesterday',
      last_active: (nowMs - DAY) / SECOND,
      title: 'Yesterday chat'
    })

    renderWithProviders(
      <PortalGroupedSessions {...sharedListProps} dotStates={{}} grouping="date" sessions={[today, yesterday]} />
    )

    expect(screen.getByText('Today chat')).toBeTruthy()
    expect(screen.getByText('Yesterday chat')).toBeTruthy()

    const todayHeader = screen.getByRole('button', { name: en.sidebar.dateDivider.today })
    expect(todayHeader.getAttribute('aria-expanded')).toBe('true')

    fireEvent.click(todayHeader)
    expect(todayHeader.getAttribute('aria-expanded')).toBe('false')
    expect(screen.queryByText('Today chat')).toBeNull()
    expect(screen.getByText('Yesterday chat')).toBeTruthy()
  })

  it('renders status groups in priority order and keeps status dots on headers', () => {
    const idle = makeSessionInfo({ id: 's-idle', title: 'Idle chat' })
    const working = makeSessionInfo({ id: 's-working', is_active: true, title: 'Working chat' })
    const dotStates: Record<string, SessionDotState> = { 's-idle': 'idle' }

    const { container } = renderWithProviders(
      <PortalGroupedSessions {...sharedListProps} dotStates={dotStates} grouping="status" sessions={[idle, working]} />
    )

    const headers = [...container.querySelectorAll('[data-slot="portal-session-group-header"]')].map(
      el => el.querySelector('.portal-session-group-label')?.textContent
    )
    expect(headers).toEqual([en.sidebar.filter.working, en.sidebar.filter.idle])
    expect(screen.getByText('Working chat')).toBeTruthy()
    expect(screen.getByText('Idle chat')).toBeTruthy()
  })
})
