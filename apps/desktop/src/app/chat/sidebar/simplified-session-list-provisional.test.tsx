import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { StableNavigateProvider } from '@/app/stable-navigate'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import type { SessionInfo } from '@/hermes'
import { setInterfaceMode } from '@/store/interface-mode'
import { $activeGatewayProfile } from '@/store/profile'
import { $activeSessionId, $selectedStoredSessionId, $sessions } from '@/store/session'
import { $sessionTiles, clearAllSessionStates } from '@/store/session-states'
import { makeSessionInfo } from '@/test/session-info'

import { NEW_SESSION_DRAFT_ID } from './provisional-chats'
import { SimplifiedSessionList } from './simplified-session-list'

const noop = () => {}

function mount(sessions: SessionInfo[], onResumeSession = vi.fn()) {
  return {
    onResumeSession,
    ...render(
      <MemoryRouter>
        <StableNavigateProvider>
          <RootTooltipProvider>
            <SimplifiedSessionList
              activeSessionId={null}
              ambiguousIds={new Set()}
              onArchiveSession={noop}
              onBranchSession={noop}
              onDeleteSession={noop}
              onResumeSession={onResumeSession}
              onUpdate={noop}
              pinnedIds={new Set()}
              sessions={sessions}
            />
          </RootTooltipProvider>
        </StableNavigateProvider>
      </MemoryRouter>
    )
  }
}

beforeEach(() => {
  clearAllSessionStates()
  setInterfaceMode('simple')
  $apiRequestScope.set({ connectionId: 'local', profile: 'default' })
  $activeGatewayProfile.set('default')
  $selectedStoredSessionId.set(null)
  $activeSessionId.set(null)
  $sessions.set([])
  $sessionTiles.set([])
})

afterEach(() => {
  cleanup()
  clearAllSessionStates()
  $sessions.set([])
  $sessionTiles.set([])
  $apiRequestScope.set({ connectionId: null, profile: null })
})

describe('the provisional new-chat row', () => {
  it('reads as a muted, selectable chat with no destructive row menu', () => {
    const provisional = makeSessionInfo({
      id: NEW_SESSION_DRAFT_ID,
      profile: 'research',
      provisional: true,
      title: 'Untitled chat'
    })
    const { container } = mount([provisional])
    const row = container.querySelector<HTMLElement>('.portal-session-row[data-provisional="true"]')

    expect(row).not.toBeNull()
    expect(row!.textContent).toContain('Untitled chat')
    // No kebab or right-click actions on a chat that does not exist yet.
    expect(within(row!).queryByRole('button', { name: /actions/i })).toBeNull()
    expect(row!.getAttribute('aria-current')).toBeNull()
  })

  it('leads back to its own draft tab when clicked', () => {
    const provisional = makeSessionInfo({
      id: NEW_SESSION_DRAFT_ID,
      profile: 'research',
      provisional: true,
      title: 'Untitled chat'
    })
    const { container, onResumeSession } = mount([provisional])
    const row = container.querySelector<HTMLElement>('.portal-session-row[data-provisional="true"]')!

    fireEvent.click(row)

    expect(onResumeSession).toHaveBeenCalledTimes(1)
    expect(onResumeSession).toHaveBeenCalledWith(NEW_SESSION_DRAFT_ID, provisional)
  })

  it('leaves ordinary chats unmarked', () => {
    const session = makeSessionInfo({ id: 'real-1', profile: 'research', title: 'A real chat' })
    const { container } = mount([session])

    expect(screen.getByText('A real chat')).toBeTruthy()
    expect(container.querySelector('[data-provisional="true"]')).toBeNull()
  })
})
