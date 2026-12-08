import { readFileSync } from 'node:fs'

import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { StableNavigateProvider } from '@/app/stable-navigate'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import type { SessionInfo } from '@/hermes'
import { setInterfaceMode } from '@/store/interface-mode'
import { $activeGatewayProfile } from '@/store/profile'
import { $activeSessionId, $freshDraftReady, $selectedStoredSessionId, $sessions } from '@/store/session'
import { $sessionTiles, clearAllSessionStates } from '@/store/session-states'
import { makeSessionInfo } from '@/test/session-info'

import { NEW_SESSION_DRAFT_ID } from './provisional-chats'
import { type SessionListCap, SimplifiedSessionList } from './simplified-session-list'

const noop = () => {}

interface MountOptions {
  activeSessionId?: null | string
  cap?: SessionListCap
  onReorder?: (rows: SessionInfo[]) => void
}

function mount(sessions: SessionInfo[], onResumeSession = vi.fn(), options: MountOptions = {}) {
  return {
    onResumeSession,
    ...render(
      <MemoryRouter>
        <StableNavigateProvider>
          <RootTooltipProvider>
            <SimplifiedSessionList
              activeSessionId={options.activeSessionId ?? null}
              ambiguousIds={new Set()}
              cap={options.cap}
              onArchiveSession={noop}
              onBranchSession={noop}
              onDeleteSession={noop}
              onReorder={options.onReorder}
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
  $freshDraftReady.set(false)
  $selectedStoredSessionId.set(null)
  $activeSessionId.set(null)
  $sessions.set([])
  $sessionTiles.set([])
})

afterEach(() => {
  cleanup()
  clearAllSessionStates()
  $freshDraftReady.set(false)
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

  it('selects the fresh main draft row when main has no session', () => {
    $freshDraftReady.set(true)
    const provisional = makeSessionInfo({
      id: NEW_SESSION_DRAFT_ID,
      profile: 'research',
      provisional: true,
      title: 'Untitled chat'
    })
    const { container } = mount([provisional])
    const row = container.querySelector<HTMLElement>('.portal-session-row[data-provisional="true"]')!

    expect(row.getAttribute('aria-current')).toBe('page')
  })

  it('selects an open provisional draft tab that owns focus', () => {
    const provisional = makeSessionInfo({
      id: 'draft-1',
      profile: 'research',
      provisional: true,
      title: 'Untitled chat'
    })
    const { container } = mount([provisional], vi.fn(), { activeSessionId: 'draft-1' })

    expect(container.querySelector('[data-provisional="true"]')?.getAttribute('aria-current')).toBe('page')
  })

  it('keeps an open draft visible even when the cap shows no chats', () => {
    const provisional = makeSessionInfo({
      id: NEW_SESSION_DRAFT_ID,
      profile: 'research',
      provisional: true,
      title: 'Untitled chat'
    })
    mount([provisional], vi.fn(), { cap: { limit: 0, onToggle: noop, showAll: false } })

    expect(screen.getByText('Untitled chat')).toBeTruthy()
  })

  it('does not let provisional draft rows spend stored-chat cap slots or fold the third chat behind Show more', () => {
    const draft = makeSessionInfo({
      id: NEW_SESSION_DRAFT_ID,
      profile: 'default',
      provisional: true,
      title: 'Untitled chat'
    })
    const secondDraft = makeSessionInfo({
      id: 'draft-tab-2',
      profile: 'default',
      provisional: true,
      title: 'Untitled chat'
    })
    const stored = [0, 1, 2].map(index =>
      makeSessionInfo({
        connection_id: 'local',
        id: `stored-${index}`,
        last_active: 100 - index,
        profile: 'default',
        title: `Stored chat ${index}`
      })
    )

    mount([draft, secondDraft, ...stored], vi.fn(), { cap: { limit: 3, onToggle: noop, showAll: false } })

    expect(screen.getAllByText('Untitled chat')).toHaveLength(2)
    expect(screen.getByText('Stored chat 0')).toBeTruthy()
    expect(screen.getByText('Stored chat 1')).toBeTruthy()
    expect(screen.getByText('Stored chat 2')).toBeTruthy()
    expect(screen.queryByRole('button', { name: /Show more/ })).toBeNull()
  })

  it('keeps folded visited-chat tracking aligned to stored chat indices when a provisional row leads the list', () => {
    const draft = makeSessionInfo({
      id: NEW_SESSION_DRAFT_ID,
      profile: 'default',
      provisional: true,
      title: 'Untitled chat'
    })
    const stored = [0, 1, 2, 3, 4].map(index =>
      makeSessionInfo({
        connection_id: 'local',
        id: `stored-${index}`,
        last_active: 100 - index,
        profile: 'default',
        title: `Stored chat ${index}`
      })
    )
    const cap: SessionListCap = { limit: 3, onToggle: noop, showAll: false }
    const view = mount([draft, ...stored], vi.fn(), { activeSessionId: 'stored-3', cap })

    // Open stored-4 (past fold), then stored-2 (inside the 3-chat cap), then return to stored-0.
    // stored-2 sits inside the 3-chat cap and must not take one of the 2 folded-visited slots
    // that keep stored-3 and stored-4 in reach.
    const renderWith = (activeSessionId: null | string) => (
      <MemoryRouter>
        <StableNavigateProvider>
          <RootTooltipProvider>
            <SimplifiedSessionList
              activeSessionId={activeSessionId}
              ambiguousIds={new Set()}
              cap={cap}
              onArchiveSession={noop}
              onBranchSession={noop}
              onDeleteSession={noop}
              onResumeSession={noop}
              onUpdate={noop}
              pinnedIds={new Set()}
              sessions={[draft, ...stored]}
            />
          </RootTooltipProvider>
        </StableNavigateProvider>
      </MemoryRouter>
    )

    view.rerender(renderWith('stored-4'))
    view.rerender(renderWith('stored-2'))
    view.rerender(renderWith('stored-0'))

    expect(screen.getByText('Untitled chat')).toBeTruthy()
    expect(screen.getByText('Stored chat 0')).toBeTruthy()
    expect(screen.getByText('Stored chat 1')).toBeTruthy()
    expect(screen.getByText('Stored chat 2')).toBeTruthy()
    expect(screen.getByText('Stored chat 3')).toBeTruthy()
    expect(screen.getByText('Stored chat 4')).toBeTruthy()
  })

  it('never lets a draft enter the persisted arrange order', () => {
    const first = makeSessionInfo({ id: 'real-1', last_active: 2, profile: 'research', title: 'First', started_at: 1 })
    const second = makeSessionInfo({
      id: 'real-2',
      last_active: 1,
      profile: 'research',
      title: 'Second',
      started_at: 1
    })
    const provisional = makeSessionInfo({
      id: NEW_SESSION_DRAFT_ID,
      profile: 'research',
      provisional: true,
      title: 'Untitled chat'
    })
    const onReorder = vi.fn()

    mount([first, second, provisional], vi.fn(), { onReorder })
    fireEvent.keyDown(screen.getByText('First').closest('.portal-session-row')!, { altKey: true, key: 'ArrowDown' })

    expect(onReorder).toHaveBeenCalledTimes(1)
    const rows = onReorder.mock.calls[0][0] as SessionInfo[]

    expect(rows.map(row => row.id)).toEqual(['real-2', 'real-1'])
    expect(rows.some(row => row.provisional)).toBe(false)
  })
})

describe('the provisional row reads as muted, not brighter than a chat', () => {
  it('wears the resting chat ink in italics under the agent list, and brightens on interaction', () => {
    const css = readFileSync('src/app/chat/sidebar/portal/portal-sidebar.css', 'utf8')
    const block = css.slice(
      css.indexOf(".portal-agent-sessions .portal-session-row[data-provisional='true'] {"),
      css.indexOf('}', css.indexOf(".portal-agent-sessions .portal-session-row[data-provisional='true'] {"))
    )

    expect(block).toContain('color: var(--portal-sidebar-chat-ink)')
    expect(block).toContain('font-style: italic')
    expect(block).not.toContain('--ui-text-tertiary')
    expect(css).toContain(".portal-agent-sessions .portal-session-row[data-provisional='true'][aria-current='page']")
  })
})
