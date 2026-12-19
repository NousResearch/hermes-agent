import { readFileSync } from 'node:fs'

import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { StableNavigateProvider } from '@/app/stable-navigate'
import { HERMES_CONTEXT_MENU_TRIGGER_ATTR } from '@/components/ui/context-menu'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import type { SessionInfo } from '@/hermes'
import { createClientSessionState } from '@/lib/chat-runtime'
import { setInterfaceMode } from '@/store/interface-mode'
import { $activeGatewayProfile } from '@/store/profile'
import {
  $activeSessionId,
  $freshDraftReady,
  $selectedStoredSessionId,
  $sessions,
  rotateFreshDraftKey
} from '@/store/session'
import { $sessionStates, $sessionTiles, clearAllSessionStates } from '@/store/session-states'
import { makeSessionInfo } from '@/test/session-info'

import { $dismissedMainDraftKey, collectCurrentProvisionalChats, NEW_SESSION_DRAFT_ID } from './provisional-chats'
import { type SessionListCap, SimplifiedSessionList } from './simplified-session-list'

const noop = () => {}

interface MountOptions {
  activeSessionId?: null | string
  cap?: SessionListCap
  onDeleteSession?: (id: string, row?: SessionInfo) => void
  onReorder?: (rows: SessionInfo[]) => void
}

function mount(sessions: SessionInfo[], onResumeSession = vi.fn(), options: MountOptions = {}) {
  const onDeleteSession = options.onDeleteSession ?? vi.fn()

  return {
    onDeleteSession,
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
              onDeleteSession={onDeleteSession}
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
  $dismissedMainDraftKey.set(null)
})

afterEach(() => {
  cleanup()
  clearAllSessionStates()
  $dismissedMainDraftKey.set(null)
  $freshDraftReady.set(false)
  $sessions.set([])
  $sessionTiles.set([])
  $apiRequestScope.set({ connectionId: null, profile: null })
})

describe('the provisional new-chat row', () => {
  it('reads as a muted, selectable chat', () => {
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

const NON_DELETE_VERBS = [
  /rename/i,
  /^pin$/i,
  /archive/i,
  /export/i,
  /branch/i,
  /move to project/i,
  /open in new tab/i,
  /copy/i,
  /mark as/i,
  /appearance/i
]

function expectDeleteOnlyMenu(menu: HTMLElement) {
  const items = within(menu).getAllByRole('menuitem')

  expect(items.map(item => item.textContent?.trim())).toEqual(['Delete'])

  for (const verb of NON_DELETE_VERBS) {
    expect(within(menu).queryByRole('menuitem', { name: verb })).toBeNull()
  }
}

describe('deleting a provisional new-chat row', () => {
  const mintedDraft = () =>
    makeSessionInfo({
      connection_id: 'local',
      id: 'draft-tab-1',
      profile: 'research',
      provisional: true,
      title: 'Untitled chat'
    })

  const mainDraft = () =>
    makeSessionInfo({ id: NEW_SESSION_DRAFT_ID, profile: 'default', provisional: true, title: 'Untitled chat' })

  it('owns its right-click: the row is a context-menu trigger, so the app menu never takes it', () => {
    const { container } = mount([mintedDraft()])
    const row = container.querySelector<HTMLElement>('.portal-session-row[data-provisional="true"]')!
    const trigger = row.closest(`[${HERMES_CONTEXT_MENU_TRIGGER_ATTR}]`)

    // AppContextMenu skips any target inside one of these (app-context-menu.tsx).
    expect(trigger).not.toBeNull()
    expect(trigger!.getAttribute('data-slot')).toBe('context-menu-trigger')

    fireEvent.contextMenu(row)

    const menu = screen.getByRole('menu')

    expectDeleteOnlyMenu(menu)
    // None of the app menu's verbs leak in.
    expect(within(menu).queryByText(/reload|minimize|settings|update hermes|new chat/i)).toBeNull()
  })

  it('offers the same Delete-only menu from the hover … button', () => {
    const { container } = mount([mintedDraft()])
    const button = screen.getByRole('button', { name: 'Session actions: Untitled chat' })

    expect(button.classList.contains('portal-row-action')).toBe(true)
    // The ⋯ sits beside the row in the shared row-item shell, so the stored rows' hover CSS applies.
    expect(button.closest('.portal-session-item[data-actions]')).not.toBeNull()
    expect(container.querySelector('.portal-session-item [data-provisional="true"]')).not.toBeNull()

    fireEvent.pointerDown(button, { button: 0, pointerType: 'mouse' })

    expectDeleteOnlyMenu(screen.getByRole('menu'))
  })

  it('opening the … menu does not activate the row', () => {
    const { onResumeSession } = mount([mintedDraft()])
    const button = screen.getByRole('button', { name: 'Session actions: Untitled chat' })

    fireEvent.pointerDown(button, { button: 0, pointerType: 'mouse' })
    fireEvent.click(button)

    expect(onResumeSession).not.toHaveBeenCalled()
  })

  it('routes a minted draft tab through the ordinary delete with its own row (owner and all)', () => {
    const draft = mintedDraft()
    // Its tab is open with a bound, empty runtime: nothing has been sent.
    $sessionStates.set({ 'runtime-draft-tab-1': createClientSessionState('draft-tab-1') })
    $sessionTiles.set([{ runtimeId: 'runtime-draft-tab-1', storedSessionId: 'draft-tab-1' }])
    const { container, onDeleteSession } = mount([draft])

    fireEvent.contextMenu(container.querySelector('.portal-session-row[data-provisional="true"]')!)
    fireEvent.click(within(screen.getByRole('menu')).getByRole('menuitem', { name: 'Delete' }))

    expect(onDeleteSession).toHaveBeenCalledTimes(1)
    expect(onDeleteSession).toHaveBeenCalledWith('draft-tab-1', draft)
  })

  it.each(['context', 'kebab'] as const)(
    'dismisses the sessionless main draft without any backend delete (%s menu)',
    via => {
      $freshDraftReady.set(true)
      const draftKey = rotateFreshDraftKey()

      expect(collectCurrentProvisionalChats('Untitled chat').map(row => row.id)).toEqual([NEW_SESSION_DRAFT_ID])

      const { container, onDeleteSession } = mount([mainDraft()])

      if (via === 'context') {
        fireEvent.contextMenu(container.querySelector('.portal-session-row[data-provisional="true"]')!)
      } else {
        fireEvent.pointerDown(screen.getByRole('button', { name: 'Session actions: Untitled chat' }), {
          button: 0,
          pointerType: 'mouse'
        })
      }

      fireEvent.click(within(screen.getByRole('menu')).getByRole('menuitem', { name: 'Delete' }))

      // NEW_SESSION_DRAFT_ID never reaches the delete callback (and so never any RPC).
      expect(onDeleteSession).not.toHaveBeenCalled()
      expect($dismissedMainDraftKey.get()).toBe(draftKey)
      expect(collectCurrentProvisionalChats('Untitled chat')).toEqual([])
    }
  )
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
