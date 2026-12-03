import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import type { ReactNode } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { type KeybindRuntimeDeps, useKeybinds } from '@/app/hooks/use-keybinds'
import { FindBar } from '@/components/find-bar'
import { I18nProvider } from '@/i18n'
import { createClientSessionState } from '@/lib/chat-runtime'
import { ESCAPE_PRIORITY, pushEscapeLayer } from '@/lib/escape-layers'
import { releaseApprovalKey } from '@/lib/keybinds/approval-keys'
import { $findInPage, closeFindBar, openFindBar } from '@/store/find-in-page'
import { $liveWorkRoster, $liveWorkRosterRoutes, setLiveWorkRosterSource } from '@/store/live-work-roster'
import { $sessions } from '@/store/session'
import { clearAllSessionStates, publishSessionState } from '@/store/session-states'
import { $subagentsBySession, type SubagentProgress, type SubagentStatus } from '@/store/subagents'
import { makeCwdSession } from '@/test/session-info'

import {
  closeSubagentPopover,
  PortalSubagentPopoverHost,
  scheduleSubagentPopoverOpen,
  subagentPopoverIdFor
} from './portal-subagent-popover'

// useKeybinds reads the theme context; the real provider persists themes and syncs a backend.
vi.mock('@/themes/context', () => ({
  useTheme: () => ({ resolvedMode: 'dark', setMode: vi.fn() })
}))

const SESSION_ID = 'pop-esc'

function KeybindHarness() {
  const deps: KeybindRuntimeDeps = {
    archiveSelectedSession: vi.fn(),
    openNewSessionTab: vi.fn(),
    requestGateway: vi.fn(),
    startFreshSession: vi.fn(),
    toggleCommandCenter: vi.fn(),
    toggleSelectedPin: vi.fn()
  }

  useKeybinds(deps)

  return null
}

const task = (id: string, status: SubagentStatus, taskIndex = 0): SubagentProgress => ({
  filesRead: [],
  filesWritten: [],
  goal: `Goal ${id}`,
  id,
  parentId: null,
  startedAt: 1 + taskIndex,
  status,
  stream: [],
  taskCount: 1,
  taskIndex,
  updatedAt: 2
})

/** A delegating chat whose row is hovered: the popover host lists its tasks. */
function mountOpenPopover(extra: ReactNode = null, tasks: SubagentProgress[] = [task('audit', 'running')]) {
  $sessions.set([makeCwdSession('/repo', { id: SESSION_ID, title: 'Delegating chat' })])
  publishSessionState(`rt-${SESSION_ID}`, { ...createClientSessionState(SESSION_ID), busy: true })
  $subagentsBySession.set({ [`rt-${SESSION_ID}`]: tasks })

  const view = render(
    <MemoryRouter>
      <div data-testid="row">Delegating chat</div>
      <PortalSubagentPopoverHost />
      {extra}
    </MemoryRouter>
  )

  act(() =>
    scheduleSubagentPopoverOpen(
      { anchorEl: screen.getByTestId('row'), popoverId: subagentPopoverIdFor(SESSION_ID), sessionId: SESSION_ID },
      true
    )
  )
  expect(screen.getByRole('tooltip')).toBeTruthy()

  return view
}

const escapeOn = (target: Element) => act(() => void fireEvent.keyDown(target, { code: 'Escape', key: 'Escape' }))

const windowEscape = vi.fn()

beforeEach(() => {
  clearAllSessionStates()
  $liveWorkRoster.set({})
  $liveWorkRosterRoutes.set({})
  $subagentsBySession.set({})
  window.addEventListener('keydown', windowEscape)
})

afterEach(() => {
  cleanup()
  window.removeEventListener('keydown', windowEscape)
  windowEscape.mockReset()
  closeFindBar()
  closeSubagentPopover()
  releaseApprovalKey()
  clearAllSessionStates()
  $liveWorkRoster.set({})
  $liveWorkRosterRoutes.set({})
  $subagentsBySession.set({})
  $sessions.set([])
})

describe('Escape over the open subagent popover', () => {
  it('closes the popover without reaching the focused composer or the window-level cancel', () => {
    const composerEscape = vi.fn()

    mountOpenPopover(<textarea aria-label="Composer" onKeyDown={event => event.key === 'Escape' && composerEscape()} />)
    const composer = screen.getByLabelText('Composer')
    composer.focus()

    escapeOn(composer)

    expect(screen.queryByRole('tooltip')).toBeNull()
    expect(composerEscape).not.toHaveBeenCalled()
    expect(windowEscape).not.toHaveBeenCalled()
  })

  it('leaves the key to a menu that holds focus', () => {
    mountOpenPopover(
      <div role="menu">
        <button role="menuitem" type="button">
          Rename
        </button>
      </div>
    )
    const item = screen.getByRole('menuitem')
    item.focus()

    escapeOn(item)

    expect(screen.getByRole('tooltip')).toBeTruthy()
    expect(windowEscape).toHaveBeenCalledTimes(1)
  })

  it('leaves a press an earlier window handler already took, as the session switcher does', () => {
    const takeEscape = (event: KeyboardEvent) => event.preventDefault()
    window.addEventListener('keydown', takeEscape, true)

    try {
      mountOpenPopover()
      escapeOn(screen.getByTestId('row'))
      expect(screen.getByRole('tooltip')).toBeTruthy()
    } finally {
      window.removeEventListener('keydown', takeEscape, true)
    }
  })

  it('yields to a drag in flight', () => {
    mountOpenPopover()
    const releaseDrag = pushEscapeLayer(ESCAPE_PRIORITY.drag)

    try {
      escapeOn(screen.getByTestId('row'))
      expect(screen.getByRole('tooltip')).toBeTruthy()
    } finally {
      releaseDrag()
    }
  })

  it('leaves the key to Find in Page opened over it', () => {
    mountOpenPopover()

    // Opened while the popover is up (the pointer never left the row): the bar's window listener
    // registers after the popover's.
    act(() => openFindBar())
    render(
      <MemoryRouter>
        <I18nProvider configClient={null} initialLocale="en">
          <FindBar />
        </I18nProvider>
      </MemoryRouter>
    )
    expect(screen.getByRole('search')).toBeTruthy()

    escapeOn(screen.getByTestId('row'))
    expect($findInPage.get().active).toBe(false)
    expect(screen.getByRole('tooltip')).toBeTruthy()

    escapeOn(screen.getByTestId('row'))
    expect(screen.queryByRole('tooltip')).toBeNull()
  })

  it('is not taken by the global dispatcher to answer a pending approval', () => {
    const deny = vi.fn()

    mountOpenPopover(
      <>
        <KeybindHarness />
        <div data-approval-stack="">
          <div data-stack-active="true">
            <button data-approval-deny="" onClick={deny} type="button">
              Reject
            </button>
          </div>
        </div>
      </>
    )

    escapeOn(screen.getByTestId('row'))

    expect(screen.queryByRole('tooltip')).toBeNull()
    expect(deny).not.toHaveBeenCalled()
  })
})

describe('the popover task list', () => {
  it('names failed and interrupted tasks as failed, not done', () => {
    mountOpenPopover(null, [
      task('live', 'running', 0),
      task('broke', 'failed', 1),
      task('cut', 'interrupted', 2),
      task('ok', 'completed', 3)
    ])

    const stateOf = (id: string) =>
      screen.getByText(`Goal ${id}`).closest('li')!.querySelector('.portal-subagent-popover-state')!.textContent

    expect(stateOf('live')).toBe('Running')
    expect(stateOf('broke')).toBe('Failed')
    expect(stateOf('cut')).toBe('Failed')
    expect(stateOf('ok')).toBe('Done')
  })

  it('lists running tasks from the live-work roster for a reloaded row with no live subagent stream', () => {
    const sid = 's-reloaded'

    $sessions.set([makeCwdSession('/repo', { id: sid, title: 'Reloaded chat' })])
    setLiveWorkRosterSource(
      'ambient',
      [
        {
          background: 0,
          session_id: sid,
          subagents: 2,
          tasks: [
            { goal: 'Verifying token contrast', started_at: 200, status: 'queued', subagent_id: 'tokens' },
            { goal: 'Checking contrast on 14 screens', started_at: 100, status: 'running', subagent_id: 'audit' }
          ]
        }
      ],
      500,
      [sid]
    )

    render(
      <MemoryRouter>
        <div data-testid="row">Reloaded chat</div>
        <PortalSubagentPopoverHost />
      </MemoryRouter>
    )

    act(() =>
      scheduleSubagentPopoverOpen(
        { anchorEl: screen.getByTestId('row'), popoverId: subagentPopoverIdFor(sid), sessionId: sid },
        true
      )
    )

    expect(screen.getByRole('tooltip').textContent).toContain('2 subagents running')
    const rows = screen.getAllByRole('listitem')

    expect(rows.map(item => item.querySelector('.portal-subagent-popover-goal')?.textContent)).toEqual([
      'Checking contrast on 14 screens',
      'Verifying token contrast'
    ])
    expect(rows.map(item => item.querySelector('.portal-subagent-popover-id')?.textContent)).toEqual([
      'audit',
      'tokens'
    ])
    expect(rows.map(item => item.querySelector('.portal-subagent-popover-state')?.textContent)).toEqual([
      'Running',
      'Running'
    ])
  })

  it('keeps rendering a count-only popover when an older backend omits roster tasks', () => {
    const sid = 's-legacy-roster'

    $sessions.set([makeCwdSession('/repo', { id: sid, title: 'Legacy backend chat' })])
    setLiveWorkRosterSource('ambient', [{ background: 0, session_id: sid, subagents: 2 }], 500, [sid])

    render(
      <MemoryRouter>
        <div data-testid="row">Legacy backend chat</div>
        <PortalSubagentPopoverHost />
      </MemoryRouter>
    )

    act(() =>
      scheduleSubagentPopoverOpen(
        { anchorEl: screen.getByTestId('row'), popoverId: subagentPopoverIdFor(sid), sessionId: sid },
        true
      )
    )

    expect(screen.getByRole('tooltip').textContent).toContain('2 subagents running')
    expect(screen.queryByRole('list')).toBeNull()
  })
})
