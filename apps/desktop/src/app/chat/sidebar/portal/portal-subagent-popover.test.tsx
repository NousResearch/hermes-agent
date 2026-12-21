import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'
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
import { $focusedStoredSessionId } from '@/store/session-focus'
import { clearAllSessionStates, publishSessionState } from '@/store/session-states'
import { $subagentsBySession, type SubagentProgress, type SubagentStatus } from '@/store/subagents'
import { onThreadPageScrollRequest } from '@/store/thread-scroll'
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

describe('keyboard scrolling of an overflowing subagent popover (HADESK-308)', () => {
  const longTasks = (count: number, prefix = 'task'): SubagentProgress[] =>
    Array.from({ length: count }, (_, index) =>
      task(`${prefix}-${index + 1}`, index < Math.ceil(count / 2) ? 'running' : 'completed', index)
    )

  function setListGeometry(list: HTMLElement, clientHeight: number, scrollHeight: number) {
    Object.defineProperty(list, 'clientHeight', { configurable: true, value: clientHeight })
    Object.defineProperty(list, 'scrollHeight', { configurable: true, value: scrollHeight })
  }

  function mountLongPopover(options?: {
    clientHeight?: number
    extra?: ReactNode
    focusRow?: boolean
    scrollHeight?: number
    sessionId?: string
    taskCount?: number
  }) {
    const sessionId = options?.sessionId ?? SESSION_ID
    const popoverId = subagentPopoverIdFor(sessionId)
    const tasks = longTasks(options?.taskCount ?? 12)

    $sessions.set([makeCwdSession('/repo', { id: sessionId, title: 'Delegating chat' })])
    publishSessionState(`rt-${sessionId}`, { ...createClientSessionState(sessionId), busy: true })
    $subagentsBySession.set({ [`rt-${sessionId}`]: tasks })

    render(
      <MemoryRouter>
        <KeybindHarness />
        <div data-testid="row">
          <button aria-describedby={popoverId} type="button">
            Delegating chat
          </button>
        </div>
        <PortalSubagentPopoverHost />
        {options?.extra ?? null}
      </MemoryRouter>
    )

    const row = screen.getByTestId('row')
    const rowButton = within(row).getByRole('button', { name: 'Delegating chat' })

    if (options?.focusRow !== false) {
      act(() => rowButton.focus())
    }

    act(() => scheduleSubagentPopoverOpen({ anchorEl: row, popoverId, sessionId }, true))

    const tooltip = screen.getByRole('tooltip')
    const list = within(tooltip).getByRole('list')
    setListGeometry(list, options?.clientHeight ?? 200, options?.scrollHeight ?? 528)

    return { list, row, rowButton, tooltip }
  }

  it('pages an overflowing popover with PageDown and PageUp from the focused row without scrolling the conversation', () => {
    const threadScroll = vi.fn()
    const stopThreadScroll = onThreadPageScrollRequest(threadScroll, $focusedStoredSessionId.get())

    try {
      const { list, rowButton, tooltip } = mountLongPopover({ clientHeight: 200, scrollHeight: 528, taskCount: 12 })

      expect(rowButton.getAttribute('aria-describedby')).toBe(tooltip.id)
      expect(tooltip.textContent).toContain('Goal task-1')
      expect(tooltip.textContent).toContain('Goal task-12')
      expect(list.scrollTop).toBe(0)

      act(() => void fireEvent.keyDown(rowButton, { code: 'PageDown', key: 'PageDown' }))
      const afterFirstPage = list.scrollTop

      expect(afterFirstPage).toBeGreaterThan(0)
      expect(afterFirstPage).toBeLessThan(200)
      expect(threadScroll).not.toHaveBeenCalled()

      // Keep paging down until the bottom of the list is reached; an extra press stays clamped
      // and never spills into the conversation transcript behind the sidebar.
      for (let i = 0; i < 4; i += 1) {
        act(() => void fireEvent.keyDown(rowButton, { code: 'PageDown', key: 'PageDown' }))
      }

      expect(list.scrollTop).toBe(528 - 200)
      expect(threadScroll).not.toHaveBeenCalled()

      // PageUp returns all the way to the top while keeping focus on the row and the tooltip open.
      for (let i = 0; i < 5; i += 1) {
        act(() => void fireEvent.keyDown(rowButton, { code: 'PageUp', key: 'PageUp' }))
      }

      expect(list.scrollTop).toBe(0)
      expect(rowButton.matches(':focus')).toBe(true)
      expect(screen.getByRole('tooltip').id).toBe(tooltip.id)
      expect(threadScroll).not.toHaveBeenCalled()
    } finally {
      stopThreadScroll()
    }
  })

  it('leaves PageDown and PageUp to the conversation when focus is outside the row or the list does not overflow', () => {
    const threadScroll = vi.fn()
    const stopThreadScroll = onThreadPageScrollRequest(threadScroll, $focusedStoredSessionId.get())

    try {
      // Hover-only open with focus elsewhere (composer): keyboard ownership follows focus.
      const { list } = mountLongPopover({
        clientHeight: 200,
        extra: <button type="button">Outside control</button>,
        focusRow: false,
        scrollHeight: 528
      })

      const outside = screen.getByRole('button', { name: 'Outside control' })
      act(() => outside.focus())

      act(() => void fireEvent.keyDown(outside, { code: 'PageDown', key: 'PageDown' }))
      expect(list.scrollTop).toBe(0)
      expect(threadScroll).toHaveBeenCalledWith(1)

      cleanup()
      closeSubagentPopover()
      threadScroll.mockReset()

      // Focused row whose popover fits without scrolling: PageDown still passes through.
      const short = mountLongPopover({ clientHeight: 200, scrollHeight: 132, taskCount: 3 })

      act(() => void fireEvent.keyDown(short.rowButton, { code: 'PageDown', key: 'PageDown' }))
      expect(short.list.scrollTop).toBe(0)
      expect(threadScroll).toHaveBeenCalledWith(1)
    } finally {
      stopThreadScroll()
    }
  })

  it('resets the list scroll position when the shared host switches directly to another delegating row', () => {
    const sessionA = 'pop-row-a'
    const sessionB = 'pop-row-b'

    $sessions.set([
      makeCwdSession('/repo', { id: sessionA, title: 'Chat A' }),
      makeCwdSession('/repo', { id: sessionB, title: 'Chat B' })
    ])
    publishSessionState(`rt-${sessionA}`, { ...createClientSessionState(sessionA), busy: true })
    publishSessionState(`rt-${sessionB}`, { ...createClientSessionState(sessionB), busy: true })
    $subagentsBySession.set({
      [`rt-${sessionA}`]: longTasks(12, 'a'),
      [`rt-${sessionB}`]: longTasks(12, 'b')
    })

    render(
      <MemoryRouter>
        <KeybindHarness />
        <div data-testid="row-a">
          <button type="button">Chat A</button>
        </div>
        <div data-testid="row-b">
          <button type="button">Chat B</button>
        </div>
        <PortalSubagentPopoverHost />
      </MemoryRouter>
    )

    const rowA = screen.getByTestId('row-a')
    const rowB = screen.getByTestId('row-b')
    const btnA = within(rowA).getByRole('button', { name: 'Chat A' })
    const btnB = within(rowB).getByRole('button', { name: 'Chat B' })

    act(() => btnA.focus())
    act(() =>
      scheduleSubagentPopoverOpen(
        { anchorEl: rowA, popoverId: subagentPopoverIdFor(sessionA), sessionId: sessionA },
        true
      )
    )

    const listA = within(screen.getByRole('tooltip')).getByRole('list')
    setListGeometry(listA, 200, 528)
    listA.scrollTop = 180
    expect(listA.scrollTop).toBe(180)

    act(() => btnB.focus())
    act(() =>
      scheduleSubagentPopoverOpen(
        { anchorEl: rowB, popoverId: subagentPopoverIdFor(sessionB), sessionId: sessionB },
        true
      )
    )

    const listB = within(screen.getByRole('tooltip')).getByRole('list')
    expect(listB.scrollTop).toBe(0)
  })

  it('resets scrollTop when switching between two rows for the same session (e.g. Pinned and Agent) but keeps it across live task updates', () => {
    const popoverId = subagentPopoverIdFor(SESSION_ID)
    const initialTasks = longTasks(12)

    $sessions.set([makeCwdSession('/repo', { id: SESSION_ID, title: 'Pinned delegating chat' })])
    publishSessionState(`rt-${SESSION_ID}`, { ...createClientSessionState(SESSION_ID), busy: true })
    $subagentsBySession.set({ [`rt-${SESSION_ID}`]: initialTasks })

    render(
      <MemoryRouter>
        <KeybindHarness />
        <div data-testid="row-pinned">
          <button type="button">Pinned row</button>
        </div>
        <div data-testid="row-agent">
          <button type="button">Agent row</button>
        </div>
        <PortalSubagentPopoverHost />
      </MemoryRouter>
    )

    const pinnedRow = screen.getByTestId('row-pinned')
    const agentRow = screen.getByTestId('row-agent')
    const pinnedBtn = within(pinnedRow).getByRole('button', { name: 'Pinned row' })
    const agentBtn = within(agentRow).getByRole('button', { name: 'Agent row' })

    act(() => pinnedBtn.focus())
    act(() => scheduleSubagentPopoverOpen({ anchorEl: pinnedRow, popoverId, sessionId: SESSION_ID }, true))

    const list = within(screen.getByRole('tooltip')).getByRole('list')
    setListGeometry(list, 200, 528)
    list.scrollTop = 180

    // A live task status update on the same row keeps the user's scroll position.
    act(() => {
      $subagentsBySession.set({
        [`rt-${SESSION_ID}`]: [...initialTasks, task('task-13', 'running', 12)]
      })
    })
    expect(within(screen.getByRole('tooltip')).getByRole('list').scrollTop).toBe(180)

    // Moving focus to a second row representing the same session resets scrollTop to 0.
    act(() => agentBtn.focus())
    act(() => scheduleSubagentPopoverOpen({ anchorEl: agentRow, popoverId, sessionId: SESSION_ID }, true))
    expect(within(screen.getByRole('tooltip')).getByRole('list').scrollTop).toBe(0)
  })

  it('preserves row overlap in very short viewports', () => {
    const { list, rowButton } = mountLongPopover({ clientHeight: 56, scrollHeight: 448, taskCount: 10 })

    act(() => void fireEvent.keyDown(rowButton, { code: 'PageDown', key: 'PageDown' }))

    // In a 56px viewport, step stays at 56 - 44 = 12px so a 44px row is never skipped across stops.
    expect(list.scrollTop).toBe(12)
  })

  it('scrolls even when a PageDown event arrives without a physical code', () => {
    const { list, rowButton } = mountLongPopover({ clientHeight: 200, scrollHeight: 528, taskCount: 12 })

    act(() => void fireEvent.keyDown(rowButton, { key: 'PageDown' }))
    expect(list.scrollTop).toBe(156)
  })

  it('never double-scrolls the conversation even if KeybindHarness mounts while the popover is already open', () => {
    const threadScroll = vi.fn()
    const stopThreadScroll = onThreadPageScrollRequest(threadScroll, $focusedStoredSessionId.get())
    const popoverId = subagentPopoverIdFor(SESSION_ID)

    try {
      $sessions.set([makeCwdSession('/repo', { id: SESSION_ID, title: 'Delegating chat' })])
      publishSessionState(`rt-${SESSION_ID}`, { ...createClientSessionState(SESSION_ID), busy: true })
      $subagentsBySession.set({ [`rt-${SESSION_ID}`]: longTasks(10) })

      const ui = (withKeybinds: boolean) => (
        <MemoryRouter>
          <div data-testid="row">
            <button type="button">Delegating chat</button>
          </div>
          <PortalSubagentPopoverHost />
          {withKeybinds ? <KeybindHarness /> : null}
        </MemoryRouter>
      )

      const { rerender } = render(ui(false))

      const row = screen.getByTestId('row')
      const rowButton = within(row).getByRole('button', { name: 'Delegating chat' })

      act(() => rowButton.focus())
      act(() => scheduleSubagentPopoverOpen({ anchorEl: row, popoverId, sessionId: SESSION_ID }, true))

      // Mounting KeybindHarness after the popover is open puts its window capture listener second.
      rerender(ui(true))

      const list = within(screen.getByRole('tooltip')).getByRole('list')
      setListGeometry(list, 200, 448)

      act(() => void fireEvent.keyDown(rowButton, { code: 'PageDown', key: 'PageDown' }))

      expect(list.scrollTop).toBeGreaterThan(0)
      expect(threadScroll).not.toHaveBeenCalled()
    } finally {
      stopThreadScroll()
    }
  })

  it('yields modified PageDown chords, higher layers, open menus, and post-Escape presses', () => {
    const threadScroll = vi.fn()
    const stopThreadScroll = onThreadPageScrollRequest(threadScroll, $focusedStoredSessionId.get())

    try {
      const { list, rowButton } = mountLongPopover({
        clientHeight: 200,
        extra: (
          <div role="menu">
            <button role="menuitem" type="button">
              Rename
            </button>
          </div>
        ),
        scrollHeight: 528
      })

      // Modified chords (e.g. Ctrl+PageDown for session.next) never scroll the popover.
      for (const init of [{ ctrlKey: true }, { altKey: true }, { metaKey: true }, { shiftKey: true }]) {
        act(() => void fireEvent.keyDown(rowButton, { code: 'PageDown', key: 'PageDown', ...init }))
      }

      expect(list.scrollTop).toBe(0)

      // A higher escape layer (e.g. an in-flight drag) blocks popover scrolling.
      const releaseDrag = pushEscapeLayer(ESCAPE_PRIORITY.drag)

      try {
        act(() => void fireEvent.keyDown(rowButton, { code: 'PageDown', key: 'PageDown' }))
        expect(list.scrollTop).toBe(0)
      } finally {
        releaseDrag()
      }

      // Focus inside an open context/dropdown menu keeps its own keys.
      const menuItem = screen.getByRole('menuitem', { name: 'Rename' })
      act(() => menuItem.focus())
      act(() => void fireEvent.keyDown(menuItem, { code: 'PageDown', key: 'PageDown' }))
      expect(list.scrollTop).toBe(0)

      // Return focus to the row, dismiss with Escape, and verify PageDown goes back to the conversation.
      act(() => rowButton.focus())
      threadScroll.mockReset()
      act(() => void fireEvent.keyDown(rowButton, { code: 'Escape', key: 'Escape' }))
      expect(screen.queryByRole('tooltip')).toBeNull()

      act(() => void fireEvent.keyDown(rowButton, { code: 'PageDown', key: 'PageDown' }))
      expect(threadScroll).toHaveBeenCalledWith(1)
    } finally {
      stopThreadScroll()
    }
  })
})

describe('the full-title tooltip on a truncated subagent task', () => {
  afterEach(() => {
    vi.useRealTimers()
  })

  it('shows the whole task label on a settled hover when the row ellipsizes it', () => {
    vi.useFakeTimers()

    const goal = "Fix Hunter's two flaky sidebar tests without breaking the drag handle"
    const longTask = { ...task('sa-0-1468e020', 'running'), goal }

    mountOpenPopover(null, [longTask])

    const row = screen.getByText(goal).closest('.portal-subagent-popover-task') as HTMLElement

    Object.defineProperty(row, 'scrollWidth', { configurable: true, value: 520 })
    Object.defineProperty(row, 'clientWidth', { configurable: true, value: 180 })

    act(() => {
      fireEvent.pointerEnter(row)
      vi.advanceTimersByTime(400)
    })

    // The popover itself is a `tooltip` role; the title tip is the distinct
    // Radix bubble. Assert both exist and the bubble carries the full label.
    const tips = screen.getAllByRole('tooltip')

    expect(tips).toHaveLength(2)

    const titleTip = tips.find(tip => tip.getAttribute('data-slot') === 'tooltip-content')

    expect(titleTip?.textContent).toContain(goal)
  })

  it('adds no redundant tip when the task label already fits', () => {
    vi.useFakeTimers()

    const goal = 'Short goal'
    const shortTask = { ...task('sa-0-1468e021', 'running'), goal }

    mountOpenPopover(null, [shortTask])

    const row = screen.getByText(goal).closest('.portal-subagent-popover-task') as HTMLElement

    Object.defineProperty(row, 'scrollWidth', { configurable: true, value: 90 })
    Object.defineProperty(row, 'clientWidth', { configurable: true, value: 90 })

    act(() => {
      fireEvent.pointerEnter(row)
      vi.advanceTimersByTime(400)
    })

    expect(screen.getAllByRole('tooltip')).toHaveLength(1)
  })
})

describe('PortalSubagentPopoverHost under Webapp CSS zoom', () => {
  it('converts sidebar/row rects and viewport bounds from zoomed pixels to layout CSS pixels', () => {
    window.document.documentElement.style.setProperty('--browser-ui-scale', '1.25')
    const prevInnerWidth = window.innerWidth
    const prevInnerHeight = window.innerHeight

    try {
      Object.defineProperty(window, 'innerWidth', { configurable: true, value: 1200 })
      Object.defineProperty(window, 'innerHeight', { configurable: true, value: 800 })

      $sessions.set([makeCwdSession('/repo', { id: SESSION_ID, title: 'Delegating chat' })])
      publishSessionState(`rt-${SESSION_ID}`, { ...createClientSessionState(SESSION_ID), busy: true })
      $subagentsBySession.set({ [`rt-${SESSION_ID}`]: [task('audit', 'running')] })

      render(
        <MemoryRouter>
          <aside className="portal-sidebar" data-testid="sidebar">
            <div data-testid="row">Delegating chat</div>
          </aside>
          <PortalSubagentPopoverHost />
        </MemoryRouter>
      )

      const sidebar = screen.getByTestId('sidebar')
      const row = screen.getByTestId('row')
      Object.defineProperty(sidebar, 'currentCSSZoom', { configurable: true, value: 1.25 })
      Object.defineProperty(row, 'currentCSSZoom', { configurable: true, value: 1.25 })
      vi.spyOn(sidebar, 'getBoundingClientRect').mockReturnValue(new DOMRect(0, 0, 300, 800))
      const rowRectSpy = vi.spyOn(row, 'getBoundingClientRect').mockReturnValue(new DOMRect(10, 200, 280, 50))

      act(() =>
        scheduleSubagentPopoverOpen(
          { anchorEl: row, popoverId: subagentPopoverIdFor(SESSION_ID), sessionId: SESSION_ID },
          true
        )
      )

      const tooltip = screen.getByRole('tooltip')
      // Sidebar right 300 / 1.25 = 240 (+8px gap = 248); row center 225 / 1.25 = 180 (-22px header offset = 158).
      expect(tooltip.style.left).toBe('248px')
      expect(tooltip.style.top).toBe('158px')

      // Near the bottom of a 1200x800 screen at 1.25x (640px layout height, 120px default popover height):
      // clamps to 640 - 120 - 8 = 512px instead of overflowing at 672px.
      rowRectSpy.mockReturnValue(new DOMRect(10, 740, 280, 50))
      act(() => {
        window.dispatchEvent(new Event('resize'))
      })
      expect(tooltip.style.top).toBe(`${640 - 120 - 8}px`)
    } finally {
      window.document.documentElement.style.removeProperty('--browser-ui-scale')
      Object.defineProperty(window, 'innerWidth', { configurable: true, value: prevInnerWidth })
      Object.defineProperty(window, 'innerHeight', { configurable: true, value: prevInnerHeight })
    }
  })
})
