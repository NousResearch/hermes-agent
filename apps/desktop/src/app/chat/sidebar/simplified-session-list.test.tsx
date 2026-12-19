import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { useState } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { StableNavigateProvider } from '@/app/stable-navigate'
import { PaneVisibleContext } from '@/components/pane-shell/pane-visibility'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import type { SessionInfo } from '@/hermes'
import { createClientSessionState } from '@/lib/chat-runtime'
import { PROFILE_SWATCHES } from '@/lib/profile-color'
import { setInterfaceMode } from '@/store/interface-mode'
import { $liveWorkRoster } from '@/store/live-work-roster'
import { $activeGatewayProfile } from '@/store/profile'
import { $activeSessionId, $selectedStoredSessionId, $sessions, sessionPinId } from '@/store/session'
import { $sessionColorOverrides, setSessionColorOverride } from '@/store/session-color'
import { $sessionTiles, clearAllSessionStates, publishSessionState } from '@/store/session-states'
import { $subagentsBySession } from '@/store/subagents'
import { makeCwdSession } from '@/test/session-info'

import type { PortalWorktreeTags } from './portal/portal-project-worktree-tags'
import {
  $subagentPopoverTarget,
  closeSubagentPopover,
  PortalSubagentPopoverHost
} from './portal/portal-subagent-popover'
import { clearTypeTransitions } from './portal/portal-type-label'
import { SimplifiedSessionList } from './simplified-session-list'

const noop = () => {}
const platform = vi.hoisted(() => ({ browserHosted: false }))

vi.mock('@/lib/platform', async (importOriginal): Promise<object> => ({
  ...(await importOriginal<object>()),
  isBrowserHostedDesktop: (): boolean => platform.browserHosted
}))

const hoverIn = (target: Element) => fireEvent.pointerOver(target, { pointerType: 'mouse' })
const hoverOut = (target: Element) => fireEvent.pointerOut(target, { pointerType: 'mouse' })

// A real picker value (the row menu's Appearance submenu writes PROFILE_SWATCHES).
const SWATCH = PROFILE_SWATCHES[0]

function mount(sessions: SessionInfo[], activeSessionId: null | string = null, branchTags?: PortalWorktreeTags) {
  return render(
    <MemoryRouter>
      <StableNavigateProvider>
        <RootTooltipProvider>
          <SimplifiedSessionList
            activeSessionId={activeSessionId}
            ambiguousIds={new Set()}
            branchTags={branchTags}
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

const idleMark = (container: HTMLElement) =>
  container.querySelector<HTMLElement>('.portal-row-mark[data-state="idle"]')!

/** The innermost span of the settled mark — the element the session color paints. */
const idleInk = (container: HTMLElement) =>
  container.querySelector<HTMLElement>('.portal-row-mark[data-state="idle"] > span > span')!

/** jsdom normalizes whatever color it is handed, so compare against that same form. */
function painted(color: string) {
  const probe = document.createElement('span')

  probe.style.backgroundColor = color

  return probe.style.backgroundColor
}

beforeEach(() => {
  clearAllSessionStates()
  $liveWorkRoster.set({})
  clearTypeTransitions()
  closeSubagentPopover()
  fireEvent.keyDown(window.document.body, { key: 'Tab' })
  setInterfaceMode('simple')
  $subagentsBySession.set({})
  $apiRequestScope.set({ connectionId: 'local', profile: 'default' })
  $activeGatewayProfile.set('default')
  $selectedStoredSessionId.set(null)
  $activeSessionId.set(null)
  $sessions.set([])
  $sessionTiles.set([])
  $sessionColorOverrides.set({})
})

afterEach(() => {
  cleanup()
  clearAllSessionStates()
  $liveWorkRoster.set({})
  clearTypeTransitions()
  closeSubagentPopover()
  setInterfaceMode('simple')
  $subagentsBySession.set({})
  $sessions.set([])
  $sessionTiles.set([])
  $sessionColorOverrides.set({})
  $apiRequestScope.set({ connectionId: null, profile: null })
})

describe('the settled row mark', () => {
  it('paints the session color where the user picked it, and restores the default ink when cleared', () => {
    const session = makeCwdSession('/www/app', {
      connection_id: 'local',
      id: 'chosen',
      profile: 'default',
      title: 'Colored row'
    })

    $sessions.set([session])
    const { container } = mount([session])

    // No color chosen: the settled mark keeps its slot but draws no dot (HADESK-443).
    expect(idleMark(container).childElementCount).toBe(0)

    // Picking a color repaints the mark in place (no remount, no stale subscription).
    // The non-empty guard keeps the comparison honest if jsdom ever drops the value.
    const expected = painted(SWATCH)

    expect(expected).not.toBe('')

    act(() => setSessionColorOverride(sessionPinId(session), SWATCH))
    expect(idleInk(container).style.backgroundColor).toBe(expected)

    // Clearing drops the dot again.
    act(() => setSessionColorOverride(sessionPinId(session), null))
    expect(idleMark(container).childElementCount).toBe(0)
  })

  it('HADESK-443: draws no dot on the open read chat either, keeping the mark slot', () => {
    const session = makeCwdSession('/www/app', {
      connection_id: 'local',
      id: 'open',
      profile: 'default',
      title: 'Open row'
    })

    $sessions.set([session])
    const { container } = mount([session], 'open')

    expect(container.querySelector('.portal-session-row[aria-current="page"]')).not.toBeNull()
    expect(idleMark(container).childElementCount).toBe(0)
  })

  it('colors a row whose color was picked under its durable lineage id', () => {
    // The row menu writes `sessionPinId(row)`, which is the lineage ROOT once
    // auto-compression has rotated the live id. The paint must resolve through
    // that key, not the row's current id.
    const session = makeCwdSession('/www/app', {
      _lineage_root_id: 'root',
      connection_id: 'local',
      id: 'compressed',
      profile: 'default',
      title: 'Colored row'
    })

    $sessions.set([session])
    setSessionColorOverride(sessionPinId(session), SWATCH)
    const { container } = mount([session])

    expect(idleInk(container).style.backgroundColor).toBe(painted(SWATCH))
  })

  it('yields to a live semantic mark: an unread row keeps its own dot, not the session color', () => {
    const session: SessionInfo = {
      ...makeCwdSession('/www/app', {
        connection_id: 'local',
        id: 'chosen',
        profile: 'default',
        title: 'Colored row'
      }),
      unread: true
    }

    $sessions.set([session])
    setSessionColorOverride(sessionPinId(session), SWATCH)
    const { container } = mount([session])

    const mark = container.querySelector('.portal-row-mark')!

    expect(mark.getAttribute('data-state')).toBe('unread')
    // SessionStatusDot owns this dot; the session color never overpaints it.
    expect(mark.querySelector<HTMLElement>('[style*="background"]')).toBeNull()
  })

  it('HADESK-284: replaces the pulsing violet delegating mark with a dotted ring and Simple/Advanced label', () => {
    const session = makeCwdSession('/www/app', {
      connection_id: 'local',
      id: 'sub-parent',
      profile: 'default',
      title: 'Waiting on subagents'
    })

    $sessions.set([session])
    publishSessionState('rt-sub', { ...createClientSessionState('sub-parent'), busy: false })
    $subagentsBySession.set({
      'rt-sub': [
        {
          filesRead: [],
          filesWritten: [],
          goal: 'Checking contrast on 14 screens',
          id: 'contrast-audit',
          parentId: null,
          startedAt: 10,
          status: 'running',
          stream: [],
          taskCount: 2,
          taskIndex: 0,
          updatedAt: 20
        },
        {
          filesRead: [],
          filesWritten: [],
          goal: 'Checking token coverage',
          id: 'token-audit',
          parentId: null,
          startedAt: 15,
          status: 'running',
          stream: [],
          taskCount: 2,
          taskIndex: 1,
          updatedAt: 25
        }
      ]
    })

    const { container } = mount([session])
    const row = container.querySelector<HTMLElement>('.portal-session-row')!
    const mark = row.querySelector('.portal-row-mark')!

    expect(mark.getAttribute('data-state')).toBe('delegating')
    expect(mark.getAttribute('aria-hidden')).toBe('true')
    expect(mark.querySelector('[data-glyph="orbit"]')).not.toBeNull()
    expect(mark.querySelector('.bg-violet-500')).toBeNull()
    expect(row.querySelector('.arc-border.arc-row')).toBeNull()
    expect(row.querySelector('[data-slot="session-meta"]')?.textContent).toBe('2 running')
    expect(within(row).getByRole('button', { name: 'Waiting on subagents, 2 running' })).toBeTruthy()

    act(() => setInterfaceMode('advanced'))
    expect(row.querySelector('.portal-type-new, .portal-type-cur')?.textContent?.replace(/\u00A0/g, ' ')).toBe(
      '2 subagents'
    )
    expect(within(row).getByRole('button', { name: 'Waiting on subagents, 2 subagents' })).toBeTruthy()
  })
})

describe('active running indicators (HADESK-284)', () => {
  it('renders leading spinner + Working label with no running arc, distinct from unread', () => {
    const running = makeCwdSession('/www/app', {
      connection_id: 'local',
      id: 'running-1',
      profile: 'default',
      title: 'Running chat'
    })

    const unread: SessionInfo = {
      ...makeCwdSession('/www/app', {
        connection_id: 'local',
        id: 'unread-1',
        profile: 'default',
        title: 'Unread chat'
      }),
      unread: true
    }

    $sessions.set([running, unread])
    publishSessionState('rt-running-1', { ...createClientSessionState('running-1'), busy: true })

    const { container } = mount([running, unread])
    const rows = Array.from(container.querySelectorAll<HTMLElement>('.portal-session-row'))
    const runningRow = rows.find(row => row.textContent?.includes('Running chat'))!
    const unreadRow = rows.find(row => row.textContent?.includes('Unread chat'))!

    expect(runningRow.dataset.working).toBe('true')
    expect(runningRow.querySelector('.arc-border.arc-row')).toBeNull()
    expect(runningRow.querySelector('.portal-row-mark[data-state="working"] [data-glyph="spinner"]')).not.toBeNull()
    expect(runningRow.querySelector('[data-slot="session-meta"]')?.textContent).toBe('Working')
    expect(within(runningRow).getByRole('button', { name: 'Running chat, Working' })).toBeTruthy()

    expect(unreadRow.dataset.working).toBeUndefined()
    expect(unreadRow.querySelector('.arc-border.arc-row')).toBeNull()
    expect(unreadRow.querySelector('.portal-row-mark[data-state="unread"] [data-glyph="dot"]')).not.toBeNull()
    expect(within(unreadRow).getByRole('button', { name: 'Unread chat, Finished — unread' })).toBeTruthy()

    act(() => publishSessionState('rt-running-1', { ...createClientSessionState('running-1'), busy: false }))
    expect(runningRow.dataset.working).toBeUndefined()
    expect(runningRow.querySelector('[data-glyph="spinner"]')).toBeNull()
  })

  it('renders Simple/Advanced labels for needs-input and background without any border arc', () => {
    const waiting = makeCwdSession('/www/app', {
      connection_id: 'local',
      id: 'wait-1',
      profile: 'default',
      title: 'Waiting chat'
    })

    const bg = makeCwdSession('/www/app', {
      connection_id: 'local',
      id: 'bg-1',
      profile: 'default',
      title: 'Background job chat'
    })

    $sessions.set([waiting, bg])
    publishSessionState('rt-wait-1', { ...createClientSessionState('wait-1'), busy: true, needsInput: true })
    $liveWorkRoster.set({
      local: {
        at: Date.now(),
        covers: new Set(['bg-1']),
        sessions: { 'bg-1': { background: 1, subagents: 0 } }
      }
    })

    const { container } = mount([waiting, bg])
    const rows = Array.from(container.querySelectorAll<HTMLElement>('.portal-session-row'))
    const waitRow = rows.find(row => row.textContent?.includes('Waiting chat'))!
    const bgRow = rows.find(row => row.textContent?.includes('Background job chat'))!

    expect(waitRow.querySelector('.arc-border.arc-row')).toBeNull()
    expect(
      waitRow.querySelector('.portal-row-mark[data-state="needs-input"] .portal-indicator-dot--attention')
    ).not.toBeNull()
    expect(waitRow.querySelector('[data-slot="session-meta"]')?.textContent).toBe('Needs you')

    expect(bgRow.querySelector('.arc-border.arc-row')).toBeNull()
    expect(bgRow.querySelector('.portal-row-mark[data-state="background"] [data-glyph="orbit"]')).not.toBeNull()
    expect(bgRow.querySelector('[data-slot="session-meta"]')?.textContent).toBe('Running')

    // A running row's accessible name repeats its status label; a waiting one says what every
    // status dot says.
    expect(within(waitRow).getByRole('button', { name: 'Waiting chat, Needs your input' })).toBeTruthy()
    expect(within(bgRow).getByRole('button', { name: 'Background job chat, Running' })).toBeTruthy()

    act(() => setInterfaceMode('advanced'))
    expect(waitRow.querySelector('.portal-type-new, .portal-type-cur')?.textContent?.replace(/\u00A0/g, ' ')).toBe(
      'Needs input'
    )
    expect(bgRow.querySelector('.portal-type-new, .portal-type-cur')?.textContent?.replace(/\u00A0/g, ' ')).toBe(
      'Background job'
    )
    expect(within(waitRow).getByRole('button', { name: 'Waiting chat, Needs your input' })).toBeTruthy()
    expect(within(bgRow).getByRole('button', { name: 'Background job chat, Background job' })).toBeTruthy()
  })

  it('names a delegating row by the count its status label shows', () => {
    const delegating = makeCwdSession('/www/app', {
      connection_id: 'local',
      id: 'deleg-1',
      profile: 'default',
      title: 'Delegating chat'
    })

    $sessions.set([delegating])
    publishSessionState('rt-deleg-1', { ...createClientSessionState('deleg-1'), busy: false })
    $subagentsBySession.set({
      'rt-deleg-1': [1, 2].map(n => ({
        filesRead: [],
        filesWritten: [],
        goal: `Audit ${n}`,
        id: `audit-${n}`,
        parentId: null,
        startedAt: n,
        status: 'running' as const,
        stream: [],
        taskCount: 2,
        taskIndex: n - 1,
        updatedAt: n + 1
      }))
    })

    const { container } = mount([delegating])
    const row = container.querySelector<HTMLElement>('.portal-session-row')!

    expect(row.querySelector('[data-slot="session-meta"]')?.textContent).toBe('2 running')
    expect(within(row).getByRole('button', { name: 'Delegating chat, 2 running' })).toBeTruthy()

    act(() => setInterfaceMode('advanced'))
    expect(within(row).getByRole('button', { name: 'Delegating chat, 2 subagents' })).toBeTruthy()
  })

  it('opens the subagent hover/focus popover only for chats with running subagents and supports Escape', () => {
    vi.useFakeTimers()

    try {
      const delegated = makeCwdSession('/www/app', {
        connection_id: 'local',
        id: 'pop-1',
        profile: 'default',
        title: 'Refactor auth middleware'
      })

      const plainWorking = makeCwdSession('/www/app', {
        connection_id: 'local',
        id: 'pop-2',
        profile: 'default',
        title: 'Plain working chat'
      })

      $sessions.set([delegated, plainWorking])
      publishSessionState('rt-pop-1', { ...createClientSessionState('pop-1'), busy: true })
      publishSessionState('rt-pop-2', { ...createClientSessionState('pop-2'), busy: true })
      $subagentsBySession.set({
        'rt-pop-1': [
          {
            delegationId: 'd1',
            filesRead: [],
            filesWritten: [],
            goal: 'Checking contrast on 14 screens',
            id: 'contrast-audit',
            parentId: null,
            startedAt: 100,
            status: 'running',
            stream: [],
            taskCount: 2,
            taskIndex: 0,
            updatedAt: 200
          },
          {
            delegationId: 'd1',
            filesRead: [],
            filesWritten: [],
            goal: 'Done item',
            id: 'done-audit',
            parentId: null,
            startedAt: 50,
            status: 'completed',
            stream: [],
            taskCount: 2,
            taskIndex: 1,
            updatedAt: 150
          }
        ]
      })

      const { container } = render(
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
                sessions={[delegated, plainWorking]}
              />
              <PortalSubagentPopoverHost />
            </RootTooltipProvider>
          </StableNavigateProvider>
        </MemoryRouter>
      )

      const rows = Array.from(container.querySelectorAll<HTMLElement>('.portal-session-row'))
      const delegatedRow = rows.find(r => r.textContent?.includes('Refactor auth middleware'))!
      const plainRow = rows.find(r => r.textContent?.includes('Plain working chat'))!

      // Plain working chat with 0 subagents never opens a popover.
      hoverIn(plainRow)
      act(() => vi.advanceTimersByTime(400))
      expect(screen.queryByRole('tooltip')).toBeNull()

      // Delegated working chat opens after the ~280ms hover delay in Simple mode.
      hoverIn(delegatedRow)
      act(() => vi.advanceTimersByTime(100))
      expect(screen.queryByRole('tooltip')).toBeNull()
      act(() => vi.advanceTimersByTime(220))

      const popover = screen.getByRole('tooltip')
      expect(popover.textContent).toContain('Writing reply · 1 task running')
      expect(popover.textContent).toContain('Checking contrast on 14 screens')
      expect(popover.textContent).toContain('Done item')
      expect(popover.textContent).not.toContain('contrast-audit')

      // Switching to Advanced mode reveals the monospace subagent id + Advanced copy.
      act(() => setInterfaceMode('advanced'))
      expect(popover.textContent).toContain('Writing reply · 1 subagent running')
      expect(popover.textContent).toContain('contrast-audit')

      // Moving the pointer onto the popover keeps it open (WCAG 1.4.13).
      hoverOut(delegatedRow)
      hoverIn(popover)
      act(() => vi.advanceTimersByTime(300))
      expect(screen.getByRole('tooltip')).toBeTruthy()

      // Escape dismisses immediately.
      fireEvent.keyDown(window, { key: 'Escape' })
      expect(screen.queryByRole('tooltip')).toBeNull()

      // Keyboard focus opens with zero delay and sets aria-describedby.
      fireEvent.keyDown(window.document.body, { key: 'Tab' })
      const rowButton = within(delegatedRow).getByRole('button', { name: 'Refactor auth middleware, Working' })
      act(() => rowButton.focus())
      const focusedPopover = screen.getByRole('tooltip')
      expect(rowButton.getAttribute('aria-describedby')).toBe(focusedPopover.id)
    } finally {
      vi.useRealTimers()
    }
  })

  describe('the subagent popover stays while its row holds focus or the pointer', () => {
    const delegatedTask = (id: string) => ({
      filesRead: [],
      filesWritten: [],
      goal: `Audit ${id}`,
      id: `audit-${id}`,
      parentId: null,
      startedAt: 1,
      status: 'running' as const,
      stream: [],
      taskCount: 1,
      taskIndex: 0,
      updatedAt: 2
    })

    /** Delegating rows beside the popover host. The list can drop rows (as a collapsing group does)
     *  and the host's pane can be covered, each without re-rendering the other. */
    function mountDelegatedRows(ids: readonly string[], busy = true) {
      const onResumeSession = vi.fn()
      const sessions = ids.map(id =>
        makeCwdSession('/www/app', { connection_id: 'local', id, profile: 'default', title: `Chat ${id}` })
      )

      $sessions.set(sessions)

      for (const id of ids) {
        publishSessionState(`rt-${id}`, { ...createClientSessionState(id), busy })
      }
      $subagentsBySession.set(Object.fromEntries(ids.map(id => [`rt-${id}`, [delegatedTask(id)]])))

      const controls = {
        setAmbiguousIds: (_: ReadonlySet<string>) => {},
        setHostVisible: (_: boolean) => {},
        setShownIds: (_: readonly string[]) => {}
      }

      function List() {
        const [shownIds, setShownIds] = useState(ids)
        const [ambiguousIds, setAmbiguousIds] = useState<ReadonlySet<string>>(new Set())
        controls.setShownIds = setShownIds
        controls.setAmbiguousIds = setAmbiguousIds

        return (
          <SimplifiedSessionList
            activeSessionId={null}
            ambiguousIds={ambiguousIds}
            onArchiveSession={noop}
            onBranchSession={noop}
            onDeleteSession={noop}
            onResumeSession={onResumeSession}
            onUpdate={noop}
            pinnedIds={new Set()}
            sessions={sessions.filter(session => shownIds.includes(session.id))}
          />
        )
      }

      function Host() {
        const [visible, setVisible] = useState(true)
        controls.setHostVisible = setVisible

        return (
          <PaneVisibleContext.Provider value={visible}>
            <PortalSubagentPopoverHost />
          </PaneVisibleContext.Provider>
        )
      }

      const { container } = render(
        <MemoryRouter>
          <StableNavigateProvider>
            <RootTooltipProvider>
              <List />
              <Host />
            </RootTooltipProvider>
          </StableNavigateProvider>
        </MemoryRouter>
      )

      const rowOf = (id: string) => {
        const row = [...container.querySelectorAll<HTMLElement>('.portal-session-row')].find(el =>
          el.textContent?.includes(`Chat ${id}`)
        )!

        const rowButton = within(row).getByRole('button', { name: `Chat ${id}, ${busy ? 'Working' : '1 running'}` })
        return { row, rowButton }
      }

      return { controls, onResumeSession, rowOf }
    }

    function mountDelegatedRow() {
      return mountDelegatedRows(['hold-1']).rowOf('hold-1')
    }

    function tap(target: HTMLElement, focus?: HTMLElement) {
      fireEvent.pointerOver(target, { pointerType: 'touch' })
      fireEvent.pointerDown(target, { pointerType: 'touch' })
      fireEvent.pointerUp(target, { pointerType: 'touch' })
      fireEvent.pointerOut(target, { pointerType: 'touch' })
      // Touch can synthesize mouse hover and focus before dispatching the click.
      fireEvent.mouseOver(target)
      act(() => focus?.focus())
      fireEvent(target, new PointerEvent('click', { bubbles: true, detail: 1, pointerType: 'touch' }))
    }

    it('resumes a chat on the first touch tap on its title without opening its details', () => {
      vi.useFakeTimers()
      try {
        const { onResumeSession, rowOf } = mountDelegatedRows(['touch-title'], false)
        const { rowButton } = rowOf('touch-title')

        tap(rowButton, rowButton)

        expect(onResumeSession).toHaveBeenCalledExactlyOnceWith(
          'touch-title',
          expect.objectContaining({ id: 'touch-title' })
        )
        expect($subagentPopoverTarget.get()).toBeNull()
        act(() => {
          vi.advanceTimersByTime(400)
        })
        expect($subagentPopoverTarget.get()).toBeNull()
      } finally {
        vi.useRealTimers()
      }
    })

    it('shows details on keyboard focus or a touch tap on the running label without resuming the chat', () => {
      vi.useFakeTimers()
      platform.browserHosted = true
      try {
        const { onResumeSession, rowOf } = mountDelegatedRows(['touch-status'], false)
        const { row, rowButton } = rowOf('touch-status')
        const label = within(row).getByText('1 running')
        // On mobile the row spans the viewport, so a side-placed popover would overlap it.
        const rowRect = new DOMRect(0, 120, window.innerWidth, 32)
        vi.spyOn(row, 'getBoundingClientRect').mockReturnValue(rowRect)

        fireEvent.keyDown(window.document.body, { key: 'Tab' })
        act(() => rowButton.focus())
        expect(screen.getByRole('tooltip').textContent).toContain('Audit touch-status')
        fireEvent.keyDown(rowButton, { key: 'Escape' })
        expect(screen.queryByRole('tooltip')).toBeNull()

        tap(label)
        expect($subagentPopoverTarget.get()?.sessionId).toBe('touch-status')
        expect(within(row).getByRole('button', { name: '1 running' }).tabIndex).toBe(-1)
        expect(onResumeSession).not.toHaveBeenCalled()
        act(() => rowButton.blur())
        act(() => {
          vi.advanceTimersByTime(400)
        })
        const popover = screen.getByRole('tooltip')
        expect(popover.textContent).toContain('Audit touch-status')
        expect(Number.parseFloat(popover.style.top)).toBeGreaterThanOrEqual(rowRect.bottom)
        tap(popover)
        expect(screen.getByRole('tooltip')).toBe(popover)

        tap(label)
        expect(screen.queryByRole('tooltip')).toBeNull()
        tap(label)
        tap(window.document.body)
        expect(screen.queryByRole('tooltip')).toBeNull()
        tap(label)
        fireEvent.keyDown(window.document.body, { key: 'Escape' })
        expect(screen.queryByRole('tooltip')).toBeNull()
        expect(onResumeSession).not.toHaveBeenCalled()
        fireEvent.click(label, { detail: 1 })
        expect(onResumeSession).toHaveBeenCalledTimes(1)
      } finally {
        platform.browserHosted = false
        vi.useRealTimers()
      }
    })

    it('treats a touch tap on the running label that arrives without a pointer type as a touch tap', () => {
      platform.browserHosted = true
      vi.stubGlobal('matchMedia', (query: string) => ({
        addEventListener: noop,
        matches: query.includes('pointer: coarse'),
        media: query,
        removeEventListener: noop
      }))

      try {
        const { onResumeSession, rowOf } = mountDelegatedRows(['touch-click'], false)
        const { row } = rowOf('touch-click')

        fireEvent.click(within(row).getByText('1 running'), { detail: 1 })
        expect($subagentPopoverTarget.get()?.sessionId).toBe('touch-click')
        expect(onResumeSession).not.toHaveBeenCalled()
      } finally {
        platform.browserHosted = false
        vi.unstubAllGlobals()
      }
    })

    it('keeps it open after the pointer passes over a focused row', () => {
      vi.useFakeTimers()

      try {
        const { row, rowButton } = mountDelegatedRow()

        act(() => rowButton.focus())
        expect(screen.getByRole('tooltip')).toBeTruthy()

        hoverIn(row)
        hoverOut(row)
        act(() => vi.advanceTimersByTime(400))
        expect(screen.getByRole('tooltip')).toBeTruthy()

        act(() => rowButton.blur())
        act(() => vi.advanceTimersByTime(400))
        expect(screen.queryByRole('tooltip')).toBeNull()
      } finally {
        vi.useRealTimers()
      }
    })

    it('keeps it open after focus leaves a hovered row', () => {
      vi.useFakeTimers()

      try {
        const { row, rowButton } = mountDelegatedRow()

        hoverIn(row)
        act(() => rowButton.focus())
        expect(screen.getByRole('tooltip')).toBeTruthy()

        act(() => rowButton.blur())
        act(() => vi.advanceTimersByTime(400))
        expect(screen.getByRole('tooltip')).toBeTruthy()

        hoverOut(row)
        act(() => vi.advanceTimersByTime(400))
        expect(screen.queryByRole('tooltip')).toBeNull()
      } finally {
        vi.useRealTimers()
      }
    })

    it('keeps it open after focus leaves while the pointer rests on the popover', () => {
      vi.useFakeTimers()

      try {
        const { rowButton } = mountDelegatedRow()

        act(() => rowButton.focus())
        const popover = screen.getByRole('tooltip')
        hoverIn(popover)

        act(() => rowButton.blur())
        act(() => vi.advanceTimersByTime(400))
        expect(screen.getByRole('tooltip')).toBeTruthy()

        hoverOut(popover)
        act(() => vi.advanceTimersByTime(400))
        expect(screen.queryByRole('tooltip')).toBeNull()
      } finally {
        vi.useRealTimers()
      }
    })

    it("opens the hovered row's details though focus leaves another row before they appear", () => {
      vi.useFakeTimers()

      try {
        const { rowOf } = mountDelegatedRows(['hold-a', 'hold-b'])

        act(() => rowOf('hold-a').rowButton.focus())
        expect(screen.getByRole('tooltip').textContent).toContain('Audit hold-a')

        hoverIn(rowOf('hold-b').row)
        act(() => rowOf('hold-a').rowButton.blur())
        act(() => vi.advanceTimersByTime(400))

        expect(screen.getByRole('tooltip').textContent).toContain('Audit hold-b')
      } finally {
        vi.useRealTimers()
      }
    })

    it('opens nothing for a row the pointer only passed over', () => {
      vi.useFakeTimers()

      try {
        const { row } = mountDelegatedRow()

        hoverIn(row)
        act(() => vi.advanceTimersByTime(100))
        hoverOut(row)
        act(() => vi.advanceTimersByTime(400))

        expect(screen.queryByRole('tooltip')).toBeNull()
      } finally {
        vi.useRealTimers()
      }
    })

    it('closes with its row when the list drops the row', () => {
      const { controls, rowOf } = mountDelegatedRows(['hold-a', 'hold-b'])

      act(() => rowOf('hold-a').rowButton.focus())
      expect(screen.getByRole('tooltip')).toBeTruthy()

      // A collapsing group or a search filter re-renders the list, not the host beside it.
      act(() => controls.setShownIds(['hold-b']))

      expect(screen.queryByRole('tooltip')).toBeNull()
    })

    it('closes when its row is rebuilt under a new wrapper', () => {
      const { controls, rowOf } = mountDelegatedRows(['hold-a'])

      act(() => rowOf('hold-a').rowButton.focus())
      expect(screen.getByRole('tooltip')).toBeTruthy()

      // A genuine twin with the same id drops the row's context menu wrapper: the row element is
      // replaced while the row component stays mounted.
      act(() => controls.setAmbiguousIds(new Set(['hold-a'])))

      expect(screen.queryByRole('tooltip')).toBeNull()
    })

    it('closes when a page or overlay covers the sidebar', () => {
      const { controls, rowOf } = mountDelegatedRows(['hold-a'])

      hoverIn(rowOf('hold-a').row)
      act(() => rowOf('hold-a').rowButton.focus())
      expect(screen.getByRole('tooltip')).toBeTruthy()

      // Covered, the sidebar stays mounted and keeps focus and hover state, but nothing of it shows.
      act(() => controls.setHostVisible(false))
      expect(screen.queryByRole('tooltip')).toBeNull()
    })

    it("keeps the shown row's details when the hovered row's work ends before its own appear", () => {
      vi.useFakeTimers()

      try {
        const { rowOf } = mountDelegatedRows(['hold-a', 'hold-b'])

        act(() => rowOf('hold-a').rowButton.focus())
        hoverIn(rowOf('hold-b').row)
        act(() => $subagentsBySession.set({ ...$subagentsBySession.get(), 'rt-hold-b': [] }))
        act(() => vi.advanceTimersByTime(400))

        expect(screen.getByRole('tooltip').textContent).toContain('Audit hold-a')
      } finally {
        vi.useRealTimers()
      }
    })

    it("hides the row the pointer left when the next row's work ends before its details appear", () => {
      vi.useFakeTimers()

      try {
        const { rowOf } = mountDelegatedRows(['hold-a', 'hold-b'])

        hoverIn(rowOf('hold-a').row)
        act(() => vi.advanceTimersByTime(400))
        expect(screen.getByRole('tooltip').textContent).toContain('Audit hold-a')

        hoverOut(rowOf('hold-a').row)
        hoverIn(rowOf('hold-b').row)
        act(() => $subagentsBySession.set({ ...$subagentsBySession.get(), 'rt-hold-b': [] }))
        act(() => vi.advanceTimersByTime(400))

        expect(screen.queryByRole('tooltip')).toBeNull()
      } finally {
        vi.useRealTimers()
      }
    })

    it("opens the hovered row's details though the shown row's work ends before they appear", () => {
      vi.useFakeTimers()

      try {
        const { rowOf } = mountDelegatedRows(['hold-a', 'hold-b'])

        act(() => rowOf('hold-a').rowButton.focus())
        hoverIn(rowOf('hold-b').row)
        act(() => $subagentsBySession.set({ ...$subagentsBySession.get(), 'rt-hold-a': [] }))
        act(() => vi.advanceTimersByTime(400))

        expect(screen.getByRole('tooltip').textContent).toContain('Audit hold-b')
      } finally {
        vi.useRealTimers()
      }
    })
  })

  it('plays the per-letter Type transition on live state changes and skips it under reduced motion', () => {
    const session = makeCwdSession('/www/app', {
      connection_id: 'local',
      id: 'type-1',
      profile: 'default',
      title: 'Type test chat'
    })

    $sessions.set([session])
    publishSessionState('rt-type-1', { ...createClientSessionState('type-1'), busy: true })

    const { container } = mount([session])
    expect(container.querySelector('.portal-type-slot.is-transitioning')).toBeNull()

    act(() => publishSessionState('rt-type-1', { ...createClientSessionState('type-1'), busy: true, needsInput: true }))
    const transitioning = container.querySelector('.portal-type-slot.is-transitioning')
    expect(transitioning).not.toBeNull()
    expect(transitioning?.querySelectorAll('.portal-type-old .portal-type-ch').length).toBe('Working'.length)
    expect(transitioning?.querySelectorAll('.portal-type-new .portal-type-ch').length).toBe('Needs you'.length)

    // With animations paused / reduced motion, the transition swaps immediately with no letter spans.
    document.documentElement.setAttribute('data-renderer-animations-paused', 'true')

    try {
      act(() => publishSessionState('rt-type-1', { ...createClientSessionState('type-1'), busy: false }))
      expect(container.querySelector('.portal-type-slot.is-transitioning')).toBeNull()
    } finally {
      document.documentElement.removeAttribute('data-renderer-animations-paused')
    }
  })

  it('reveals the title from the width it had before the status label shrank', () => {
    const session = makeCwdSession('/www/app', {
      connection_id: 'local',
      id: 'reveal-1',
      profile: 'default',
      title: 'A long chat title the status label used to cover'
    })

    $sessions.set([session])
    publishSessionState('rt-reveal-1', { ...createClientSessionState('reveal-1'), busy: true })

    // jsdom has no layout, so model the row's: the title takes what the in-flow label leaves (the
    // erasing old label is absolutely positioned), 8px a letter out of 300, and its text overflows.
    const titleWidth = (title: Element) => {
      const meta = title.closest('.portal-session-row')?.querySelector('[data-slot="session-meta"]')

      return 300 - 8 * (meta?.querySelector('.portal-type-new, .portal-type-cur')?.textContent?.length ?? 0)
    }

    const isTitle = (el: Element) => el.getAttribute('data-slot') === 'session-title'

    vi.spyOn(Element.prototype, 'clientWidth', 'get').mockImplementation(function (this: Element) {
      return isTitle(this) ? titleWidth(this) : 0
    })
    vi.spyOn(Element.prototype, 'scrollWidth', 'get').mockImplementation(function (this: Element) {
      return isTitle(this) ? 1000 : 0
    })

    // The row records its title width from the shared ResizeObserver, not from a per-render
    // clientWidth read; jsdom's inert observer never delivers, so this one does it on demand.
    class RevealResizeObserver {
      static all: RevealResizeObserver[] = []
      readonly targets = new Set<Element>()

      constructor(private readonly callback: ResizeObserverCallback) {
        RevealResizeObserver.all.push(this)
      }

      observe(target: Element) {
        this.targets.add(target)
      }

      unobserve(target: Element) {
        this.targets.delete(target)
      }

      disconnect() {
        this.targets.clear()
      }

      fire(target: Element, width: number) {
        this.callback(
          [{ contentRect: { width } as DOMRect, target } as ResizeObserverEntry],
          this as unknown as ResizeObserver
        )
      }
    }

    vi.stubGlobal('ResizeObserver', RevealResizeObserver)

    try {
      const { container } = mount([session])
      const title = container.querySelector<HTMLElement>('[data-slot="session-title"]')!
      expect(title.classList.contains('portal-title-reveal')).toBe(false)

      const observer = RevealResizeObserver.all.find(entry => entry.targets.has(title))
      expect(observer).toBeTruthy()

      act(() => observer!.fire(title, titleWidth(title)))

      act(() => publishSessionState('rt-reveal-1', { ...createClientSessionState('reveal-1'), busy: false }))

      expect(container.querySelector('.portal-type-slot.is-transitioning')).not.toBeNull()
      expect(title.classList.contains('portal-title-reveal')).toBe(true)
      // The mask starts where "Working" used to end, 32px of soft edge past it.
      expect(title.style.getPropertyValue('--rv-from')).toBe(`${300 - 8 * 'Working'.length + 32}px`)
    } finally {
      vi.unstubAllGlobals()
      vi.restoreAllMocks()
    }
  })
})

describe('the full-title tooltip on truncated chat rows', () => {
  afterEach(() => {
    vi.useRealTimers()
  })

  const longTitle = 'A very long chat title that the sidebar row cannot possibly fit inside itself'

  const setWidths = (el: HTMLElement, scrollWidth: number, clientWidth: number) => {
    Object.defineProperty(el, 'scrollWidth', { configurable: true, value: scrollWidth })
    Object.defineProperty(el, 'clientWidth', { configurable: true, value: clientWidth })
  }

  const mountRow = (onResumeSession = noop) => {
    const session = makeCwdSession('/www/app', {
      connection_id: 'local',
      id: 'truncated-title',
      profile: 'default',
      title: longTitle
    })

    $sessions.set([session])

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
              onResumeSession={onResumeSession}
              onUpdate={noop}
              pinnedIds={new Set()}
              sessions={[session]}
            />
          </RootTooltipProvider>
        </StableNavigateProvider>
      </MemoryRouter>
    )
  }

  it('shows the whole title after a settled hover once the row title is truncated', () => {
    vi.useFakeTimers()
    mountRow()

    const title = screen.getByText(longTitle)

    setWidths(title, 480, 140)

    act(() => {
      fireEvent.pointerEnter(title)
      vi.advanceTimersByTime(400)
    })

    expect(screen.getByRole('tooltip').textContent).toContain(longTitle)
  })

  it('stays quiet when the title already fits the row', () => {
    vi.useFakeTimers()
    mountRow()

    const title = screen.getByText(longTitle)

    setWidths(title, 140, 140)

    act(() => {
      fireEvent.pointerEnter(title)
      vi.advanceTimersByTime(400)
    })

    expect(screen.queryByRole('tooltip')).toBeNull()
  })

  it('opens on keyboard focus without waiting for the hover delay', () => {
    mountRow()

    const title = screen.getByText(longTitle)

    setWidths(title, 480, 140)

    // A real Tab puts the document in keyboard modality before focus lands on
    // the row button; `focusin` then bubbles into the title span. jsdom never
    // matches `:focus-visible`, so state the ring Chromium would paint.
    fireEvent.keyDown(title, { key: 'Tab' })

    const rowButton = screen.getByRole('button', { name: longTitle })
    const nativeMatches = rowButton.matches.bind(rowButton)

    Object.defineProperty(rowButton, 'matches', {
      configurable: true,
      value: (selector: string) => (selector === ':focus-visible' ? true : nativeMatches(selector))
    })

    act(() => {
      rowButton.focus()
    })

    expect(screen.getByRole('tooltip').textContent).toContain(longTitle)
  })

  it('keeps row activation and its context menu working beneath the title tooltip', () => {
    const onResumeSession = vi.fn()

    mountRow(onResumeSession)

    const title = screen.getByText(longTitle)

    setWidths(title, 480, 140)

    fireEvent.click(title)
    expect(onResumeSession).toHaveBeenCalledTimes(1)

    fireEvent.contextMenu(title)
    expect(screen.getByRole('menu')).toBeTruthy()
  })
})

describe('branched chat markers (HADESK-585)', () => {
  const parent = makeCwdSession('/repo/app', {
    connection_id: 'local',
    id: 'parent',
    last_active: 300,
    profile: 'default',
    source: 'desktop',
    title: 'Plan a long weekend in Lisbon'
  })
  const branch = makeCwdSession('/repo/app', {
    _branched_from: 'parent',
    connection_id: 'local',
    id: 'branch',
    last_active: 290,
    parent_session_id: 'parent',
    profile: 'default',
    source: 'desktop',
    title: 'Make day 2 a beach day'
  })
  const normal = makeCwdSession('/repo/app', {
    connection_id: 'local',
    id: 'normal',
    last_active: 200,
    profile: 'default',
    source: 'desktop',
    title: 'Unrelated chat'
  })

  it('draws one decorative 16px-slot arrow inside a branch row and none on parent or normal rows', () => {
    const { container } = mount([parent, branch, normal])
    const branchRow = container.querySelector('[data-branch-row="true"]')!

    expect(branchRow.querySelectorAll('[data-slot="branch-arrow"]')).toHaveLength(1)

    const arrow = branchRow.querySelector('[data-slot="branch-arrow"]')

    expect(arrow?.getAttribute('aria-hidden')).toBe('true')
    expect(arrow?.querySelector('svg')?.getAttribute('aria-hidden')).toBe('true')
    expect(arrow?.querySelector('svg')?.getAttribute('width')).toBe('10')
    expect(arrow?.querySelector('svg')?.getAttribute('height')).toBe('11')

    expect(
      screen.getByRole('button', { name: 'Plan a long weekend in Lisbon' }).querySelector('[data-slot="branch-arrow"]')
    ).toBeNull()
    expect(
      screen.getByRole('button', { name: 'Unrelated chat' }).querySelector('[data-slot="branch-arrow"]')
    ).toBeNull()
  })

  it('keeps the arrow on a selected branch and announces the parent', () => {
    const { container } = mount([parent, branch, normal], 'branch')
    const branchRow = container.querySelector('[data-branch-row="true"]')!

    expect(branchRow.querySelector('[data-slot="branch-arrow"]')).toBeTruthy()
    expect(branchRow.querySelector('.portal-session-row')?.getAttribute('aria-current')).toBe('page')
    expect(
      screen.getByRole('button', { name: 'Make day 2 a beach day, branch of Plan a long weekend in Lisbon' })
    ).toBeTruthy()
  })
})
