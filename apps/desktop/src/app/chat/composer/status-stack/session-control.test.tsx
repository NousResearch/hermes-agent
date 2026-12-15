import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type * as GoalsModule from '@/store/goals'
import type * as SessionControlModule from '@/store/session-control'

const { mockRefreshSessionControl, mockRunSessionControlAction, mockRefreshSessionGoal } = vi.hoisted(() => ({
  mockRefreshSessionControl: vi.fn(),
  mockRunSessionControlAction: vi.fn(),
  mockRefreshSessionGoal: vi.fn()
}))

vi.mock('@/store/session-control', async importOriginal => {
  const actual = await importOriginal<typeof SessionControlModule>()

  return {
    ...actual,
    refreshSessionControl: mockRefreshSessionControl,
    runSessionControlAction: mockRunSessionControlAction
  }
})

vi.mock('@/store/goals', async importOriginal => {
  const actual = await importOriginal<typeof GoalsModule>()

  return {
    ...actual,
    refreshSessionGoal: mockRefreshSessionGoal
  }
})

import { I18nProvider } from '@/i18n'
import { clearQueuedPrompts, getQueuedPrompts } from '@/store/composer-queue'
import { $goalsBySession } from '@/store/goals'
import { setSessionsWaitingOnCard } from '@/store/session-card-wait'
import {
  $sessionControlBySession,
  type SessionControlEntry,
  type SessionControlGoal,
  type SessionControlHeartbeat,
  type SessionControlLoop,
  type SessionControlSnapshot
} from '@/store/session-control'
import { resetBackgroundPollingGuardAfterRebind } from '@/store/session-gone-latch'
import { $sessionStates } from '@/store/session-states'
import { $todosBySession } from '@/store/todos'

import { ComposerStatusStack } from './index'

class ResizeObserverStub {
  observe() {}
  unobserve() {}
  disconnect() {}
}
vi.stubGlobal('ResizeObserver', ResizeObserverStub)

const SID = 'sess-ctrl-1'

const sampleGoal = (overrides?: Partial<SessionControlGoal>): SessionControlGoal => ({
  contract: {
    boundaries: 'test boundaries',
    constraints: 'test constraints',
    outcome: 'test outcome',
    stop_when: 'test stop condition',
    verification: 'test verification'
  },
  gates: [
    {
      attempts: 1,
      command: 'npm test',
      last_exit_code: 0,
      max_retries: 3,
      timeout_seconds: 30
    }
  ],
  max_turns: 20,
  status: 'active',
  subgoals: ['First criterion', 'Second criterion'],
  title: 'Execute complete work order',
  turns_used: 3,
  ...overrides
})

const sampleLoop = (overrides?: Partial<SessionControlLoop>): SessionControlLoop => ({
  awaiting_response: false,
  created_at: 1700000000,
  current_delay: 120,
  deferred_by_goal: false,
  interval_seconds: 120,
  last_fired_at: 1700000000,
  max_ticks: 10,
  mode: 'interval',
  next_due_at: 1700000120,
  prompt: 'Check pending reviews',
  status: 'active',
  ticks_fired: 3,
  times: 10,
  until: '',
  ...overrides
})

const sampleHeartbeat = (overrides?: Partial<SessionControlHeartbeat>): SessionControlHeartbeat => ({
  created_at: 1700000000,
  fire_count: 4,
  interval_seconds: 1800,
  last_fired_at: 1700000000,
  prompt: 'System health check',
  status: 'active',
  ...overrides
})

const sampleSnapshot = (overrides?: Partial<SessionControlSnapshot>): SessionControlSnapshot => ({
  goal: sampleGoal(),
  heartbeat: null,
  loop: null,
  revision: 'rev-goal-1',
  updated_at: 1700000000,
  ...overrides
})

const mockEntry = (overrides?: Partial<SessionControlEntry>): SessionControlEntry => ({
  capability: 'supported',
  error: null,
  loading: false,
  pendingAction: null,
  snapshot: sampleSnapshot(),
  ...overrides
})

function renderStack(sessionId: null | string = SID, props: Record<string, unknown> = {}) {
  return render(
    <MemoryRouter initialEntries={['/settings']}>
      <I18nProvider configClient={null} initialLocale="en">
        <ComposerStatusStack queue={null} sessionId={sessionId} {...props} />
      </I18nProvider>
    </MemoryRouter>
  )
}

describe('ComposerStatusStack session-control UI', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    $goalsBySession.set({})
    $sessionControlBySession.set({})
    $todosBySession.set({})
    mockRefreshSessionControl.mockResolvedValue(undefined)
    mockRefreshSessionGoal.mockResolvedValue(undefined)
  })

  afterEach(() => {
    cleanup()
    $goalsBySession.set({})
    $sessionControlBySession.set({})
    $todosBySession.set({})
    $sessionStates.set({})
    setSessionsWaitingOnCard([])
    clearQueuedPrompts('stored-1')
  })

  // 1. initial structured hydration on mount; old-gateway/legacy goal remains until supported
  // 1. initial structured hydration on mount; old-gateway/legacy goal remains until supported
  it('calls refreshSessionControl on mount and keeps legacy goal while capability is unknown/unsupported', () => {
    $goalsBySession.set({
      [SID]: { status: 'active', title: 'Legacy Goal Title', updatedAt: Date.now() }
    })
    $sessionControlBySession.set({
      [SID]: { capability: 'unknown', error: null, loading: false, pendingAction: null, snapshot: null }
    })

    renderStack()

    expect(mockRefreshSessionControl).toHaveBeenCalledWith(SID)
    expect(mockRefreshSessionGoal).not.toHaveBeenCalled()
    // Legacy goal remains available while capability is unknown.
    fireEvent.click(screen.getByRole('button', { name: /Goal active/ }))
    expect(screen.getByText('Legacy Goal Title')).toBeTruthy()
  })

  // 2. supported structured goal replaces, not duplicates, legacy goal
  it('replaces legacy goal when structured session control is supported without duplication', () => {
    $goalsBySession.set({
      [SID]: { status: 'active', title: 'Legacy Goal Title', updatedAt: Date.now() }
    })
    $sessionControlBySession.set({
      [SID]: mockEntry({
        capability: 'supported',
        snapshot: sampleSnapshot({ goal: sampleGoal({ title: 'Structured Goal Title' }) })
      })
    })

    renderStack()

    fireEvent.click(screen.getByRole('button', { name: /Goal active/ }))
    expect(screen.getByText('Structured Goal Title')).toBeTruthy()
    expect(screen.queryByText('Legacy Goal Title')).toBeNull()
  })

  // 11. loop pause/resume/stop calls exact action
  it('calls loop.pause when pause loop is clicked', async () => {
    mockRunSessionControlAction.mockResolvedValue({
      type: 'exec',
      output: 'Paused loop',
      notice: null,
      message: null,
      display: null
    })

    $sessionControlBySession.set({
      [SID]: mockEntry({
        snapshot: sampleSnapshot({
          goal: null,
          loop: sampleLoop({ status: 'active' })
        })
      })
    })

    renderStack()

    const loopMenuTrigger = screen.getByRole('button', { name: /loop actions/i })
    fireEvent.click(loopMenuTrigger)

    const pauseItem = await screen.findByRole('menuitem', { name: /pause loop/i })
    fireEvent.click(pauseItem)

    await waitFor(() => {
      expect(mockRunSessionControlAction).toHaveBeenCalledWith(SID, 'loop.pause', undefined)
    })
  })

  // 12. heartbeat interval/next/fire count and controls
  it("shows a precise live countdown and makes an overdue heartbeat's idle wait explicit", () => {
    vi.useFakeTimers()
    vi.setSystemTime(new Date(1_700_000_030_000))

    try {
      $sessionControlBySession.set({
        [SID]: mockEntry({
          snapshot: sampleSnapshot({
            goal: null,
            heartbeat: sampleHeartbeat({
              created_at: 1_700_000_000,
              fire_count: 0,
              interval_seconds: 90,
              last_fired_at: 0,
              status: 'active'
            })
          })
        })
      })

      renderStack()

      expect(screen.getByText(/Heartbeat active · every 90s · next 00:01:00/)).toBeTruthy()

      act(() => {
        vi.advanceTimersByTime(60_000)
      })

      expect(screen.getByText(/Heartbeat active · every 90s · due — waiting for idle/)).toBeTruthy()
    } finally {
      vi.useRealTimers()
    }
  })

  // 12b. the loop's next-run label is a live countdown, not a value frozen at render time
  it('counts a loop down to its next wakeup and makes an overdue one explicit', () => {
    vi.useFakeTimers()
    vi.setSystemTime(new Date(1_700_000_030_000))

    try {
      $sessionControlBySession.set({
        [SID]: mockEntry({ snapshot: sampleSnapshot({ goal: null, loop: sampleLoop({ next_due_at: 1_700_002_730 }) }) })
      })

      renderStack()

      expect(screen.getByText(/Loop active · Run 3\/10 · next 00:45:00/)).toBeTruthy()

      act(() => {
        vi.advanceTimersByTime(61_000)
      })

      expect(screen.getByText(/Loop active · Run 3\/10 · next 00:43:59/)).toBeTruthy()

      act(() => {
        vi.advanceTimersByTime(44 * 60_000)
      })

      expect(screen.getByText(/Loop active · Run 3\/10 · due — waiting for idle/)).toBeTruthy()
    } finally {
      vi.useRealTimers()
    }
  })

  it('refreshes on each matching reattach even while the previous read is pending', () => {
    const error = 'request timed out after 30s: session.control.read'
    $sessionControlBySession.set({ [SID]: mockEntry({ error, snapshot: null }) })
    renderStack()
    const rebind = (id: string) => resetBackgroundPollingGuardAfterRebind('session.resume', { session_id: id }, {})
    rebind(SID)
    act(() => $sessionControlBySession.set({ [SID]: mockEntry({ loading: true, snapshot: null }) }))
    rebind('other')
    expect(mockRefreshSessionControl).toHaveBeenCalledTimes(2)
    rebind(SID)
    expect(mockRefreshSessionControl).toHaveBeenCalledTimes(3)
  })

  it('offers a read-only retry and only confirms work for a live turn not waiting on permission', () => {
    const error = 'request timed out after 30s: session.control.read'
    $sessionControlBySession.set({ [SID]: mockEntry({ error, snapshot: null }) })
    $sessionStates.set({ [SID]: { busy: true, turnLive: true } as never })
    renderStack()

    expect(screen.getByText(/Your agent is still working/)).toBeTruthy()
    act(() => setSessionsWaitingOnCard([SID]))
    expect(screen.getByText(/Your agent may still be working/).closest('[role="status"]')).toBeTruthy()
    expect(screen.queryByText(/session.control.read/)).toBeNull()
    mockRefreshSessionControl.mockClear()
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
    expect(mockRefreshSessionControl).toHaveBeenCalledExactlyOnceWith(SID, { retry: false })
    expect(mockRunSessionControlAction).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button', { name: 'Dismiss' }))
    expect(screen.queryByText(/refresh chat controls/)).toBeNull()
  })

  // 13. action rejection produces alert/live feedback
  it('displays an alert role when action rejects', async () => {
    mockRunSessionControlAction.mockRejectedValue(new Error('Gateway rejected mutation'))

    $sessionControlBySession.set({
      [SID]: mockEntry({
        snapshot: sampleSnapshot({
          goal: sampleGoal({ status: 'active' })
        })
      })
    })

    renderStack()

    const menuTrigger = screen.getByRole('button', { name: /goal actions/i })
    fireEvent.click(menuTrigger)

    const pauseItem = await screen.findByRole('menuitem', { name: /pause goal/i })
    fireEvent.click(pauseItem)

    const alert = await screen.findByRole('alert')
    expect(alert.textContent).toContain('Gateway rejected mutation')
  })

  // 14. send dispatch submits exact hidden continuation via ChatBar callback and never calls a text slash path
  it('submits hidden continuation on send dispatch through onSubmit callback', async () => {
    const onSubmit = vi.fn().mockResolvedValue(true)

    mockRunSessionControlAction.mockResolvedValue({
      type: 'send',
      message: 'Continue toward goal: verify tests',
      output: null,
      notice: null,
      display: null
    })

    $sessionControlBySession.set({
      [SID]: mockEntry({
        snapshot: sampleSnapshot({
          goal: sampleGoal({ status: 'paused' })
        })
      })
    })

    renderStack(SID, { onSubmit })

    const menuTrigger = screen.getByRole('button', { name: /goal actions/i })
    fireEvent.click(menuTrigger)

    const resumeItem = await screen.findByRole('menuitem', { name: /resume goal/i })
    fireEvent.click(resumeItem)

    await waitFor(() => {
      expect(onSubmit).toHaveBeenCalledWith('Continue toward goal: verify tests', {
        displayKind: 'hidden',
        sessionId: SID
      })
    })
  })

  it('offers a goal that ran out of turns another round from the card, not only a generic resume', async () => {
    const onSubmit = vi.fn().mockResolvedValue(true)

    mockRunSessionControlAction.mockResolvedValue({
      display: null,
      message: 'Continue toward goal: ship it',
      notice: null,
      output: null,
      type: 'send'
    })

    $sessionControlBySession.set({
      [SID]: mockEntry({
        snapshot: sampleSnapshot({
          goal: sampleGoal({ max_turns: 50, paused_reason: 'turn budget exhausted (50/50)', status: 'paused', turns_used: 50 })
        })
      })
    })

    renderStack(SID, { onSubmit })

    fireEvent.click(screen.getByRole('button', { name: 'Continue for 50 more turns' }))

    await waitFor(() => {
      expect(mockRunSessionControlAction).toHaveBeenCalledWith(SID, 'goal.resume', undefined)
      expect(onSubmit).toHaveBeenCalledWith('Continue toward goal: ship it', { displayKind: 'hidden', sessionId: SID })
    })

    fireEvent.click(screen.getByRole('button', { name: /goal actions/i }))
    expect(await screen.findByRole('menuitem', { name: 'Continue for 50 more turns' })).toBeTruthy()
    expect(screen.queryByRole('menuitem', { name: /resume goal/i })).toBeNull()
  })

  // 21. continuation failure when onSubmit returns false
  it('reports continuation failure when onSubmit returns false or is missing', async () => {
    const onSubmit = vi.fn().mockResolvedValue(false)

    mockRunSessionControlAction.mockResolvedValue({
      display: null,
      message: 'Continue toward goal: run checks',
      notice: null,
      output: null,
      type: 'send'
    })

    $sessionControlBySession.set({
      [SID]: mockEntry({
        snapshot: sampleSnapshot({ goal: sampleGoal({ status: 'paused' }) })
      })
    })

    renderStack(SID, { onSubmit })

    const menuTrigger = screen.getByRole('button', { name: /goal actions/i })
    fireEvent.click(menuTrigger)

    const resumeItem = await screen.findByRole('menuitem', { name: /resume goal/i })
    fireEvent.click(resumeItem)

    await waitFor(() => {
      const alert = screen.getByRole('alert')
      expect(alert.textContent).toContain('Failed to submit goal continuation')
    })
  })

  it('queues the resume continuation instead of failing when the target session is busy', async () => {
    const onSubmit = vi.fn().mockResolvedValue(false)
    $sessionStates.set({ [SID]: { busy: true, storedSessionId: 'stored-1' } as never })

    mockRunSessionControlAction.mockResolvedValue({
      display: '/goal resume',
      message: 'Continue toward goal: verify tests',
      notice: null,
      output: null,
      type: 'send'
    })
    $sessionControlBySession.set({
      [SID]: mockEntry({ snapshot: sampleSnapshot({ goal: sampleGoal({ status: 'paused' }) }) })
    })

    renderStack(SID, { onSubmit })
    fireEvent.click(screen.getByRole('button', { name: /goal actions/i }))
    fireEvent.click(await screen.findByRole('menuitem', { name: /resume goal/i }))

    await waitFor(() => {
      expect(getQueuedPrompts('stored-1')).toMatchObject([
        { displayText: '/goal resume', text: 'Continue toward goal: verify tests' }
      ])
    })
    expect(onSubmit).not.toHaveBeenCalled()
    expect(screen.queryByRole('alert')).toBeNull()
    expect(screen.getByText(/continuation queued/i)).toBeTruthy()
  })

  // The badge shows the CURRENT lifecycle state; `/goal resume` keeps the judge's last verdict.
  const lifecycleCases: [string, Partial<SessionControlGoal>, string, string][] = [
    ['active after a resumed block', { last_verdict: 'blocked', status: 'active' }, 'Goal active', 'text-ds-success'],
    [
      'waiting after a block',
      {
        last_verdict: 'blocked',
        status: 'active',
        wait_barrier: { reason: '', type: 'until', until_at: 1_900_000_000 }
      },
      'Goal waiting',
      'text-ds-warning'
    ],
    ['done after a block', { last_verdict: 'blocked', status: 'done' }, 'Goal done', 'text-muted-foreground/70'],
    [
      'paused by a blocked verdict',
      { last_verdict: 'blocked', paused_reason: 'judged unachievable: needs a key', status: 'paused' },
      'Goal blocked',
      'text-ds-danger'
    ],
    [
      'user-paused after a resumed block',
      { last_verdict: 'blocked', paused_reason: 'user-paused', status: 'paused' },
      'Goal paused',
      'text-ds-warning'
    ],
    ['paused for another reason', { last_verdict: 'continue', status: 'paused' }, 'Goal paused', 'text-ds-warning']
  ]

  it.each(lifecycleCases)('labels a goal %s by its lifecycle state', (_name, overrides, label, iconClass) => {
    $sessionControlBySession.set({
      [SID]: mockEntry({ snapshot: sampleSnapshot({ goal: sampleGoal(overrides) }) })
    })

    const view = renderStack()
    const section = view.container.querySelector('[data-slot="session-control-goal"]')
    const icon = section?.querySelector('.codicon-target')

    expect(section?.textContent).toContain(label)
    expect(section?.textContent).not.toContain(label === 'Goal blocked' ? 'Goal paused' : 'Goal blocked')
    expect(icon?.classList.contains(iconClass)).toBe(true)
    expect(icon?.classList.contains('text-ds-danger')).toBe(iconClass === 'text-ds-danger')
  })

  it('offers a one-click dismiss only for a goal that died off, never a freshly paused one', async () => {
    const nowSeconds = Date.now() / 1000
    const deadReason = 'judge model returned unparseable output 3 turns in a row'
    mockRunSessionControlAction.mockResolvedValue({
      type: 'exec',
      output: null,
      notice: null,
      message: null,
      display: null
    })

    const show = (updatedAt: number) => {
      cleanup()
      $sessionControlBySession.set({
        [SID]: mockEntry({
          snapshot: sampleSnapshot({
            goal: sampleGoal({ paused_reason: deadReason, status: 'paused', updated_at: updatedAt })
          })
        })
      })

      return renderStack()
    }

    show(nowSeconds - 60)
    expect(screen.queryByRole('button', { name: 'Dismiss goal' })).toBeNull()

    show(nowSeconds - 2 * 86_400 - 60)
    expect(screen.getByText(/Goal paused · Turn 3\/20 · idle 2d/)).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Dismiss goal' }))

    // No "this cannot be undone" confirm stands between the user and a dead goal.
    await waitFor(() => expect(mockRunSessionControlAction).toHaveBeenCalledWith(SID, 'goal.clear', undefined))
    expect(screen.queryByRole('alertdialog')).toBeNull()
  })
})
