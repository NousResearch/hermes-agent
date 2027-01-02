import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter, useNavigate } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type * as GoalsModule from '@/store/goals'
import type * as SessionControlModule from '@/store/session-control'

const { mockReadFresh, mockRefreshSessionControl, mockRunSessionControlAction, mockRefreshSessionGoal } = vi.hoisted(
  () => ({
    mockReadFresh: vi.fn(),
    mockRefreshSessionControl: vi.fn(),
    mockRunSessionControlAction: vi.fn(),
    mockRefreshSessionGoal: vi.fn()
  })
)

vi.mock('@/store/session-control', async importOriginal => {
  const actual = await importOriginal<typeof SessionControlModule>()

  return {
    ...actual,
    readFreshSessionControl: mockReadFresh,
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

import { JsonRpcGatewayError, requestTimedOutText } from '@hermes/shared'

import { ComposerScopeProvider, MAIN_COMPOSER_SCOPE } from '@/app/chat/composer/scope'
import { useChatAgentScope } from '@/app/chat/use-chat-agent-scope'
import { useRouteResume } from '@/app/session/hooks/use-route-resume'
import { I18nProvider } from '@/i18n'
import { clearQueuedPrompts, getQueuedPrompts } from '@/store/composer-queue'
import { $goalDialogDrafts } from '@/store/goal-editor-drafts'
import { $goalsBySession } from '@/store/goals'
import { setLiveWorkRosterRoutes } from '@/store/live-work-roster'
import { $activeGatewayProfile } from '@/store/profile'
import {
  $busy,
  $gatewayState,
  $selectedStoredSessionId,
  $sessionResumeRequest,
  $sessions,
  forgetSessionOwnerHintsForSession,
  requestSessionResume,
  setSelectedStoredSessionId,
  setSessions
} from '@/store/session'
import {
  $sessionControlBySession,
  type SessionControlEntry,
  type SessionControlGoal,
  type SessionControlHeartbeat,
  type SessionControlLoop,
  type SessionControlSnapshot
} from '@/store/session-control'
import { $resumeVisit, beginResumeVisit, expireResumeVisit, rememberResumeRuntime } from '@/store/session-resume-visit'
import { $sessionStates } from '@/store/session-states'
import { $todosBySession } from '@/store/todos'

import { ComposerStatusStack } from './index'

// What older gateways answer for a guard key they predate (see goal-dialogs.tsx::refusedGuardField).
const tuiUnknownKey = (field: string) =>
  new JsonRpcGatewayError(`invalid params for session.control: args.${field}: Extra inputs are not permitted`, {
    code: 4000
  })

const canonicalUnknownKeys = (...fields: string[]) =>
  new JsonRpcGatewayError('invalid_params', { code: 4001, data: { fields, reason: 'invalid_params' } })

const canonicalBareRefusal = () =>
  new JsonRpcGatewayError('invalid_params', { code: 4001, data: { reason: 'invalid_params' } })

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

function expectGoalActionsDisabled(disabled: boolean) {
  const buttons = within(screen.getByRole('group', { name: /goal actions/i })).getAllByRole<HTMLButtonElement>('button')
  for (const button of buttons) {
    expect(button.disabled, button.getAttribute('aria-label') ?? '').toBe(disabled)
  }
}

describe('ComposerStatusStack session-control UI', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    $gatewayState.set('open')
    $goalDialogDrafts.set({})
    $sessions.set([])
    $selectedStoredSessionId.set(null)
    $goalsBySession.set({})
    $sessionControlBySession.set({})
    $todosBySession.set({})
    mockRefreshSessionControl.mockResolvedValue(undefined)
    mockRefreshSessionGoal.mockResolvedValue(undefined)
    // The owner, read fresh, holds what the store shows unless a test says otherwise.
    mockReadFresh.mockImplementation(async (id: string) => {
      const snapshot = $sessionControlBySession.get()[id]?.snapshot

      if (!snapshot) {
        throw new Error('owner unreachable')
      }

      return snapshot
    })
  })

  afterEach(() => {
    cleanup()
    $goalsBySession.set({})
    $sessionControlBySession.set({})
    $todosBySession.set({})
    $busy.set(false)
    $sessionStates.set({})
    setSelectedStoredSessionId(null)
    setSessions([])
    setLiveWorkRosterRoutes({})
    clearQueuedPrompts('stored-1')
  })

  it('shows only incoming progress, read-only until binding, then accepts an empty live snapshot', async () => {
    const owner = { connectionId: 'work', profile: 'dev' }
    $sessionStates.set({
      old: { storedSessionId: 'other', owner } as never,
      [SID]: { storedSessionId: 'incoming', owner } as never
    })
    $sessionControlBySession.set({
      old: mockEntry({ error: 'Outgoing error' }),
      [SID]: mockEntry({
        snapshot: sampleSnapshot({ goal: sampleGoal({ title: 'Incoming goal' }), loop: sampleLoop() })
      })
    })
    $goalsBySession.set({ [SID]: { status: 'active', title: 'Obsolete legacy goal', updatedAt: 1 } })
    $todosBySession.set({
      [SID]: [
        { content: 'Checked', id: 'a', status: 'completed' },
        { content: 'Still to check', id: 'b', status: 'pending' }
      ]
    })
    const stack = (id: string | null) => (
      <MemoryRouter initialEntries={['/incoming?connection=work&profile=dev']}>
        <ComposerStatusStack queue={null} sessionId={id} />
      </MemoryRouter>
    )
    const view = render(stack('old'))
    expect(screen.queryByText(/Outgoing error/)).toBeNull()
    expect(mockRefreshSessionControl).not.toHaveBeenCalled()
    expect(screen.getByRole('button', { name: /Tasks 1\/2/ })).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: /Goal active/ }))
    expect(screen.getByText('Incoming goal')).toBeTruthy()
    expect(screen.queryByText('Obsolete legacy goal')).toBeNull()
    expect(screen.queryByRole('group', { name: /loop actions/i })).toBeNull()
    expectGoalActionsDisabled(true)
    fireEvent.contextMenu(screen.getByRole('button', { name: /Goal active/ }))
    const previewMenuItems = await screen.findAllByRole('menuitem')
    expect(previewMenuItems.length).toBeGreaterThan(0)
    for (const item of previewMenuItems) {
      expect(item.getAttribute('aria-disabled'), item.textContent ?? '').toBe('true')
    }
    fireEvent.keyDown(previewMenuItems[0], { key: 'Escape' })

    act(() => setSelectedStoredSessionId('incoming'))
    view.rerender(stack(SID))
    expect(mockRefreshSessionControl).toHaveBeenCalledWith(SID)
    expect(screen.getByText('Incoming goal')).toBeTruthy()
    expectGoalActionsDisabled(false)
    fireEvent.contextMenu(screen.getByRole('button', { name: /Goal active/ }))
    const liveMenuItems = await screen.findAllByRole('menuitem')
    expect(liveMenuItems.length).toBeGreaterThan(0)
    for (const item of liveMenuItems) {
      expect(item.getAttribute('aria-disabled'), item.textContent ?? '').not.toBe('true')
    }
    fireEvent.keyDown(liveMenuItems[0], { key: 'Escape' })
    act(() => {
      $sessionControlBySession.set({ [SID]: mockEntry({ snapshot: sampleSnapshot({ goal: null }) }) })
      $todosBySession.set({})
    })
    expect(screen.queryByRole('button', { name: /Goal active|Tasks/ })).toBeNull()
  })

  it('honors the pop-out owner over a cached twin and a conflicting hash', () => {
    const previous = window.location.href
    const state = { storedSessionId: 'incoming', owner: { connectionId: 'work', profile: 'dev' } }
    try {
      window.history.replaceState(null, '', '/?win=secondary&connectionId=mini&profile=dev')
      setSessions([{ id: 'incoming', connection_id: 'work', profile: 'dev' } as never])
      $sessionStates.set({ [SID]: state as never })
      $sessionControlBySession.set({ [SID]: mockEntry() })
      const view = render(
        <MemoryRouter initialEntries={['/incoming']}>
          <ComposerStatusStack queue={null} sessionId={null} />
        </MemoryRouter>
      )
      expect(screen.queryByRole('button', { name: /Goal active/ })).toBeNull()
      expect(mockRefreshSessionControl).not.toHaveBeenCalled()
      view.unmount()

      setSelectedStoredSessionId('incoming')
      $sessionStates.set({ mini: { ...state, owner: { connectionId: 'mini', profile: 'dev' } } as never })
      $sessionControlBySession.set({ mini: mockEntry() })
      render(
        <MemoryRouter initialEntries={['/incoming?connection=work&profile=dev']}>
          <ComposerStatusStack queue={null} sessionId="mini" />
        </MemoryRouter>
      )
      expect(mockRefreshSessionControl).toHaveBeenCalledWith('mini')
      expect(screen.getByRole('button', { name: /Goal active/ })).toBeTruthy()
    } finally {
      window.history.replaceState(null, '', previous)
    }
  })

  it('shows the explicitly selected pop-out profile only for that visit', () => {
    const previous = window.location.href
    const owner = { connectionId: 'mini', profile: 'research' }
    const resumeSession = vi.fn(async () => undefined)
    const search = '?connection=mini&profile=research'
    function Chat({
      cached,
      offline,
      route,
      runtime
    }: {
      cached?: string
      offline?: boolean
      route: string
      runtime: null | string
    }) {
      const settings = route === 'settings'
      const selected = settings ? 'incoming' : route
      useRouteResume({
        activeSessionId: runtime,
        activeSessionIdRef: { current: runtime },
        creatingSessionRef: { current: false },
        currentView: settings ? 'settings' : 'chat',
        freshDraftReady: false,
        gatewayState: offline ? 'closed' : 'open',
        locationPathname: `/${route}`,
        locationSearch: settings ? '' : search,
        resumeExhaustedSessionId: null,
        resumeFailedSessionId: null,
        resumeSession,
        routedSessionId: settings ? null : route,
        runtimeIdByStoredSessionIdRef: {
          current: new Map([[cached ?? selected, route === 'other' ? 'other-rt' : SID]])
        },
        selectedStoredSessionId: selected,
        selectedStoredSessionIdRef: { current: selected },
        sessionResumeRequest: $sessionResumeRequest.get(),
        startFreshSessionDraft: vi.fn()
      })

      return settings ? null : (
        <MemoryRouter initialEntries={[`/${route}${search}`]} key={route}>
          <ComposerStatusStack queue={null} sessionId={runtime} />
        </MemoryRouter>
      )
    }

    try {
      window.history.replaceState(null, '', '/?win=secondary&connectionId=mini&profile=dev')
      $sessionStates.set({ [SID]: { storedSessionId: 'incoming', owner } as never })
      $sessionControlBySession.set({ [SID]: mockEntry() })
      requestSessionResume('incoming', owner)
      const view = render(<Chat route="incoming" runtime={null} />)
      expect(resumeSession).toHaveBeenCalledWith('incoming', true, owner)
      expect(screen.getByRole('button', { name: /Goal active/ })).toBeTruthy()
      expect(mockRefreshSessionControl).not.toHaveBeenCalled()
      act(() => {
        setSelectedStoredSessionId('incoming')
        $todosBySession.set({ [SID]: [{ id: 'contrast', content: 'Check contrast', status: 'in_progress' }] })
      })
      view.rerender(<Chat route="incoming" runtime={SID} />)
      expect(mockRefreshSessionControl).toHaveBeenCalledWith(SID)
      expect(screen.getByRole('button', { name: /Tasks 0\/1/ })).toBeTruthy()

      // Goal dialogs belong to the visit's owner (research), never the window pin (dev).
      fireEvent.click(screen.getByRole('button', { name: 'Edit goal' }))
      expect(Object.keys($goalDialogDrafts.get())).toEqual([JSON.stringify(['mini', 'research', 'incoming'])])
      fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
      expect($goalDialogDrafts.get()).toEqual({})

      // The picker queues a resume even when it just fronts an existing tile.
      act(() => requestSessionResume('other-tile'))
      view.rerender(<Chat route="incoming" runtime={SID} />)
      expect(screen.getByRole('button', { name: /Goal active/ })).toBeTruthy()
      expect(screen.getByRole('button', { name: /Tasks 0\/1/ })).toBeTruthy()
      view.rerender(<Chat route="settings" runtime={SID} />)
      view.rerender(<Chat route="incoming" runtime={SID} />)
      expect(resumeSession).toHaveBeenCalledTimes(1)
      expect(screen.getByRole('button', { name: /Goal active/ })).toBeTruthy()
      expect(mockRefreshSessionControl).toHaveBeenCalledTimes(2)
      act(() => {
        // Another tile holds focus during compression: route and selection stay on A before the sidebar row arrives.
        $sessionStates.set({ [SID]: { storedSessionId: 'tip', owner } as never })
      })
      view.rerender(<Chat cached="tip" route="incoming" runtime={SID} />)
      expect(resumeSession).toHaveBeenCalledTimes(1)
      expect(mockRefreshSessionControl).toHaveBeenCalledTimes(2)
      expect(screen.getByRole('button', { name: /Goal active/ })).toBeTruthy()
      expect(screen.getByRole('button', { name: /Tasks 0\/1/ })).toBeTruthy()
      expectGoalActionsDisabled(false)
      act(() => {
        $sessionStates.set({
          [SID]: { storedSessionId: 'tip', owner: { ...owner, profile: 'dev' } } as never,
          'other-rt': { storedSessionId: 'tip', owner } as never
        })
        $sessionControlBySession.set({ [SID]: mockEntry(), 'other-rt': mockEntry() })
      })
      expect(screen.queryByRole('button', { name: /Goal active|Tasks/ })).toBeNull()
      view.rerender(<Chat cached="tip" route="incoming" runtime="other-rt" />)
      expect(screen.queryByRole('button', { name: /Goal active|Tasks/ })).toBeNull()
      act(() => {
        // Once the main pane follows compression, URL and selection advance before the new sidebar row arrives.
        $sessionStates.set({ [SID]: { storedSessionId: 'tip', owner } as never })
        $sessionControlBySession.set({ [SID]: mockEntry() })
        setSelectedStoredSessionId('tip')
      })
      view.rerender(<Chat route="tip" runtime={SID} />)
      expect(resumeSession).toHaveBeenCalledTimes(1)
      fireEvent.click(screen.getByRole('button', { name: /Goal active/ }))
      expectGoalActionsDisabled(false)
      // Lose the runtime before any sidebar row links the successor to its root.
      view.rerender(<Chat offline route="tip" runtime={null} />)
      view.rerender(<Chat route="tip" runtime={null} />)
      expect(resumeSession).toHaveBeenLastCalledWith('tip', true, owner)
      view.rerender(<Chat route="tip" runtime={SID} />)
      act(() => setSessions([{ id: 'tip', _lineage_root_id: 'incoming' } as never]))
      expectGoalActionsDisabled(false)
      // A warm selection can skip dispatch. It must still end the old visit.
      act(() => {
        $sessionStates.set({ 'other-rt': { storedSessionId: 'other', owner } as never })
        setSelectedStoredSessionId('other')
      })
      view.rerender(<Chat route="other" runtime="other-rt" />)
      view.rerender(<Chat offline route="other" runtime={null} />)
      view.rerender(<Chat route="other" runtime={null} />)
      expect(resumeSession).toHaveBeenLastCalledWith('other', true, { connectionId: 'mini', profile: 'dev' })
      act(() => {
        $sessionStates.set({ [SID]: { storedSessionId: 'tip', owner } as never })
        setSelectedStoredSessionId('tip')
      })
      view.rerender(<Chat route="tip" runtime={SID} />)
      view.rerender(<Chat offline route="tip" runtime={null} />)
      view.rerender(<Chat route="tip" runtime={null} />)
      expect(resumeSession).toHaveBeenLastCalledWith('tip', true, { connectionId: 'mini', profile: 'dev' })
      view.rerender(<Chat route="incoming" runtime={null} />)
      expect(resumeSession).toHaveBeenLastCalledWith('incoming', true, { connectionId: 'mini', profile: 'dev' })
      expect(screen.queryByRole('button', { name: /Goal active/ })).toBeNull()
    } finally {
      cleanup()
      $resumeVisit.set({ expiredSequence: 0 })
      $sessionResumeRequest.set(null)
      forgetSessionOwnerHintsForSession('incoming')
      window.history.replaceState(null, '', previous)
    }
  })

  it('keeps goal controls live when selection and runtime advance past the root URL', () => {
    setSessions([{ id: 'tip', _lineage_root_id: 'root-id' } as never])
    setSelectedStoredSessionId('tip')
    $sessionStates.set({ [SID]: { storedSessionId: 'tip' } as never })
    $sessionControlBySession.set({ [SID]: mockEntry() })
    render(
      <MemoryRouter initialEntries={['/root-id']}>
        <ComposerStatusStack queue={null} sessionId={SID} />
      </MemoryRouter>
    )
    expect(mockRefreshSessionControl).toHaveBeenCalledWith(SID)
    fireEvent.click(screen.getByRole('button', { name: /Goal active/ }))
    expectGoalActionsDisabled(false)
  })

  it('withholds settled progress and never borrows a twin’s cached rows', () => {
    const state = { storedSessionId: 'incoming', owner: { connectionId: 'work', profile: 'dev' } }
    $sessionStates.set({ [SID]: state as never })
    $goalsBySession.set({ [SID]: { status: 'waiting', title: 'Waiting for input', updatedAt: 1 } })
    $todosBySession.set({ [SID]: [{ content: 'Finished', id: 'a', status: 'completed' }] })
    const stack = (connection: string, id: null | string = null) => (
      <MemoryRouter initialEntries={[`/incoming?connection=${connection}&profile=dev`]} key={connection}>
        <ComposerStatusStack queue={null} sessionId={id} />
      </MemoryRouter>
    )
    const view = render(stack('elsewhere'))
    expect(screen.queryByRole('button', { name: /Goal|Tasks/ })).toBeNull()
    act(() => setSelectedStoredSessionId('incoming'))
    view.rerender(stack('elsewhere', SID))
    expect(screen.queryByRole('button', { name: /Goal|Tasks/ })).toBeNull()
    expect(mockRefreshSessionControl).not.toHaveBeenCalled()
    view.rerender(stack('work'))
    expect(screen.getByRole('button', { name: /Goal waiting/ })).toBeTruthy()
    expect(screen.queryByRole('button', { name: /Tasks/ })).toBeNull()
    act(() => $sessionStates.set({ [SID]: { ...state, owner: { ...state.owner, profile: 'other' } } as never }))
    expect(screen.queryByRole('button', { name: /Goal/ })).toBeNull()
    act(() => $sessionStates.set({ [SID]: state as never }))
    expect(screen.getByRole('button', { name: /Goal waiting/ })).toBeTruthy()
    act(() => setLiveWorkRosterRoutes({ work: ['incoming'], elsewhere: ['incoming'] }))
    expect(screen.queryByRole('button', { name: /Goal/ })).toBeNull()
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

  // 11. loop and heartbeat actions are one click away in the bar, by state
  it.each([
    ['loop', 'active', ['Pause loop', 'Stop loop'], 'loop.pause'],
    ['loop', 'paused', ['Resume loop', 'Stop loop'], 'loop.resume'],
    ['loop', 'done', ['Dismiss loop'], 'loop.stop'],
    ['heartbeat', 'active', ['Pause heartbeat', 'Clear heartbeat'], 'heartbeat.pause'],
    ['heartbeat', 'paused', ['Resume heartbeat', 'Clear heartbeat'], 'heartbeat.resume']
  ] as const)('runs a %s (%s) action straight from its bar', async (kind, status, labels, action) => {
    mockRunSessionControlAction.mockResolvedValue({
      type: 'exec',
      output: '',
      notice: null,
      message: null,
      display: null
    })
    $sessionControlBySession.set({
      [SID]: mockEntry({
        snapshot: sampleSnapshot({
          goal: null,
          ...(kind === 'loop'
            ? { loop: sampleLoop({ status }) }
            : { heartbeat: sampleHeartbeat({ status: status as SessionControlHeartbeat['status'] }) })
        })
      })
    })

    renderStack()

    const buttons = within(screen.getByRole('group', { name: new RegExp(`${kind} actions`, 'i') })).getAllByRole(
      'button'
    )
    expect(buttons.map(button => button.getAttribute('aria-label'))).toEqual(labels)
    fireEvent.click(buttons[0])

    await waitFor(() => expect(mockRunSessionControlAction).toHaveBeenCalledWith(SID, action, undefined))
  })

  it('asks before stopping a loop from its bar', async () => {
    $sessionControlBySession.set({ [SID]: mockEntry({ snapshot: sampleSnapshot({ goal: null, loop: sampleLoop() }) }) })
    renderStack()

    fireEvent.click(screen.getByRole('button', { name: 'Stop loop' }))
    const dialog = await screen.findByRole('dialog')
    expect(mockRunSessionControlAction).not.toHaveBeenCalled()
    fireEvent.click(within(dialog).getByRole('button', { name: 'Stop loop' }))

    await waitFor(() => expect(mockRunSessionControlAction).toHaveBeenCalledWith(SID, 'loop.stop', undefined))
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

  // 13. action rejection produces alert/live feedback
  it('raises no alert about a late control read while the turn runs, and one if it is still failing after', () => {
    const error = requestTimedOutText(30, 'session.control.read')
    $sessionControlBySession.set({
      [SID]: { capability: 'unknown', error, loading: false, pendingAction: null, snapshot: null }
    })
    $busy.set(true)
    renderStack()
    expect(screen.queryByRole('alert')).toBeNull()

    act(() => $busy.set(false))
    // In a person's words: a busy gateway, never the RPC's name (#178416).
    expect(screen.getByRole('alert').textContent).toContain('It may be busy; try again in a moment.')
    expect(screen.getByRole('alert').textContent).not.toContain('session.control.read')
  })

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

    fireEvent.click(screen.getByRole('button', { name: /pause goal/i }))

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

    fireEvent.click(screen.getByRole('button', { name: /resume goal/i }))

    await waitFor(() => {
      expect(onSubmit).toHaveBeenCalledWith('Continue toward goal: verify tests', {
        displayKind: 'hidden',
        sessionId: SID
      })
    })
  })

  it.each(['active', 'paused'] as const)(
    'edits the full %s goal without replacing a concurrent change',
    async status => {
      const title = 'Ship the release\n  Check each platform'
      const show = (value: string) =>
        $sessionControlBySession.set({
          [SID]: mockEntry({ snapshot: sampleSnapshot({ goal: sampleGoal({ status, title: value }) }) })
        })
      show(title)
      renderStack()
      fireEvent.click(screen.getByRole('button', { name: 'Edit goal' }))
      const editor = screen.getByRole<HTMLTextAreaElement>('textbox')
      expect(editor.value).toBe(title)
      fireEvent.change(editor, { target: { value: '  ' } })
      expect(screen.getByRole<HTMLButtonElement>('button', { name: 'Save' }).disabled).toBe(true)
      fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
      expect(mockRunSessionControlAction).not.toHaveBeenCalled()

      fireEvent.click(screen.getByRole('button', { name: 'Edit goal' }))
      const text = 'Review the release\nThen publish'
      fireEvent.change(screen.getByRole('textbox'), { target: { value: text } })
      // A goal replaced elsewhere is never the target of this edit: Save waits and says why.
      act(() => show('Changed elsewhere'))
      expect(screen.getByRole<HTMLButtonElement>('button', { name: 'Save' }).disabled).toBe(true)
      expect(screen.getByText(/goal changed since you opened this/i)).toBeTruthy()
      // The backend stays the authority: a race it refuses keeps the dialog and the text.
      act(() => show(title))
      await waitFor(() => expect(screen.getByRole<HTMLButtonElement>('button', { name: 'Save' }).disabled).toBe(false))
      mockRunSessionControlAction.mockRejectedValueOnce(new Error('Goal changed'))
      fireEvent.click(screen.getByRole('button', { name: 'Save' }))
      await waitFor(() =>
        expect(mockRunSessionControlAction).toHaveBeenCalledWith(SID, 'goal.edit', { expected_title: title, text })
      )
      expect(await screen.findByText(/Goal changed/i, { selector: '[role="alert"]' })).toBeTruthy()
      expect(screen.getByRole<HTMLTextAreaElement>('textbox').value).toBe(text)
    }
  )

  it('offers copy on expansion and asks before stopping a live goal', async () => {
    $sessionControlBySession.set({ [SID]: mockEntry() })
    renderStack()
    fireEvent.click(screen.getByRole('button', { name: /goal active/i }))
    expect(screen.getByRole('button', { name: 'Copy goal' })).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Stop goal' }))
    expect(mockRunSessionControlAction).not.toHaveBeenCalled()
    mockRunSessionControlAction.mockResolvedValueOnce({ type: 'exec' })
    fireEvent.click(screen.getByRole('button', { name: 'Clear goal' }))
    await waitFor(() => expect(mockRunSessionControlAction).toHaveBeenCalledWith(SID, 'goal.clear', undefined))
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
          goal: sampleGoal({
            max_turns: 50,
            paused_reason: 'turn budget exhausted (50/50)',
            status: 'paused',
            turns_used: 50
          })
        })
      })
    })

    renderStack(SID, { onSubmit })

    fireEvent.click(screen.getByRole('button', { name: 'Continue for 50 more turns' }))

    await waitFor(() => {
      expect(mockRunSessionControlAction).toHaveBeenCalledWith(SID, 'goal.resume', undefined)
      expect(onSubmit).toHaveBeenCalledWith('Continue toward goal: ship it', { displayKind: 'hidden', sessionId: SID })
    })

    fireEvent.contextMenu(screen.getByRole('button', { name: 'Continue for 50 more turns' }))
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

    fireEvent.click(screen.getByRole('button', { name: /resume goal/i }))

    await waitFor(() => {
      const alert = screen.getByRole('alert')
      expect(alert.textContent).toContain('Failed to submit goal continuation')
    })
  })

  it('queues the resume continuation instead of failing when the target session is busy', async () => {
    const onSubmit = vi.fn().mockResolvedValue(false)
    setSelectedStoredSessionId('stored-1')
    $sessionStates.set({ [SID]: { busy: true, storedSessionId: 'stored-1' } as never })

    mockRunSessionControlAction.mockResolvedValue({
      display: '/goal resume',
      goalResume: 'resume-token',
      message: 'Continue toward goal: verify tests',
      notice: null,
      output: null,
      type: 'send'
    })
    $sessionControlBySession.set({
      [SID]: mockEntry({ snapshot: sampleSnapshot({ goal: sampleGoal({ status: 'paused' }) }) })
    })

    renderStack(SID, { onSubmit })
    fireEvent.click(screen.getByRole('button', { name: /resume goal/i }))

    await waitFor(() => {
      expect(getQueuedPrompts('stored-1')).toMatchObject([
        { displayText: '/goal resume', text: 'Continue toward goal: verify tests', goalResume: 'resume-token' }
      ])
    })
    expect(onSubmit).not.toHaveBeenCalled()
    expect(screen.queryByRole('alert')).toBeNull()
    expect(screen.getByText(/continuation queued/i)).toBeTruthy()
  })

  // The badge shows the CURRENT lifecycle state; `/goal resume` keeps the judge's last verdict.
  const lifecycleCases: [string, Partial<SessionControlGoal>, string][] = [
    ['active after a resumed block', { last_verdict: 'blocked', status: 'active' }, 'Goal active'],
    [
      'waiting after a block',
      {
        last_verdict: 'blocked',
        status: 'active',
        wait_barrier: { reason: '', type: 'until', until_at: 1_900_000_000 }
      },
      'Goal waiting'
    ],
    ['done after a block', { last_verdict: 'blocked', status: 'done' }, 'Goal done'],
    [
      'paused by a blocked verdict',
      { last_verdict: 'blocked', paused_reason: 'judged unachievable: needs a key', status: 'paused' },
      'Goal blocked'
    ],
    [
      'user-paused after a resumed block',
      { last_verdict: 'blocked', paused_reason: 'user-paused', status: 'paused' },
      'Goal paused'
    ],
    ['paused for another reason', { last_verdict: 'continue', status: 'paused' }, 'Goal paused']
  ]

  it.each(lifecycleCases)('labels a goal %s by its lifecycle state', (_name, overrides, label) => {
    $sessionControlBySession.set({
      [SID]: mockEntry({ snapshot: sampleSnapshot({ goal: sampleGoal(overrides) }) })
    })

    const view = renderStack()
    const section = view.container.querySelector('[data-slot="session-control-goal"]')

    expect(section?.textContent).toContain(label)
    expect(section?.textContent).not.toContain(label === 'Goal blocked' ? 'Goal paused' : 'Goal blocked')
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

  const stackAt = (sessionId: null | string) => (
    <MemoryRouter initialEntries={['/settings']}>
      <I18nProvider configClient={null} initialLocale="en">
        <ComposerStatusStack queue={null} sessionId={sessionId} />
      </I18nProvider>
    </MemoryRouter>
  )

  const goalEntry = (title: string, createdAt = 100) =>
    mockEntry({ snapshot: sampleSnapshot({ goal: sampleGoal({ created_at: createdAt, title }) }) })

  const saveButton = () => screen.getByRole<HTMLButtonElement>('button', { name: 'Save' })

  it('keeps a visit draft separate when reconnect binds the pin but composer scope still names the visit', async () => {
    const previous = window.location.href
    const owner = { connectionId: 'local', profile: 'research' }
    const key = JSON.stringify(['local', 'research', 'incoming'])
    function Chat({ runtime }: { runtime: null | string }) {
      const scope = useChatAgentScope('incoming', MAIN_COMPOSER_SCOPE, owner)

      return (
        <MemoryRouter initialEntries={['/incoming?connection=local&profile=research']}>
          <ComposerScopeProvider value={scope}>
            <ComposerStatusStack queue={null} sessionId={runtime} />
          </ComposerScopeProvider>
        </MemoryRouter>
      )
    }

    try {
      window.history.replaceState(null, '', '/?win=secondary&connectionId=local&profile=dev')
      setSelectedStoredSessionId('incoming')
      requestSessionResume('incoming', owner)
      $sessionStates.set({
        visit: { storedSessionId: 'incoming', owner } as never,
        pin: { storedSessionId: 'incoming', owner: { ...owner, profile: 'dev' } } as never
      })
      $sessionControlBySession.set({ visit: mockEntry(), pin: mockEntry({ snapshot: sampleSnapshot({ goal: null }) }) })
      const view = render(<Chat runtime="visit" />)
      fireEvent.click(screen.getByRole('button', { name: 'Edit goal' }))
      fireEvent.change(screen.getByRole('textbox'), { target: { value: 'Visit only' } })
      await waitFor(() => expect(saveButton().disabled).toBe(false))
      act(() => $gatewayState.set('closed'))
      view.rerender(<Chat runtime={null} />)
      expect(saveButton().disabled).toBe(true)
      // The visit ends independently of this dialog. The old hash still feeds ChatRuntimeBoundary.
      act(() => {
        $resumeVisit.set({ expiredSequence: $sessionResumeRequest.get()!.sequence })
        $gatewayState.set('open')
      })
      view.rerender(<Chat runtime="pin" />)
      await waitFor(() => expect(mockRefreshSessionControl).toHaveBeenCalledWith('pin'))
      expect(mockReadFresh).not.toHaveBeenCalledWith('pin')
      expect(screen.queryByRole('textbox')).toBeNull()
      expect($goalDialogDrafts.get()[key]?.edit?.text).toBe('Visit only')
      act(() => requestSessionResume('incoming', owner))
      expect(saveButton().disabled).toBe(true)
      view.rerender(<Chat runtime="visit" />)
      await waitFor(() => expect(saveButton().disabled).toBe(false))
      expect(screen.getByRole<HTMLTextAreaElement>('textbox').value).toBe('Visit only')
      expect(mockRunSessionControlAction).not.toHaveBeenCalled()
    } finally {
      cleanup()
      $resumeVisit.set({ expiredSequence: 0 })
      $sessionResumeRequest.set(null)
      window.history.replaceState(null, '', previous)
    }
  })

  it('keeps the focused pop-out editor through compression and reconnect before the sidebar catches up', async () => {
    const previous = window.location.href
    const owner = { connectionId: 'local', profile: 'research' }
    const search = '?connection=local&profile=research'
    let navigate!: ReturnType<typeof useNavigate>
    function Chat({ runtime }: { runtime: null | string }) {
      navigate = useNavigate()
      return <ComposerStatusStack queue={null} sessionId={runtime} />
    }
    const stack = (runtime: null | string) => (
      <MemoryRouter initialEntries={[`/original${search}`]}>
        <Chat runtime={runtime} />
      </MemoryRouter>
    )

    try {
      window.history.replaceState(null, '', '/?win=secondary&connectionId=local&profile=dev')
      setSelectedStoredSessionId('original')
      requestSessionResume('original', owner)
      const request = $sessionResumeRequest.get()!
      beginResumeVisit(request, SID)
      $sessionStates.set({ [SID]: { storedSessionId: 'original', owner } as never })
      $sessionControlBySession.set({ [SID]: mockEntry() })
      const view = render(stack(SID))
      fireEvent.click(screen.getByRole('button', { name: 'Edit goal' }))
      const editor = screen.getByRole<HTMLTextAreaElement>('textbox')
      fireEvent.change(editor, { target: { value: 'Keep this selection' } })
      await waitFor(() => expect(saveButton().disabled).toBe(false))
      editor.setSelectionRange(5, 9)
      fireEvent.select(editor)
      const checkEditor = () => {
        expect(screen.queryByRole('textbox')).toBe(editor)
        expect(editor.ownerDocument.activeElement).toBe(editor)
        expect(editor.value).toBe('Keep this selection')
        expect([editor.selectionStart, editor.selectionEnd]).toEqual([5, 9])
      }
      // Selection advances before the URL, including on subsequent rotations.
      for (const tip of ['first-tip', 'second-tip', 'successor']) {
        act(() => {
          $sessionStates.set({ [SID]: { storedSessionId: tip, owner } as never })
          setSelectedStoredSessionId(tip)
        })
        checkEditor()
        await act(async () => navigate(`/${tip}${search}`))
        checkEditor()
        act(() => rememberResumeRuntime(tip, SID, owner))
      }
      view.rerender(stack(null))
      checkEditor()
      expect(saveButton().disabled).toBe(true)
      view.rerender(stack(SID))
      await waitFor(() => expect(saveButton().disabled).toBe(false))
      checkEditor()
      // A runtime from the pinned profile must not take over the visit's draft.
      act(() => {
        $sessionStates.set({ pin: { storedSessionId: 'successor', owner: { ...owner, profile: 'dev' } } as never })
        $sessionControlBySession.set({ pin: mockEntry() })
      })
      view.rerender(stack('pin'))
      checkEditor()
      expect(saveButton().disabled).toBe(true)
      expect(mockReadFresh).not.toHaveBeenCalledWith('pin')
      act(() => expireResumeVisit(request.sequence))
      expect(screen.queryByRole('textbox')).toBeNull()
      const key = JSON.stringify(['local', 'research', 'original'])
      expect($goalDialogDrafts.get()[key]?.edit?.text).toBe('Keep this selection')
      expect(mockReadFresh).not.toHaveBeenCalledWith('pin')
      expect(mockRunSessionControlAction).not.toHaveBeenCalled()
    } finally {
      cleanup()
      $resumeVisit.set({ expiredSequence: 0 })
      $sessionResumeRequest.set(null)
      window.history.replaceState(null, '', previous)
    }
  })

  it('abandons a pending Save if the owner loses its action runtime during validation', async () => {
    $selectedStoredSessionId.set('stored-goal')
    $sessionControlBySession.set({ [SID]: mockEntry() })
    const view = render(stackAt(SID))
    fireEvent.click(screen.getByRole('button', { name: 'Edit goal' }))
    fireEvent.change(screen.getByRole('textbox'), { target: { value: 'Draft' } })
    await waitFor(() => expect(saveButton().disabled).toBe(false))
    let resolve!: (snapshot: SessionControlSnapshot) => void
    mockReadFresh.mockReturnValueOnce(new Promise<SessionControlSnapshot>(done => (resolve = done)))
    fireEvent.click(saveButton())
    view.rerender(stackAt(null))
    await act(async () => resolve(sampleSnapshot()))
    expect(mockRunSessionControlAction).not.toHaveBeenCalled()
    expect(screen.getByRole<HTMLTextAreaElement>('textbox').value).toBe('Draft')
  })

  it('keeps the same focused goal editor open and editable while the runtime is gone, then saves on demand', async () => {
    const title = 'Ship the release'
    const entry = goalEntry(title)
    $selectedStoredSessionId.set('stored-goal')
    $sessionControlBySession.set({ 'rt-1': entry })
    const view = render(stackAt('rt-1'))
    fireEvent.click(screen.getByRole('button', { name: 'Edit goal' }))
    const editor = await screen.findByRole<HTMLTextAreaElement>('textbox')
    await waitFor(() => expect(editor.ownerDocument.activeElement).toBe(editor))
    fireEvent.change(editor, { target: { value: `${title} before the drop` } })
    editor.setSelectionRange(5, 12)
    fireEvent.select(editor)

    // The machine drops: Save waits, the editor stays the editor.
    act(() => $gatewayState.set('closed'))
    expect(saveButton().disabled).toBe(true)
    expect(screen.getByText('Updates and sending paused')).toBeTruthy()

    // Recovery unbinds the runtime: the goal card is gone, the dialog is not.
    view.rerender(stackAt(null))
    expect(screen.queryByRole('button', { name: 'Edit goal' })).toBeNull()
    expect(screen.getByRole('textbox')).toBe(editor)
    expect(editor.ownerDocument.activeElement).toBe(editor)
    expect([editor.selectionStart, editor.selectionEnd]).toEqual([5, 12])
    expect(editor.readOnly || editor.disabled).toBe(false)
    const typed = `${title} typed while the runtime was gone`
    fireEvent.change(editor, { target: { value: typed } })

    // Rebound under a new runtime id on the reconnected machine: same node, and only a click saves.
    act(() => {
      $sessionControlBySession.set({ 'rt-2': entry })
      $gatewayState.set('open')
    })
    view.rerender(stackAt('rt-2'))
    expect(screen.getByRole('textbox')).toBe(editor)
    expect(editor.value).toBe(typed)
    await waitFor(() => expect(saveButton().disabled).toBe(false))
    expect(mockRunSessionControlAction).not.toHaveBeenCalled()

    mockRunSessionControlAction.mockResolvedValueOnce({ type: 'exec' })
    fireEvent.click(saveButton())
    await waitFor(() =>
      expect(mockRunSessionControlAction).toHaveBeenCalledWith('rt-2', 'goal.edit', {
        expected_created_at: 100,
        expected_title: title,
        text: typed
      })
    )
    await waitFor(() => expect(screen.queryByRole('textbox')).toBeNull())
    expect($goalDialogDrafts.get()).toEqual({})
  })

  it('re-reads the owner on a warm reconnect of the same runtime and refuses a same-title replacement', async () => {
    const title = 'Ship the release'
    $selectedStoredSessionId.set('stored-goal')
    $sessionControlBySession.set({ 'rt-1': goalEntry(title, 100) })
    render(stackAt('rt-1'))
    fireEvent.click(screen.getByRole('button', { name: 'Edit goal' }))
    fireEvent.change(screen.getByRole('textbox'), { target: { value: 'Ship it better' } })
    await waitFor(() => expect(saveButton().disabled).toBe(false))
    const reads = mockReadFresh.mock.calls.length

    // While the link is down the goal is replaced with the very same text; the cached entry still
    // shows the old round (a failed read keeps it). The runtime id never changes.
    act(() => $gatewayState.set('closed'))
    mockReadFresh.mockResolvedValue(sampleSnapshot({ goal: sampleGoal({ created_at: 200, title }) }))
    act(() => $gatewayState.set('open'))

    await waitFor(() => expect(mockReadFresh.mock.calls.length).toBeGreaterThan(reads))
    await waitFor(() => expect(screen.getByText(/goal changed since you opened this/i)).toBeTruthy())
    expect(saveButton().disabled).toBe(true)
    expect(screen.getByRole<HTMLTextAreaElement>('textbox').value).toBe('Ship it better')
    expect(mockRunSessionControlAction).not.toHaveBeenCalled()
  })

  it('never saves on cached state: a failed fresh read at Save sends nothing and keeps the text', async () => {
    $selectedStoredSessionId.set('stored-goal')
    $sessionControlBySession.set({ 'rt-1': goalEntry('Ship the release') })
    render(stackAt('rt-1'))
    fireEvent.click(screen.getByRole('button', { name: 'Edit goal' }))
    fireEvent.change(screen.getByRole('textbox'), { target: { value: 'Ship it better' } })
    await waitFor(() => expect(saveButton().disabled).toBe(false))

    mockReadFresh.mockRejectedValueOnce(new Error('owner unreachable'))
    fireEvent.click(saveButton())
    expect(await screen.findByRole('alert')).toBeTruthy()
    expect(mockRunSessionControlAction).not.toHaveBeenCalled()
    expect(screen.getByRole<HTMLTextAreaElement>('textbox').value).toBe('Ship it better')
  })

  it('keeps Add criterion per owner and never adds it to a replaced goal or while offline', async () => {
    const show = (title: string) => $sessionControlBySession.set({ 'rt-1': goalEntry(title) })
    $selectedStoredSessionId.set('stored-goal')
    $activeGatewayProfile.set('default')
    show('Execute complete work order')
    const view = render(stackAt('rt-1'))
    fireEvent.click(screen.getByRole('button', { name: /goal active/i }))
    fireEvent.click(screen.getByRole('button', { name: 'Add criterion' }))
    const field = await screen.findByRole<HTMLTextAreaElement>('textbox')
    fireEvent.change(field, { target: { value: 'Docs updated' } })
    const add = () => screen.getByRole<HTMLButtonElement>('button', { name: 'Add' })
    await waitFor(() => expect(add().disabled).toBe(false))

    act(() => $gatewayState.set('closed'))
    expect(add().disabled).toBe(true)
    act(() => $gatewayState.set('open'))

    // Another profile with a chat of the same stored id and goal title has no dialog of its own.
    act(() => $activeGatewayProfile.set('work'))
    view.rerender(stackAt('rt-1'))
    expect(screen.queryByRole('textbox')).toBeNull()
    act(() => $activeGatewayProfile.set('default'))
    view.rerender(stackAt('rt-1'))
    expect(screen.getByRole<HTMLTextAreaElement>('textbox').value).toBe('Docs updated')

    act(() => show('A different goal'))
    await waitFor(() => expect(add().disabled).toBe(true))
    act(() => show('Execute complete work order'))
    await waitFor(() => expect(add().disabled).toBe(false))
    mockRunSessionControlAction.mockResolvedValueOnce({ type: 'exec' })
    fireEvent.click(add())
    await waitFor(() =>
      expect(mockRunSessionControlAction).toHaveBeenCalledWith('rt-1', 'subgoal.add', {
        expected_created_at: 100,
        expected_title: 'Execute complete work order',
        text: 'Docs updated'
      })
    )
  })

  it.each(['canonical', 'tui'])('re-checks the owner after an older %s gateway refuses Add', async gateway => {
    const title = 'Execute complete work order'
    $selectedStoredSessionId.set('stored-goal')
    $sessionControlBySession.set({ 'rt-1': goalEntry(title) })
    render(stackAt('rt-1'))
    fireEvent.click(screen.getByRole('button', { name: /goal active/i }))
    fireEvent.click(screen.getByRole('button', { name: 'Add criterion' }))
    fireEvent.change(await screen.findByRole('textbox'), { target: { value: 'Docs updated' } })
    const add = () => screen.getByRole<HTMLButtonElement>('button', { name: 'Add' })
    await waitFor(() => expect(add().disabled).toBe(false))

    // Any other refusal (a replaced goal carries a detail) is never retried.
    mockRunSessionControlAction.mockRejectedValueOnce(new Error('Goal changed', { cause: new Error('refused') }))
    fireEvent.click(add())
    expect(await screen.findByRole('alert')).toBeTruthy()
    expect(mockRunSessionControlAction).toHaveBeenCalledTimes(1)

    // An older gateway refuses each guard key it does not know, before touching the goal: the owner
    // is read again (same round) before every weaker form, and each form is sent once.
    const reads = mockReadFresh.mock.calls.length
    mockRunSessionControlAction.mockReset()
    mockRunSessionControlAction
      .mockRejectedValueOnce(gateway === 'canonical' ? canonicalBareRefusal() : tuiUnknownKey('expected_created_at'))
      .mockRejectedValueOnce(canonicalBareRefusal())
      .mockResolvedValueOnce({ type: 'exec' })
    fireEvent.click(add())
    await waitFor(() =>
      expect(mockRunSessionControlAction.mock.calls).toEqual([
        ['rt-1', 'subgoal.add', { expected_created_at: 100, expected_title: title, text: 'Docs updated' }],
        ['rt-1', 'subgoal.add', { expected_title: title, text: 'Docs updated' }],
        ['rt-1', 'subgoal.add', { text: 'Docs updated' }]
      ])
    )
    expect(mockReadFresh.mock.calls.length).toBe(reads + 3)

    // A goal replaced between the two tries is caught by the re-check: no untitled add lands on it.
    await waitFor(() => expect(screen.queryByRole('textbox')).toBeNull())
    fireEvent.click(screen.getByRole('button', { name: 'Add criterion' }))
    fireEvent.change(await screen.findByRole('textbox'), { target: { value: 'Tests updated' } })
    await waitFor(() => expect(add().disabled).toBe(false))
    mockRunSessionControlAction.mockReset()
    mockRunSessionControlAction.mockRejectedValueOnce(canonicalUnknownKeys('args.expected_created_at'))
    mockReadFresh
      .mockResolvedValueOnce(sampleSnapshot({ goal: sampleGoal({ created_at: 100, title }) }))
      .mockResolvedValueOnce(sampleSnapshot({ goal: sampleGoal({ created_at: 300, title }) }))
    fireEvent.click(add())
    expect(await screen.findByRole('alert')).toBeTruthy()
    expect(mockRunSessionControlAction).toHaveBeenCalledTimes(1)
    expect(add().disabled).toBe(true)
  })

  it.each(['bare', 'fields'])('keeps expected_title on edit after a %s refusal', async refusal => {
    const title = 'Ship the release'
    $selectedStoredSessionId.set('stored-goal')
    $sessionControlBySession.set({ 'rt-1': goalEntry(title) })
    render(stackAt('rt-1'))
    fireEvent.click(screen.getByRole('button', { name: 'Edit goal' }))
    fireEvent.change(screen.getByRole('textbox'), { target: { value: 'Ship it better' } })
    await waitFor(() => expect(saveButton().disabled).toBe(false))
    // An ambiguous refusal (more than the guard key named) is final: nothing is sent again.
    mockRunSessionControlAction.mockRejectedValueOnce(canonicalUnknownKeys('args.expected_created_at', 'args.text'))
    fireEvent.click(saveButton())
    expect(await screen.findByRole('alert')).toBeTruthy()
    expect(mockRunSessionControlAction).toHaveBeenCalledTimes(1)

    // A gateway that refuses exactly expected_created_at gets the edit once more, still title-guarded;
    // a further refusal is final (goal.edit never goes out unguarded).
    mockRunSessionControlAction.mockReset()
    mockRunSessionControlAction
      .mockRejectedValueOnce(
        refusal === 'bare' ? canonicalBareRefusal() : canonicalUnknownKeys('args.expected_created_at')
      )
      .mockRejectedValueOnce(canonicalBareRefusal())
    fireEvent.click(saveButton())
    await waitFor(() => expect(mockRunSessionControlAction).toHaveBeenCalledTimes(2))
    expect(mockRunSessionControlAction.mock.calls).toEqual([
      ['rt-1', 'goal.edit', { expected_created_at: 100, expected_title: title, text: 'Ship it better' }],
      ['rt-1', 'goal.edit', { expected_title: title, text: 'Ship it better' }]
    ])
  })

  it('recovers Save after a failed owner read: retried on its own, on a fresh refresh, and by hand', async () => {
    const title = 'Ship the release'
    $selectedStoredSessionId.set('stored-goal')
    $sessionControlBySession.set({ 'rt-1': goalEntry(title) })
    // Every read fails: the cached entry still shows the goal, and Save must not trust it.
    mockReadFresh.mockRejectedValue(new Error('timeout'))
    vi.useFakeTimers()

    try {
      render(stackAt('rt-1'))
      fireEvent.click(screen.getByRole('button', { name: 'Edit goal' }))
      fireEvent.change(screen.getByRole('textbox'), { target: { value: 'Ship it better' } })
      await act(async () => vi.advanceTimersByTimeAsync(0))
      expect(mockReadFresh).toHaveBeenCalledTimes(1)
      await act(async () => vi.advanceTimersByTimeAsync(1000))
      expect(mockReadFresh).toHaveBeenCalledTimes(2)
      expect(saveButton().disabled).toBe(true)
    } finally {
      vi.useRealTimers()
    }

    // A new snapshot applied by the store's own refresh triggers a fresh read; only its answer counts.
    mockReadFresh.mockImplementation(async (id: string) => $sessionControlBySession.get()[id]!.snapshot!)
    act(() =>
      $sessionControlBySession.set({
        'rt-1': mockEntry({
          snapshot: sampleSnapshot({ goal: sampleGoal({ created_at: 100, title }), revision: 'rev-2' })
        })
      })
    )
    await waitFor(() => expect(saveButton().disabled).toBe(false))

    // And by hand: the waiting note offers Retry after a failure, keeping the draft.
    act(() => $gatewayState.set('closed'))
    mockReadFresh.mockRejectedValue(new Error('timeout'))
    act(() => $gatewayState.set('open'))
    const retry = await screen.findByRole('button', { name: 'Retry' })
    mockReadFresh.mockImplementation(async (id: string) => $sessionControlBySession.get()[id]!.snapshot!)
    fireEvent.click(retry)
    await waitFor(() => expect(saveButton().disabled).toBe(false))
    expect(screen.getByRole<HTMLTextAreaElement>('textbox').value).toBe('Ship it better')
  })

  it('keeps text typed after Save was clicked when the save completes late', async () => {
    $selectedStoredSessionId.set('stored-goal')
    $sessionControlBySession.set({ 'rt-1': goalEntry('Ship the release') })
    render(stackAt('rt-1'))
    fireEvent.click(screen.getByRole('button', { name: 'Edit goal' }))
    fireEvent.change(screen.getByRole('textbox'), { target: { value: 'Submitted wording' } })
    await waitFor(() => expect(saveButton().disabled).toBe(false))
    let finish: (value: unknown) => void = () => {}
    mockRunSessionControlAction.mockReturnValueOnce(new Promise(resolve => (finish = resolve)))
    fireEvent.click(saveButton())
    await waitFor(() => expect(mockRunSessionControlAction).toHaveBeenCalled())

    // Another pane took the dialog over and the user kept typing before the reply landed.
    const [key, drafts] = Object.entries($goalDialogDrafts.get())[0]!
    act(() => $goalDialogDrafts.set({ [key]: { edit: { ...drafts.edit!, text: 'Newer wording' } } }))
    expect(saveButton().disabled).toBe(true)
    act(() => finish({ type: 'exec' }))
    // Save comes back once the finished save has settled the draft.
    await waitFor(() => expect(saveButton().disabled).toBe(false))
    expect($goalDialogDrafts.get()[key]?.edit?.text).toBe('Newer wording')
  })

  it('reopens a kept editor with its text when its chat is selected again after a recycle', async () => {
    $selectedStoredSessionId.set('stored-goal')
    $sessionControlBySession.set({ 'rt-1': goalEntry('Ship the release') })
    render(stackAt('rt-1'))
    fireEvent.click(screen.getByRole('button', { name: 'Edit goal' }))
    const editor = screen.getByRole<HTMLTextAreaElement>('textbox')
    fireEvent.change(editor, { target: { value: 'Ship the release today' } })

    // A backend recycle wipes the selection; the draft stays and comes back with the chat.
    act(() => $selectedStoredSessionId.set(null))
    expect(screen.queryByRole('textbox')).toBeNull()
    act(() => $selectedStoredSessionId.set('stored-goal'))
    const reopened = await screen.findByRole<HTMLTextAreaElement>('textbox')
    await waitFor(() => expect(reopened.ownerDocument.activeElement).toBe(reopened))
    expect(reopened.value).toBe('Ship the release today')
  })

  it("ignores another profile's same-id row when resolving this chat's lineage", () => {
    $activeGatewayProfile.set('default')
    $selectedStoredSessionId.set('tip-1')
    $sessionControlBySession.set({ 'rt-1': goalEntry('Ship the release') })
    render(stackAt('rt-1'))
    fireEvent.click(screen.getByRole('button', { name: 'Edit goal' }))
    const editor = screen.getByRole<HTMLTextAreaElement>('textbox')
    fireEvent.change(editor, { target: { value: 'Unsaved wording' } })

    // All profiles: a "work" chat with the same stored id but another lineage is listed first.
    act(() =>
      $sessions.set([
        { _lineage_root_id: 'work-root', id: 'tip-1', profile: 'work' } as never,
        { _lineage_root_id: 'root-1', id: 'tip-1', profile: 'default' } as never
      ])
    )
    act(() =>
      $sessions.set([
        { _lineage_root_id: 'root-1', id: 'tip-1', profile: 'default' } as never,
        { _lineage_root_id: 'work-root', id: 'tip-1', profile: 'work' } as never
      ])
    )
    expect(screen.getByRole('textbox')).toBe(editor)
    expect(editor.value).toBe('Unsaved wording')
  })

  it('does not let Escape close Add criterion while it is saving', async () => {
    $selectedStoredSessionId.set('stored-goal')
    $sessionControlBySession.set({ 'rt-1': goalEntry('Execute complete work order') })
    render(stackAt('rt-1'))
    fireEvent.click(screen.getByRole('button', { name: /goal active/i }))
    fireEvent.click(screen.getByRole('button', { name: 'Add criterion' }))
    const field = await screen.findByRole('textbox')
    fireEvent.change(field, { target: { value: 'Docs updated' } })
    await waitFor(() => expect(screen.getByRole<HTMLButtonElement>('button', { name: 'Add' }).disabled).toBe(false))
    mockRunSessionControlAction.mockReturnValueOnce(new Promise(() => {}))
    fireEvent.click(screen.getByRole('button', { name: 'Add' }))
    await waitFor(() => expect(mockRunSessionControlAction).toHaveBeenCalled())
    fireEvent.keyDown(field, { key: 'Escape' })
    expect(screen.getByRole('textbox')).toBe(field)
  })

  it('presents one owner once when two panes show the same chat, and hands it over without losing text', async () => {
    $selectedStoredSessionId.set('stored-goal')
    $sessionControlBySession.set({ 'rt-1': goalEntry('Ship the release') })
    const second = render(stackAt('rt-1'))
    const first = render(stackAt('rt-1'))
    fireEvent.click(screen.getAllByRole('button', { name: 'Edit goal' })[0])
    fireEvent.change(screen.getByRole('textbox'), { target: { value: 'One draft' } })
    // Count portals in the DOM, not the accessibility tree (a modal hides a second one from it).
    const editors = () => first.baseElement.querySelectorAll('[data-slot="goal-editor"]')
    expect(editors()).toHaveLength(1)

    second.unmount()
    await waitFor(() => expect(screen.getByRole<HTMLTextAreaElement>('textbox').value).toBe('One draft'))
    expect(editors()).toHaveLength(1)
    first.unmount()
  })

  it('keeps the open editor through compression and missing reads until the owner reports done', async () => {
    $selectedStoredSessionId.set('tip-1')
    $sessionControlBySession.set({ 'rt-1': mockEntry() })
    render(stackAt('rt-1'))
    fireEvent.click(screen.getByRole('button', { name: 'Edit goal' }))
    const editor = screen.getByRole<HTMLTextAreaElement>('textbox')
    fireEvent.change(editor, { target: { value: 'Unsaved wording' } })

    // The sessions list learns this chat is a compression tip of lineage root-1: same dialog, same text.
    act(() => $sessions.set([{ _lineage_root_id: 'root-1', id: 'tip-1' } as never]))
    expect(screen.getByRole('textbox')).toBe(editor)
    expect(editor.value).toBe('Unsaved wording')
    // The row leaving the list (paging, eviction) moves nothing either.
    act(() => $sessions.set([]))
    expect(screen.getByRole('textbox')).toBe(editor)

    // A continuation can be readable before its goal is. Even a fresh null is not proof of clear.
    await waitFor(() => expect(saveButton().disabled).toBe(false))
    editor.setSelectionRange(2, 7)
    fireEvent.select(editor)
    act(() => $sessionControlBySession.set({ 'rt-1': mockEntry({ snapshot: sampleSnapshot({ goal: null }) }) }))
    expect(screen.getByRole('textbox')).toBe(editor)
    act(() => $gatewayState.set('closed'))
    act(() => $gatewayState.set('open'))
    const retry = await screen.findByRole('button', { name: 'Retry' })
    expect(saveButton().disabled).toBe(true)
    expect(screen.getByRole('textbox')).toBe(editor)
    expect(editor.ownerDocument.activeElement).toBe(editor)
    expect([editor.selectionStart, editor.selectionEnd]).toEqual([2, 7])
    expect(editor.value).toBe('Unsaved wording')
    mockReadFresh.mockResolvedValueOnce(sampleSnapshot({ goal: sampleGoal({ status: 'paused' }) }))
    fireEvent.click(retry)
    await waitFor(() => expect(saveButton().disabled).toBe(false))
    expect(mockRunSessionControlAction).not.toHaveBeenCalled()

    mockReadFresh.mockResolvedValueOnce(sampleSnapshot({ goal: sampleGoal({ status: 'done' }) }))
    fireEvent.click(saveButton())
    await waitFor(() => expect(screen.queryByRole('textbox')).toBeNull())
    expect($goalDialogDrafts.get()).toEqual({})
    expect(mockRunSessionControlAction).not.toHaveBeenCalled()
  })

  it('keeps Save ready and accepts a same-round prewrite across turns and heartbeat revisions', async () => {
    const update = (turns: number) => {
      const goal = sampleGoal({ title: 'Ship it', created_at: 100, turns_used: turns })
      const snapshot = sampleSnapshot({ goal, heartbeat: sampleHeartbeat(), revision: `turn-${turns}` })
      $sessionControlBySession.set({ [SID]: mockEntry({ snapshot }) })
    }
    update(7)
    renderStack()
    fireEvent.click(screen.getByRole('button', { name: 'Edit goal' }))
    fireEvent.change(screen.getByRole('textbox'), { target: { value: 'Ship it better' } })
    await waitFor(() => expect(saveButton().disabled).toBe(false))
    act(() => update(8))
    expect(saveButton().disabled).toBe(false)
    let resolve!: (snapshot: SessionControlSnapshot) => void
    mockReadFresh.mockReturnValueOnce(new Promise<SessionControlSnapshot>(done => (resolve = done)))
    mockRunSessionControlAction.mockResolvedValueOnce({ type: 'exec' })
    fireEvent.click(saveButton())
    act(() => update(9))
    await act(async () => resolve(goalEntry('Ship it').snapshot!))
    expect(mockRunSessionControlAction.mock.calls).toEqual([
      [SID, 'goal.edit', { expected_created_at: 100, expected_title: 'Ship it', text: 'Ship it better' }]
    ])
    expect(screen.queryByRole('textbox')).toBeNull()
  })

  it.each(['empty', 'failed'])('does not restart the %s read budget on ordinary revisions', async mode => {
    $sessionControlBySession.set({ [SID]: goalEntry('Ship it') })
    renderStack()
    fireEvent.click(screen.getByRole('button', { name: 'Edit goal' }))
    fireEvent.change(screen.getByRole('textbox'), { target: { value: 'Keep this draft' } })
    await waitFor(() => expect(saveButton().disabled).toBe(false))
    const update = (n: number) => {
      const goal = mode === 'empty' ? null : sampleGoal({ title: 'Ship it', created_at: 100, turns_used: n })
      const snapshot = sampleSnapshot({ goal, revision: `rev-${n}`, heartbeat: sampleHeartbeat({ fire_count: n }) })
      $sessionControlBySession.set({ [SID]: mockEntry({ snapshot }) })
    }
    act(() => $gatewayState.set('closed'))
    act(() => update(0))
    mockReadFresh.mockClear()
    if (mode === 'failed') {
      mockReadFresh.mockRejectedValue(new Error('timeout'))
    }
    vi.useFakeTimers()
    try {
      await act(async () => $gatewayState.set('open'))
      const retry = screen.getByRole('button', { name: 'Retry' })
      for (let n = 1; n <= 8; n++) {
        await act(async () => update(n))
        expect(screen.getByRole('button', { name: 'Retry' })).toBe(retry)
        expect(saveButton().disabled).toBe(true)
        await act(async () => vi.advanceTimersByTimeAsync(1000))
      }
      await act(async () => vi.advanceTimersByTimeAsync(60000))
      expect(mockReadFresh).toHaveBeenCalledTimes(4)
      expect(mockRunSessionControlAction).not.toHaveBeenCalled()
    } finally {
      vi.useRealTimers()
    }
  })

  it('ignores a late successful probe from before a missing goal even after the same round returns', async () => {
    const entry = goalEntry('Ship it')
    $sessionControlBySession.set({ [SID]: entry })
    let resolve!: (snapshot: SessionControlSnapshot) => void
    mockReadFresh.mockReturnValueOnce(new Promise<SessionControlSnapshot>(done => (resolve = done)))
    mockReadFresh.mockResolvedValue(sampleSnapshot({ goal: null }))
    renderStack()
    fireEvent.click(screen.getByRole('button', { name: 'Edit goal' }))
    fireEvent.change(screen.getByRole('textbox'), { target: { value: 'Keep this draft' } })
    await act(async () =>
      $sessionControlBySession.set({ [SID]: mockEntry({ snapshot: sampleSnapshot({ goal: null }) }) })
    )
    await act(async () => $sessionControlBySession.set({ [SID]: entry }))
    await act(async () => resolve(entry.snapshot!))
    expect(saveButton().disabled).toBe(true)
    expect(screen.getByRole('button', { name: 'Retry' })).toBeTruthy()
    expect(mockRunSessionControlAction).not.toHaveBeenCalled()
  })

  it.each(['missing', 'replaced'])(
    'does not let an older Save read override a newly %s goal on the same runtime',
    async state => {
      const entry = goalEntry('Ship it')
      $sessionControlBySession.set({ [SID]: entry })
      renderStack()
      fireEvent.click(screen.getByRole('button', { name: 'Edit goal' }))
      fireEvent.change(screen.getByRole('textbox'), { target: { value: 'Keep this draft' } })
      await waitFor(() => expect(saveButton().disabled).toBe(false))
      let resolve!: (snapshot: SessionControlSnapshot) => void
      mockReadFresh.mockReturnValueOnce(new Promise<SessionControlSnapshot>(done => (resolve = done)))
      fireEvent.click(saveButton())
      const next =
        state === 'missing' ? mockEntry({ snapshot: sampleSnapshot({ goal: null }) }) : goalEntry('Ship it', 200)
      await act(async () => $sessionControlBySession.set({ [SID]: next }))
      if (state === 'missing') {
        expect(screen.getByRole('button', { name: 'Retry' })).toBeTruthy()
      }
      await act(async () => resolve(entry.snapshot!))
      expect(mockRunSessionControlAction).not.toHaveBeenCalled()
      expect(saveButton().disabled).toBe(true)
      expect(screen.getByRole<HTMLTextAreaElement>('textbox').value).toBe('Keep this draft')
    }
  )

  it.each(['Save', 'Add'])('a null prewrite read blocks %s and retries only the read, with a limit', async label => {
    $sessionControlBySession.set({ [SID]: goalEntry('Ship it') })
    renderStack()
    if (label === 'Add') {
      fireEvent.click(screen.getByRole('button', { name: /goal active/i }))
    }
    fireEvent.click(screen.getByRole('button', { name: label === 'Add' ? 'Add criterion' : 'Edit goal' }))
    const editor = screen.getByRole<HTMLTextAreaElement>('textbox')
    fireEvent.change(editor, { target: { value: 'Keep this draft' } })
    const submit = screen.getByRole<HTMLButtonElement>('button', { name: label })
    await waitFor(() => expect(submit.disabled).toBe(false))
    mockReadFresh.mockClear().mockResolvedValue(sampleSnapshot({ goal: null }))
    vi.useFakeTimers()
    try {
      await act(async () => fireEvent.click(submit))
      expect(submit.disabled).toBe(true)
      expect(mockReadFresh).toHaveBeenCalledTimes(1)
      await act(async () => vi.advanceTimersByTimeAsync(1000))
      await act(async () => vi.advanceTimersByTimeAsync(2000))
      await act(async () => vi.advanceTimersByTimeAsync(4000))
      await act(async () => vi.advanceTimersByTimeAsync(60000))
      expect(mockReadFresh).toHaveBeenCalledTimes(4)
      expect(screen.getByRole('textbox')).toBe(editor)
      expect(editor.value).toBe('Keep this draft')
      mockReadFresh.mockResolvedValueOnce(goalEntry('Ship it', 200).snapshot)
      await act(async () => fireEvent.click(screen.getByRole('button', { name: 'Retry' })))
      expect(submit.disabled).toBe(true)
      expect(screen.getByText(/goal changed since you opened this/i)).toBeTruthy()
      expect(mockRunSessionControlAction).not.toHaveBeenCalled()
    } finally {
      vi.useRealTimers()
    }
  })
})
