import { act, cleanup, fireEvent, render, within } from '@testing-library/react'
import { atom } from 'nanostores'
import { Profiler } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { type SessionView, SessionViewProvider } from '@/app/chat/session-view'
import { I18nProvider } from '@/i18n/context'
import type { ChatMessage } from '@/lib/chat-messages'
import { $activeSessionId } from '@/store/session'
import {
  $delegationOutcomesBySession,
  $settledSubagentsBySession,
  $subagentsBySession,
  clearSessionSubagents,
  pruneFinishedSessionSubagents,
  reconcileSubagentSnapshot,
  recordDelegationOutcomes,
  upsertSubagent
} from '@/store/subagents'
import * as windowsStore from '@/store/windows'

import { DelegateTool } from './delegate'

const SESSION = 'session-delegate-task-test'
const TWO_TASKS = {
  tasks: [{ goal: "Tomorrow's events" }, { goal: 'Inbox reminders' }]
}

function view(): SessionView {
  return {
    kind: 'primary',
    $runtimeId: atom<string | null>(SESSION),
    $storedId: atom<string | null>(null),
    $transcriptStoredId: atom<string | null>(null),
    $messages: atom<ChatMessage[]>([]),
    $busy: atom(false),
    $awaitingResponse: atom(false),
    $messagesEmpty: atom(true),
    $lastVisibleIsUser: atom(false),
    $turnStartedAt: atom<null | number>(null),
    $cwd: atom(''),
    $model: atom(''),
    $provider: atom(''),
    $fast: atom(false),
    $reasoningEffort: atom(''),
    $reasoningEffortPending: atom(false),
    $reasoningEffortWire: atom('')
  } satisfies SessionView
}

function renderCard(args: unknown = TWO_TASKS, result?: unknown, toolCallId = 'call-1') {
  return render(
    <I18nProvider configClient={null} initialLocale="en">
      <SessionViewProvider value={view()}>
        <DelegateTool args={args} result={result} toolCallId={toolCallId} />
      </SessionViewProvider>
    </I18nProvider>
  )
}

// A background fan-out whose children all finish, then the parent's completion
// turn prunes them from the live list.
function settleFanOut(delegationId: string, goals: readonly string[]) {
  goals.forEach((goal, index) => {
    const child = {
      delegation_id: delegationId,
      goal,
      subagent_id: `${delegationId}:${index}`,
      task_count: goals.length,
      task_index: index
    }

    upsertSubagent(SESSION, child, true, 'subagent.start')
    upsertSubagent(SESSION, { ...child, status: 'completed', summary: `done ${index}` }, true, 'subagent.complete')
  })
  pruneFinishedSessionSubagents(SESSION)
}

const progressLine = (container: HTMLElement) => container.querySelector('[data-slot="delegate-progress"]')?.textContent

/** Each task row's status, as the task list states it (`data-status`), in row order. */
const statuses = (container: HTMLElement) =>
  [...container.querySelectorAll('[data-slot="aui_work-task-status"]')].map(node => node.getAttribute('data-status'))

afterEach(() => {
  cleanup()
  clearSessionSubagents(SESSION)
  $subagentsBySession.set({})
  $settledSubagentsBySession.set({})
  $delegationOutcomesBySession.set({})
  $activeSessionId.set(null)
  vi.restoreAllMocks()
})

describe('delegate tasks', () => {
  it('lists the user’s goals with their status in words, never a tool name or child id', () => {
    const { container, getByText, getAllByText } = renderCard()

    expect(getByText("Tomorrow's events")).toBeTruthy()
    expect(getByText('Inbox reminders')).toBeTruthy()
    expect(getAllByText('Checking')).toHaveLength(2)
    expect(container.textContent).not.toContain('delegate-tool:call-1:0')
    expect(container.querySelectorAll('[data-slot="aui_work-task"]')).toHaveLength(2)
    // Each status is its own live region, so one task finishing does not re-read the list.
    expect(container.querySelectorAll('[role="status"][aria-live="polite"]')).toHaveLength(2)
  })

  it('keeps every row in place as tasks settle, changing only its status word', () => {
    const { container, getAllByText } = renderCard(TWO_TASKS, {
      results: [
        { duration_seconds: 56, status: 'ok', summary: 'Checked calendar connection' },
        { duration_seconds: 4, status: 'ok', summary: 'Checked inbox connection' }
      ]
    })

    expect(getAllByText('Complete')).toHaveLength(2)
    expect(container.querySelectorAll('[data-slot="aui_work-task"]')).toHaveLength(2)
  })

  it('shows a failed task as Failed in text, not colour alone', () => {
    const { getByText } = renderCard({ tasks: [{ goal: 'Sync notes' }] }, {
      results: [{ status: 'error', summary: 'Permission denied' }]
    })

    expect(getByText('Failed')).toBeTruthy()
  })

  it('expands a task to only its own activity, with the child’s own duration', () => {
    const { container, getByRole } = renderCard(TWO_TASKS, {
      results: [
        { duration_seconds: 56, status: 'ok', summary: 'Checked calendar connection' },
        { duration_seconds: 4, status: 'ok', summary: 'Checked inbox connection' }
      ]
    })

    expect(container.querySelector('[data-slot="aui_work-task-activity"]')).toBeNull()
    fireEvent.click(getByRole('button', { name: /Tomorrow's events/ }))

    const activity = container.querySelector('[data-slot="aui_work-task-activity"]')

    expect(activity?.textContent).toBe('Checked calendar connection · 56s')
    expect(container.textContent).not.toContain('Checked inbox connection')
    expect(getByRole('button', { name: /Tomorrow's events/ }).getAttribute('aria-expanded')).toBe('true')
  })

  it('shows a parked background dispatch as Dispatched, never Checking', () => {
    const { getByText, queryByText } = renderCard(
      { tasks: [{ goal: 'Check files' }] },
      { status: 'dispatched', tasks: [{ goal: 'Check files' }] }
    )

    expect(getByText('Dispatched')).toBeTruthy()
    expect(queryByText('Checking')).toBeNull()
  })

  it('opens a child session in a watch window when the child reports a session id', () => {
    const openSpy = vi.spyOn(windowsStore, 'openSessionInNewWindow').mockResolvedValue()
    upsertSubagent(
      SESSION,
      { child_session_id: 'child-sess-42', delegation_id: 'batch-watch', goal: 'Inspect logs', subagent_id: 'worker-42', task_index: 0 },
      true,
      'subagent.start'
    )

    const { getByRole } = renderCard(
      { tasks: [{ goal: 'Inspect logs' }] },
      { delegation_id: 'batch-watch', results: [{ status: 'ok', summary: '' }] }
    )

    fireEvent.click(getByRole('button', { name: 'Open Inspect logs in new window' }))
    expect(openSpy).toHaveBeenCalledWith('child-sess-42', { parentSessionId: null, watch: true })
  })
})

describe('delegate card after its children are pruned', () => {
  const goals = ['Audit the repo', 'Write notes']

  // An earlier call's finished children must not settle a later call that
  // shares its goals: neither one still being placed, nor one that was refused
  // (nothing ran for it, so it reads cancelled, never waiting).
  it('keeps a pruned call to its own card', () => {
    settleFanOut('deleg_old', goals)
    const tasks = { tasks: goals.map(goal => ({ goal })) }

    expect(
      progressLine(renderCard(tasks, { delegation_id: 'deleg_old', goals, status: 'dispatched' }, 'call-old').container)
    ).toBe('2 of 2 done')
    expect(progressLine(renderCard(tasks, undefined, 'call-new').container)).toBe('0 of 2 done · 2 running')
    expect(progressLine(renderCard(tasks, { error: 'delegation refused' }, 'call-refused').container)).toBe(
      '0 of 2 done · 2 cancelled'
    )
  })

  // A renderer reload loses every live child of a background fan-out; the
  // session's subagent.list outcomes settle exactly that call's tasks by index,
  // never another call's or another session's, and never with borrowed text.
  it('restores a finished background fan-out after a reload from its own outcomes only', () => {
    const tasks = { tasks: goals.map(goal => ({ goal })) }
    const dispatched = { delegation_id: 'deleg_bg', goals, status: 'dispatched' }
    recordDelegationOutcomes('another-session', [{ delegation_id: 'deleg_bg', task_index: 0, status: 'failed' }])
    recordDelegationOutcomes(SESSION, [
      { delegation_id: 'deleg_bg-1', task_index: 0, status: 'completed' },
      { delegation_id: 'deleg_bg-2', task_index: 1, status: 'timeout' },
      { delegation_id: 'deleg_other', task_index: 0, status: 'completed' }
    ])

    const card = renderCard(tasks, dispatched, 'call-bg')
    expect(progressLine(card.container)).toBe('2 of 2 done')
    expect(statuses(card.container).filter(status => status === 'failed')).toHaveLength(1)
    // Settled from outcomes alone: no task borrows activity text from another call.
    expect(card.container.querySelectorAll('[aria-expanded]')).toHaveLength(0)

    // A sibling call sharing the goals but not the id stays parked.
    const sibling = { ...dispatched, delegation_id: 'deleg_bg2' }
    expect(progressLine(renderCard(tasks, sibling, 'call-sibling').container)).toBe('0 of 2 done · 2 waiting')
  })

  it('lets a live child of the call win over a stale outcome', () => {
    recordDelegationOutcomes(SESSION, [{ delegation_id: 'deleg_live', task_index: 0, status: 'completed' }])
    upsertSubagent(
      SESSION,
      { delegation_id: 'deleg_live', goal: goals[0], status: 'running', subagent_id: 'live-0', task_index: 0 },
      true,
      'subagent.start'
    )

    const card = renderCard(
      { tasks: goals.map(goal => ({ goal })) },
      { delegation_id: 'deleg_live', goals, status: 'dispatched' },
      'call-live'
    )

    expect(progressLine(card.container)).toBe('0 of 2 done · 1 running · 1 waiting')
  })

  // The roster stops listing a finished queued child while a sibling of its
  // call still runs, so the store keeps that child queued; the durable store
  // already knows how it ended, and that terminal outcome wins.
  it('settles a queued child the roster omits from its terminal outcome', () => {
    const child = (index: number, status: string) => ({
      delegation_id: 'deleg_q',
      goal: goals[index],
      status,
      subagent_id: `q-${index}`,
      task_index: index
    })

    upsertSubagent(SESSION, child(0, 'running'), true, 'subagent.start')
    upsertSubagent(SESSION, child(1, 'queued'), true, 'subagent.start')
    reconcileSubagentSnapshot(SESSION, [child(0, 'running')])
    recordDelegationOutcomes(SESSION, [{ delegation_id: 'deleg_q', task_index: 1, status: 'completed' }])

    const card = renderCard(
      { tasks: goals.map(goal => ({ goal })) },
      { delegation_id: 'deleg_q', goals, status: 'dispatched' },
      'call-q'
    )

    expect(progressLine(card.container)).toBe('1 of 2 done · 1 running')
  })

  // 33 one-child background calls: the oldest must stay settled both after its
  // turn pruned it and after a reload (#171421), while the history stays a
  // bound of whole calls.
  it('keeps the oldest of many small background calls settled, by whole calls', () => {
    const calls = Array.from({ length: 33 }, (_call, index) => `deleg_one${index}`)
    calls.forEach(id => settleFanOut(id, ['Solo task']))
    recordDelegationOutcomes(
      SESSION,
      calls.map(id => ({ delegation_id: id, task_index: 0, status: 'completed' }))
    )
    const done = (id: string) =>
      renderCard(
        { tasks: [{ goal: 'Solo task' }] },
        { delegation_id: id, goals: ['Solo task'], status: 'dispatched' },
        `call-${id}`
      ).container.querySelectorAll('[data-slot="aui_work-task-status"][data-status="complete"]').length

    expect(done('deleg_one0')).toBe(1)
    $settledSubagentsBySession.set({})
    expect(done('deleg_one0')).toBe(1)

    // Past the bound the oldest whole call goes first, never part of one.
    const many = Array.from({ length: 600 }, (_call, index) => ({
      delegation_id: `deleg_many${index}`,
      task_index: 0,
      status: 'completed'
    }))
    recordDelegationOutcomes(SESSION, [...many, { delegation_id: 'deleg_last', task_index: 1, status: 'failed' }])
    recordDelegationOutcomes(SESSION, [{ delegation_id: 'deleg_last', task_index: 0, status: 'completed' }])
    const kept = $delegationOutcomesBySession.get()[SESSION] ?? []
    expect(kept.length).toBeGreaterThanOrEqual(500)
    expect(kept.length).toBeLessThanOrEqual(512)
    expect(kept.some(item => item.delegationId === 'deleg_one0')).toBe(false)
    expect(kept.filter(item => item.delegationId === 'deleg_last').length).toBe(2)
  })

  // A background handle lists the tasks its backend refused: no child ever runs
  // for them, so they settle from the handle and no other call's child (still
  // in the live list this turn) can be claimed for them by goal.
  it('settles refused tasks from the handle and never by another call’s child', () => {
    upsertSubagent(
      SESSION,
      { goal: 'Write notes', status: 'completed', subagent_id: 'other-0', task_index: 0 },
      true,
      'subagent.complete'
    )
    const tasks = { tasks: goals.map(goal => ({ goal })) }

    const handle = {
      delegation_id: 'deleg_part',
      goals,
      refused: [{ error: 'no route', status: 'error', task_index: 1 }],
      status: 'dispatched'
    }

    const part = renderCard(tasks, handle, 'call-part').container
    expect(progressLine(part)).toBe('1 of 2 done · 1 waiting')
    expect(statuses(part).filter(status => status === 'failed')).toHaveLength(1)
    fireEvent.click(within(part).getByRole('button', { name: /Write notes/ }))
    expect(part.querySelector('[data-slot="aui_work-task-activity"]')?.textContent).toBe('no route')
    expect(progressLine(renderCard(tasks, { error: 'Not continued: full' }, 'call-refused').container)).toBe(
      '0 of 2 done · 2 cancelled'
    )
  })

  it('keeps every outcome of a large fan-out, compactly', () => {
    const many = Array.from({ length: 501 }, (_goal, index) => `Item ${index}`)
    settleFanOut('deleg_big', many)

    const card = renderCard(
      { tasks: many.map(goal => ({ goal })) },
      { delegation_id: 'deleg_big', goals: many, status: 'dispatched' },
      'call-big'
    )

    expect(progressLine(card.container)).toBe('501 of 501 done')

    const settled = $settledSubagentsBySession.get()[SESSION] ?? []
    expect(settled.every(item => !('filesRead' in item) && item.stream.length <= 1)).toBe(true)
  })

  it('shows a pre-token fallback model in the inline row and its activity', () => {
    const child = {
      delegation_id: 'deleg_fallback',
      goal: 'Inspect logs',
      model: 'primary-model',
      status: 'running',
      subagent_id: 'sa-fallback',
      task_count: 1,
      task_index: 0
    }

    upsertSubagent(SESSION, child, true, 'subagent.start')
    const { container, getByRole } = renderCard(
      { tasks: [{ goal: 'Inspect logs' }] },
      { delegation_id: 'deleg_fallback', goals: ['Inspect logs'], status: 'dispatched' },
      'call-fallback'
    )

    expect(container.querySelector('[data-slot="aui_work-task-model"]')?.textContent).toBe('primary-model')
    expect(container.textContent).not.toContain('Search Files')

    act(() =>
      upsertSubagent(
        SESSION,
        {
          ...child,
          model: 'fallback-model',
          text: '⚡ fallback-model (fallback-provider)'
        },
        false,
        'subagent.progress'
      )
    )

    expect(container.querySelector('[data-slot="aui_work-task-model"]')?.textContent).toBe('fallback-model')
    fireEvent.click(getByRole('button', { name: /Inspect logs/ }))
    expect(container.querySelector('[data-slot="aui_work-task-activity"]')?.textContent).toContain(
      '⚡ fallback-model (fallback-provider)'
    )
  })

  it('bounds the inline activity to eight wrapped text lines', () => {
    upsertSubagent(
      SESSION,
      {
        delegation_id: 'deleg_wrap',
        goal: 'Read long output',
        status: 'running',
        subagent_id: 'sa-wrap',
        task_count: 1,
        task_index: 0
      },
      true,
      'subagent.start'
    )
    const longLine = `prefix ${'wrapped-activity '.repeat(10)}suffix`
    act(() =>
      upsertSubagent(
        SESSION,
        { text: longLine, status: 'running', subagent_id: 'sa-wrap', task_count: 1, task_index: 0 },
        false,
        'subagent.progress'
      )
    )

    const { container, getByRole } = renderCard(
      { tasks: [{ goal: 'Read long output' }] },
      { delegation_id: 'deleg_wrap', goals: ['Read long output'], status: 'dispatched' },
      'call-wrap'
    )

    fireEvent.click(getByRole('button', { name: /Read long output/ }))
    const activity = container.querySelector<HTMLElement>('[data-slot="aui_work-task-activity"]')
    const line = activity?.querySelector('p')

    expect(activity?.className).toContain('max-h-[calc(8*var(--conversation-line-height))]')
    expect(activity?.className).toContain('overflow-y-auto')
    expect(line?.className).toContain('whitespace-pre-wrap')
    expect(line?.className).toContain('break-words')
    expect(line?.textContent).toContain('suffix')
  })

  it('pauses following while the reader is scrolled up', () => {
    const child = {
      delegation_id: 'deleg_pause',
      goal: 'Pause activity',
      status: 'running',
      subagent_id: 'sa-pause',
      task_count: 1,
      task_index: 0
    }

    upsertSubagent(SESSION, child, true, 'subagent.start')
    act(() =>
      upsertSubagent(SESSION, { ...child, text: 'first line' }, false, 'subagent.progress')
    )
    const { container, getByRole } = renderCard(
      { tasks: [{ goal: 'Pause activity' }] },
      { delegation_id: 'deleg_pause', goals: ['Pause activity'], status: 'dispatched' },
      'call-pause'
    )

    fireEvent.click(getByRole('button', { name: /Pause activity/ }))
    const activity = container.querySelector<HTMLElement>('[data-slot="aui_work-task-activity"]')!
    let scrollHeight = 400
    Object.defineProperties(activity, {
      clientHeight: { configurable: true, value: 128 },
      scrollHeight: { configurable: true, get: () => scrollHeight }
    })

    activity.scrollTop = 24
    fireEvent.scroll(activity)
    expect(activity.dataset.following).toBe('false')

    scrollHeight = 480
    act(() =>
      upsertSubagent(SESSION, { ...child, text: 'while paused' }, false, 'subagent.progress')
    )

    expect(activity.textContent).toContain('while paused')
    expect(activity.scrollTop).toBe(24)
  })

  it('resumes following when the reader returns to the bottom', () => {
    const child = {
      delegation_id: 'deleg_resume',
      goal: 'Resume activity',
      status: 'running',
      subagent_id: 'sa-resume',
      task_count: 1,
      task_index: 0
    }

    upsertSubagent(SESSION, child, true, 'subagent.start')
    act(() =>
      upsertSubagent(SESSION, { ...child, text: 'first line' }, false, 'subagent.progress')
    )
    const { container, getByRole } = renderCard(
      { tasks: [{ goal: 'Resume activity' }] },
      { delegation_id: 'deleg_resume', goals: ['Resume activity'], status: 'dispatched' },
      'call-resume'
    )

    fireEvent.click(getByRole('button', { name: /Resume activity/ }))
    const activity = container.querySelector<HTMLElement>('[data-slot="aui_work-task-activity"]')!
    let scrollHeight = 400
    Object.defineProperties(activity, {
      clientHeight: { configurable: true, value: 128 },
      scrollHeight: { configurable: true, get: () => scrollHeight }
    })

    activity.scrollTop = 24
    fireEvent.scroll(activity)
    expect(activity.dataset.following).toBe('false')

    activity.scrollTop = scrollHeight - 128
    fireEvent.scroll(activity)
    expect(activity.dataset.following).toBe('true')

    scrollHeight = 480
    act(() =>
      upsertSubagent(SESSION, { ...child, text: 'after returning' }, false, 'subagent.progress')
    )

    expect(activity.textContent).toContain('after returning')
    expect(activity.scrollTop).toBe(480)
  })
})

// A fan-out where only some children have started.
// The waiting ones must read Queued, never Checking, and a child's start time
// is when it started, not when it was queued.
describe('delegate card with waiting children', () => {
  it('marks only running children live and stamps their start when they start', () => {
    vi.useFakeTimers({ now: 1_000_000 })

    try {
      const goals = ['First', 'Second', 'Third']
      const child = (index: number) => ({
        delegation_id: 'deleg_q',
        goal: goals[index],
        subagent_id: `deleg_q:${index}`,
        task_count: 3,
        task_index: index
      })

      goals.forEach((_goal, index) =>
        upsertSubagent(SESSION, { ...child(index), status: 'queued' }, true, 'subagent.spawn_requested')
      )
      upsertSubagent(SESSION, { ...child(0), status: 'running' }, true, 'subagent.start')

      const { container } = renderCard(
        { tasks: goals.map(goal => ({ goal })) },
        { delegation_id: 'deleg_q', goals, status: 'dispatched' },
        'call-q'
      )

      expect(progressLine(container)).toBe('0 of 3 done · 1 running · 2 waiting')
      expect(statuses(container)).toEqual(['checking', 'queued', 'queued'])
      expect(container.textContent).toContain('Queued')

      act(() => {
        vi.setSystemTime(1_009_000)
        upsertSubagent(SESSION, { ...child(1), status: 'running' }, true, 'subagent.start')
      })

      expect(statuses(container)).toEqual(['checking', 'checking', 'queued'])
      // The second child waited 9 s; its start time is when it started, not when it was queued.
      expect($subagentsBySession.get()[SESSION]?.[1]?.startedAt).toBe(1_009_000)
    } finally {
      vi.useRealTimers()
    }
  })
  it('leaves a finished card alone while another call of the session reports progress', () => {
    const goals = Array.from({ length: 20 }, (_, index) => `Task ${index}`)
    const start = (goal: string, index: number, delegation: string) => ({
      delegation_id: delegation,
      goal,
      subagent_id: `${delegation}:${index}`,
      task_count: goals.length,
      task_index: index
    })

    settleFanOut('del-done', ['Old one', 'Old two'])
    goals.forEach((goal, index) => upsertSubagent(SESSION, start(goal, index, 'del-live'), true, 'subagent.start'))

    const commits = { done: 0, live: 0 }
    const count = (id: string) => void (commits[id as keyof typeof commits] += 1)

    const { container } = render(
      <I18nProvider configClient={null} initialLocale="en">
        <SessionViewProvider value={view()}>
          <Profiler id="done" onRender={count}>
            <DelegateTool
              args={{ tasks: [{ goal: 'Old one' }, { goal: 'Old two' }] }}
              result={JSON.stringify({ delegation_id: 'del-done', status: 'dispatched' })}
              toolCallId="call-done"
            />
          </Profiler>
          <Profiler id="live" onRender={count}>
            <DelegateTool
              args={{ tasks: goals.map(goal => ({ goal })) }}
              result={JSON.stringify({ delegation_id: 'del-live', status: 'dispatched' })}
              toolCallId="call-live"
            />
          </Profiler>
        </SessionViewProvider>
      </I18nProvider>
    )

    expect(statuses(container).slice(0, 2)).toEqual(['complete', 'complete'])
    commits.done = 0
    commits.live = 0

    act(() => upsertSubagent(SESSION, { ...start(goals[3], 3, 'del-live'), status: 'completed' }, true, 'subagent.complete'))

    expect(statuses(container)[2 + 3]).toBe('complete')
    expect(commits).toEqual({ done: 0, live: 1 })

    // A write that only concerns another session renders neither.
    act(() => upsertSubagent('another-session', start('Elsewhere', 0, 'del-x'), true, 'subagent.start'))
    expect(commits).toEqual({ done: 0, live: 1 })
  })
})
