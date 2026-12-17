import { act, cleanup, render } from '@testing-library/react'
import { atom } from 'nanostores'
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

import { DelegateTool } from './delegate'

const SESSION = 'sess-delegate-test'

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

function renderCard(
  args: unknown = { tasks: [{ goal: 'Inspect the delegate card' }] },
  result?: unknown,
  toolCallId = 'call-1'
) {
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

afterEach(() => {
  cleanup()
  clearSessionSubagents(SESSION)
  $subagentsBySession.set({})
  $settledSubagentsBySession.set({})
  $delegationOutcomesBySession.set({})
  $activeSessionId.set(null)
})

describe('delegate card fade', () => {
  // Scaffold opacity opens a stacking context. The activity ticker is a
  // transformed reel clipped to one line; when the mark sat on the wrapper
  // around both, the reel's clip degraded and every old activity line painted
  // through the current one (#105579). The mark belongs on the goal row; the
  // ticker stays outside it.
  it('does not put the activity ticker inside a scaffold fade', () => {
    $activeSessionId.set(SESSION)
    upsertSubagent(
      SESSION,
      {
        goal: 'Inspect the delegate card',
        status: 'running',
        subagent_id: 'delegate-tool:call-1:0',
        task_index: 0,
        text: 'Thinking about the card'
      },
      true,
      'subagent.thinking'
    )
    upsertSubagent(
      SESSION,
      {
        subagent_id: 'delegate-tool:call-1:0',
        task_index: 0,
        tool_name: 'terminal',
        tool_preview: 'git status'
      },
      false,
      'subagent.tool'
    )

    const { container } = renderCard()
    const ticker = container.querySelector('[data-tool-ticker]')
    const marked = container.querySelector('[data-conversation-scaffold]')

    expect(ticker).not.toBeNull()
    expect(marked).not.toBeNull()
    expect(ticker?.closest('[data-conversation-scaffold]')).toBeNull()
    // The card wrapper itself carries no mark — the fade is per surface, never
    // on a container (styles.css invariant).
    expect(container.querySelector('[data-delegate-card]')?.hasAttribute('data-conversation-scaffold')).toBe(false)
  })

  it('constrains the delegate card, row grid, and live ticker to a single column track', () => {
    $activeSessionId.set(SESSION)
    upsertSubagent(
      SESSION,
      {
        goal: 'Inspect the delegate card',
        status: 'running',
        subagent_id: 'delegate-tool:call-1:0',
        task_index: 0,
        text: 'Running checks'
      },
      true,
      'subagent.thinking'
    )

    const { container } = renderCard()
    const card = container.querySelector('[data-delegate-card]')
    const row = card?.firstElementChild
    const ticker = container.querySelector('[data-tool-ticker]')

    expect(card?.classList.contains('grid-cols-1')).toBe(true)
    expect(row?.classList.contains('grid-cols-1')).toBe(true)
    expect(ticker?.classList.contains('min-w-0')).toBe(true)
  })
})

// HADESK-597: the sweeping highlight on the activity line competed with the
// spinner beside the command that is actually running, and a second looping
// spinner on the card made several rows compete for the eye at once.
describe('delegate card animation budget', () => {
  it('keeps the live activity line steady and holds the status glyph still', () => {
    $activeSessionId.set(SESSION)
    upsertSubagent(
      SESSION,
      {
        goal: 'Inspect the delegate card',
        status: 'running',
        subagent_id: 'delegate-tool:call-1:0',
        task_index: 0,
        text: 'Running checks'
      },
      true,
      'subagent.thinking'
    )

    const { container } = renderCard()

    // The activity text reports progress by changing, not by sweeping.
    expect(container.querySelector('.shimmer')).toBeNull()
    expect(container.querySelector('[data-tool-ticker]')?.textContent).toBe('Running checks')
    // No looping glyph: the running command owns the only spinner on screen.
    expect(container.querySelector('.glyph-spinner')).toBeNull()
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
    expect(card.container.querySelectorAll('[aria-label="Error"]').length).toBe(1)
    expect(card.container.querySelector('[data-tool-ticker]')).toBeNull()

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
      ).container.querySelectorAll('[aria-label="Done"]').length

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
    expect(part.querySelectorAll('[aria-label="Error"]').length).toBe(1)
    expect(part.querySelector('[data-tool-ticker]')?.textContent).toBe('no route')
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
})

// A fan-out wider than its running window: only the admitted children run.
// The waiting ones must not draw the running mark or a ticking timer, and a
// child's timer counts from when it started, not from when it was queued.
describe('delegate card with waiting children', () => {
  it('marks only running children live and times them from their start', () => {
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

      const marks = () => [...container.querySelectorAll('[aria-label]')].map(node => node.getAttribute('aria-label'))
      const timers = () => [...container.querySelectorAll('[data-slot="activity-timer"]')].map(node => node.textContent)

      expect(progressLine(container)).toBe('0 of 3 done · 1 running · 2 waiting')
      expect(marks()).toEqual(['Running', 'Queued', 'Queued'])
      expect(timers()).toHaveLength(1)

      act(() => {
        vi.setSystemTime(1_009_000)
        upsertSubagent(SESSION, { ...child(1), status: 'running' }, true, 'subagent.start')
      })

      expect(marks()).toEqual(['Running', 'Running', 'Queued'])
      // The second child waited 9 s; its timer starts at its start.
      expect(timers()[1]).toBe('0s')
      expect($subagentsBySession.get()[SESSION]?.[1]?.startedAt).toBe(1_009_000)
    } finally {
      vi.useRealTimers()
    }
  })
})
