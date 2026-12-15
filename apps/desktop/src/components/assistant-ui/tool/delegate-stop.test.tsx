import { cleanup, render } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { type SessionView, SessionViewProvider } from '@/app/chat/session-view'
import { I18nProvider } from '@/i18n/context'
import type { ChatMessage } from '@/lib/chat-messages'
import { $activeSessionId } from '@/store/session'
import {
  $subagentsBySession,
  activeSubagentCount,
  clearSessionSubagents,
  pruneFinishedSessionSubagents,
  reconcileSubagentSnapshot,
  upsertSubagent
} from '@/store/subagents'

import { DelegateTool } from './delegate'

const SESSION = 'sess-delegate-stop'
const GOAL = 'Write the three report files'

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

function renderCard(result?: unknown) {
  return render(
    <I18nProvider configClient={null} initialLocale="en">
      <SessionViewProvider value={view()}>
        <DelegateTool args={{ tasks: [{ goal: GOAL }] }} result={result} toolCallId="call-stop" />
      </SessionViewProvider>
    </I18nProvider>
  )
}

const text = (container: HTMLElement, slot: string) => container.querySelector(`[data-slot="${slot}"]`)?.textContent

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  clearSessionSubagents(SESSION)
  $subagentsBySession.set({})
  $activeSessionId.set(null)
})

describe('delegate card after a stop', () => {
  it('says a live child is still stopping, and calls it overdue once its step outlives the stop', () => {
    vi.useFakeTimers({ now: 1_000_000 })
    $activeSessionId.set(SESSION)
    reconcileSubagentSnapshot(SESSION, [
      { goal: GOAL, status: 'running', subagent_id: 'sa-1', started_at: 990, stop_requested_at: 995 }
    ])

    const first = renderCard()
    expect(text(first.container, 'delegate-stop-note')).toBe('Stopping — waiting for its current step to exit')
    first.unmount()

    vi.setSystemTime(1_000_000 + 40_000)
    const later = renderCard()
    expect(text(later.container, 'delegate-stop-note')).toBe(
      'Still stopping after 45s: its current step has not exited'
    )
  })

  it('reports what a stopped child did once it settles, naming the calls behind each count, without a rollback claim', () => {
    $activeSessionId.set(SESSION)
    upsertSubagent(SESSION, { goal: GOAL, status: 'running', subagent_id: 'sa-2', stop_requested_at: 5 })
    upsertSubagent(
      SESSION,
      {
        goal: GOAL,
        status: 'interrupted',
        stop_receipt: {
          calls: [
            { call_id: 'c1', outcome: 'succeeded', target: 'a.txt', tool: 'write_file' },
            { call_id: 'c0', outcome: 'failed', target: 'ro.txt', tool: 'write_file' },
            { call_id: 'c2', outcome: 'unknown', target: 'b.txt', tool: 'write_file' },
            { call_id: 'c3', outcome: 'skipped', tool: 'write_file' },
            { call_id: 'c4', outcome: 'unknown', tool: 'terminal' }
          ],
          failed: 1,
          skipped: 1,
          succeeded: 1,
          unknown: 2
        },
        subagent_id: 'sa-2'
      },
      false,
      'subagent.complete'
    )

    const { container } = renderCard()
    expect(text(container, 'delegate-stop-note')).toBeUndefined()
    expect(text(container, 'delegate-stop-receipt')).toBe(
      'Stopped — succeeded: 1, failed: 1, not started: 1, outcome unknown: 2. Nothing was undone.' +
        'Succeeded: write_file (a.txt)' +
        'Failed: write_file (ro.txt)' +
        'Unknown: write_file (b.txt), terminal' +
        'Not started: write_file'
    )
    expect(container.textContent).not.toMatch(/retry|rerun|undo it/i)
  })

  it('keeps a settled child "still stopping" while its worker lives, then closes it without a second completion', () => {
    vi.useFakeTimers({ now: 1_000_000 })
    $activeSessionId.set(SESSION)
    upsertSubagent(SESSION, { goal: GOAL, status: 'running', subagent_id: 'sa-3', stop_requested_at: 960 })
    upsertSubagent(
      SESSION,
      {
        goal: GOAL,
        status: 'interrupted',
        cleanup: 'pending',
        stop_receipt: { failed: 0, skipped: 0, succeeded: 0, unknown: 1 },
        subagent_id: 'sa-3'
      },
      false,
      'subagent.complete'
    )
    // A new turn prunes finished rows before any roster poll ran: the completion itself said the step
    // that ignored the stop has not exited, so the row stays, and it still counts as running work.
    pruneFinishedSessionSubagents(SESSION)
    expect($subagentsBySession.get()[SESSION]?.[0]).toMatchObject({ cleanupPending: true, status: 'interrupted' })
    expect(activeSubagentCount($subagentsBySession.get()[SESSION] ?? [])).toBe(1)
    // A poll read before the worker's cleanup stamped the record lists it without `cleanup`: still pending.
    reconcileSubagentSnapshot(SESSION, [{ goal: GOAL, status: 'running', subagent_id: 'sa-3' }])
    expect($subagentsBySession.get()[SESSION]?.[0]).toMatchObject({ cleanupPending: true, status: 'interrupted' })
    expect(activeSubagentCount($subagentsBySession.get()[SESSION] ?? [])).toBe(1)
    // The roster still lists it on the next poll.
    reconcileSubagentSnapshot(SESSION, [
      { cleanup: 'pending', goal: GOAL, status: 'running', subagent_id: 'sa-3', stop_requested_at: 960 }
    ])
    expect($subagentsBySession.get()[SESSION]?.[0]).toMatchObject({ cleanupPending: true, status: 'interrupted' })

    const pending = renderCard()
    expect(text(pending.container, 'delegate-stop-note')).toBe(
      'Still stopping after 40s: its current step has not exited'
    )
    pending.unmount()

    // The worker exits: its record leaves the roster. Same row, same status, no new completion row.
    reconcileSubagentSnapshot(SESSION, [])
    const rows = $subagentsBySession.get()[SESSION] ?? []
    expect(rows).toHaveLength(1)
    expect(rows[0]).toMatchObject({ cleanupPending: false, status: 'interrupted' })
    expect(activeSubagentCount(rows)).toBe(0)
    expect(text(renderCard().container, 'delegate-stop-note')).toBeUndefined()
  })

  it('tells a reloaded transcript that an abandoned step may still finish on its own', () => {
    const result = JSON.stringify({
      results: [{ cleanup: 'pending', error: 'Parent agent interrupted', status: 'interrupted', task_index: 0 }]
    })

    const { container } = renderCard(result)
    expect(text(container, 'delegate-stop-receipt')).toBe(
      'Stopped before its current step exited; that step may still finish on its own'
    )
  })
})
