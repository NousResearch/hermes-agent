import { cleanup, render } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { type SessionView, SessionViewProvider } from '@/app/chat/session-view'
import { I18nProvider } from '@/i18n/context'
import type { ChatMessage } from '@/lib/chat-messages'
import { $activeSessionId } from '@/store/session'
import {
  $subagentsBySession,
  clearSessionSubagents,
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

  it('reports what a stopped child did once it settles, without implying a rollback', () => {
    $activeSessionId.set(SESSION)
    upsertSubagent(SESSION, { goal: GOAL, status: 'running', subagent_id: 'sa-2', stop_requested_at: 5 })
    upsertSubagent(
      SESSION,
      { goal: GOAL, status: 'interrupted', subagent_id: 'sa-2', stop_receipt: { finished: 1, skipped: 1, unknown: 2 } },
      false,
      'subagent.complete'
    )

    const { container } = renderCard()
    expect(text(container, 'delegate-stop-note')).toBeUndefined()
    expect(text(container, 'delegate-stop-receipt')).toBe(
      'Stopped — finished: 1, not started: 1, outcome unknown: 2. Nothing was undone.'
    )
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
