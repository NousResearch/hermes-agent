import { cleanup, fireEvent, render } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { type SessionView, SessionViewProvider } from '@/app/chat/session-view'
import { I18nProvider } from '@/i18n/context'
import type { ChatMessage } from '@/lib/chat-messages'
import { clearSessionSubagents, upsertSubagent } from '@/store/subagents'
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

function renderCard(args: unknown = TWO_TASKS, result?: unknown) {
  return render(
    <I18nProvider configClient={null} initialLocale="en">
      <SessionViewProvider value={view()}>
        <DelegateTool args={args} result={result} toolCallId="call-1" />
      </SessionViewProvider>
    </I18nProvider>
  )
}

afterEach(() => {
  cleanup()
  clearSessionSubagents(SESSION)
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
    const { getByText } = renderCard(
      { tasks: [{ goal: 'Sync notes' }] },
      {
        results: [{ status: 'error', summary: 'Permission denied' }]
      }
    )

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
      {
        child_session_id: 'child-sess-42',
        delegation_id: 'batch-watch',
        goal: 'Inspect logs',
        subagent_id: 'worker-42',
        task_index: 0
      },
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
