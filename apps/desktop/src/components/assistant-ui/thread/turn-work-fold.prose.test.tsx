import type { ThreadMessage } from '@assistant-ui/react'
import { cleanup, fireEvent, render, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { $activeSessionId } from '@/store/session'
import { clearSessionSubagents, pruneFinishedSessionSubagents, upsertSubagent } from '@/store/subagents'
import { $toolDisclosureStates, setToolViewMode } from '@/store/tool-view'

import { stubThreadEnvironment, stubThreadViewportSize, ThreadRuntime, userMessage } from '../test-utils'
import { Thread } from '../thread'

stubThreadEnvironment()
stubThreadViewportSize()

const REPORT = 'Here is what the dataset holds so far: 18 shards, six columns.'
const CLOSER = 'Downloaded and verified.'

const thought = { type: 'reasoning', text: 'Check the shard count.' }
const call = {
  type: 'tool-call' as const,
  toolCallId: 'poll-1',
  toolName: 'terminal',
  args: { command: 'ls data/' },
  argsText: JSON.stringify({ command: 'ls data/' }),
  result: { exit_code: 0, stdout: 'shard-18.parquet' }
}

const text = (value: string) => ({ type: 'text' as const, text: value })

function settled(id: string, content: unknown[]): ThreadMessage {
  return {
    id,
    role: 'assistant',
    content,
    status: { type: 'complete', reason: 'stop' },
    createdAt: new Date('2026-12-01T00:00:00.000Z'),
    metadata: { unstable_state: null, unstable_annotations: [], unstable_data: [], steps: [], custom: {} }
  } as unknown as ThreadMessage
}

const summary = (container: HTMLElement) => container.querySelector<HTMLElement>('[data-slot="aui_turn-work-summary"]')

beforeEach(() => {
  $activeSessionId.set('sess-prose-fold')
  $toolDisclosureStates.set({})
  setToolViewMode('product')
})

afterEach(() => {
  cleanup()
  clearSessionSubagents('sess-prose-fold')
  $activeSessionId.set(null)
})

describe('a settled turn folds its steps and notes, never its final message', () => {
  it('keeps the user’s typed directory answer visible while other work folds', async () => {
    const said = 'Use the local files instead.'
    const directory = {
      ...call,
      toolCallId: 'directory',
      toolName: 'manage_connections',
      args: { action: 'display' },
      argsText: JSON.stringify({ action: 'display' }),
      result: JSON.stringify({ newly_connected: [], said })
    }
    const { container, getByText } = render(
      <ThreadRuntime messages={[userMessage(), settled('a-1', [directory, call, text(CLOSER)])]}>
        <Thread />
      </ThreadRuntime>
    )

    await waitFor(() => expect(summary(container)).not.toBeNull())
    expect(getByText(said)).toBeTruthy()
    expect(getByText(CLOSER)).toBeTruthy()
  })

  it.each([
    ['one bubble', [settled('a-1', [text(REPORT), thought, call, text(CLOSER)])]],
    [
      'report and call in one bubble, closer in the next',
      [settled('a-1', [text(REPORT), thought, call]), settled('a-2', [text(CLOSER)])]
    ],
    [
      'report, call and closer each in their own bubble',
      [settled('a-1', [text(REPORT)]), settled('a-2', [thought, call]), settled('a-3', [text(CLOSER)])]
    ]
  ])('folds a report written before the last call, and opens onto it (%s)', async (_shape, messages) => {
    const { container, getAllByText, queryAllByRole, queryAllByText } = render(
      <ThreadRuntime messages={[userMessage(), ...messages]}>
        <Thread />
      </ThreadRuntime>
    )

    await waitFor(() => expect(summary(container)).not.toBeNull())
    const checkFold = (open: boolean) => {
      expect(container.querySelectorAll('[data-tool-row]')).toHaveLength(open ? 1 : 0)
      expect(queryAllByRole('button', { name: /thought/i })).toHaveLength(open ? 1 : 0)
      expect(queryAllByText(REPORT)).toHaveLength(open ? 1 : 0)
      expect(getAllByText(CLOSER)).toHaveLength(1)
    }
    const toggle = () => within(summary(container)!).getByRole('button')
    checkFold(false)
    fireEvent.click(toggle())
    checkFold(true)
    fireEvent.click(toggle())
    checkFold(false)
    // Only a bubble of nothing but folded work is hidden whole (styles.css), never one holding the final message.
    const hiddenWhole = [...container.querySelectorAll('[data-slot="aui_work-folded-message"]')]
    expect(hiddenWhole.filter(mark => mark.closest('[data-message-id]')?.textContent?.includes(CLOSER))).toHaveLength(0)
  })
})

describe('a settled turn that closes with less than its full answer', () => {
  const FIRST = `Earlier findings. ${'Every shard was opened and counted. '.repeat(25)}`.trim()
  const ANSWER = `Full answer. ${'The dataset is complete and ready to train on. '.repeat(20)}`.trim()
  const LINKED = `Reading [the log](https://example.com/${'signed'.repeat(150)}) next.`
  const step = (id: string) => ({ ...call, toolCallId: id })

  // Live, a turn spans several bubbles; a reload reads it back as one.
  const shapes = (...parts: { type: string }[]) => [
    [settled('a-1', parts)],
    parts.map((part, index) => settled(`a-${index}`, [part]))
  ]

  const inView = async (messages: ThreadMessage[], texts: string[]) => {
    const { container, unmount } = render(
      <ThreadRuntime messages={[userMessage(), ...messages]}>
        <Thread />
      </ThreadRuntime>
    )

    await waitFor(() => expect(summary(container)).not.toBeNull())
    const page = container.textContent ?? ''
    unmount()

    return texts.map(value => page.includes(value.replace(/\]\(.*?\)|\[/g, '')))
  }

  it('keeps that answer in view, and only the last one', async () => {
    const parts = [text(FIRST), step('one'), text(ANSWER), step('two'), text(LINKED), step('three'), text(CLOSER)]

    for (const messages of shapes(...parts)) {
      expect(await inView(messages, [FIRST, ANSWER, LINKED, CLOSER])).toEqual([false, true, false, true])
    }
  })

  it('folds a long note when the final message says more', async () => {
    for (const messages of shapes(text(FIRST), step('one'), text(`${ANSWER} ${ANSWER}`))) {
      expect(await inView(messages, [FIRST, ANSWER])).toEqual([false, true])
    }
  })
})

describe('a settled delegation', () => {
  it('keeps the matching child tool preview when the summary takes over', async () => {
    const goal = 'Check files'
    const child = { subagent_id: 'worker', delegation_id: 'batch', goal, task_index: 0 }
    upsertSubagent('sess-prose-fold', { ...child, tool_name: 'terminal', tool_preview: 'ls data/' }, true, 'subagent.tool')
    upsertSubagent('sess-prose-fold', { ...child, status: 'completed' }, false, 'subagent.complete')
    const delegate = {
      ...call,
      toolName: 'delegate_task',
      args: { goal },
      argsText: JSON.stringify({ goal }),
      result: { delegation_id: 'batch', results: [{ status: 'ok', summary: 'Files checked' }] }
    }
    const { container, findByRole } = render(
      <ThreadRuntime messages={[userMessage(), settled('a-1', [delegate, text(CLOSER)])]}>
        <Thread />
      </ThreadRuntime>
    )

    fireEvent.click(await findByRole('button', { name: /1 task complete/ }))
    fireEvent.click(await findByRole('button', { name: /Check files/ }))
    expect(container.querySelector('[data-slot="aui_work-task-activity"]')?.textContent).toContain('ls data/')
  })

  it('keeps its helpers and lines after the next turn prunes finished agents', async () => {
    const goal = 'Check files'
    const child = { subagent_id: 'worker', delegation_id: 'batch', goal, task_index: 0 }
    const helper = { subagent_id: 'helper', parent_id: 'worker', delegation_id: 'inner', goal: 'Read docs', task_index: 0 }
    upsertSubagent('sess-prose-fold', child, true, 'subagent.start')
    upsertSubagent('sess-prose-fold', helper, true, 'subagent.start')
    upsertSubagent('sess-prose-fold', { ...helper, status: 'completed', summary: 'Nothing new' }, false, 'subagent.complete')
    upsertSubagent('sess-prose-fold', { ...child, status: 'completed' }, false, 'subagent.complete')
    pruneFinishedSessionSubagents('sess-prose-fold')
    const delegate = {
      ...call,
      toolName: 'delegate_task',
      args: { goal },
      argsText: JSON.stringify({ goal }),
      // The notice comes after the answer; the row still says the answer.
      result: { delegation_id: 'batch', results: [{ missed_steer: 'stop', status: 'ok', summary: 'Files checked' }] }
    }
    const { container, findByRole } = render(
      <ThreadRuntime messages={[userMessage(), settled('a-1', [delegate, text(CLOSER)])]}>
        <Thread />
      </ThreadRuntime>
    )

    fireEvent.click(await findByRole('button', { name: /1 task complete/ }))
    const details = [...container.querySelectorAll('[data-slot="aui_work-task-detail"]')].map(node => node.textContent)
    expect(details).toEqual(['Files checked', 'Nothing new'])
    expect(container.querySelector('[data-traced]')).not.toBeNull()
  })

  it('leaves a background fan-out in view when the turn ends', async () => {
    const delegate = {
      ...call,
      toolCallId: 'background-1',
      toolName: 'delegate_task',
      args: { goal: 'Check files' },
      argsText: JSON.stringify({ goal: 'Check files' }),
      result: { delegation_id: 'background', goals: ['Check files'], status: 'dispatched' }
    }
    const { container } = render(
      <ThreadRuntime messages={[userMessage(), settled('a-1', [call, delegate, text(CLOSER)])]}>
        <Thread />
      </ThreadRuntime>
    )

    await waitFor(() => expect(summary(container)).not.toBeNull())
    expect(container.querySelectorAll('[data-delegate-card]')).toHaveLength(1)
  })

  it('summarizes a skipped connection offer as Skipped instead of Could not connect', async () => {
    const skipped = {
      type: 'tool-call' as const,
      toolCallId: 'conn-skip-1',
      toolName: 'manage_connections',
      args: { action: 'connect', targets: ['gmail'] },
      argsText: JSON.stringify({ action: 'connect', targets: ['gmail'] }),
      result: { targets: [{ name: 'gmail', state: 'skipped' }] }
    }
    const { findByRole } = render(
      <ThreadRuntime messages={[userMessage(), settled('a-1', [skipped, text('Okay, skipped.')])]}>
        <Thread />
      </ThreadRuntime>
    )

    expect((await findByRole('button', { name: /Skipped Gmail/ })).textContent).not.toContain('Could not connect')
  })

  it('folds two finished tasks into one line, then restores their names and activity', async () => {
    const delegate = {
      type: 'tool-call' as const,
      toolCallId: 'delegate-1',
      toolName: 'delegate_task',
      args: { tasks: [{ goal: "Tomorrow's events" }, { goal: 'Inbox reminders' }] },
      argsText: JSON.stringify({ tasks: [{ goal: "Tomorrow's events" }, { goal: 'Inbox reminders' }] }),
      result: {
        results: [
          { duration_seconds: 56, status: 'ok', summary: 'Checked calendar connection' },
          { duration_seconds: 4, status: 'ok', summary: 'Checked inbox connection' }
        ]
      }
    }
    const { container, findByRole } = render(
      <ThreadRuntime messages={[userMessage(), settled('a-1', [delegate, text('Both done.')])]}>
        <Thread />
      </ThreadRuntime>
    )

    const toggle = await findByRole('button', { name: /2 tasks complete/ })

    expect(container.textContent).toContain('Both done.')
    expect(container.querySelector('[data-delegate-card]')).toBeNull()
    fireEvent.click(toggle)
    expect(await findByRole('button', { name: /Tomorrow's events/ })).toBeTruthy()
    fireEvent.click(await findByRole('button', { name: /Tomorrow's events/ }))
    expect(container.textContent).toContain('Checked calendar connection · 56s')
    // The reply stays on screen through both opens.
    expect(container.textContent).toContain('Both done.')
    // The original delegate card never doubles the task list.
    expect(container.querySelector('[data-delegate-card]')).toBeNull()
  })
})
