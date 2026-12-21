import type { ThreadMessage } from '@assistant-ui/react'
import { cleanup, fireEvent, render, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { $activeSessionId } from '@/store/session'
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

const summary = (container: HTMLElement) => container.querySelector('[data-slot="aui_turn-work-summary"]')

beforeEach(() => {
  $activeSessionId.set('sess-prose-fold')
  $toolDisclosureStates.set({})
  setToolViewMode('product')
})

afterEach(() => {
  cleanup()
  $activeSessionId.set(null)
})

describe('a settled turn folds its steps, never its prose', () => {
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
  ])('keeps a report written before the last call in view (%s)', async (_shape, messages) => {
    const { container, getAllByText, getByRole, queryAllByRole } = render(
      <ThreadRuntime messages={[userMessage(), ...messages]}>
        <Thread />
      </ThreadRuntime>
    )

    await waitFor(() => expect(summary(container)).not.toBeNull())
    const checkFold = (open: boolean) => {
      expect(container.querySelectorAll('[data-tool-row]')).toHaveLength(open ? 1 : 0)
      expect(queryAllByRole('button', { name: /thought/i })).toHaveLength(open ? 1 : 0)
      expect(getAllByText(REPORT)).toHaveLength(1)
      expect(getAllByText(CLOSER)).toHaveLength(1)
    }
    checkFold(false)
    fireEvent.click(getByRole('button', { name: /worked/i, expanded: false }))
    checkFold(true)
    fireEvent.click(getByRole('button', { name: /worked/i, expanded: true }))
    checkFold(false)
    // Only a bubble of nothing but folded work is hidden whole (styles.css), never one holding prose.
    const hiddenWhole = [...container.querySelectorAll('[data-slot="aui_work-folded-message"]')]
    expect(hiddenWhole.filter(mark => mark.closest('[data-message-id]')?.textContent?.includes(REPORT))).toHaveLength(0)
  })
})
