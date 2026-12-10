import type { ThreadMessage } from '@assistant-ui/react'
import { cleanup, fireEvent, render, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { toChatMessages } from '@/lib/chat-messages'
import { toRuntimeMessage } from '@/lib/chat-runtime'
import { setShowToolActivityFromConfig } from '@/store/tool-activity'
import { $toolDisclosureStates } from '@/store/tool-view'
import type { SessionMessage } from '@/types/hermes'

import { stubThreadEnvironment, ThreadRuntime } from '../test-utils'

import { Thread } from '.'

beforeEach(() => {
  stubThreadEnvironment()
  setShowToolActivityFromConfig(undefined)
  $toolDisclosureStates.set({})
})
afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

it('keeps background continuations in one response with one action bar and the original message identities', async () => {
  const content = '[IMPORTANT: Background process proc_example completed normally (exit code 0).\nOutput:\nVerified.]'
  const clipboard = { writeText: vi.fn().mockResolvedValue(undefined) }
  vi.stubGlobal('navigator', { ...navigator, clipboard })
  const branch = vi.fn()

  for (const display of [
    {},
    { display_kind: 'process_complete', display_metadata: { display_text: 'Background Process Finished: verify' } },
    { display_kind: 'async_delegation_complete', display_metadata: { display_text: 'Background agent finished' } }
  ]) {
    const stored = [
      { role: 'user', content: 'Verify it.', timestamp: 1 },
      { role: 'assistant', content: 'Checking the deployment.', timestamp: 2 },
      { role: 'user', content, timestamp: 3, ...display },
      { role: 'assistant', content: 'The deployment is verified.', timestamp: 4 }
    ] as SessionMessage[]

    const messages = toChatMessages(stored).map(toRuntimeMessage)

    const { container, rerender, unmount } = render(
      <ThreadRuntime messages={messages.slice(0, 2)}>
        <Thread onBranchInNewChat={branch} />
      </ThreadRuntime>
    )

    const original = container.querySelector('[data-role="assistant"]')

    rerender(
      <ThreadRuntime messages={messages}>
        <Thread onBranchInNewChat={branch} />
      </ThreadRuntime>
    )
    await waitFor(() => expect(container.textContent).toContain('The deployment is verified.'))
    expect(container.querySelectorAll('[data-slot="aui_turn-pair"]')).toHaveLength(1)
    expect(container.querySelectorAll('[data-slot="aui_response-group"]')).toHaveLength(1)
    expect(container.querySelectorAll('[data-slot="aui_msg-actions"]')).toHaveLength(1)
    expect(container.querySelector('[data-role="assistant"]')).toBe(original)
    expect(
      [...container.querySelectorAll('[data-role="assistant"]')].map(e => e.getAttribute('data-message-id'))
    ).toEqual([messages[1]!.id, messages[3]!.id])
    const actions = container.querySelector('[data-slot="aui_msg-actions"]') as HTMLElement
    // Default Copy reads only the tail reply; the full-response scope is a
    // separate explicit action (#118864). Each input-mode lane is covered in
    // response-copy-scope.test.tsx.
    fireEvent.click(within(actions).getAllByRole('button', { name: /^copy$/i })[0]!)
    await waitFor(() => expect(clipboard.writeText).toHaveBeenLastCalledWith('The deployment is verified.'))
    fireEvent.click(within(actions).getByRole('button', { name: /copy full response/i }))
    await waitFor(() =>
      expect(clipboard.writeText).toHaveBeenLastCalledWith('Checking the deployment.\n\nThe deployment is verified.')
    )
    fireEvent.click(within(actions).getByRole('button', { name: /branch/i }))
    expect(branch).toHaveBeenLastCalledWith(messages[3]!.id)

    const pending: ThreadMessage[] = [
      ...messages,
      { ...messages[3]!, role: 'assistant', id: 'next', content: [], status: { type: 'running' } } as ThreadMessage
    ]

    rerender(
      <ThreadRuntime messages={pending}>
        <Thread onBranchInNewChat={branch} />
      </ThreadRuntime>
    )
    await waitFor(() => expect(container.querySelectorAll('[data-role="assistant"]')).toHaveLength(3))
    expect(container.querySelectorAll('[data-slot="aui_msg-actions"]')).toHaveLength(1)

    unmount()

    const reloaded = render(
      <ThreadRuntime messages={messages}>
        <Thread />
      </ThreadRuntime>
    )

    expect(reloaded.container.querySelectorAll('[data-slot="aui_msg-actions"]')).toHaveLength(1)
    reloaded.unmount()
  }
})

it('ends the response at a real user prompt or unrelated system event', () => {
  const messages = toChatMessages([
    { role: 'user', content: 'First question', timestamp: 1 },
    { role: 'assistant', content: 'First answer', timestamp: 2 },
    { role: 'system', content: 'slash:/model\nmodel changed', timestamp: 3 },
    { role: 'assistant', content: 'Separate answer', timestamp: 4 },
    { role: 'user', content: 'Second question', timestamp: 5 },
    { role: 'assistant', content: 'Second answer', timestamp: 6 }
  ]).map(toRuntimeMessage)

  const { container } = render(
    <ThreadRuntime messages={messages}>
      <Thread />
    </ThreadRuntime>
  )

  expect(container.querySelectorAll('[data-slot="aui_turn-pair"]')).toHaveLength(2)
  expect(container.querySelectorAll('[data-slot="aui_msg-actions"]')).toHaveLength(3)
})

const activityMessage = (): ThreadMessage =>
  ({
    id: 'assistant-activity',
    role: 'assistant',
    content: [
      { type: 'reasoning', text: 'check the files' },
      {
        type: 'tool-call',
        toolCallId: 'read-1',
        toolName: 'read_file',
        args: { path: '/repo/a.ts' },
        result: { content: 'a' }
      },
      {
        type: 'tool-call',
        toolCallId: 'read-2',
        toolName: 'read_file',
        args: { path: '/repo/b.ts' },
        result: { content: 'b' }
      },
      {
        type: 'tool-call',
        toolCallId: 'fail-1',
        toolName: 'terminal',
        args: { command: 'xyzzy_no_parse' },
        isError: true,
        result: ''
      },
      { type: 'text', text: 'done' }
    ],
    status: { type: 'complete', reason: 'stop' },
    createdAt: new Date('2026-06-03T00:00:00.000Z'),
    metadata: { unstable_state: null, unstable_annotations: [], unstable_data: [], steps: [], custom: {} }
  }) as unknown as ThreadMessage

const activityPrompt = {
  attachments: [],
  content: [{ text: 'do the work', type: 'text' }],
  createdAt: new Date('2026-06-03T00:00:00.000Z'),
  id: 'user-activity',
  metadata: { custom: {} },
  role: 'user'
} as unknown as ThreadMessage

async function expandActivityLog(container: HTMLElement) {
  fireEvent.click(within(container).getByRole('button', { name: /Worked/ }))
  await waitFor(() => expect(within(container).getByRole('button', { name: 'Copy activity trace' })).toBeTruthy())
}

it('copies a data-built trace with [x] for a reasonless failure even after its stage subgroup collapses', async () => {
  const clipboard = { writeText: vi.fn().mockResolvedValue(undefined) }
  vi.stubGlobal('navigator', { ...navigator, clipboard })
  const { container } = render(
    <ThreadRuntime messages={[activityPrompt, activityMessage()]}>
      <Thread />
    </ThreadRuntime>
  )

  await expandActivityLog(container)
  const subgroup = within(container).getByRole('button', { name: /Explored 2 files/ })
  fireEvent.click(subgroup)
  expect(subgroup.getAttribute('aria-expanded')).toBe('false')

  fireEvent.click(within(container).getByRole('button', { name: 'Copy activity trace' }))
  await waitFor(() => expect(clipboard.writeText).toHaveBeenCalled())

  const markdown = clipboard.writeText.mock.calls.at(-1)?.[0] as string
  expect(markdown).toMatch(/^- \[x\] .*xyzzy_no_parse/m)
  expect(markdown).not.toMatch(/^- \[✓\] .*xyzzy_no_parse/m)
})

it('reports copy failure instead of copied when the clipboard write rejects', async () => {
  const clipboard = { writeText: vi.fn().mockRejectedValue(new Error('denied')) }
  vi.stubGlobal('navigator', { ...navigator, clipboard })
  const { container } = render(
    <ThreadRuntime messages={[activityPrompt, activityMessage()]}>
      <Thread />
    </ThreadRuntime>
  )

  await expandActivityLog(container)
  fireEvent.click(within(container).getByRole('button', { name: 'Copy activity trace' }))
  await waitFor(() =>
    expect(within(container).getByRole('button', { name: 'Copy activity trace failed' })).toBeTruthy()
  )
  expect(within(container).queryByRole('button', { name: 'Copied activity trace' })).toBeNull()
})
