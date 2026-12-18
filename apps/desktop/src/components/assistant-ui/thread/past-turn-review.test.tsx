// Registers the turn recorder on $sessionStates, as the app does.
import '@/store/review'

import { AssistantRuntimeProvider, type ThreadMessage, useExternalStoreRuntime } from '@assistant-ui/react'
import { act, cleanup, render, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { ClientSessionState } from '@/app/types'
import type { ChatMessage } from '@/lib/chat-messages/types'
import { $reviewTurnRecords } from '@/store/review-range'
import { $activeSessionId } from '@/store/session'
import { $sessionStates } from '@/store/session-states'

import { stubThreadEnvironment, stubThreadViewportSize } from '../test-utils'

import { TranscriptWindowProvider } from './transcript-window'

import { Thread } from '.'

vi.mock('@/lib/oneshot', () => ({ requestOneShot: vi.fn() }))
vi.mock('@/store/coding-status', () => ({ refreshRepoStatus: vi.fn(), repoStatusForCwd: () => ({ get: () => null }) }))

stubThreadEnvironment()
stubThreadViewportSize()

const createdAt = new Date('2026-12-01T00:00:00.000Z')
const flush = () => act(() => new Promise(resolve => setTimeout(resolve, 0)))

function state(storedSessionId: string, busy: boolean, messages: ChatMessage[]): ClientSessionState {
  return { busy, cwd: '/repo', messages, model: '', provider: '', storedSessionId } as unknown as ClientSessionState
}

const liveUser = (text: string): ChatMessage => ({ id: `user-${text}`, parts: [{ text, type: 'text' }], role: 'user' })

/** Run one turn on `runtimeId` while another chat is on screen, settling with `reply` (live ids). */
async function settleOffscreen(runtimeId: string, chat: string, prompt: string, reply: ChatMessage[]) {
  $sessionStates.set({ ...$sessionStates.get(), [runtimeId]: state(chat, true, [liveUser(prompt)]) })
  await flush()
  $sessionStates.set({ ...$sessionStates.get(), [runtimeId]: state(chat, false, [liveUser(prompt), ...reply]) })
  await flush()
  await flush()
}

const storedUser = (row: number, text: string) =>
  ({
    id: `history-synthetic-user-row-${row}`,
    role: 'user',
    content: [{ type: 'text', text }],
    attachments: [],
    createdAt,
    metadata: { custom: { rowId: row } }
  }) as ThreadMessage

const storedAssistant = (id: string, content: unknown[], custom: Record<string, unknown> = {}) =>
  ({
    id,
    role: 'assistant',
    content,
    status: { type: 'complete', reason: 'stop' },
    createdAt,
    metadata: { unstable_state: null, unstable_annotations: [], unstable_data: [], steps: [], custom }
  }) as unknown as ThreadMessage

function Harness({ messages }: { messages: ThreadMessage[] }) {
  const runtime = useExternalStoreRuntime<ThreadMessage>({ isRunning: false, messages, onNew: async () => {} })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <TranscriptWindowProvider value={{ olderAvailable: false, expandWindow: () => {} }}>
        <Thread sessionId="s1" sessionKey="s1" />
      </TranscriptWindowProvider>
    </AssistantRuntimeProvider>
  )
}

const links = (container: HTMLElement) => [...container.querySelectorAll('[data-slot="review-past-turn"]')]

beforeEach(() => {
  let shot = 0
  const review = {
    diff: vi.fn(async () => ''),
    list: vi.fn(async () => ({ base: null, files: [] })),
    revParse: vi.fn(async () => null),
    shipInfo: vi.fn(async () => ({ ghReady: false, pr: null })),
    snapshot: vi.fn(async () => ({ head: 'h', tree: String(++shot).repeat(40) }))
  }

  ;(window as unknown as { hermesDesktop?: unknown }).hermesDesktop = { git: { review } }
  $activeSessionId.set('rt-other')
  $sessionStates.set({ 'rt-other': state('chat-other', false, []) })
  $reviewTurnRecords.set([])
})

afterEach(() => {
  cleanup()
  delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
})

describe('a past turn reply link', () => {
  it('stays on the stored reply after an off-screen settle, batched hydration and a remount, in its own chat only', async () => {
    // Turn one ends on a text reply bound to row 11; turn two ends in a stopped tool-only tail
    // whose partial receipt names no final row: the transcript renders it folded into "sealed".
    await settleOffscreen('rt-a', 'chat-a', 'edit one', [
      {
        id: 'assistant-stream-1',
        role: 'assistant',
        rowId: 11,
        parts: [{ type: 'text', text: 'Edited one.', sourceRowId: 11 }],
        persistedTurn: { complete: true, final_assistant_row_id: 11, row_ids: [10, 11], user_row_ids: [10] }
      }
    ])
    await settleOffscreen('rt-a', 'chat-a', 'edit two', [
      { id: 'sealed', role: 'assistant', interim: true, parts: [{ type: 'text', text: 'Editing two.' }] },
      {
        id: 'tools',
        role: 'assistant',
        interrupted: true,
        parts: [{ type: 'tool-call', toolName: 'edit', toolCallId: 'edit-2', args: {} }],
        persistedTurn: { complete: false, row_ids: [20, 21, 22], user_row_ids: [20] }
      }
    ] as ChatMessage[])
    expect($reviewTurnRecords.get()).toHaveLength(2)

    // The chat comes on screen from its stored rows: new renderer ids, a freshly mounted list.
    const stored = [
      storedUser(10, 'edit one'),
      storedAssistant('history-synthetic-assistant-row-11', [{ type: 'text', text: 'Edited one.', sourceRowId: 11 }], {
        rowId: 11
      }),
      storedUser(20, 'edit two'),
      storedAssistant(
        'history-synthetic-assistant-row-21',
        [
          { type: 'text', text: 'Editing two.', sourceRowId: 21 },
          { type: 'tool-call', toolCallId: 'edit-2', toolName: 'edit', args: {}, argsText: '{}' }
        ],
        { rowId: 21 }
      ),
      storedUser(30, 'thanks'),
      storedAssistant('history-synthetic-assistant-row-31', [{ type: 'text', text: 'Done.', sourceRowId: 31 }], {
        rowId: 31
      })
    ]

    $activeSessionId.set('rt-a2')
    $sessionStates.set({ ...$sessionStates.get(), 'rt-a2': state('chat-a', false, []) })
    const { container, unmount } = render(<Harness messages={stored} />)
    await waitFor(() => expect(links(container).length).toBe(2), { timeout: 4000 })

    // One link per recorded turn, each on the reply that turn rendered as.
    const replies = links(container).map(link => link.closest('[data-role="assistant"]')?.textContent ?? '')
    expect(replies).toHaveLength(2)
    expect(replies[0]).toContain('Edited one.')
    expect(replies[1]).toContain('Editing two.')
    unmount()

    // Another chat on the same machine and folder never claims chat-a's turns.
    $activeSessionId.set('rt-b')
    $sessionStates.set({ ...$sessionStates.get(), 'rt-b': state('chat-b', false, []) })
    const other = render(<Harness messages={stored} />)
    await flush()
    expect(links(other.container)).toHaveLength(0)
  })
})
