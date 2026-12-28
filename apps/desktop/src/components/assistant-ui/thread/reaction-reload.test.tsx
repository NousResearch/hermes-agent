// A tapback seen by the person who made it: it stays on the reply after the chat is read again,
// and the same tapback then takes it off, on the row that holds it.
import { AssistantRuntimeProvider, type ThreadMessage, useExternalStoreRuntime } from '@assistant-ui/react'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { toChatMessages } from '@/lib/chat-messages'
import { toRuntimeMessage } from '@/lib/chat-runtime'
import type * as ReactionsStore from '@/store/reactions'
import { toggleMessageReaction } from '@/store/reactions'
import { $reactionsEnabled } from '@/store/reactions-enabled'
import { $localReactions } from '@/store/reactions-local'
import type { SessionMessage } from '@/types/hermes'

import { stubThreadEnvironment } from '../test-utils'

import { Thread } from '.'
stubThreadEnvironment()

vi.mock('@/store/reactions', async importOriginal => ({
  ...(await importOriginal<typeof ReactionsStore>()),
  toggleMessageReaction: vi.fn(async () => true)
}))

// Narration with a tool call, its result, the answer the person hearted.
const STORED: SessionMessage[] = [
  { id: 1, role: 'user', content: 'look it up', timestamp: 1 },
  {
    id: 2,
    role: 'assistant',
    content: 'Looking.',
    timestamp: 2,
    tool_calls: [{ id: 'call-1', type: 'function', function: { name: 'terminal', arguments: '{}' } }]
  },
  { id: 3, role: 'tool', content: 'ok', tool_call_id: 'call-1', timestamp: 3 },
  {
    id: 4,
    role: 'assistant',
    content: 'Shall I do it?',
    timestamp: 4,
    display_metadata: { reactions: [{ emoji: '❤️', author: 'user', at: 100 }] }
  }
]

// What the 👍 set off: a hidden prompt and the agent's next reply, in the same response.
const ANSWERED: SessionMessage[] = [
  ...STORED,
  { id: 5, role: 'user', content: 'yes, do it', display_kind: 'hidden', timestamp: 5 },
  { id: 6, role: 'assistant', content: 'Started.', timestamp: 6 }
]

function Reloaded({ rows = STORED }: { rows?: SessionMessage[] }) {
  const runtime = useExternalStoreRuntime<ThreadMessage>({
    messages: toChatMessages(rows).map(toRuntimeMessage),
    isRunning: false,
    onNew: async () => {}
  })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <Thread />
    </AssistantRuntimeProvider>
  )
}

beforeEach(() => {
  $localReactions.set({})
  $reactionsEnabled.set(true)
  vi.mocked(toggleMessageReaction).mockClear()
})

afterEach(() => {
  cleanup()
  $reactionsEnabled.set(false)
})

const rootOf = async (text: string) => (await screen.findByText(text)).closest('[data-slot="aui_assistant-message-root"]')!
const shownOn = (root: Element) => root.querySelector('[data-reacted]')?.textContent ?? ''

it('keeps the reaction on its message once the agent has answered it below', async () => {
  const { rerender } = render(<Reloaded />)
  expect(shownOn(await rootOf('Shall I do it?'))).toContain('❤️')

  rerender(<Reloaded rows={ANSWERED} />)

  expect(shownOn(await rootOf('Started.'))).toBe('')
  expect(shownOn(await rootOf('Shall I do it?'))).toContain('❤️')
})

it('shows the stored reaction, and the same tapback takes it off its own row', async () => {
  render(<Reloaded />)

  const root = await rootOf('Shall I do it?')

  expect(shownOn(root)).toContain('❤️')

  fireEvent.doubleClick(root, { detail: 2 })

  await waitFor(() => expect(shownOn(root)).not.toContain('❤️'))
  expect(vi.mocked(toggleMessageReaction).mock.calls[0][0]).toMatchObject({ role: 'assistant', rowId: 4 })
})

it('takes back a tapback the backend refused', async () => {
  vi.mocked(toggleMessageReaction).mockResolvedValueOnce(false)
  render(<Reloaded rows={STORED.slice(0, 3).concat({ ...STORED[3], display_metadata: undefined })} />)

  const root = await rootOf('Shall I do it?')

  fireEvent.doubleClick(root, { detail: 2 })

  await waitFor(() => expect(toggleMessageReaction).toHaveBeenCalledTimes(1))
  await waitFor(() => expect(shownOn(root)).toBe(''))
  expect($localReactions.get()).toEqual({})
})
