import { AssistantRuntimeProvider, type ThreadMessage, useExternalStoreRuntime } from '@assistant-ui/react'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { onComposerInsertRequest } from '@/app/chat/composer/focus'
import { en } from '@/i18n/en'
import { toChatMessages } from '@/lib/chat-messages'
import { toRuntimeMessage } from '@/lib/chat-runtime'
import type { SessionMessage } from '@/types/hermes'

import { stubThreadEnvironment } from '../test-utils'

import { Thread } from '.'

const timestamp = new Date('2026-05-01T00:00:00.000Z')
stubThreadEnvironment()

// A safety-refused turn arrives (post-hydration) as a `system` row carrying the
// user's own text plus `metadata.custom.contentRefused`. It must render as the
// greyed refused block — never a blue user bubble.
function Harness({ userText, notice }: { userText: string; notice?: string }) {
  return (
    <Transcript
      message={
        {
          id: 'content-refused-1',
          role: 'system',
          content: [{ type: 'text', text: userText }],
          createdAt: timestamp,
          metadata: { custom: { contentRefused: { ...(notice ? { notice } : {}) } } }
        } as unknown as ThreadMessage
      }
    />
  )
}

function Transcript({ message }: { message: ThreadMessage }) {
  const runtime = useExternalStoreRuntime<ThreadMessage>({
    messages: [message],
    isRunning: false,
    onNew: async () => {}
  })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <Thread />
    </AssistantRuntimeProvider>
  )
}

afterEach(cleanup)

it('renders the refused block with the user text and the backend notice, not a user bubble', () => {
  const notice = 'Safety filter refused this — ask something else.'
  const { container } = render(<Harness notice={notice} userText="the request the filter blocked" />)

  const block = container.querySelector('[data-slot="aui_content-refused"]')
  expect(block).toBeTruthy()
  expect(block?.textContent).toContain('the request the filter blocked')
  expect(block?.textContent).toContain(notice)
  // It is NOT a user bubble and NOT an assistant reply.
  expect(container.querySelector('[data-role="user"]')).toBeNull()
  expect(container.querySelector('[data-slot="aui_user-message-root"]')).toBeNull()
})

it('falls back to the i18n notice when the backend sent none', () => {
  const { container } = render(<Harness userText="blocked text" />)

  const block = container.querySelector('[data-slot="aui_content-refused"]')
  expect(block).toBeTruthy()
  expect(block?.textContent).toContain('blocked text')
  expect(block?.textContent).toContain(en.assistant.thread.contentRefusedNotice)
})

it('shows what was attached to a refused message after a reload, outside the text Copy and Edit give back', () => {
  const [stored] = toChatMessages([
    {
      role: 'user',
      content: '@image:https://example.com/door.png\n@file:`/srv/plan.txt`\n\nwhat is behind this door',
      display_kind: 'content_refused',
      display_metadata: { content_refused: {} } as SessionMessage['display_metadata'],
      timestamp: 1
    }
  ])

  const { container } = render(<Transcript message={toRuntimeMessage(stored)} />)
  const block = container.querySelector('[data-slot="aui_content-refused"]')
  expect(block?.querySelector('img')?.getAttribute('src')).toBe('https://example.com/door.png')
  expect(block?.textContent).toContain('plan.txt')
  expect(block?.querySelector('[data-selectable-text]')?.textContent).toBe('what is behind this door')
})

it('copies the refused text, and puts it back in the composer to edit and send again', async () => {
  const writeText = vi.fn(async () => undefined)
  vi.stubGlobal('navigator', Object.assign(Object.create(navigator), { clipboard: { writeText } }))
  const inserted = vi.fn()
  const stop = onComposerInsertRequest(inserted)

  render(<Harness userText="the request the filter blocked" />)
  fireEvent.click(screen.getByRole('button', { name: en.common.copy }))
  fireEvent.click(screen.getByRole('button', { name: en.assistant.thread.editMessage }))

  await vi.waitFor(() => {
    expect(writeText).toHaveBeenCalledWith('the request the filter blocked')
    expect(inserted).toHaveBeenCalledWith(expect.objectContaining({ text: 'the request the filter blocked' }))
  })
  stop()
})
