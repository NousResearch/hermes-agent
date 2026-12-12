// A sent prompt's attachments (image thumbnails, file chips) render as a strip
// in normal flow below the sticky prompt bubble — a sibling of the bubble, not
// part of it (thread/user-message.tsx). The redesign shell right-aligns the
// bubble, so the strip needs its own slot for the shell to align it too.
// Without it the strip stretched the full column and its thumbnails packed from
// the far left while the prompt sat at the right edge (#87357).
import { AssistantRuntimeProvider, ExportedMessageRepository, type ThreadMessage } from '@assistant-ui/react'
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { useIncrementalExternalStoreRuntime } from '@/lib/incremental-external-store-runtime'

import { assistantMessage, stubThreadEnvironment, stubThreadViewportSize, userMessage } from '../test-utils'

import { Thread } from '.'

stubThreadEnvironment()
stubThreadViewportSize()

afterEach(cleanup)

function messageWithRefs(refs: string[]): ThreadMessage {
  return { ...userMessage(), metadata: { custom: { attachmentRefs: refs } } } as ThreadMessage
}

function Harness({ message }: { message: ThreadMessage }) {
  const runtime = useIncrementalExternalStoreRuntime<ThreadMessage>({
    messageRepository: ExportedMessageRepository.fromArray([message, assistantMessage()]),
    isRunning: false,
    setMessages: () => {},
    onNew: async () => {},
    onCancel: async () => {},
    onReload: async () => {}
  })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <Thread />
    </AssistantRuntimeProvider>
  )
}

describe('sent attachments', () => {
  it('renders the attachment strip as its own slotted row beside the prompt', async () => {
    const { container } = render(<Harness message={messageWithRefs(['@image:/tmp/screenshot.png'])} />)

    await screen.findByRole('button', { name: 'Edit message' })

    const row = container.querySelector("[data-slot='aui_user-attachments']")

    expect(row).not.toBeNull()
    expect(row?.querySelector("[data-slot='aui_directive-text']")).not.toBeNull()
  })

  it('keeps the strip out of the prompt bubble', async () => {
    const { container } = render(<Harness message={messageWithRefs(['@image:/tmp/screenshot.png'])} />)

    await screen.findByRole('button', { name: 'Edit message' })

    const bubble = container.querySelector("[data-slot='aui_user-bubble-actions']")
    const row = container.querySelector("[data-slot='aui_user-attachments']")

    expect(bubble?.contains(row as Node)).toBe(false)
  })
})
