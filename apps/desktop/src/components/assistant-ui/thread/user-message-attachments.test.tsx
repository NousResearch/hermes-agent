import { AssistantRuntimeProvider, type ThreadMessage, useExternalStoreRuntime } from '@assistant-ui/react'
import { cleanup, render, waitFor } from '@testing-library/react'
import { afterEach, assert, beforeEach, describe, expect, it } from 'vitest'

import { assistantMessage, stubThreadEnvironment, stubThreadViewportSize, userMessage } from '../test-utils'

import { Thread } from '.'

stubThreadEnvironment()
stubThreadViewportSize()

function Harness({ messages }: { messages: ThreadMessage[] }) {
  const runtime = useExternalStoreRuntime<ThreadMessage>({
    isRunning: false,
    messages,
    onNew: async () => {}
  })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <Thread />
    </AssistantRuntimeProvider>
  )
}

beforeEach(() => {
  window.document.documentElement.dataset.shell = 'portal'
})

afterEach(() => {
  cleanup()
  delete window.document.documentElement.dataset.shell
})

describe('sent user image attachment alignment (HADESK-842)', () => {
  it('mounts user image attachments in aui_user-message-attachments alongside aui_embedded-images', async () => {
    const base = userMessage('with-image', 'check this screenshot')
    assert(base.role === 'user')
    const withImage: ThreadMessage = {
      ...base,
      metadata: {
        ...base.metadata,
        custom: {
          ...base.metadata.custom,
          attachmentRefs: ['@image:/tmp/pasted-shot.png']
        }
      }
    }

    const { container } = render(<Harness messages={[withImage, assistantMessage()]} />)

    await waitFor(() => {
      expect(container.querySelector('[data-slot="aui_user-message-attachments"]')).not.toBeNull()
    })

    const attachments = container.querySelector<HTMLElement>('[data-slot="aui_user-message-attachments"]')!
    expect(attachments.querySelector('[data-slot="aui_embedded-images"]')).not.toBeNull()
    // Lives outside the sticky prompt root so attachments scroll away behind the pinned bubble.
    expect(attachments.closest('[data-slot="aui_user-message-root"]')).toBeNull()
  })

  it('keeps image-only user turns in the same aui_user-message-attachments slot', async () => {
    const base = userMessage('image-only', '')
    assert(base.role === 'user')
    const imageOnly: ThreadMessage = {
      ...base,
      metadata: {
        ...base.metadata,
        custom: {
          ...base.metadata.custom,
          attachmentRefs: ['@image:/tmp/only-shot.png']
        }
      }
    }

    const { container } = render(<Harness messages={[imageOnly]} />)

    await waitFor(() => {
      expect(container.querySelector('[data-slot="aui_user-message-attachments"]')).not.toBeNull()
    })

    const attachments = container.querySelector<HTMLElement>('[data-slot="aui_user-message-attachments"]')!
    expect(attachments.querySelector('[data-slot="aui_embedded-images"]')).not.toBeNull()
  })
})
