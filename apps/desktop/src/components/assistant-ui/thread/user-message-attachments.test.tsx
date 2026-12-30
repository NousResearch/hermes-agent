import { AssistantRuntimeProvider, type ThreadMessage, useExternalStoreRuntime } from '@assistant-ui/react'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, assert, beforeEach, describe, expect, it } from 'vitest'

import { resetTranscriptLightbox } from '@/store/transcript-lightbox'

import { assistantMessage, stubThreadEnvironment, stubThreadViewportSize, userMessage } from '../test-utils'

import { Thread } from '.'

stubThreadEnvironment()
stubThreadViewportSize()

function Harness({ messages }: { messages: ThreadMessage[] }) {
  const runtime = useExternalStoreRuntime<ThreadMessage>({
    isRunning: false,
    messages,
    onEdit: async () => {},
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
  resetTranscriptLightbox()
  delete window.document.documentElement.dataset.shell
})

describe('sent user image attachment alignment (HADESK-842)', () => {
  it('opens a photo after the caption without editing the message', async () => {
    const message = userMessage('mobile', 'See this\n@file:https://example.test/photo.jpg')
    const { container } = render(<Harness messages={[message]} />)

    const image = await screen.findByRole('img')
    fireEvent.pointerDown(image)
    fireEvent.click(image)

    expect(container.querySelector('[data-slot="aui_edit-composer-root"]')).toBeNull()
    expect(await screen.findByRole('dialog')).toBeTruthy()
    expect(image.closest('[data-slot="aui_user-message-attachments"]')).not.toBeNull()
    expect(container.querySelector('button button')).toBeNull()
  })

  it('keeps the caption editable and leaves code examples out of the media row', async () => {
    const message = userMessage('mixed', 'See @file:`two words.jpg`\n```\n@file:example.jpg\n```')
    const { container } = render(<Harness messages={[message]} />)

    const edit = await screen.findByRole('button', { name: 'Edit message' })
    expect(edit.querySelector('code')?.textContent).toContain('@file:example.jpg')
    expect(edit.querySelector('[data-slot="aui_embedded-images"]')).toBeNull()
    expect(container.querySelectorAll('[data-slot="aui_embedded-images"]')).toHaveLength(1)
    fireEvent.click(edit)
    const editor = await screen.findByRole('textbox', { name: 'Edit message' })
    expect(editor.textContent).toContain('See')
  })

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
