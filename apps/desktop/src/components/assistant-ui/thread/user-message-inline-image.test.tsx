import { AssistantRuntimeProvider, type ThreadMessage, useExternalStoreRuntime } from '@assistant-ui/react'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { resetTranscriptLightbox } from '@/store/transcript-lightbox'

import { stubThreadEnvironment, stubThreadViewportSize, userMessage } from '../test-utils'

import { Thread } from '.'

const PNG = 'data:image/png;base64,iVBORw0KGgo='
const desktopWindow = window as unknown as { hermesDesktop?: Window['hermesDesktop'] }

stubThreadEnvironment()
stubThreadViewportSize()

function Harness({ text }: { text: string }) {
  const messages: ThreadMessage[] = [userMessage('photo', text)]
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

// A photo sent from another client arrives as an `@file:` image ref in the
// prompt text. Inside the bubble's edit button, its zoom button was one click
// from the editor: pressing the thumbnail opened the editor, not the photo.
describe('a photo in a sent prompt (HADESK-1394)', () => {
  beforeEach(() => {
    window.document.documentElement.dataset.shell = 'portal'
    desktopWindow.hermesDesktop = {
      readFileDataUrl: async () => PNG
    } as unknown as Window['hermesDesktop']
  })

  afterEach(() => {
    cleanup()
    resetTranscriptLightbox()
    delete window.document.documentElement.dataset.shell
    delete desktopWindow.hermesDesktop
  })

  it('opens the photo from the row below the bubble without entering edit mode', async () => {
    const { container } = render(<Harness text={'@file:/home/u/Pictures/cat.jpg\nwhat is this?'} />)

    await waitFor(() => expect(container.querySelector('[data-slot="aui_directive-image"] img')).not.toBeNull())

    const thumbnail = container.querySelector<HTMLElement>('[data-slot="aui_directive-image"] img')!
    // The editor opens on pointerdown, so a real press needs both events.
    fireEvent.pointerDown(thumbnail)
    fireEvent.click(thumbnail)

    expect(await screen.findByRole('dialog')).toBeTruthy()
    expect(container.querySelector('[data-slot="aui_edit-composer-root"]')).toBeNull()
    // The photo lives in the attachment row outside the bubble's edit button,
    // so no button is nested inside another one.
    expect(thumbnail.closest('[data-slot="aui_user-message-attachments"]')).not.toBeNull()
    expect(container.querySelector('button[aria-label="Edit message"] button')).toBeNull()
  })

  it('still opens the editor from the caption text', async () => {
    const { container } = render(<Harness text={'@file:/home/u/Pictures/cat.jpg\nwhat is this?'} />)

    const caption = await screen.findByText(/what is this\?/)
    fireEvent.pointerDown(caption)
    fireEvent.click(caption)

    expect(await screen.findByRole('textbox', { name: 'Edit message' })).toBeTruthy()
    expect(container.querySelector('[data-slot="aui_edit-composer-root"]')).not.toBeNull()
  })
})
