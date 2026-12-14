import { AssistantRuntimeProvider, ExportedMessageRepository, type ThreadMessage } from '@assistant-ui/react'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { useIncrementalExternalStoreRuntime } from '@/lib/incremental-external-store-runtime'
import { $touchPointer } from '@/lib/touch-interaction'

import { assistantMessage, stubThreadEnvironment, stubThreadViewportSize, userMessage } from '../test-utils'

import { USER_ACTION_ICON_BUTTON_CLASS } from './user-message'

import { Thread } from '.'

stubThreadEnvironment()
stubThreadViewportSize()

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

function Harness({ prompt, restorable = false }: { prompt: string; restorable?: boolean }) {
  const repository = ExportedMessageRepository.fromArray([userMessage('user-1', prompt), assistantMessage()])

  const runtime = useIncrementalExternalStoreRuntime<ThreadMessage>({
    messageRepository: repository,
    isRunning: false,
    setMessages: () => {},
    onNew: async () => {},
    onEdit: async () => {},
    onCancel: async () => {},
    onReload: async () => {}
  })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <Thread onRestoreToMessage={restorable ? () => {} : undefined} />
    </AssistantRuntimeProvider>
  )
}

describe('user message copy action', () => {
  it('copies the exact prompt through the desktop clipboard bridge without opening the edit composer', async () => {
    const writeClipboard = vi.fn().mockResolvedValue(true)
    const writeText = vi.fn().mockResolvedValue(undefined)
    const prompt = 'first line\n`literal code` and 한글'

    // Electron exposes `hermesDesktop.writeClipboard`; the renderer's
    // `navigator.clipboard` can throw once the document loses focus, so the
    // bridge must win whenever it is present.
    vi.stubGlobal('hermesDesktop', { writeClipboard })
    Object.defineProperty(navigator, 'clipboard', {
      configurable: true,
      value: { writeText }
    })

    const { container } = render(<Harness prompt={prompt} />)

    const userMessageRoot = await waitFor(() => {
      const node = container.querySelector('[data-slot="aui_user-message-root"]')
      expect(node).toBeTruthy()

      return node as HTMLElement
    })

    fireEvent.click(within(userMessageRoot).getByRole('button', { name: 'Copy' }))

    await waitFor(() => expect(writeClipboard).toHaveBeenCalledWith(prompt))
    expect(writeText).not.toHaveBeenCalled()
    expect(container.querySelector('[data-slot="aui_edit-composer-root"]')).toBeNull()
    expect(screen.getByRole('button', { name: 'Edit message' })).toBeTruthy()
  })

  it("wears the bubble action buttons' shape and hover beside Restore", async () => {
    const { container } = render(<Harness prompt="styled prompt" restorable />)

    const userMessageRoot = await waitFor(() => {
      const node = container.querySelector('[data-slot="aui_user-message-root"]')
      expect(node).toBeTruthy()

      return node as HTMLElement
    })

    const copyButton = within(userMessageRoot).getByRole('button', { name: 'Copy' })
    const restoreButton = within(userMessageRoot).getByRole('button', { name: 'Restore checkpoint' })

    // Both share the cluster's class; the ghost Button's own corner and hover
    // fill must merge away so Copy does not read as a different control.
    for (const token of USER_ACTION_ICON_BUTTON_CLASS.split(/\s+/)) {
      expect(copyButton.classList).toContain(token)
      expect(restoreButton.classList).toContain(token)
    }

    expect(copyButton.classList).toContain('size-6')
    expect(copyButton.classList).not.toContain('rounded-[4px]')
    expect(copyButton.classList).not.toContain('hover:bg-(--chrome-action-hover)')
  })

  it('leaves copying to the platform long-press on touch', async () => {
    window.document.documentElement.dataset.hermesDesktopHost = 'browser'
    $touchPointer.set(true)

    try {
      // Restore keeps the action cluster mounted on touch, so a missing Copy is
      // the touch guard at work rather than the cluster not rendering at all.
      const { container } = render(<Harness prompt="touch prompt" restorable />)

      const userMessageRoot = await waitFor(() => {
        const node = container.querySelector('[data-slot="aui_user-message-root"]')
        expect(node).toBeTruthy()

        return node as HTMLElement
      })

      expect(within(userMessageRoot).getByRole('button', { name: 'Restore checkpoint' })).toBeTruthy()
      expect(within(userMessageRoot).queryByRole('button', { name: 'Copy' })).toBeNull()
    } finally {
      $touchPointer.set(false)
      delete window.document.documentElement.dataset.hermesDesktopHost
    }
  })
})
