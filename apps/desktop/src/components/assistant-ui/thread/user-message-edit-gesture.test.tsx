import {
  type AppendMessage,
  AssistantRuntimeProvider,
  ExportedMessageRepository,
  type ThreadMessage
} from '@assistant-ui/react'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { composerPlainText } from '@/app/chat/composer/rich-editor'
import { useIncrementalExternalStoreRuntime } from '@/lib/incremental-external-store-runtime'
import { $touchPointer } from '@/lib/touch-interaction'
import { onThreadEditOpen } from '@/store/thread-scroll'

import { assistantMessage, stubThreadEnvironment, stubThreadViewportSize, userMessage } from '../test-utils'

import { Thread } from '.'
stubThreadEnvironment()

afterEach(() => {
  cleanup()
  $touchPointer.set(false)
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

stubThreadViewportSize()

function Harness({ onEdit }: { onEdit: (message: AppendMessage) => Promise<void> }) {
  const repository = ExportedMessageRepository.fromArray([userMessage(), assistantMessage()])

  const runtime = useIncrementalExternalStoreRuntime<ThreadMessage>({
    messageRepository: repository,
    isRunning: false,
    setMessages: () => {},
    onNew: async () => {},
    onEdit,
    onCancel: async () => {},
    onReload: async () => {}
  })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <Thread cwd={null} gateway={null} sessionId="session-1" />
    </AssistantRuntimeProvider>
  )
}

// Regression for the desktop "editing a message, clicking the arrow does
// nothing — I have to click revert" report.
//
// On macOS a <button> does NOT take DOM focus on mousedown, so clicking the
// send arrow blurs the contenteditable (relatedTarget = null). The blur
// schedules an 80ms timer that cancels the edit, tearing down the assistant-ui
// edit-composer core. When the click's send() then runs, and again when the
// blur timer fires, cancel()/send() on a torn-down core throw "Composer is not
// available". The throw wedged the arrow (submitting stuck true) so only revert
// worked.
//
// The blur throw fires from a real setTimeout, which jsdom routes to Node as an
// `uncaughtException` (not a DOM error event), so a window 'error' probe misses
// it. Capture process-level uncaught exceptions for the duration of the gesture
// instead — an unguarded throw registers here and fails the test.
describe('edit send arrow — macOS click gesture (blur races cancel)', () => {
  it('keeps touch prose outside the edit button and requires explicit Edit', async () => {
    $touchPointer.set(true)
    render(<Harness onEdit={vi.fn(async () => {})} />)
    const text = await screen.findByText('edit me please')
    expect(text.closest('button, [role="button"]')).toBeNull()
    fireEvent.click(text)
    expect(screen.queryByRole('textbox', { name: 'Edit message' })).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Edit message' }))
    expect(await screen.findByRole('textbox', { name: 'Edit message' })).toBeTruthy()
  })
  it('opens a line on a touch Return instead of saving the edit (#156562)', async () => {
    $touchPointer.set(true)
    const onEdit = vi.fn(async () => {})
    render(<Harness onEdit={onEdit} />)
    fireEvent.click(await screen.findByRole('button', { name: 'Edit message' }))
    const editor = await screen.findByRole('textbox', { name: 'Edit message' })

    await act(async () => {
      // As the browser does: its own line break follows a keydown nobody prevented.
      if (fireEvent.keyDown(editor, { key: 'Enter' })) {
        editor.dispatchEvent(
          new InputEvent('beforeinput', { bubbles: true, cancelable: true, inputType: 'insertParagraph' })
        )
      }
    })

    expect(onEdit).not.toHaveBeenCalled()
    expect(composerPlainText(editor)).toBe('edit me please\n')
  })
  it('takes the edit hold when the bubble is opened from the keyboard (Enter/Space, no pointerdown)', async () => {
    const opened = vi.fn()
    const off = onThreadEditOpen(opened)

    try {
      render(<Harness onEdit={vi.fn(async () => {})} />)
      await screen.findByText('edit me please')
      const bubble = screen
        .getAllByRole('button', { name: 'Edit message' })
        .find(button => button.dataset.slot !== 'aui_user-touch-edit')!

      // A keyboard activation is a click with detail 0 and no pointer events before it.
      fireEvent.click(bubble, { detail: 0 })
      expect(await screen.findByRole('textbox', { name: 'Edit message' })).toBeTruthy()
      expect(opened).toHaveBeenCalledTimes(1)
    } finally {
      off()
    }
  })
  it('sends without an uncaught "Composer is not available" when the arrow-click blurs the editor', async () => {
    const uncaught: unknown[] = []

    const onUncaught = (err: unknown) => {
      uncaught.push(err)
    }

    process.on('uncaughtException', onUncaught)

    try {
      const onEdit = vi.fn(async () => {})
      render(<Harness onEdit={onEdit} />)

      fireEvent.click(await screen.findByRole('button', { name: 'Edit message' }))
      const editor = await screen.findByRole('textbox', { name: 'Edit message' })

      await act(async () => {
        editor.focus()
        editor.textContent = 'edited then clicked the arrow'
        fireEvent.input(editor)
      })

      const send = await screen.findByRole('button', { name: 'Send edited message' })

      // The real gesture: mousedown on the arrow (no focus on macOS) blurs the
      // editor to <body>, then the click fires the send, then the blur's 80ms
      // cancel timer runs on the now-torn-down core. Wait past 80ms so the timer
      // completes within the captured window.
      await act(async () => {
        fireEvent.pointerDown(send)
        editor.blur()
        fireEvent.click(send)
        await new Promise(resolve => setTimeout(resolve, 200))
      })

      await waitFor(() => {
        expect(onEdit).toHaveBeenCalledTimes(1)
      })

      const composerErrors = uncaught.filter(err => /Composer is not available/.test(String(err)))

      expect(composerErrors).toEqual([])
    } finally {
      process.off('uncaughtException', onUncaught)
    }
  })
})
