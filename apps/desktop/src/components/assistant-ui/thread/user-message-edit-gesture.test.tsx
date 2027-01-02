import {
  type AppendMessage,
  AssistantRuntimeProvider,
  ExportedMessageRepository,
  type ThreadMessage
} from '@assistant-ui/react'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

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

function Harness({ onEdit }: { onEdit?: (message: AppendMessage) => Promise<void> }) {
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

// Put a non-collapsed selection over an element's first text node, as a
// drag-select (or a tap that selects under the finger) would leave behind.
function selectText(element: Element) {
  const textNode = element.childNodes[0]!

  if (textNode.nodeType !== Node.TEXT_NODE) {
    throw new Error('expected a text node')
  }

  // eslint-disable-next-line no-restricted-globals -- building a real selection range needs the live document
  const range = document.createRange()

  range.setStart(textNode, 0)
  range.setEnd(textNode, textNode.textContent!.length)

  const selection = window.getSelection()!

  selection.removeAllRanges()
  selection.addRange(range)
}

// One press on the bubble: where it lifts, how long it held, and what the
// browser selected before the click arrived.
function press(target: Element, { heldMs = 60, onHold = () => {}, travel = 0 } = {}) {
  fireEvent(target, touchEvent('pointerdown', 1_000, 10))
  onHold()
  fireEvent(target, touchEvent('click', 1_000 + heldMs, 10 + travel))
}

function touchEvent(type: string, timeStamp: number, clientX: number) {
  const event = new MouseEvent(type, { bubbles: true, cancelable: true, clientX, clientY: 10, detail: 1 })
  Object.defineProperties(event, { pointerType: { value: 'touch' }, timeStamp: { value: timeStamp } })

  return event
}

async function settle(ms = 100) {
  await act(async () => {
    await new Promise(resolve => setTimeout(resolve, ms))
  })
}

const editor = () => screen.queryByRole('textbox', { name: 'Edit message' })

describe('tap on a sent message (#176642)', () => {
  beforeEach(() => {
    window.document.documentElement.dataset.hermesDesktopHost = 'browser'
  })

  afterEach(() => {
    delete window.document.documentElement.dataset.hermesDesktopHost
    window.getSelection()?.removeAllRanges()
  })

  // The touch layout's plain bubble, and the button bubble a browser that
  // reports a mouse as its main pointer keeps on a touch screen.
  it.each([true, false])(
    'opens the editor even when the tap left a selection behind (touch layout: %s)',
    async layout => {
      $touchPointer.set(layout)
      render(<Harness onEdit={vi.fn(async () => {})} />)
      const text = await screen.findByText('edit me please')

      press(text, { onHold: () => selectText(text) })
      expect(await screen.findByRole('textbox', { name: 'Edit message' })).toBeTruthy()
    }
  )

  it('leaves a long press, a drag and a link to the browser', async () => {
    $touchPointer.set(true)
    render(<Harness onEdit={vi.fn(async () => {})} />)
    const text = await screen.findByText('edit me please')

    press(text, { heldMs: 700 })
    press(text, { travel: 80 })
    const link = text.appendChild(window.document.createElement('a'))
    press(link)
    await settle()
    expect(editor()).toBeNull()

    // The control: the same bubble does open on a tap.
    press(text)
    expect(await screen.findByRole('textbox', { name: 'Edit message' })).toBeTruthy()
  })

  it('does nothing in a chat that takes no edits', async () => {
    const failed = vi.fn((event: ErrorEvent) => event.preventDefault())
    window.addEventListener('error', failed)
    $touchPointer.set(true)
    render(<Harness />)

    press(await screen.findByText('edit me please'))
    await settle()
    window.removeEventListener('error', failed)
    expect(failed).not.toHaveBeenCalled()
    expect(editor()).toBeNull()
  })
})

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
  it('keeps touch prose outside the edit button, which opens the editor', async () => {
    $touchPointer.set(true)
    render(<Harness onEdit={vi.fn(async () => {})} />)
    const text = await screen.findByText('edit me please')
    expect(text.closest('button, [role="button"]')).toBeNull()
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
