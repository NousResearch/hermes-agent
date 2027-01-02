// A paste while an input method still holds uncommitted text (#179701). Inserting it ourselves edits
// the DOM under the composition, and on Windows the text then lands twice and the user's words are
// lost, so the browser does the paste, as plain text. jsdom pastes nothing by itself: what is pinned
// is that neither editor touches its own DOM and that the browser is asked for plain text.
import {
  AssistantRuntimeProvider,
  ExportedMessageRepository,
  type ThreadMessage,
  type ThreadMessageLike,
  useExternalStoreRuntime
} from '@assistant-ui/react'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import {
  assistantMessage,
  stubThreadEnvironment,
  stubThreadViewportSize,
  userMessage
} from '@/components/assistant-ui/test-utils'
import { Thread } from '@/components/assistant-ui/thread'
import { I18nProvider } from '@/i18n'
import { useIncrementalExternalStoreRuntime } from '@/lib/incremental-external-store-runtime'
import { $composerDraft, clearSessionDraft, freshDraftScope, mainComposerScope } from '@/store/composer'

import { composerPlainText } from './rich-editor'
import type { ChatBarState } from './types'

import { ChatBar } from './index'

stubThreadEnvironment()
stubThreadViewportSize()

afterEach(() => {
  cleanup()
  $composerDraft.set('')
  clearSessionDraft(freshDraftScope())
  mainComposerScope.clear()
})

const state: ChatBarState = {
  model: { canSwitch: false, model: '', provider: '' },
  tools: { enabled: false, label: '' },
  voice: { enabled: false, active: false }
}

const onAttachPastedText = vi.fn(async () => true)

function MessageBox() {
  const runtime = useExternalStoreRuntime({
    convertMessage: (message: ThreadMessageLike) => message,
    isRunning: false,
    messages: [] as ThreadMessageLike[],
    onNew: async () => {}
  })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <MemoryRouter>
        <I18nProvider configClient={null} initialLocale="en">
          <ChatBar
            busy={false}
            disabled={false}
            gateway={null}
            onAttachPastedText={onAttachPastedText}
            onCancel={vi.fn()}
            onSubmit={vi.fn(async () => true)}
            state={state}
          />
        </I18nProvider>
      </MemoryRouter>
    </AssistantRuntimeProvider>
  )
}

function SentMessage() {
  const runtime = useIncrementalExternalStoreRuntime<ThreadMessage>({
    messageRepository: ExportedMessageRepository.fromArray([userMessage(), assistantMessage()]),
    isRunning: false,
    setMessages: () => {},
    onNew: async () => {},
    onEdit: async () => {},
    onCancel: async () => {},
    onReload: async () => {}
  })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <Thread />
    </AssistantRuntimeProvider>
  )
}

const openEditor = {
  'the message box': async () => {
    render(<MessageBox />)

    return screen.findByRole('textbox')
  },
  'a sent message being edited': async () => {
    render(<SentMessage />)
    fireEvent.click(await screen.findByRole('button', { name: 'Edit message' }))

    return screen.findByRole('textbox', { name: 'Edit message' })
  }
}

function paste(editor: HTMLElement, text: string) {
  // jsdom has no isContentEditable; without it the window's paste router takes the event.
  Object.defineProperty(editor, 'isContentEditable', { configurable: true, value: true })
  editor.focus()

  // `false` = the app handled it itself (preventDefault).
  const native = fireEvent.paste(editor, {
    clipboardData: { files: [], getData: (type: string) => (type.startsWith('text/html') ? '' : text), items: [] }
  })

  return { native, takes: editor.getAttribute('contenteditable') }
}

it.each(Object.entries(openEditor))(
  'a paste into %s mid-composition is the browser\'s, as plain text',
  async (_name, open) => {
    const editor = await open()
    const before = composerPlainText(editor)

    fireEvent.compositionStart(editor)
    expect(paste(editor, 'PASTED')).toEqual({ native: true, takes: 'plaintext-only' })
    expect(composerPlainText(editor)).toBe(before)
    await waitFor(() => expect(editor.getAttribute('contenteditable')).toBe('true'))

    // Composition over: pastes are the composer's own again.
    fireEvent.compositionEnd(editor, { data: '' })
    act(() => void expect(paste(editor, 'PASTED').native).toBe(false))
    expect(composerPlainText(editor)).toContain('PASTED')
  }
)

it.each(Object.entries(openEditor))('undo after a paste into %s mid-composition removes only the paste', async (_name, open) => {
  const editor = await open()

  // The words typed so far, the last of them still uncommitted.
  editor.textContent = 'earlier words きょうは'
  fireEvent.compositionStart(editor)
  paste(editor, 'PASTED')
  editor.textContent += 'PASTED' // what the browser does
  fireEvent.compositionEnd(editor, { data: '' })
  act(() => void fireEvent.keyDown(editor, { ctrlKey: true, key: 'z' }))

  expect(composerPlainText(editor)).toBe('earlier words きょうは')
})

it('a long paste mid-composition still becomes a file', async () => {
  const editor = await openEditor['the message box']()
  const long = 'a line of the pasted log\n'.repeat(1000).trim()

  fireEvent.compositionStart(editor)
  expect(paste(editor, long).native).toBe(false)
  expect(onAttachPastedText).toHaveBeenCalledWith(long)
  expect(composerPlainText(editor).trim()).toBe('')
})
