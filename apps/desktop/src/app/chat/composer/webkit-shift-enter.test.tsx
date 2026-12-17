// @vitest-environment jsdom
import { AssistantRuntimeProvider, useExternalStoreRuntime } from '@assistant-ui/react'
import type { ThreadMessageLike } from '@assistant-ui/react'
import { cleanup, fireEvent, render } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { mainComposerScope } from '@/store/composer'

import { composerPlainText, renderComposerContents, RICH_INPUT_SLOT } from './rich-editor'
import { placeCaretAtEnd } from './test-utils'
import type { ChatBarState } from './types'

import { ChatBar } from './index'

afterEach(() => {
  cleanup()
  mainComposerScope.clear()
})

// Safari stores Shift+Enter as a block (`text<div><br></div>`), which the editor's
// cleanup reads as Chromium's junk, so a trailing break vanished from the draft
// (#152086). On WebKit the keydown handler inserts the editor's own <br> instead;
// Chromium's native one is already that shape and is left to the browser.
// Driven through the REAL ChatBar with a keydown on its contentEditable; the vendor
// string is the engine signal and jsdom ships Safari's, so each case pins it.
const state: ChatBarState = {
  model: { canSwitch: false, model: '', provider: '' },
  tools: { enabled: false, label: '' },
  voice: { enabled: false, active: false }
}

function Harness() {
  // The adapter's message generic infers to `never` from an empty array, so the empty
  // store is typed explicitly; the runtime only satisfies ChatBar's provider.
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
          <ChatBar busy={false} disabled={false} gateway={null} onCancel={vi.fn()} onSubmit={vi.fn(async () => true)} state={state} />
        </I18nProvider>
      </MemoryRouter>
    </AssistantRuntimeProvider>
  )
}

function mountEditor(vendor: string): HTMLElement {
  Object.defineProperty(window.navigator, 'vendor', { configurable: true, value: vendor })

  const { container } = render(<Harness />)
  const editor = container.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)!

  // jsdom does not implement isContentEditable; the real element has it.
  Object.defineProperty(editor, 'isContentEditable', { configurable: true, value: true })
  editor.focus()
  renderComposerContents(editor, 'Test')
  placeCaretAtEnd(editor)

  return editor
}

/** The keydown a Shift+Enter produces, dispatched; asserted on after the handler. */
function shiftEnter(editor: HTMLElement): KeyboardEvent {
  const event = new KeyboardEvent('keydown', { key: 'Enter', shiftKey: true, bubbles: true, cancelable: true })

  fireEvent(editor, event)

  return event
}

describe('Shift+Enter in the composer', () => {
  it('on WebKit the handler inserts the break itself and cancels the native one', () => {
    const editor = mountEditor('Apple Computer, Inc.')

    expect(shiftEnter(editor).defaultPrevented).toBe(true)
    expect(editor.innerHTML).toBe('Test<br><br>')
    expect(composerPlainText(editor)).toBe('Test\n\n')
  })

  it('on WebKit an empty composer keeps the native path', () => {
    // Nothing to anchor a break to: the block WebKit leaves is cleaned up, as before.
    const editor = mountEditor('Apple Computer, Inc.')

    renderComposerContents(editor, '')
    placeCaretAtEnd(editor)

    expect(shiftEnter(editor).defaultPrevented).toBe(false)
    expect(editor.innerHTML).toBe('')
  })

  it('on Chromium the native break is left to the browser', () => {
    const editor = mountEditor('Google LLC')

    expect(shiftEnter(editor).defaultPrevented).toBe(false)
    expect(editor.innerHTML).toBe('Test')
  })
})
