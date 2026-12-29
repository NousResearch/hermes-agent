// @vitest-environment jsdom
// A phone keyboard's only line-break key is Return, so on touch it opens a line
// and the Send button sends (#156562).
import { AssistantRuntimeProvider, useExternalStoreRuntime } from '@assistant-ui/react'
import type { ThreadMessageLike } from '@assistant-ui/react'
import { act, cleanup, fireEvent, render, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { $touchPointer } from '@/lib/touch-interaction'
import { mainComposerScope } from '@/store/composer'
import { setReactionsEnabled } from '@/store/reactions-enabled'

import { composerPlainText, placeCaretEnd, renderComposerContents, RICH_INPUT_SLOT } from './rich-editor'
import type { ChatBarState } from './types'

import { ChatBar } from './index'

const state: ChatBarState = {
  model: { canSwitch: false, model: '', provider: '' },
  tools: { enabled: false, label: '' },
  voice: { enabled: false, active: false }
}

function Harness({ onSubmit }: { onSubmit: (text: string) => Promise<boolean> }) {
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
            onCancel={vi.fn()}
            onSteer={vi.fn(async () => true)}
            onSubmit={onSubmit}
            state={state}
          />
        </I18nProvider>
      </MemoryRouter>
    </AssistantRuntimeProvider>
  )
}

beforeEach(() => {
  setReactionsEnabled(true)
  vi.stubGlobal('fetch', vi.fn(async () => new Response('[]', { headers: { 'content-type': 'application/json' } })))
  window.document.documentElement.dataset.hermesDesktopHost = 'browser'
  $touchPointer.set(true)
})

afterEach(() => {
  cleanup()
  $touchPointer.set(false)
  mainComposerScope.clear()
  setReactionsEnabled(false)
  window.document.documentElement.removeAttribute('data-hermes-desktop-host')
  vi.unstubAllGlobals()
})

async function mountWith(text: string) {
  const onSubmit = vi.fn(async (_text: string) => true)
  const { container } = render(<Harness onSubmit={onSubmit} />)
  const editor = container.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)!

  // jsdom does not make contenteditable focusable like Chromium does.
  editor.tabIndex = 0

  await act(async () => {
    editor.focus()
    editor.textContent = text
    placeCaretEnd(editor)
    fireEvent.input(editor)
  })

  return { container, editor, onSubmit }
}

/** A keypress as the browser runs it: keydown, then its own edit unless prevented. */
const pressReturn = (editor: HTMLElement, shiftKey = false) =>
  act(async () => {
    if (fireEvent.keyDown(editor, { key: 'Enter', shiftKey })) {
      const inputType = shiftKey ? 'insertLineBreak' : 'insertParagraph'

      editor.dispatchEvent(new InputEvent('beforeinput', { bubbles: true, cancelable: true, inputType }))
    }
  })

describe('composer Return on touch (#156562)', () => {
  it('opens one line per press and sends nothing', async () => {
    const { editor, onSubmit } = await mountWith('one')

    await pressReturn(editor)
    await pressReturn(editor, true)

    expect(onSubmit).not.toHaveBeenCalled()
    expect(composerPlainText(editor)).toBe('one\n\n')

    // A reloaded draft paints the open line again: a trailing <br> alone has no height.
    renderComposerContents(editor, 'one\n')
    expect(editor.querySelectorAll('br')).toHaveLength(2)
    expect(composerPlainText(editor)).toBe('one\n')
  })

  it('sends from the button while the keyboard still holds the last word', async () => {
    const { container, editor, onSubmit } = await mountWith('call the plumber')

    await waitFor(() => expect(container.querySelector('button[type="submit"]:not([disabled])')).not.toBeNull())
    fireEvent.compositionStart(editor)

    const send = container.querySelector<HTMLButtonElement>('button[type="submit"]')!
    const tap = { clientX: 10, clientY: 10, isPrimary: true, pointerId: 1, pointerType: 'touch' }

    await act(async () => {
      fireEvent.pointerDown(send, tap)
      fireEvent.pointerUp(send, tap)
    })

    await waitFor(() => expect(onSubmit).toHaveBeenCalledTimes(1))
    expect(onSubmit.mock.calls[0][0]).toBe('call the plumber')
  })
})
