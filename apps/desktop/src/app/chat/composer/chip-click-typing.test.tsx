// @vitest-environment jsdom
// A chip's label is an ordinary text node inside a contenteditable=false span.
// A click on it leaves the selection in that label with the editor still
// focused, where Chromium drops every key and a paste rewrites the label while
// the sent reference stays the same (#175888).
import { AssistantRuntimeProvider, useExternalStoreRuntime } from '@assistant-ui/react'
import type { ThreadMessageLike } from '@assistant-ui/react'
import { act, cleanup, fireEvent, render } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { mainComposerScope } from '@/store/composer'

import {
  composerPlainText,
  insertComposerContentsAtCaret,
  renderComposerContents,
  RICH_INPUT_SLOT
} from './rich-editor'
import type { ChatBarState } from './types'

import { ChatBar } from './index'

afterEach(() => {
  cleanup()
  mainComposerScope.clear()
})

const state: ChatBarState = {
  model: { canSwitch: false, model: '', provider: '' },
  tools: { enabled: false, label: '' },
  voice: { enabled: false, active: false }
}

function Harness() {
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
            onSubmit={vi.fn(async () => true)}
            state={state}
          />
        </I18nProvider>
      </MemoryRouter>
    </AssistantRuntimeProvider>
  )
}

/** The message box holding a file chip and a word, and the chip's label node. */
async function boxWithChip() {
  const { container } = render(<Harness />)
  const editor = container.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)!

  await act(async () => {
    renderComposerContents(editor, '@file:`memo.txt` hello')
    fireEvent.input(editor)
  })

  const chip = editor.querySelector<HTMLElement>('[data-ref-text]')!

  return { chip, editor, label: chip.lastChild!, word: chip.nextSibling! }
}

it.each([
  ['a click on the chip', 3, false],
  ['a selection dragged from the text back onto the chip', 3, true]
])('%s never leaves the selection starting inside the chip', async (_name, offset, dragged) => {
  const { chip, editor, label, word } = await boxWithChip()

  window
    .getSelection()!
    .setBaseAndExtent(label, offset, dragged ? word : label, dragged ? word.textContent!.length : offset)
  await act(async () => {
    fireEvent.mouseUp(editor)
  })

  const range = window.getSelection()!.getRangeAt(0)

  expect(chip.contains(range.startContainer)).toBe(false)
  expect(range.toString()).toBe(dragged ? ' hello' : '')
})

it('a paste with the caret in a chip lands behind it, not in its label', async () => {
  const { editor, label } = await boxWithChip()

  window.getSelection()!.collapse(label, 3)
  insertComposerContentsAtCaret(editor, 'PASTED')

  expect(label.textContent).toBe('memo.txt')
  expect(composerPlainText(editor)).toBe('@file:`memo.txt`PASTED hello')
})
