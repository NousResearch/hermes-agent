// @vitest-environment jsdom
// The main chat composer shares useComposerUndo with the edit composer and has
// the same two blind spots: Chromium runs a cut and an intra-editor text drag
// without a React-visible beforeinput (deleteByCut / insertFromDrop never reach
// the onBeforeInput polyfill), so the pre-edit snapshot has to be banked from
// the native `cut` / `drop` events instead — or ⌘Z skips the cut entirely
// (#115462, main-composer sibling of the edit-composer fix).
import { AssistantRuntimeProvider, useExternalStoreRuntime } from '@assistant-ui/react'
import type { ThreadMessageLike } from '@assistant-ui/react'
import { act, cleanup, fireEvent, render } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, describe, expect, it, onTestFinished, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { mainComposerScope } from '@/store/composer'

import {
  caretOffsetInEditor,
  composerPlainText,
  placeCaretAtOffset,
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

async function openComposer() {
  const { container } = render(<Harness />)
  const editor = container.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)!

  // jsdom does not make contenteditable focusable like Chromium does.
  editor.tabIndex = 0

  await act(async () => {
    editor.focus()
    editor.textContent = 'one two three four'
    fireEvent.input(editor)
  })

  return editor
}

function select(editor: HTMLElement, start: number, end: number) {
  const text = editor.firstChild!

  if (text.nodeType !== Node.TEXT_NODE) {
    throw new Error('expected a text node editor')
  }

  const range = window.document.createRange()
  range.setStart(text, start)
  range.setEnd(text, end)
  const selection = window.getSelection()
  selection?.removeAllRanges()
  selection?.addRange(range)
}

async function undo(editor: HTMLElement) {
  await act(async () => {
    editor.focus()
    fireEvent.keyDown(editor, { key: 'z', metaKey: true })
  })
}

// Chromium's cut: a cancelable `cut` event, then the DOM mutation, then
// `input` deleteByCut (jsdom has no editing pipeline, so the mutation is
// applied where the pipeline would).
async function cutSelection(editor: HTMLElement) {
  await act(async () => {
    fireEvent.cut(editor)
    editor.textContent = editor.textContent!.replace(' three', '')
    fireEvent.input(editor)
  })
}

// Chromium's intra-editor drag-move: a plain-text `drop` (no attachment MIME),
// then the mutation, then `input` insertFromDrop.
async function dropText(editor: HTMLElement, dragged: string) {
  await act(async () => {
    fireEvent.drop(editor, { dataTransfer: { types: ['text/plain'], files: [], items: [], getData: () => dragged } })
    editor.textContent = editor.textContent!.replace(` ${dragged}`, '') + ` ${dragged}`
    fireEvent.input(editor)
  })
}

describe('main composer undo — cut and drag coverage', () => {
  it('undo restores text removed by a cut', async () => {
    const editor = await openComposer()

    select(editor, 8, 14) // " three"
    await cutSelection(editor)
    expect(editor.textContent).toBe('one two four')

    await undo(editor)
    expect(editor.textContent).toBe('one two three four')
  })

  it('undo restores text after a drag-move within the editor', async () => {
    const editor = await openComposer()

    select(editor, 9, 12) // "two"
    await dropText(editor, 'two')
    expect(editor.textContent).toBe('one three four two')

    await undo(editor)
    expect(editor.textContent).toBe('one two three four')
  })
})

/** Repaint the focused editor with `text` (refs become chips) and put the caret at `caret`. */
async function draftWithCaret(editor: HTMLElement, text: string, caret: number) {
  await act(async () => {
    editor.focus()
    renderComposerContents(editor, text)
    placeCaretAtOffset(editor, caret)
    fireEvent.input(editor)
  })
}

async function press(editor: HTMLElement, init: KeyboardEventInit) {
  let allowed = true

  await act(async () => {
    allowed = fireEvent.keyDown(editor, init)
  })

  return allowed
}

const draftState = (editor: HTMLElement) => ({
  caret: caretOffsetInEditor(editor),
  chips: [...editor.querySelectorAll<HTMLElement>('[data-ref-text]')].map(chip => chip.dataset.refText),
  text: composerPlainText(editor)
})

describe('main composer undo — keys the composer edits itself', () => {
  const CHIP = '@file:`a/b.ts`'

  it.each([
    ['Backspace after a chip', `see ${CHIP} now`, 4 + CHIP.length, { key: 'Backspace' }, 'see now'],
    ['Space after a typed link', 'go https://a.dev', 16, { key: ' ' }, 'go @url:`https://a.dev` '],
    ['Space after a typed path', 'go @src/x', 9, { key: ' ' }, 'go @file:`src/x` ']
  ])('%s is one undo step that restores text, chips and caret', async (_name, text, caret, key, edited) => {
    const editor = await openComposer()

    await draftWithCaret(editor, text, caret)
    const before = draftState(editor)

    expect(await press(editor, key)).toBe(false)
    const after = draftState(editor)
    expect(after.text).toBe(edited)

    await undo(editor)
    expect(draftState(editor)).toEqual(before)

    await press(editor, { key: 'z', metaKey: true, shiftKey: true })
    expect(draftState(editor)).toEqual(after)
  })

  it.each(['Backspace', 'Delete'])('%s over a selection holding a chip and a line break undoes whole', async key => {
    const editor = await openComposer()
    const text = `one\n${CHIP} two`

    await draftWithCaret(editor, text, 0)
    const range = window.document.createRange()
    range.setStart(editor.firstChild!, 1)
    range.setEnd(editor.lastChild!, 2)
    window.getSelection()!.removeAllRanges()
    window.getSelection()!.addRange(range)

    expect(await press(editor, { key })).toBe(false)
    expect(composerPlainText(editor)).toBe('owo')

    await undo(editor)
    expect(draftState(editor)).toEqual({ caret: 1, chips: [CHIP], text })
  })

  it.each(['Backspace', 'Delete', ' '])('a plain %j never copies the draft', async key => {
    const editor = await openComposer()

    await draftWithCaret(editor, `one ${CHIP}\ntwo`, 4 + CHIP.length + 3)
    const clone = vi.spyOn(Range.prototype, 'cloneContents')
    onTestFinished(() => clone.mockRestore())

    // Left to the browser, as before.
    expect(await press(editor, { key })).toBe(true)
    expect(clone).not.toHaveBeenCalled()
  })
})
