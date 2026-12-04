// @vitest-environment jsdom
import { AssistantRuntimeProvider, useExternalStoreRuntime } from '@assistant-ui/react'
import type { ThreadMessageLike } from '@assistant-ui/react'
import { act, cleanup, fireEvent, render } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { $composerDraft, clearSessionDraft, mainComposerScope, stashedDraftScopes } from '@/store/composer'

import { composerPlainText, RICH_INPUT_SLOT } from './rich-editor'
import type { ChatBarState } from './types'

import { ChatBar } from './index'

// THE INVARIANT: a paste lands where the caret is, not at the top of the
// draft.
//
// The reported bug: caret in the middle of the sentence, click into the
// transcript, click back, ⌘V — and the text appeared at the very front of the
// message because Chromium's programmatic focus parked the selection at the
// draft's start. Moving that caret to the end is equally wrong, so the caret
// the user leaves is remembered on selectionchange and restored when a
// programmatic focus invents one.
//
// The paste handler is driven through the REAL ChatBar with a real paste event
// on the contentEditable, focused first — the same harness paste-url-is-text
// uses. jsdom has no clipboard, so the event carries a fake DataTransfer.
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
          <ChatBar busy={false} disabled={false} gateway={null} onCancel={vi.fn()} onSubmit={vi.fn(async () => true)} state={state} />
        </I18nProvider>
      </MemoryRouter>
    </AssistantRuntimeProvider>
  )
}

function setup() {
  const { container } = render(<Harness />)
  const editor = container.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)!

  // Draft persistence is module-level: a draft a previous test left behind can
  // be repainted into a fresh editor on mount. These tests own the editor text.
  if (editor.textContent) {
    act(() => {
      editor.textContent = ''
    })
  }

  // jsdom does not implement isContentEditable, so the app's window-level paste
  // router would treat this target as page chrome. Pin it.
  Object.defineProperty(editor, 'isContentEditable', { configurable: true, value: true })

  return editor
}

function pasteInto(editor: HTMLElement, text: string) {
  editor.focus()

  const event = new Event('paste', { bubbles: true, cancelable: true }) as ClipboardEvent

  Object.defineProperty(event, 'clipboardData', {
    value: {
      getData: (type: string) => (type === 'text' || type === 'text/plain' ? text : ''),
      files: [],
      items: []
    }
  })

  act(() => {
    fireEvent(editor, event)
  })

  return event
}

function caretAt(editor: HTMLElement, node: Node, offset: number) {
  const range = document.createRange()

  range.setStart(node, offset)
  range.collapse(true)

  const selection = window.getSelection()!

  selection.removeAllRanges()
  selection.addRange(range)
}

/** Stand-in for the gesture that precedes a real caret move, so the composer's
 *  selectionchange recorder treats the position as the user's own. */
function userGesture(editor: HTMLElement) {
  act(() => {
    fireEvent.keyDown(editor, { key: 'ArrowRight' })
  })
}

function flushSelectionChange() {
  act(() => {
    document.dispatchEvent(new Event('selectionchange'))
  })
}

/** Inject the caret Chromium leaves behind on a programmatic focus: the
 *  boundary sits on the editor element at offset 0. This is NOT a user caret,
 *  and jsdom's focus() will not produce it on its own. */
function simulateChromiumInventedCaret(editor: HTMLElement) {
  caretAt(editor, editor, 0)
  act(() => {
    document.dispatchEvent(new Event('selectionchange'))
  })
}

describe('paste at the caret', () => {
  afterEach(() => {
    // Unmount FIRST: the composer stashes its live draft on unmount, so clearing
    // before cleanup would leave that stash behind for the next test — and the
    // stash is module-level, so it would be restored into the next editor.
    cleanup()

    for (const scope of stashedDraftScopes()) {
      clearSessionDraft(scope)
    }

    mainComposerScope.clear()
    $composerDraft.set('')
  })

  it('inserts mid-text at the caret', () => {
    const editor = setup()

    editor.textContent = 'hello world'
    caretAt(editor, editor.firstChild!, 6)

    pasteInto(editor, 'THERE')

    expect(composerPlainText(editor)).toBe('hello THEREworld')
  })

  it('replaces the selected span', () => {
    const editor = setup()

    editor.textContent = 'abXYef'

    const text = editor.firstChild!
    const range = document.createRange()

    range.setStart(text, 2)
    range.setEnd(text, 4)

    const selection = window.getSelection()!

    selection.removeAllRanges()
    selection.addRange(range)

    pasteInto(editor, 'cd')

    expect(composerPlainText(editor)).toBe('abcdef')
  })

  it('appends into an empty composer', () => {
    const editor = setup()

    pasteInto(editor, 'fresh')

    expect(composerPlainText(editor)).toBe('fresh')
  })

  it('keeps a mid-text caret across a click into the transcript and back', () => {
    const editor = setup()

    editor.textContent = 'fung: 執行副官與財務守門員'
    caretAt(editor, editor.firstChild!, 6)

    // The user moved the caret there with a real gesture…
    userGesture(editor)
    flushSelectionChange()

    // …then clicked into the transcript; Chromium's focus() on the way back
    // parks a caret at the draft's start.
    editor.focus()
    simulateChromiumInventedCaret(editor)

    pasteInto(editor, '現在是')

    expect(composerPlainText(editor)).toBe('fung: 現在是執行副官與財務守門員')
  })

  it('appends when a start caret was never preceded by a user caret', () => {
    const editor = setup()

    editor.textContent = 'hello world'

    // No remembered caret: the invented start caret falls back to the end
    // rather than prepending to the sentence.
    editor.focus()
    simulateChromiumInventedCaret(editor)

    pasteInto(editor, 'Z')

    expect(composerPlainText(editor)).toBe('hello worldZ')
  })

  // The same offset 0 is two different things: Chromium's litter (above) and a
  // caret the user deliberately put on the first character. The three ways to
  // get there below must all insert AT the front — the start-caret guard is
  // only allowed to veto a caret nothing the user did accounts for.
  it('inserts at the front when the user clicked the first character', () => {
    const editor = setup()

    editor.textContent = 'hello world'

    // pointerdown lands first (it is what places the click caret), then the
    // caret is on character 0, then focus, then the selectionchange echo.
    act(() => {
      fireEvent.pointerDown(editor, { button: 0 })
    })
    caretAt(editor, editor.firstChild!, 0)
    editor.focus()
    flushSelectionChange()

    pasteInto(editor, 'Z')

    expect(composerPlainText(editor)).toBe('Zhello world')
  })

  it('inserts at the front after Home', () => {
    const editor = setup()

    editor.textContent = 'hello world'

    act(() => {
      fireEvent.keyDown(editor, { key: 'Home' })
    })
    caretAt(editor, editor.firstChild!, 0)
    flushSelectionChange()

    pasteInto(editor, 'Z')

    expect(composerPlainText(editor)).toBe('Zhello world')
  })

  it('inserts at the front after ⌘↑', () => {
    const editor = setup()

    editor.textContent = 'hello world'

    act(() => {
      fireEvent.keyDown(editor, { key: 'ArrowUp', metaKey: true })
    })
    caretAt(editor, editor.firstChild!, 0)
    flushSelectionChange()

    pasteInto(editor, 'Z')

    expect(composerPlainText(editor)).toBe('Zhello world')
  })

  it('keeps a front caret across a pause between the click and the paste', () => {
    const editor = setup()

    editor.textContent = 'hello world'

    act(() => {
      fireEvent.pointerDown(editor, { button: 0 })
    })
    caretAt(editor, editor.firstChild!, 0)
    editor.focus()
    flushSelectionChange()

    // The old gate was a 250 ms wall-clock window, so a pause could expire it.
    // Push the clock forward five seconds: the pointer epoch is claimed by a
    // selectionchange, not by time, so nothing here may depend on the pause.
    const base = performance.now()
    const clock = vi.spyOn(performance, 'now').mockReturnValue(base + 5_000)

    try {
      pasteInto(editor, 'Z')
    } finally {
      clock.mockRestore()
    }

    expect(composerPlainText(editor)).toBe('Zhello world')
  })
})
