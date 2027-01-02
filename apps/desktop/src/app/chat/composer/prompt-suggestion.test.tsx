// @vitest-environment jsdom
// Next-prompt ghost text in the main composer: the gateway's `prompt.suggestion` for the newest
// finished turn paints as the empty editor's placeholder, Tab/Right/the key badge fill the draft
// (never send), typing hides it, Esc dismisses it, and a stale or foreign suggestion never paints.
import { AssistantRuntimeProvider, useExternalStoreRuntime } from '@assistant-ui/react'
import type { ThreadMessageLike } from '@assistant-ui/react'
import { act, cleanup, fireEvent, render, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { mainComposerScope } from '@/store/composer'
import { setComposerAutopredict } from '@/store/composer-autopredict'
import { $promptSuggestionTracks, notePromptSuggestionFrame } from '@/store/prompt-suggestion'

import { RICH_INPUT_SLOT } from './rich-editor'
import type { ChatBarState } from './types'

import { ChatBar } from './index'

// A fresh session per test: an unsent draft is stashed per session and would follow into the next.
let sessionCounter = 0
let SID = ''
const SUGGESTION = 'now run the tests'

const state: ChatBarState = {
  model: { canSwitch: false, model: '', provider: '' },
  tools: { enabled: false, label: '' },
  voice: { enabled: false, active: false }
}

beforeEach(() => {
  $promptSuggestionTracks.set({})
  setComposerAutopredict(true)
  SID = `session-${++sessionCounter}`
})

afterEach(() => {
  cleanup()
  mainComposerScope.clear()
  setComposerAutopredict(true)
  $promptSuggestionTracks.set({})
})

function Harness({ busy = false, onSubmit }: { busy?: boolean; onSubmit: () => Promise<boolean> }) {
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
            busy={busy}
            disabled={false}
            gateway={null}
            onCancel={vi.fn()}
            onSubmit={onSubmit}
            sessionId={SID}
            state={state}
          />
        </I18nProvider>
      </MemoryRouter>
    </AssistantRuntimeProvider>
  )
}

function openComposer(busy = false) {
  const onSubmit = vi.fn(async () => true)
  const view = render(<Harness busy={busy} onSubmit={onSubmit} />)
  const editor = view.container.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)!

  // jsdom does not make contenteditable focusable like Chromium does.
  editor.tabIndex = 0
  act(() => editor.focus())

  return { ...view, editor, onSubmit }
}

/** One finished turn, then its suggestion, as the gateway orders them. */
function finishTurn(turnId: string, text = SUGGESTION, sessionId: string = SID, suggestionTurnId = turnId) {
  act(() => {
    notePromptSuggestionFrame(sessionId, { payload: { turn_id: turnId }, type: 'message.start' })
    notePromptSuggestionFrame(sessionId, { payload: {}, type: 'message.complete' })
    notePromptSuggestionFrame(sessionId, { payload: { text, turn_id: suggestionTurnId }, type: 'prompt.suggestion' })
  })
}

const hint = (container: HTMLElement) =>
  container.querySelector<HTMLButtonElement>('[data-slot="composer-prompt-suggestion-hint"]')

function type(editor: HTMLElement, text: string) {
  act(() => {
    editor.textContent = text
    fireEvent.input(editor)
  })
}

describe('composer next-prompt suggestion', () => {
  it('paints the newest finished turn’s suggestion as the placeholder with a key hint', () => {
    const { container, editor } = openComposer()

    expect(editor.hasAttribute('data-prompt-suggestion')).toBe(false)
    expect(hint(container)).toBeNull()

    finishTurn('turn-1')

    expect(editor.getAttribute('data-placeholder')).toBe(SUGGESTION)
    expect(editor.getAttribute('aria-placeholder')).toBe(SUGGESTION)
    expect(editor.hasAttribute('data-prompt-suggestion')).toBe(true)
    expect(hint(container)?.textContent).toBe('Tab')
  })

  it('Tab fills the draft with the suggestion and sends nothing', () => {
    const { editor, onSubmit } = openComposer()
    finishTurn('turn-1')

    let defaultAllowed = true
    act(() => {
      defaultAllowed = fireEvent.keyDown(editor, { key: 'Tab' })
    })

    expect(defaultAllowed).toBe(false)
    expect(editor.textContent).toBe(SUGGESTION)
    expect(onSubmit).not.toHaveBeenCalled()
  })

  it('Tab accepts the painted suggestion once, then the next Tab moves focus on', () => {
    const { editor, onSubmit } = openComposer()
    finishTurn('turn-1')

    let firstAllowed = true
    act(() => {
      firstAllowed = fireEvent.keyDown(editor, { key: 'Tab' })
    })

    // Taken: the suggestion becomes the draft and the composer keeps the caret.
    expect(firstAllowed).toBe(false)
    expect(editor.textContent).toBe(SUGGESTION)
    expect(editor.ownerDocument.activeElement).toBe(editor)
    expect(onSubmit).not.toHaveBeenCalled()

    // Nothing is offered over a filled draft, so this Tab is the browser's and
    // moves focus to the next control (the model picker) instead of re-filling.
    let secondAllowed = false
    act(() => {
      secondAllowed = fireEvent.keyDown(editor, { key: 'Tab' })
    })

    expect(secondAllowed).toBe(true)
    expect(editor.textContent).toBe(SUGGESTION)
    expect(onSubmit).not.toHaveBeenCalled()
  })

  it('Right arrow at the empty draft and a click on the hint accept too', () => {
    const first = openComposer()
    finishTurn('turn-1')
    act(() => {
      fireEvent.keyDown(first.editor, { key: 'ArrowRight' })
    })
    expect(first.editor.textContent).toBe(SUGGESTION)
    cleanup()
    mainComposerScope.clear()
    SID = `session-${++sessionCounter}`
    finishTurn('turn-1')

    const second = openComposer()
    act(() => {
      fireEvent.click(hint(second.container)!)
    })
    expect(second.editor.textContent).toBe(SUGGESTION)
    expect(second.onSubmit).not.toHaveBeenCalled()
  })

  it('Enter on the empty composer never sends the ghost', () => {
    const { editor, onSubmit } = openComposer()
    finishTurn('turn-1')

    act(() => {
      fireEvent.keyDown(editor, { key: 'Enter' })
    })

    expect(onSubmit).not.toHaveBeenCalled()
    expect(editor.textContent).toBe('')
  })

  it('typing hides it; clearing the draft back to empty shows it again', async () => {
    const { container, editor } = openComposer()
    finishTurn('turn-1')

    // Typed text reaches the draft store on the editor's next flush; CSS hides the ghost at once.
    type(editor, 'x')
    await waitFor(() => expect(editor.hasAttribute('data-prompt-suggestion')).toBe(false))
    expect(editor.getAttribute('data-placeholder')).not.toBe(SUGGESTION)
    expect(hint(container)).toBeNull()

    // Tab with a draft keeps its old behaviour: nothing is replaced.
    act(() => {
      fireEvent.keyDown(editor, { key: 'Tab' })
    })
    expect(editor.textContent).toBe('x')

    type(editor, '')
    await waitFor(() => expect(editor.getAttribute('data-placeholder')).toBe(SUGGESTION))
  })

  it('Esc dismisses it until the next turn’s suggestion', () => {
    const { container, editor } = openComposer()
    finishTurn('turn-1')

    act(() => {
      fireEvent.keyDown(editor, { key: 'Escape' })
    })

    expect(editor.hasAttribute('data-prompt-suggestion')).toBe(false)
    expect(hint(container)).toBeNull()

    finishTurn('turn-2', 'open the report')
    expect(editor.getAttribute('data-placeholder')).toBe('open the report')
  })

  it('stays off while composer autopredict is disabled and returns when re-enabled', () => {
    setComposerAutopredict(false)
    const { container, editor } = openComposer()

    finishTurn('turn-1')

    expect(editor.hasAttribute('data-prompt-suggestion')).toBe(false)
    expect(hint(container)).toBeNull()

    // Tab belongs to the editor again while the ghost is off.
    let defaultAllowed = false
    act(() => {
      defaultAllowed = fireEvent.keyDown(editor, { key: 'Tab' })
    })
    expect(defaultAllowed).toBe(true)
    expect(editor.textContent).toBe('')

    act(() => setComposerAutopredict(true))
    expect(editor.getAttribute('data-placeholder')).toBe(SUGGESTION)
    expect(hint(container)?.textContent).toBe('Tab')

    // Turning it back off takes the painted suggestion away at once.
    act(() => setComposerAutopredict(false))
    expect(editor.hasAttribute('data-prompt-suggestion')).toBe(false)
    expect(hint(container)).toBeNull()
  })

  it('never paints a suggestion for an older turn, or for another session', () => {
    const { editor } = openComposer()

    finishTurn('turn-2', SUGGESTION, SID, 'turn-1')
    expect(editor.hasAttribute('data-prompt-suggestion')).toBe(false)

    finishTurn('turn-3', SUGGESTION, `${SID}-other`)
    expect(editor.hasAttribute('data-prompt-suggestion')).toBe(false)
  })

  it('stays away while a turn runs', () => {
    const { editor } = openComposer(true)
    finishTurn('turn-1')

    expect(editor.hasAttribute('data-prompt-suggestion')).toBe(false)
  })

  it('with no suggestion, Tab, Right arrow and Esc keep their old behaviour', () => {
    const { editor } = openComposer()

    for (const key of ['Tab', 'ArrowRight', 'Escape']) {
      let defaultAllowed = false
      act(() => {
        defaultAllowed = fireEvent.keyDown(editor, { key })
      })
      expect({ key, defaultAllowed }).toEqual({ key, defaultAllowed: true })
    }

    expect(editor.textContent).toBe('')
  })

  it('match-as-you-type shows the remaining inline suffix via HistoryGhost and accepts without a newline', async () => {
    const { container, editor } = openComposer()
    const rectSpy = vi
      .spyOn(Element.prototype, 'getClientRects')
      .mockReturnValue([{ top: 0 }] as unknown as DOMRectList)

    try {
      finishTurn('turn-1')
      editor.focus()
      type(editor, 'NOW ')
      const range = window.document.createRange()

      range.selectNodeContents(editor)
      range.collapse(false)
      window.getSelection()?.removeAllRanges()
      window.getSelection()?.addRange(range)
      window.document.dispatchEvent(new Event('selectionchange'))

      await waitFor(() =>
        expect(container.querySelector('[data-slot="composer-history-ghost"]')?.textContent).toContain(
          SUGGESTION.slice(4)
        )
      )
      expect(editor.hasAttribute('data-prompt-suggestion')).toBe(false)

      act(() => {
        editor.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, cancelable: true, key: 'Tab' }))
      })

      expect(editor.querySelector('br')).toBeNull()
      expect(editor.textContent).toBe(`NOW ${SUGGESTION.slice(4)}`)
    } finally {
      rectSpy.mockRestore()
    }
  })
})
