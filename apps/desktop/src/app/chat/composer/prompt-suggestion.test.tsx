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
import { composerHost } from '@/sdk/composer'
import { mainComposerScope } from '@/store/composer'
import { setComposerAutopredict } from '@/store/composer-autopredict'
import { $gatewayActivationEpoch } from '@/store/gateway-activation-epoch'
import { $promptSuggestionTracks, notePromptSuggestionFrame } from '@/store/prompt-suggestion'
import {
  $activeSessionId,
  $connection,
  $selectedStoredSessionId,
  forgetSessionOwnerHintsForSession,
  setSessionOwnerHint
} from '@/store/session'

import { RICH_INPUT_SLOT } from './rich-editor'
import { placeCaretAtEnd } from './test-utils'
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
            queueSessionKey={SID}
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

describe('plugin prompt predictions', () => {
  const owner = { connectionId: 'local', profile: 'writer' }
  const begin = () => composerHost.beginPredictions({ ...owner, sessionId: SID })
  const offer = (suggestions: string[]) => {
    const handle = begin()
    return handle && composerHost.setPredictions(handle, suggestions) ? handle : null
  }
  const tab = (editor: HTMLElement, shiftKey = false) => fireEvent.keyDown(editor, { key: 'Tab', shiftKey })

  beforeEach(() => {
    $connection.set({
      connectionId: 'local',
      baseUrl: 'http://localhost',
      wsUrl: 'ws://localhost',
      token: '',
      logs: [],
      isFullscreen: false,
      nativeOverlayWidth: 0,
      windowButtonPosition: null
    })
    setSessionOwnerHint(SID, owner)
    $activeSessionId.set(SID)
    $selectedStoredSessionId.set(SID)
  })

  afterEach(() => {
    cleanup()
    $activeSessionId.set(null)
    $selectedStoredSessionId.set(null)
    forgetSessionOwnerHintsForSession(SID)
    $connection.set(null)
  })

  function publish(texts = ['First', 'Second']) {
    let handle: ReturnType<typeof offer> = null
    act(() => {
      handle = offer(texts)
    })
    expect(handle).not.toBeNull()
    return handle!
  }

  function delayedOffer() {
    const handle = begin()
    expect(handle).not.toBeNull()
    const { promise, resolve } = Promise.withResolvers<string[]>()
    const result = promise.then(suggestions => composerHost.setPredictions(handle!, suggestions))
    return { resolve, result }
  }

  it.each(['A → B → A', 'next turn', 'same-id gateway activation', 'runtime rebind', 'off → on'])(
    'rejects a delayed prediction after %s even without a replacement request',
    async reason => {
      const { editor, onSubmit } = openComposer()
      finishTurn('one')
      const old = delayedOffer()
      if (reason === 'next turn') {
        finishTurn('two')
      } else if (reason === 'same-id gateway activation') {
        act(() => $gatewayActivationEpoch.set($gatewayActivationEpoch.get() + 1))
      } else if (reason === 'off → on') {
        act(() => setComposerAutopredict(false))
        act(() => setComposerAutopredict(true))
      } else {
        const source = reason === 'runtime rebind' ? $activeSessionId : $selectedStoredSessionId
        act(() => {
          source.set('other')
          source.set(SID)
        })
      }
      await act(async () => {
        old.resolve(['Stale'])
        expect(await old.result).toBe(false)
      })
      expect(tab(editor)).toBe(false)
      expect(composerHost.predictionSelection.get()).toBeNull()
      expect(editor.textContent).toBe(SUGGESTION)
      publish(['Fresh'])
      expect(tab(editor)).toBe(false)
      expect(editor.textContent).toBe('Fresh')
      expect(onSubmit).not.toHaveBeenCalled()
    }
  )

  it.each(['before', 'after'])('rejects an older refresh resolving %s its replacement', async order => {
    const { editor } = openComposer()
    publish(['Visible'])
    const old = delayedOffer()
    const fresh = delayedOffer()
    const finish = async (request: ReturnType<typeof delayedOffer>, text: string, accepted: boolean) => {
      await act(async () => {
        request.resolve([text])
        expect(await request.result).toBe(accepted)
      })
    }
    if (order === 'before') {
      await finish(old, 'Stale', false)
      expect(editor.dataset.placeholder).toBe('Visible')
    }
    await finish(fresh, 'Fresh', true)
    if (order === 'after') {
      await finish(old, 'Stale', false)
    }
    expect(tab(editor)).toBe(false)
    expect(editor.textContent).toBe('Fresh')
  })

  it('cancels pending work, rejects replays and keeps the last good offer', () => {
    const { editor } = openComposer()
    const shown = publish()
    const cancelled = begin()!
    expect(composerHost.clearPredictions(cancelled)).toBe(true)
    expect(composerHost.setPredictions(cancelled, ['Late'])).toBe(false)
    expect(composerHost.setPredictions(shown, ['Replay'])).toBe(false)
    expect(composerHost.setPredictions(Symbol(), ['Unknown'])).toBe(false)
    expect(editor.dataset.placeholder).toBe('First')
    const pending = begin()!
    fireEvent.keyDown(editor, { key: 'Escape' })
    expect(composerHost.setPredictions(pending, ['Dismissed'])).toBe(false)
    expect(tab(editor)).toBe(true)
  })

  it('fences batched turns with no id but allows native text to arrive during generation', async () => {
    const { editor } = openComposer()
    const old = delayedOffer()
    act(() => {
      notePromptSuggestionFrame(SID, { type: 'message.start' })
      expect(begin()).toBeNull()
      notePromptSuggestionFrame(SID, { type: 'message.complete' })
    })
    old.resolve(['Stale'])
    expect(await old.result).toBe(false)
    act(() => {
      notePromptSuggestionFrame(SID, { type: 'message.start', payload: { turn_id: 'two' } })
      notePromptSuggestionFrame(SID, { type: 'message.complete' })
    })
    const fresh = delayedOffer()
    act(() =>
      notePromptSuggestionFrame(SID, { type: 'prompt.suggestion', payload: { turn_id: 'two', text: SUGGESTION } })
    )
    await act(async () => {
      fresh.resolve(['Fresh'])
      expect(await fresh.result).toBe(true)
    })
    tab(editor)
    expect(editor.textContent).toBe(SUGGESTION)
    tab(editor)
    expect(editor.textContent).toBe('Fresh')
  })

  it('cycles through the native guess and distinct plugin alternatives without submitting', () => {
    const { editor, onSubmit } = openComposer()
    finishTurn('one')
    act(() => {
      expect(offer(['First', 'Second', 'Third', 'FIRST', 'now  run the tests'])).not.toBeNull()
    })
    expect(editor.textContent).toBe('')
    expect(editor.dataset.placeholder).toBe(SUGGESTION)

    for (const text of [SUGGESTION, 'First', 'Second', 'Third', SUGGESTION]) {
      expect(tab(editor)).toBe(false)
      expect(editor.textContent).toBe(text)
      expect(editor.ownerDocument.activeElement).toBe(editor)
    }
    expect(tab(editor, true)).toBe(false)
    expect(editor.textContent).toBe('Third')
    expect(fireEvent.keyDown(editor, { key: 'Escape' })).toBe(false)
    expect(editor.textContent).toBe('')
    expect(onSubmit).not.toHaveBeenCalled()
  })

  it('lets a late plugin join an untouched native fill, then drops it on refresh', () => {
    const { editor } = openComposer()
    finishTurn('one')
    fireEvent.keyDown(editor, { key: 'ArrowRight' })
    const old = publish()
    expect(editor.textContent).toBe(SUGGESTION)
    expect(tab(editor)).toBe(false)
    expect(editor.textContent).toBe('First')
    const next = publish(['Replacement'])
    expect(composerHost.clearPredictions(old)).toBe(false)
    expect(tab(editor)).toBe(true)
    expect(editor.textContent).toBe('First')
    act(() => {
      expect(composerHost.clearPredictions(next)).toBe(true)
    })
  })

  it('paints plugin-only choices in the same ghost and lets Escape dismiss the offer', () => {
    const { editor } = openComposer()
    publish()
    expect(editor.dataset.placeholder).toBe('First')
    expect(tab(editor, true)).toBe(true)
    expect(tab(editor)).toBe(false)
    expect(editor.textContent).toBe('First')
    expect(tab(editor)).toBe(false)
    expect(editor.textContent).toBe('Second')
    fireEvent.keyDown(editor, { key: 'Escape' })
    fireEvent.keyDown(editor, { key: 'Escape' })
    expect(editor.textContent).toBe('')
    expect(tab(editor)).toBe(true)
  })

  it('joins a late native event without repainting the accepted plugin text', () => {
    const { editor } = openComposer()
    act(() => {
      notePromptSuggestionFrame(SID, { type: 'message.start', payload: { turn_id: 'one' } })
    })
    expect(offer(['too early'])).toBeNull()
    act(() => notePromptSuggestionFrame(SID, { type: 'message.complete', payload: {} }))
    publish()
    tab(editor)
    act(() =>
      notePromptSuggestionFrame(SID, { type: 'prompt.suggestion', payload: { turn_id: 'one', text: SUGGESTION } })
    )
    expect(editor.textContent).toBe('First')
    expect(tab(editor, true)).toBe(false)
    expect(editor.textContent).toBe(SUGGESTION)
  })

  it('keeps ordinary Tab traversal for a single distinct choice', () => {
    const { editor } = openComposer()
    finishTurn('one')
    publish([SUGGESTION.toUpperCase()])
    expect(tab(editor)).toBe(false)
    expect(tab(editor)).toBe(true)
    expect(editor.textContent).toBe(SUGGESTION)
  })

  it('keeps a real edit, even if the user types the same words, and ignores unsolicited fill claims', () => {
    const { editor } = openComposer()
    const handle = publish()
    tab(editor)
    type(editor, 'First')
    placeCaretAtEnd(editor)
    composerHost.notePredictionFill(handle, 'First')
    expect(tab(editor)).toBe(true)
    expect(editor.textContent).toBe('First')
    expect(composerHost.predictionSelection.get()).toBeNull()
  })

  it.each(['blur', 'caret', 'composition', 'new turn', 'switch back', 'endpoint change'])(
    'releases an accepted fill on %s',
    reason => {
      const { editor } = openComposer()
      finishTurn('one')
      publish()
      tab(editor)
      expect(composerHost.predictionSelection.get()?.native).toBe(true)
      act(() => {
        if (reason === 'blur') {
          editor.blur()
          editor.focus()
          placeCaretAtEnd(editor)
        } else if (reason === 'caret') {
          editor.ownerDocument.getSelection()?.collapse(editor, 0)
        } else if (reason === 'composition') {
          fireEvent.compositionStart(editor)
          fireEvent.compositionEnd(editor)
        } else if (reason === 'new turn') {
          notePromptSuggestionFrame(SID, { type: 'message.start', payload: { turn_id: 'two' } })
        } else if (reason === 'switch back') {
          $selectedStoredSessionId.set('other')
          $selectedStoredSessionId.set(SID)
        } else {
          $connection.set({ ...$connection.get()!, wsUrl: 'ws://other' })
        }
      })
      expect(tab(editor)).toBe(true)
      expect(editor.textContent).toBe(SUGGESTION)
      expect(composerHost.predictionSelection.get()).toBeNull()
    }
  )

  it('never replaces a fast whitespace edit or accepts a composing or modified key', () => {
    const { editor } = openComposer()
    finishTurn('one')
    publish()
    for (const init of [{ isComposing: true }, { keyCode: 229 }, { altKey: true }, { ctrlKey: true }]) {
      fireEvent.keyDown(editor, { key: 'Tab', ...init })
      expect(editor.textContent).toBe('')
    }
    editor.textContent = ' '
    tab(editor)
    expect(editor.textContent).toBe(' ')
  })

  it('lets a focused plugin button hand off only a confirmed SDK write to an empty draft', async () => {
    const { editor, onSubmit } = openComposer()
    finishTurn('one')
    const handle = publish()
    expect(composerHost.predictionNeighbor(handle, 'Second')).toBe(SUGGESTION)
    expect(composerHost.predictionNeighbor(handle, 'First', true)).toBe(SUGGESTION)
    await act(async () => {
      expect(await composerHost.setDraft(SID, 'First')).toBe(true)
      composerHost.notePredictionFill(handle, 'First')
    })
    expect(composerHost.predictionNeighbor(handle, 'Second')).toBeNull()
    expect(composerHost.predictionSelection.get()).toMatchObject({ index: 1, total: 3 })
    expect(tab(editor)).toBe(false)
    expect(editor.textContent).toBe('Second')
    expect(onSubmit).not.toHaveBeenCalled()
  })

  it('rejects malformed, foreign or ambiguous offers without displacing the current publication', () => {
    const { editor, unmount } = openComposer()
    const handle = publish()
    const payload = { ...owner, sessionId: SID }
    for (const change of [{ profile: 'default' }, { connectionId: 'remote' }, { sessionId: 'other' }]) {
      expect(composerHost.beginPredictions({ ...payload, ...change })).toBeNull()
    }
    for (const bad of [[], ['  '], Array<string>(2), Array<string>(9).fill('x'), ['x'.repeat(16_385)]]) {
      expect(offer(bad)).toBeNull()
    }
    expect(editor.dataset.placeholder).toBe('First')
    act(() => setSessionOwnerHint(SID, { ...owner, connectionId: 'another' }))
    expect(offer(['ignored'])).toBeNull()
    expect(composerHost.clearPredictions(handle)).toBe(false)
    unmount()
    expect(offer(['no editor'])).toBeNull()
  })

  it('honors the host switch and never binds a busy editor', () => {
    const { rerender, editor, onSubmit } = openComposer(true)
    expect(offer(['busy'])).toBeNull()
    rerender(<Harness onSubmit={onSubmit} />)
    publish()
    act(() => setComposerAutopredict(false))
    expect(offer(['disabled'])).toBeNull()
    expect(tab(editor)).toBe(true)
    expect(editor.textContent).toBe('')
  })
})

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
})
