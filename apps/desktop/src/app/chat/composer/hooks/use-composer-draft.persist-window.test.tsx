import { act, cleanup, render } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import {
  clearSessionDraft,
  mainComposerScope,
  requestComposerDraftSync,
  stashSessionDraft,
  takeSessionDraft
} from '@/store/composer'
import { DRAFT_STASH_STORAGE_KEY } from '@/store/composer-draft-stash'
import { browseBackward, resetBrowseState } from '@/store/composer-input-history'

import { TYPING_STORE_IDLE_MS } from '../composer-store-writer'
import { DRAFT_PERSIST_DEBOUNCE_MS, type QueueEditState } from '../composer-utils'
import { RICH_INPUT_SLOT } from '../rich-editor'
import { ComposerScopeProvider, MAIN_COMPOSER_SCOPE } from '../scope'

import { useComposerDraft } from './use-composer-draft'

// A composer runtime that behaves like assistant-ui's: setText updates the
// state and notifies subscribers synchronously.
const runtime = vi.hoisted(() => {
  let text = ''
  const listeners = new Set<() => void>()

  const setText = vi.fn((next: string) => {
    text = next
    listeners.forEach(listener => listener())
  })

  return {
    composer: { setText },
    getState: () => ({ text }),
    reset: () => {
      text = ''
      listeners.clear()
      setText.mockClear()
    },
    subscribe: (listener: () => void) => {
      listeners.add(listener)

      return () => listeners.delete(listener)
    }
  }
})

vi.mock('@assistant-ui/react', () => ({
  useAui: () => ({ composer: () => runtime.composer }),
  useAuiState: (selector: (state: { composer: { text: string } }) => unknown) =>
    selector({ composer: runtime.getState() }),
  useComposerRuntime: () => runtime
}))

const SCOPE = 'session-persist-window'
const OTHER_SCOPE = 'session-persist-window-other'
const THIRD_SCOPE = 'session-persist-window-third'
let draft: ReturnType<typeof useComposerDraft>
const queueEditRef = { current: null as QueueEditState | null }

function Harness({ scope = SCOPE }: { scope?: string }) {
  draft = useComposerDraft({
    activeQueueSessionKey: scope,
    focusKey: null,
    inputDisabled: false,
    queueEditRef,
    sessionId: scope
  })

  return (
    <div
      contentEditable
      data-slot={RICH_INPUT_SLOT}
      data-testid="editor"
      ref={draft.editorRef}
      suppressContentEditableWarning
    />
  )
}

const editorText = (editor: HTMLElement) =>
  editor.ownerDocument.createTreeWalker(editor, NodeFilter.SHOW_TEXT).nextNode() as Text

describe('useComposerDraft — the draft stash window starts at the keystroke', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    runtime.reset()
  })

  afterEach(() => {
    cleanup()
    queueEditRef.current = null
    resetBrowseState(SCOPE)
    vi.useRealTimers()
    mainComposerScope.clear()
    clearSessionDraft(SCOPE)
    clearSessionDraft(OTHER_SCOPE)
    clearSessionDraft(THIRD_SCOPE)
  })

  it('stashes typed text one persist debounce after the keystroke, while its store write still coalesces', () => {
    stashSessionDraft(SCOPE, 'hello', [])
    const { getByTestId } = render(<Harness />)
    const editor = getByTestId('editor')

    // A keystroke that flips no composer-text edge: the store write waits for a typing pause.
    const typed = editorText(editor)
    typed.appendData(' draft')
    act(() => {
      draft.syncDraftFromEditor(true)
    })
    expect(runtime.composer.setText).not.toHaveBeenCalledWith('hello draft')

    act(() => {
      vi.advanceTimersByTime(TYPING_STORE_IDLE_MS)
    })
    expect(runtime.composer.setText).toHaveBeenLastCalledWith('hello draft')

    // Closing the window right after the debounce must find the draft saved;
    // the coalesced store write landing later does not restart the window.
    act(() => {
      vi.advanceTimersByTime(DRAFT_PERSIST_DEBOUNCE_MS - TYPING_STORE_IDLE_MS)
    })
    expect(takeSessionDraft(SCOPE).text).toBe('hello draft')
  })

  it('stashes the latest keystroke synchronously when the window starts to close', () => {
    stashSessionDraft(SCOPE, 'hello', [])
    const { getByTestId } = render(<Harness />)
    const typed = editorText(getByTestId('editor'))

    // Typed, and not even the rAF flush has run: only the DOM has the text.
    typed.appendData(' closing')
    window.dispatchEvent(new Event('beforeunload'))

    expect(takeSessionDraft(SCOPE).text).toBe('hello closing')
  })

  it('does not write a draft another window sent back when this untouched window closes', () => {
    stashSessionDraft(SCOPE, 'sent from the other window', [])
    render(<Harness />)
    act(() => {
      vi.advanceTimersByTime(DRAFT_PERSIST_DEBOUNCE_MS)
    })

    // The other window sends it: the shared stash clears, this editor still shows the old text.
    clearSessionDraft(SCOPE)
    window.dispatchEvent(new Event('beforeunload'))

    expect(takeSessionDraft(SCOPE).text).toBe('')
  })

  it('writes back neither by its delayed save nor on a session switch a draft it never edited', () => {
    const { rerender } = render(<Harness scope={OTHER_SCOPE} />)
    stashSessionDraft(SCOPE, 'sent from the other window', [])
    rerender(<Harness scope={SCOPE} />)

    // The other window sends it inside this window's post-load save delay.
    clearSessionDraft(SCOPE)
    act(() => {
      vi.advanceTimersByTime(DRAFT_PERSIST_DEBOUNCE_MS)
    })
    expect(takeSessionDraft(SCOPE).text).toBe('')

    rerender(<Harness scope={OTHER_SCOPE} />)
    expect(takeSessionDraft(SCOPE).text).toBe('')

    // An attachment-only edit is this window's own: the switch still saves it.
    act(() => {
      mainComposerScope.$attachments.set([{ id: 'notes.md', kind: 'file', label: 'notes.md', occurrenceId: 'occ-1' }])
    })
    rerender(<Harness scope={SCOPE} />)
    expect(takeSessionDraft(OTHER_SCOPE).attachments.map(a => a.occurrenceId)).toEqual(['occ-1'])
  })

  it("keeps this window's image-only draft when another window saves or sends a different draft", () => {
    stashSessionDraft(OTHER_SCOPE, 'sent from the other window', [])
    const { rerender } = render(<Harness scope={SCOPE} />)
    act(() => {
      mainComposerScope.$attachments.set([
        { id: 'shot.png', kind: 'image', label: 'shot.png', occurrenceId: 'occ-img' }
      ])
    })
    rerender(<Harness scope={OTHER_SCOPE} />)

    // The other window sends OTHER_SCOPE's draft and saves one in a third session.
    const at = Date.now() + 1_000
    window.localStorage.setItem(
      DRAFT_STASH_STORAGE_KEY,
      JSON.stringify({ cleared: { [OTHER_SCOPE]: at }, drafts: { [THIRD_SCOPE]: { at, text: 'typed elsewhere' } } })
    )
    window.dispatchEvent(new StorageEvent('storage', { key: DRAFT_STASH_STORAGE_KEY }))
    expect(takeSessionDraft(THIRD_SCOPE).text).toBe('typed elsewhere')
    expect(takeSessionDraft(OTHER_SCOPE).text).toBe('')

    // No window ever saw the image-only draft, so none of them could have sent it.
    rerender(<Harness scope={SCOPE} />)
    expect(mainComposerScope.$attachments.get().map(a => a.occurrenceId)).toEqual(['occ-img'])
  })

  it("saves the user's own draft, never the queued row on screen, and returns to it after a reload request", () => {
    stashSessionDraft(SCOPE, 'my own draft', [])
    const { getByTestId } = render(<Harness />)
    act(() => {
      queueEditRef.current = { attachments: [], draft: 'my own draft, edited', entryId: 'q1', sessionKey: SCOPE }
      draft.loadIntoComposer('queued prompt', [])
      requestComposerDraftSync('flush')
    })
    expect(takeSessionDraft(SCOPE).text).toBe('my own draft, edited')

    // The HUD rewrote the draft meanwhile: the row stays on screen, and the edit ends on the new draft.
    act(() => {
      stashSessionDraft(SCOPE, 'typed in the HUD', [])
      requestComposerDraftSync('reload')
    })
    expect(getByTestId('editor').textContent).toBe('queued prompt')
    expect(queueEditRef.current?.draft).toBe('typed in the HUD')
  })

  it('does not save a sent message recalled from history as a draft', () => {
    render(<Harness />)
    act(() => {
      draft.loadIntoComposer(browseBackward(SCOPE, '', ['already sent'])!, [])
      requestComposerDraftSync('flush')
    })
    expect(takeSessionDraft(SCOPE).text).toBe('')
  })

  it('saves text just typed in a tab when every composer is asked to', () => {
    const { getByTestId } = render(
      <ComposerScopeProvider value={{ ...MAIN_COMPOSER_SCOPE, target: `tile:${SCOPE}` }}>
        <Harness />
      </ComposerScopeProvider>
    )
    getByTestId('editor').textContent = 'typed in a tab'

    requestComposerDraftSync('flush')
    expect(takeSessionDraft(SCOPE).text).toBe('')

    act(() => void requestComposerDraftSync('flush', '*'))
    expect(takeSessionDraft(SCOPE).text).toBe('typed in a tab')
  })
})
