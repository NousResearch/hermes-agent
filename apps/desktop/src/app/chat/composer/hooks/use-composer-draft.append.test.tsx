import { act, cleanup, render } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { appendSessionDraft, clearSessionDraft, stashSessionDraft, takeSessionDraft } from '@/store/composer'
import { browseBackward, browseForward, resetBrowseState } from '@/store/composer-input-history'

import type { QueueEditState } from '../composer-utils'
import { caretOffsetInEditor, composerPlainText, placeCaretAtOffset } from '../rich-editor'

import { useComposerDraft } from './use-composer-draft'

vi.mock('@assistant-ui/react', () => ({
  useAui: () => ({ composer: () => ({ setText: vi.fn() }) }),
  useAuiState: (selector: (state: { composer: { text: string } }) => unknown) => selector({ composer: { text: '' } }),
  useComposerRuntime: () => ({ getState: () => ({ text: '' }), subscribe: () => () => undefined })
}))

const queueEditRef: { current: null | QueueEditState } = { current: null }
let draft!: ReturnType<typeof useComposerDraft>

function Composer({ disabled = false, scope }: { disabled?: boolean; scope: string }) {
  draft = useComposerDraft({
    activeQueueSessionKey: scope,
    focusKey: null,
    inputDisabled: disabled,
    queueEditRef,
    sessionId: `runtime-of-${scope}`
  })

  return <div contentEditable data-slot="composer-rich-input" ref={draft.editorRef} tabIndex={0} />
}

const shown = () => composerPlainText(draft.editorRef.current!)
const append = (scope: string) => act(() => appendSessionDraft([scope], 'recovered'))

function reset() {
  queueEditRef.current = null
  resetBrowseState('runtime-of-chat-a')
  clearSessionDraft('chat-a')
  clearSessionDraft('chat-b')
}

describe('useComposerDraft: text appended to a chat’s draft', () => {
  beforeEach(reset)

  afterEach(() => {
    cleanup()
    reset()
  })

  it.each([false, true])('lands in the composer showing that chat and survives a switch (disabled: %s)', disabled => {
    stashSessionDraft('chat-a', 'half a message', [])
    const { rerender } = render(<Composer disabled={disabled} scope="chat-a" />)

    append('chat-a')
    expect(shown()).toBe('half a message\n\nrecovered')

    rerender(<Composer disabled={disabled} scope="chat-b" />)
    expect(shown()).toBe('')
    expect(takeSessionDraft('chat-a').text).toBe('half a message\n\nrecovered')
  })

  it('never shows in another chat’s composer', () => {
    render(<Composer scope="chat-b" />)

    append('chat-a')

    expect(shown()).toBe('')
    expect(takeSessionDraft('chat-a').text).toBe('recovered')
    expect(takeSessionDraft('chat-b').text).toBe('')
  })

  it('takes no focus, and leaves a caret in use where it was', () => {
    stashSessionDraft('chat-a', 'half a message', [])
    render(<Composer disabled scope="chat-a" />)
    const editor = draft.editorRef.current!

    append('chat-a')
    expect(window.document.activeElement).not.toBe(editor)

    editor.focus()
    placeCaretAtOffset(editor, 4)
    append('chat-a')
    expect(caretOffsetInEditor(editor)).toBe(4)
  })

  it('goes to the waiting draft, not the queued prompt being edited', () => {
    const edit: QueueEditState = { attachments: [], draft: 'half a message', entryId: 'q', sessionKey: 'chat-a' }
    queueEditRef.current = edit
    render(<Composer scope="chat-a" />)
    act(() => draft.loadIntoComposer('queued prompt', []))

    append('chat-a')

    expect(shown()).toBe('queued prompt')
    expect(edit.draft).toBe('half a message\n\nrecovered')
    expect(takeSessionDraft('chat-a').text).toBe('half a message\n\nrecovered')
  })

  it('goes to the waiting draft, not the recalled message', () => {
    render(<Composer scope="chat-a" />)
    browseBackward('runtime-of-chat-a', 'half a message', ['sent before'])
    act(() => draft.loadIntoComposer('sent before', []))

    append('chat-a')

    expect(shown()).toBe('sent before')
    expect(browseForward('runtime-of-chat-a', 'sent before', ['sent before'])?.text).toBe('half a message\n\nrecovered')
  })
})
