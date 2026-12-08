import { act, cleanup, fireEvent, render } from '@testing-library/react'
import { useRef } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { createTouchImeBreak } from './touch-ime-break'

afterEach(cleanup)

beforeEach(() => {
  vi.useFakeTimers()
})

afterEach(() => {
  vi.useRealTimers()
})

// Faithful mirror of index.tsx's touch-Enter wiring: the keydown branch that
// sees an open composition, the counter it arms, the fallback timer, and the
// compositionend handler that lands the deferred break.
//
// Regression repro for the phone keyboard: ↵ doubles as the IME's commit key,
// so a Return pressed with a word still in the buffer commits that word and the
// break is swallowed — which read as "the first press does nothing". Both the
// landing path and the fallback are pinned here, including that neither fires
// twice for one press and that two presses are two lines.
function Harness({ onFlush }: { onFlush: (text: string) => void }) {
  const editorRef = useRef<HTMLDivElement>(null)
  const composingRef = useRef(false)
  const touchImeBreakRef = useRef(createTouchImeBreak())
  const touchImeBreak = touchImeBreakRef.current

  const flush = () => {
    onFlush(editorRef.current?.textContent ?? '')
  }

  // index.tsx's insertComposerLineBreak, reduced to what this test observes.
  const insertBreak = (editor: HTMLDivElement) => {
    editor.append(editor.ownerDocument.createElement('br'))
  }

  const land = () => {
    const editor = editorRef.current

    if (!editor) {
      return
    }

    insertBreak(editor)
    flush()
  }

  const handleKeyDown = (event: React.KeyboardEvent<HTMLDivElement>) => {
    if (composingRef.current && !event.nativeEvent.isComposing) {
      composingRef.current = false
    }

    if (event.key === 'Enter' && !event.shiftKey && (composingRef.current || event.nativeEvent.isComposing)) {
      event.preventDefault()
      touchImeBreak.note(land)

      return
    }

    if (composingRef.current || event.nativeEvent.isComposing) {
      return
    }
  }

  return (
    <div
      contentEditable
      data-testid="editor"
      onBlur={() => {
        composingRef.current = false
        touchImeBreak.cancel()
      }}
      onCompositionEnd={() => {
        composingRef.current = false

        if (touchImeBreak.pending > 0) {
          touchImeBreak.flush(land)
        }
      }}
      onCompositionStart={() => {
        composingRef.current = true
      }}
      onKeyDown={handleKeyDown}
      ref={editorRef}
      suppressContentEditableWarning
    />
  )
}

const composingEnter = { key: 'Enter', isComposing: true }

function typeInto(editor: HTMLElement, text: string) {
  editor.textContent = text
}

describe('a phone Return while the IME still holds a word', () => {
  it('opens one line when the composition ends, and the fallback then stays quiet', async () => {
    const onFlush = vi.fn()
    const { getByTestId } = render(<Harness onFlush={onFlush} />)
    const editor = getByTestId('editor')

    typeInto(editor, 'مرحبا')
    fireEvent.compositionStart(editor)
    fireEvent.keyDown(editor, composingEnter)
    fireEvent.compositionEnd(editor)

    expect(editor.querySelectorAll('br')).toHaveLength(1)

    await act(async () => {
      vi.advanceTimersByTime(400)
    })

    // The compositionend already landed it; the armed fallback must not add a
    // second line for the same press.
    expect(editor.querySelectorAll('br')).toHaveLength(1)
  })

  it('opens the line anyway when the keyboard never sends compositionend (Gboard)', async () => {
    const onFlush = vi.fn()
    const { getByTestId } = render(<Harness onFlush={onFlush} />)
    const editor = getByTestId('editor')

    typeInto(editor, 'hello')
    fireEvent.compositionStart(editor)
    fireEvent.keyDown(editor, composingEnter)

    expect(editor.querySelectorAll('br')).toHaveLength(0)

    await act(async () => {
      vi.advanceTimersByTime(220)
    })

    expect(editor.querySelectorAll('br')).toHaveLength(1)
    expect(onFlush).toHaveBeenCalled()

    // A late compositionend must not land a second one.
    fireEvent.compositionEnd(editor)
    expect(editor.querySelectorAll('br')).toHaveLength(1)
  })

  it('two Returns inside one fallback window are two lines', async () => {
    const onFlush = vi.fn()
    const { getByTestId } = render(<Harness onFlush={onFlush} />)
    const editor = getByTestId('editor')

    typeInto(editor, 'line')
    fireEvent.compositionStart(editor)
    fireEvent.keyDown(editor, composingEnter)
    fireEvent.keyDown(editor, composingEnter)

    await act(async () => {
      vi.advanceTimersByTime(220)
    })

    expect(editor.querySelectorAll('br')).toHaveLength(2)
  })

  it('a blur drops the intent, so no line arrives after the keyboard closes', async () => {
    const { getByTestId } = render(<Harness onFlush={vi.fn()} />)
    const editor = getByTestId('editor')

    fireEvent.compositionStart(editor)
    fireEvent.keyDown(editor, composingEnter)
    fireEvent.blur(editor)

    await act(async () => {
      vi.advanceTimersByTime(400)
    })

    expect(editor.querySelectorAll('br')).toHaveLength(0)
  })
})
