// @vitest-environment jsdom
import { cleanup, render } from '@testing-library/react'
import { useRef } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { COMPOSER_CARET_IDLE_MS, useIdleCaret } from './use-idle-caret'

function Harness() {
  const ref = useRef<HTMLDivElement | null>(null)
  useIdleCaret(ref)

  return <div contentEditable data-testid="editor" ref={ref} suppressContentEditableWarning tabIndex={0} />
}

describe('useIdleCaret', () => {
  beforeEach(() => {
    vi.useFakeTimers()
  })

  afterEach(() => {
    cleanup()
    vi.useRealTimers()
  })

  it('marks a focused editor idle after COMPOSER_CARET_IDLE_MS, keeping focus, and wakes on input or blur', () => {
    const { getByTestId, unmount } = render(<Harness />)
    const editor = getByTestId('editor')

    // Unfocused: never marked idle.
    vi.advanceTimersByTime(COMPOSER_CARET_IDLE_MS * 2)
    expect(editor.hasAttribute('data-caret-idle')).toBe(false)

    // Focus -> idle after COMPOSER_CARET_IDLE_MS; focus stays intact.
    editor.focus()
    vi.advanceTimersByTime(COMPOSER_CARET_IDLE_MS - 1)
    expect(editor.hasAttribute('data-caret-idle')).toBe(false)
    vi.advanceTimersByTime(1)
    expect(editor.hasAttribute('data-caret-idle')).toBe(true)
    expect(window.document.activeElement).toBe(editor)

    // Keydown immediately wakes and restarts the timer.
    editor.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, key: 'a' }))
    expect(editor.hasAttribute('data-caret-idle')).toBe(false)
    vi.advanceTimersByTime(COMPOSER_CARET_IDLE_MS)
    expect(editor.hasAttribute('data-caret-idle')).toBe(true)

    // Blur clears the attribute and stays non-idle across the timeout (any React/jsdom
    // scheduler micro-timer aside, our idle timer is cancelled).
    const clearSpy = vi.spyOn(window, 'clearTimeout')
    editor.blur()
    expect(editor.hasAttribute('data-caret-idle')).toBe(false)
    vi.advanceTimersByTime(COMPOSER_CARET_IDLE_MS * 2)
    expect(editor.hasAttribute('data-caret-idle')).toBe(false)
    expect(clearSpy).not.toHaveBeenCalled()

    // Blurring mid-countdown cancels the pending timer.
    editor.focus()
    vi.advanceTimersByTime(COMPOSER_CARET_IDLE_MS / 2)
    clearSpy.mockClear()
    editor.blur()
    expect(clearSpy).toHaveBeenCalledTimes(1)
    vi.advanceTimersByTime(COMPOSER_CARET_IDLE_MS)
    expect(editor.hasAttribute('data-caret-idle')).toBe(false)

    // Unmount removes pending timer.
    editor.focus()
    clearSpy.mockClear()
    unmount()
    expect(clearSpy).toHaveBeenCalledTimes(1)
  })
})
