// @vitest-environment jsdom
import { act, cleanup, renderHook } from '@testing-library/react'
import { useLayoutEffect } from 'react'
import { afterEach, expect, it, vi } from 'vitest'

import { useComposerComposing } from './use-composer-composing'

const draft = vi.hoisted(() => ({ composer: { text: '已有文字' } }))

vi.mock('@assistant-ui/react', () => ({
  useAuiState: (select: (state: typeof draft) => boolean) => select(draft)
}))

afterEach(cleanup)

it('keeps the IME guard synchronous without re-rendering a composer with text', () => {
  const committed = vi.fn()
  const { result, rerender } = renderHook(() => {
    const state = useComposerComposing()
    useLayoutEffect(() => {
      committed()
    })

    return state
  })
  const editor = document.createElement('div')

  editor.textContent = draft.composer.text
  committed.mockClear()

  for (const word of ['连续', '输入', '中文']) {
    act(() => result.current.setComposing(true))
    expect(result.current.composingRef.current).toBe(true)
    editor.textContent += word
    act(() => result.current.endComposition(editor))
    expect(result.current.composingRef.current).toBe(false)
  }

  expect(committed).not.toHaveBeenCalled()

  // Clearing the draft mid-composition still keeps the placeholder hidden.
  act(() => result.current.setComposing(true))
  draft.composer.text = ''
  rerender()
  expect(result.current.composing).toBe(true)
  act(() => result.current.clearComposing())
  expect(result.current.composing).toBe(false)
})
