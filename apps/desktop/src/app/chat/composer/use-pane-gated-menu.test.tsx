import { act, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $virtualKeyboardOpen } from '@/lib/browser-viewport'

import { usePaneGatedMenu } from './use-pane-gated-menu'

let viewport: EventTarget
let field: HTMLTextAreaElement

beforeEach(() => {
  vi.useFakeTimers()
  viewport = new EventTarget()
  vi.stubGlobal('visualViewport', viewport)
  field = document.createElement('textarea')
  document.body.append(field)
  field.focus()
})

afterEach(() => {
  $virtualKeyboardOpen.set(false)
  field.remove()
  vi.unstubAllGlobals()
  vi.useRealTimers()
})

it('opens on a phone only once the keyboard has gone, so its rows do not move under the finger', () => {
  $virtualKeyboardOpen.set(true)
  const { result } = renderHook(() => usePaneGatedMenu())

  act(() => result.current.setOpen(true))
  expect(document.activeElement).not.toBe(field)
  expect(result.current.open).toBe(false)

  // The keyboard slides away over several resizes: still moving, still closed.
  for (let step = 0; step < 4; step++) {
    act(() => {
      viewport.dispatchEvent(new Event('resize'))
      vi.advanceTimersByTime(40)
    })
    expect(result.current.open).toBe(false)
  }

  act(() => vi.advanceTimersByTime(1000))
  expect(result.current.open).toBe(true)
})

it('opens at once with no keyboard up, and keeps the field focused for the menu to take over', () => {
  const { result } = renderHook(() => usePaneGatedMenu())

  act(() => result.current.setOpen(true))
  expect(result.current.open).toBe(true)
  expect(document.activeElement).toBe(field)
})
