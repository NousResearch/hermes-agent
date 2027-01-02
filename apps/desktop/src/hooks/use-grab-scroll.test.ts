// @vitest-environment jsdom
import { act, renderHook } from '@testing-library/react'
import type { MouseEvent as ReactMouseEvent } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { useGrabScroll } from './use-grab-scroll'

const PAN_EVENTS = new Set(['blur', 'mousemove', 'mouseup'])

function overflowingElement(): HTMLElement {
  const el = document.createElement('div')
  Object.defineProperties(el, {
    clientHeight: { value: 100 },
    clientWidth: { value: 100 },
    scrollHeight: { value: 400 },
    scrollWidth: { value: 400 }
  })
  el.getBoundingClientRect = () => ({ bottom: 100, height: 100, left: 0, right: 100, top: 0, width: 100 }) as DOMRect

  return el
}

describe('useGrabScroll', () => {
  afterEach(() => vi.restoreAllMocks())

  it('detaches its window pan listeners when unmounted mid-drag', () => {
    let attached: Array<[string, EventListenerOrEventListenerObject]> = []
    const add = window.addEventListener.bind(window)
    const remove = window.removeEventListener.bind(window)

    vi.spyOn(window, 'addEventListener').mockImplementation((type, listener, options) => {
      if (PAN_EVENTS.has(type) && listener) {
        attached.push([type, listener])
      }

      add(type, listener, options)
    })
    vi.spyOn(window, 'removeEventListener').mockImplementation((type, listener, options) => {
      attached = attached.filter(([t, l]) => t !== type || l !== listener)

      remove(type, listener, options)
    })

    const el = overflowingElement()
    const { result, unmount } = renderHook(() => useGrabScroll({ current: el }))

    act(() => {
      result.current.onMouseDown({
        button: 0,
        clientX: 50,
        clientY: 50,
        preventDefault: () => undefined,
        target: el
      } as unknown as ReactMouseEvent)
    })
    expect(attached.length).toBe(3)

    unmount()

    // The surface closed mid-pan: nothing may keep hijacking window mousemove.
    expect(attached.length).toBe(0)
  })
})
