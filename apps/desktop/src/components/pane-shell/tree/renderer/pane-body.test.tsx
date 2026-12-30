import { act, cleanup, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { PaneBody } from './pane-body'

// A visible resize (the rail's edge, a sash, a window resize) must not commit React state: the
// width animation used to re-render every pane's subtree — the transcript included — once per
// frame. The last visible box is remembered in a ref and frozen only when the body hides.

class ResizeObserverProbe {
  targets = new Set<Element>()

  constructor(readonly callback: ResizeObserverCallback) {}

  observe(target: Element) {
    this.targets.add(target)
  }

  unobserve(target: Element) {
    this.targets.delete(target)
  }

  disconnect() {
    this.targets.clear()
  }
}

let observers = new Set<ResizeObserverProbe>()

function resize(target: HTMLElement, width: number, height: number) {
  const size = { inlineSize: width, blockSize: height }

  const entry: ResizeObserverEntry = {
    target,
    contentRect: new DOMRectReadOnly(0, 0, width, height),
    borderBoxSize: [size],
    contentBoxSize: [size],
    devicePixelContentBoxSize: [size]
  }

  for (const observer of observers) {
    if (observer.targets.has(target)) {
      observer.callback([entry], observer)
    }
  }
}

let renders = 0

function Counter() {
  renders += 1

  return <span data-testid="counter">body</span>
}

beforeEach(() => {
  renders = 0
  observers = new Set()

  class CapturingObserver extends ResizeObserverProbe {
    constructor(callback: ResizeObserverCallback) {
      super(callback)
      observers.add(this)
    }
  }

  vi.stubGlobal('ResizeObserver', CapturingObserver)
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

it('does not re-render the pane subtree on a visible resize, and freezes the last box on hide', () => {
  const { rerender } = render(
    <PaneBody hidden={false}>
      <Counter />
    </PaneBody>
  )
  const body = screen.getByTestId('counter').parentElement!

  expect(renders).toBe(1)

  act(() => resize(body, 300, 200))
  expect(renders).toBe(1)

  act(() => resize(body, 240, 200))
  expect(renders).toBe(1)

  rerender(
    <PaneBody hidden>
      <Counter />
    </PaneBody>
  )

  expect(body.style.position).toBe('absolute')
  expect(body.style.width).toBe('240px')
  expect(body.style.height).toBe('200px')
})
