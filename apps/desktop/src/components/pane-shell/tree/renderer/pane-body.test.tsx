import { act, cleanup, render } from '@testing-library/react'
import { Profiler } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { PaneBody } from './pane-body'

class CapturingResizeObserver {
  static instances: CapturingResizeObserver[] = []

  readonly callback: ResizeObserverCallback
  readonly targets: Element[] = []

  constructor(callback: ResizeObserverCallback) {
    this.callback = callback
    CapturingResizeObserver.instances.push(this)
  }

  disconnect() {}
  observe(target: Element) {
    this.targets.push(target)
  }

  unobserve() {}

  deliver(width: number, height: number) {
    this.callback(
      [{ contentRect: { height, width }, target: this.targets[0] } as unknown as ResizeObserverEntry],
      this as unknown as ResizeObserver
    )
  }
}

function Harness({ hidden }: { hidden: boolean }) {
  return (
    <PaneBody hidden={hidden}>
      <span>content</span>
    </PaneBody>
  )
}

function committed(onRender: () => void, hidden: boolean) {
  return (
    <Profiler id="pane-body" onRender={onRender}>
      <Harness hidden={hidden} />
    </Profiler>
  )
}

afterEach(() => {
  cleanup()
  CapturingResizeObserver.instances = []
})

describe('PaneBody', () => {
  it('does not commit on visible resize, and freezes the last visible box on hide', () => {
    vi.stubGlobal('ResizeObserver', CapturingResizeObserver)
    let commits = 0
    const onRender = () => {
      commits += 1
    }

    const view = render(committed(onRender, false))
    const observer = CapturingResizeObserver.instances.at(-1)!

    commits = 0
    act(() => observer.deliver(320, 240))

    // A live resize frame only remembers the rect; no React state commit.
    expect(commits).toBe(0)
    expect(view.container.firstElementChild).not.toHaveProperty('style.position', 'absolute')

    view.rerender(committed(onRender, true))

    const body = view.container.firstElementChild as HTMLElement
    expect(commits).toBeGreaterThan(0)
    expect(body.style.position).toBe('absolute')
    expect(observer.targets[0]).toBe(view.container.firstElementChild)
    expect(body.style.width).toBe('320px')
    expect(view.container.firstElementChild).toHaveProperty('style.height', '240px')

    // Hidden measurements are ignored, as before: the fixed box keeps the last
    // visible viewport for background browser input.
    act(() => observer.deliver(640, 480))
    expect(view.container.firstElementChild).toHaveProperty('style.width', '320px')
  })
})
