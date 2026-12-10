// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import { observeActiveTerminalResize } from './active-resize'
import { installManualFrames } from './manual-frames.test-helper'

afterEach(() => {
  vi.unstubAllGlobals()
})

it('runs one frame at a time and honors cancellation within a frame', () => {
  const raf = installManualFrames()
  const calls: string[] = []
  requestAnimationFrame(() => {
    calls.push('first')
    cancelAnimationFrame(cancelled)
    requestAnimationFrame(() => calls.push('next'))
  })
  const cancelled = requestAnimationFrame(() => calls.push('cancelled'))

  raf.flush()
  expect(calls).toEqual(['first'])
  expect(raf.pending()).toBe(1)
  raf.flush()
  expect(calls).toEqual(['first', 'next'])
  expect(raf.pending()).toBe(0)
})

describe('observeActiveTerminalResize', () => {
  it('fits once on activation and coalesces later resize bursts', () => {
    const raf = installManualFrames()
    const resize = { current: null as ResizeObserverCallback | null }
    const disconnect = vi.fn()

    vi.stubGlobal(
      'ResizeObserver',
      class {
        constructor(callback: ResizeObserverCallback) {
          resize.current = callback
        }

        disconnect = disconnect
        observe = vi.fn((target: Element) => {
          resize.current?.([{ target } as ResizeObserverEntry], this as unknown as ResizeObserver)
        })
        unobserve = vi.fn()
      } as unknown as typeof ResizeObserver
    )

    const onFit = vi.fn()
    const onActivate = vi.fn()
    const host = document.createElement('div')
    const dispose = observeActiveTerminalResize(host, { onActivate, onFit })

    // ResizeObserver's initial delivery is absorbed by the activation frame.
    expect(raf.pending()).toBe(1)
    raf.flush()
    expect(onFit).toHaveBeenCalledTimes(1)
    expect(onActivate).toHaveBeenCalledTimes(1)

    resize.current?.([], {} as ResizeObserver)
    resize.current?.([], {} as ResizeObserver)
    resize.current?.([], {} as ResizeObserver)
    expect(raf.pending()).toBe(1)
    raf.flush()
    expect(onFit).toHaveBeenCalledTimes(2)

    dispose()
    expect(disconnect).toHaveBeenCalledTimes(1)
  })

  it('cancels activation without fitting when hidden before the first frame', () => {
    const raf = installManualFrames()

    vi.stubGlobal(
      'ResizeObserver',
      class {
        disconnect = vi.fn()
        observe = vi.fn()
        unobserve = vi.fn()
      } as unknown as typeof ResizeObserver
    )

    const onFit = vi.fn()

    const dispose = observeActiveTerminalResize(document.createElement('div'), {
      onActivate: vi.fn(),
      onFit
    })

    dispose()

    raf.flush()
    expect(onFit).not.toHaveBeenCalled()
  })

  it('absorbs a real browser-style initial resize delivered after activation', () => {
    const raf = installManualFrames()
    const resize = { current: null as ResizeObserverCallback | null }

    vi.stubGlobal(
      'ResizeObserver',
      class {
        constructor(callback: ResizeObserverCallback) {
          resize.current = callback
        }

        disconnect = vi.fn()
        observe = vi.fn()
        unobserve = vi.fn()
      } as unknown as typeof ResizeObserver
    )

    const onFit = vi.fn()
    observeActiveTerminalResize(document.createElement('div'), { onActivate: vi.fn(), onFit })

    raf.flush()
    expect(onFit).toHaveBeenCalledTimes(1)

    // Browser initial delivery: the activation fit already covered this size.
    resize.current?.([], {} as ResizeObserver)
    expect(raf.pending()).toBe(0)

    // A later real resize schedules exactly one fit.
    resize.current?.([], {} as ResizeObserver)
    expect(raf.pending()).toBe(1)
    raf.flush()
    expect(onFit).toHaveBeenCalledTimes(2)
  })

  it('reuses a first-mount fit without fitting again on activation', () => {
    const raf = installManualFrames()

    vi.stubGlobal(
      'ResizeObserver',
      class {
        disconnect = vi.fn()
        observe = vi.fn()
        unobserve = vi.fn()
      } as unknown as typeof ResizeObserver
    )

    const onActivate = vi.fn()
    const onFit = vi.fn()

    observeActiveTerminalResize(document.createElement('div'), {
      fitOnActivate: false,
      onActivate,
      onFit
    })

    raf.flush()

    expect(onActivate).toHaveBeenCalledOnce()
    expect(onFit).not.toHaveBeenCalled()
  })
})
