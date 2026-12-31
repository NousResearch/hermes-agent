import { act, type ReactNode } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { installWindowStateBridge, type WindowStateBridge } from '../../test/window-state'

import { DiffusionCanvas } from './image-generation-placeholder'

let root: Root | null = null
let container: HTMLDivElement | null = null
let windowState: WindowStateBridge

function render(ui: ReactNode = <DiffusionCanvas />) {
  container = document.createElement('div')
  document.body.append(container)
  root = createRoot(container)

  act(() => {
    root!.render(ui)
  })
}

function cleanup() {
  if (root) {
    act(() => {
      root!.unmount()
    })
  }

  container?.remove()
  root = null
  container = null
}

/** A 2D context with every call the placeholder makes; `fillRect` reports each paint. */
function context2d(onPaint: () => void = () => {}) {
  const gradient = { addColorStop: vi.fn() }

  return {
    clearRect: vi.fn(),
    createLinearGradient: () => gradient,
    createRadialGradient: () => gradient,
    fillRect: onPaint,
    fillText: vi.fn(),
    setTransform: vi.fn()
  } as unknown as CanvasRenderingContext2D
}

function installRaf() {
  let nextId = 1
  const frames = new Map<number, FrameRequestCallback>()

  const request = vi.fn((callback: FrameRequestCallback) => {
    const id = nextId++
    frames.set(id, callback)

    return id
  })

  const cancel = vi.fn((id: number) => {
    frames.delete(id)
  })

  Object.defineProperty(window, 'requestAnimationFrame', { configurable: true, value: request })
  Object.defineProperty(window, 'cancelAnimationFrame', { configurable: true, value: cancel })

  return {
    pending: () => frames.size,
    request,
    runNext: (now: number) => {
      const next = frames.entries().next().value

      if (!next) {
        throw new Error('No pending RAF')
      }

      const [id, callback] = next
      frames.delete(id)
      callback(now)
    }
  }
}

describe('DiffusionCanvas scheduling', () => {
  beforeEach(() => {
    ;(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true
    vi.spyOn(document, 'hasFocus').mockReturnValue(true)
    windowState = installWindowStateBridge()
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(context2d())
  })

  afterEach(() => {
    cleanup()
    vi.useRealTimers()
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
    delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
  })

  it('keeps animating while unfocused but cancels its loop while minimized', () => {
    const raf = installRaf()

    render()
    expect(raf.request).toHaveBeenCalledTimes(1)
    expect(raf.pending()).toBe(1)

    act(() => {
      window.dispatchEvent(new Event('blur'))
    })
    expect(raf.pending()).toBe(1)

    act(() => {
      window.dispatchEvent(new Event('focus'))
    })
    expect(raf.pending()).toBe(1)

    act(() => {
      windowState.emit({ isMinimized: true, isVisible: false })
    })
    expect(raf.pending()).toBe(0)

    cleanup()
    act(() => {
      window.dispatchEvent(new Event('focus'))
    })
    expect(raf.pending()).toBe(0)
  })

  it('leaves no placeholder blank when a resize erases it, animated or still', async () => {
    installRaf()

    // Like Chromium: assigning a canvas's width erases it, and the observer
    // delivers its first size after the mount effects have already drawn.
    const painted = new Set<HTMLCanvasElement>()
    const setWidth = Object.getOwnPropertyDescriptor(HTMLCanvasElement.prototype, 'width')!
    vi.spyOn(HTMLCanvasElement.prototype, 'width', 'set').mockImplementation(function (this: HTMLCanvasElement, value) {
      setWidth.set!.call(this, value)
      painted.delete(this)
    })
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockImplementation(function (this: HTMLCanvasElement) {
      return context2d(() => painted.add(this)) as never
    })

    const observed: Element[] = []
    let deliver: ResizeObserverCallback = () => {}
    vi.stubGlobal(
      'ResizeObserver',
      class {
        constructor(callback: ResizeObserverCallback) {
          deliver = callback
        }
        disconnect() {}
        observe(target: Element) {
          observed.push(target)
        }
        unobserve() {}
      }
    )
    // The shared observer is a module singleton: load it under this stub.
    vi.resetModules()
    const { DiffusionCanvas: Placeholder } = await import('./image-generation-placeholder')

    render([1, 2, 3, 4].map(n => <Placeholder key={n} />))
    const resize = () =>
      deliver(
        observed.map(target => ({ target }) as ResizeObserverEntry),
        {} as ResizeObserver
      )
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })

    // First delivery: the size the mount already drew.
    resize()
    vi.runAllTimers()
    const canvases = [...container!.querySelectorAll('canvas')]
    expect(canvases).toHaveLength(4)
    expect(canvases.map(canvas => painted.has(canvas))).toEqual([true, true, true, true])

    // A real size change refits every canvas and still leaves it drawn.
    vi.spyOn(HTMLCanvasElement.prototype, 'getBoundingClientRect').mockReturnValue({
      height: 300,
      width: 300
    } as DOMRect)
    resize()
    vi.runAllTimers()
    expect(canvases.every(canvas => canvas.width >= 300)).toBe(true)
    expect(canvases.map(canvas => painted.has(canvas))).toEqual([true, true, true, true])
  })
})
