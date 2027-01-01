import { act } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { hiddenPaneProps, PANE_HIDDEN_ATTR } from '@/components/pane-shell/pane-visibility'
import { $expandedPane } from '@/components/pane-shell/tree/expanded-pane'
import { $paneStates } from '@/store/panes'
import { reactRoot } from '@/test/react-root'

import { installWindowStateBridge, setDocumentHidden, type WindowStateBridge } from '../../../test/window-state'
import { $terminalTakeover } from '../store'

import { PersistentTerminal, TerminalSlot } from './persistent'

vi.mock('../store', async () => ({
  $terminalTakeover: (await import('nanostores')).atom(false)
}))

vi.mock('./terminals', () => ({
  ensureTerminal: vi.fn()
}))

vi.mock('./workspace', () => ({
  TerminalWorkspace: () => <div data-testid="terminal-workspace" />
}))

let resizeObserverCallback: ResizeObserverCallback | null = null
let mutationObserverCallback: MutationCallback | null = null
let mutationObserveCalls: Array<{ options?: MutationObserverInit; target: Node }> = []
const mount = reactRoot()
let windowState: WindowStateBridge

function rect(top: number, left: number, width: number, height: number): DOMRect {
  return {
    bottom: top + height,
    height,
    left,
    right: left + width,
    top,
    width,
    x: left,
    y: top,
    toJSON: () => ({})
  } as DOMRect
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
    cancel,
    pending: () => frames.size,
    request,
    runNext: () => {
      const next = frames.entries().next().value

      if (!next) {
        throw new Error('No pending RAF')
      }

      const [id, callback] = next
      frames.delete(id)
      callback(0)
    }
  }
}

/** Fake `hermesDesktop.zoom`; `fire()` delivers one zoom change to the tracker. */
function installZoomBridge() {
  let zoomListener: (() => void) | null = null
  ;(window as unknown as { hermesDesktop?: Record<string, unknown> }).hermesDesktop = {
    ...((window as unknown as { hermesDesktop?: Record<string, unknown> }).hermesDesktop ?? {}),
    zoom: {
      onChanged: vi.fn((callback: () => void) => {
        zoomListener = callback

        return () => {
          zoomListener = null
        }
      })
    }
  }

  return { fire: () => zoomListener?.() }
}

function Harness() {
  return (
    <>
      <TerminalSlot className="slot" />
      <PersistentTerminal onAddSelectionToChat={() => undefined} />
    </>
  )
}

function HiddenPaneHarness({ hidden }: { hidden: boolean }) {
  return (
    <>
      <div {...hiddenPaneProps(hidden)}>
        <TerminalSlot className="slot" />
      </div>
      <PersistentTerminal onAddSelectionToChat={() => undefined} />
    </>
  )
}

describe('PersistentTerminal rect tracking', () => {
  beforeEach(() => {
    ;(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true
    setDocumentHidden(false)
    vi.spyOn(document, 'hasFocus').mockReturnValue(true)
    windowState = installWindowStateBridge()
    resizeObserverCallback = null
    mutationObserverCallback = null
    mutationObserveCalls = []
    vi.stubGlobal(
      'ResizeObserver',
      class {
        constructor(callback: ResizeObserverCallback) {
          resizeObserverCallback = callback
        }

        disconnect = vi.fn()
        observe = vi.fn()
        unobserve = vi.fn()
      } as unknown as typeof ResizeObserver
    )
    vi.stubGlobal(
      'MutationObserver',
      class {
        constructor(callback: MutationCallback) {
          mutationObserverCallback = callback
        }

        disconnect = vi.fn()
        observe = vi.fn((target: Node, options?: MutationObserverInit) => {
          mutationObserveCalls.push({ options, target })
        })
        takeRecords = vi.fn(() => [])
      } as unknown as typeof MutationObserver
    )
  })

  afterEach(() => {
    mount.unmount()
    $terminalTakeover.set(false)
    vi.unstubAllGlobals()
    vi.restoreAllMocks()
    setDocumentHidden(false)
    delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
  })

  it('hides immediately on close even before the slot geometry catches up, keeping the shell mounted', () => {
    installRaf()
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockReturnValue(rect(10, 20, 200, 100))
    $terminalTakeover.set(true)
    mount.render(<Harness />)
    const overlay = mount.container!.lastElementChild as HTMLElement
    const workspace = mount.container!.querySelector('[data-testid="terminal-workspace"]')
    expect(overlay.style.visibility).toBe('visible')
    act(() => $terminalTakeover.set(false))
    expect(overlay.style.visibility).toBe('hidden')
    expect(overlay.style.pointerEvents).toBe('none')
    expect(overlay.hasAttribute('inert')).toBe(true)
    expect(mount.container!.querySelector('[data-testid="terminal-workspace"]')).toBe(workspace)
    act(() => $terminalTakeover.set(true))
    expect(overlay.style.visibility).toBe('visible')
  })

  it('is out of reach under a page grown over the workspace, and stays mounted and painted', () => {
    installRaf()
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockReturnValue(rect(10, 20, 200, 100))
    $terminalTakeover.set(true)
    mount.render(<Harness />)
    const overlay = mount.container!.lastElementChild as HTMLElement
    const workspace = mount.container!.querySelector<HTMLElement>('[data-testid="terminal-workspace"]')!
    workspace.tabIndex = 0
    workspace.focus()
    expect(overlay.hasAttribute('inert')).toBe(false)

    act(() => $expandedPane.set('preview-tile:url:1'))
    expect(overlay.hasAttribute('inert')).toBe(true)
    expect(overlay.getAttribute('aria-hidden')).toBe('true')
    expect(window.document.activeElement).not.toBe(workspace)
    expect(overlay.style.visibility).toBe('visible')

    act(() => $expandedPane.set(null))
    expect(overlay.hasAttribute('inert')).toBe(false)
    expect(mount.container!.querySelector('[data-testid="terminal-workspace"]')).toBe(workspace)
  })

  it('does not read slot geometry while the terminal is closed', () => {
    const raf = installRaf()
    const box = vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockReturnValue(rect(10, 20, 200, 100))

    mount.render(<Harness />)
    expect(box).not.toHaveBeenCalled()

    act(() => {
      mutationObserverCallback?.([], {} as MutationObserver)
      raf.runNext()
    })
    expect(box).not.toHaveBeenCalled()

    act(() => $terminalTakeover.set(true))
    expect(box).toHaveBeenCalled()
  })

  it('settles after rect changes instead of polling forever', () => {
    const raf = installRaf()
    $terminalTakeover.set(true)
    let currentRect = rect(10, 20, 200, 100)
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(() => currentRect)

    mount.render(<Harness />)

    expect(raf.request).toHaveBeenCalledTimes(1)

    act(() => {
      raf.runNext()
    })

    expect(raf.request).toHaveBeenCalledTimes(1)
    expect(raf.pending()).toBe(0)

    currentRect = rect(12, 24, 220, 120)
    act(() => {
      resizeObserverCallback?.([], {} as ResizeObserver)
    })

    expect(raf.request).toHaveBeenCalledTimes(2)

    act(() => {
      raf.runNext()
    })

    expect(raf.request).toHaveBeenCalledTimes(3)

    act(() => {
      raf.runNext()
    })

    expect(raf.request).toHaveBeenCalledTimes(3)
    expect(raf.pending()).toBe(0)
  })

  it('remeasures when layout moves the slot without resizing it', () => {
    const raf = installRaf()
    $terminalTakeover.set(true)
    let currentRect = rect(10, 20, 200, 100)
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(() => currentRect)

    mount.render(<Harness />)

    expect(mutationObserveCalls.length).toBeGreaterThan(0)
    expect(mutationObserveCalls.every(call => call.options?.subtree === false)).toBe(true)

    act(() => {
      raf.runNext()
    })

    const overlay = mount.container!.lastElementChild as HTMLElement
    expect(overlay.style.top).toBe('10px')
    expect(overlay.style.left).toBe('20px')
    expect(raf.pending()).toBe(0)

    currentRect = rect(32, 48, 200, 100)
    act(() => {
      mutationObserverCallback?.([], {} as MutationObserver)
    })

    expect(raf.request).toHaveBeenCalledTimes(2)

    act(() => {
      raf.runNext()
    })

    expect(overlay.style.top).toBe('32px')
    expect(overlay.style.left).toBe('48px')

    act(() => {
      raf.runNext()
    })

    expect(raf.pending()).toBe(0)
  })

  it('remeasures from an explicit pane-layout state change', () => {
    const raf = installRaf()
    $terminalTakeover.set(true)
    const before = $paneStates.get()
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockReturnValue(rect(10, 20, 200, 100))

    mount.render(<Harness />)
    raf.runNext()
    expect(raf.pending()).toBe(0)

    act(() => {
      $paneStates.set({ ...before, __terminal_rect_test__: { open: true } })
    })

    expect(raf.pending()).toBe(1)

    act(() => {
      raf.runNext()
      $paneStates.set(before)
    })
  })

  it('does not schedule rect RAFs while the Electron window is paused, then resumes when visible', () => {
    const raf = installRaf()
    $terminalTakeover.set(true)
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockReturnValue(rect(10, 20, 200, 100))

    mount.render(<Harness />)

    expect(raf.request).toHaveBeenCalledTimes(1)

    act(() => {
      windowState.emit({ isMinimized: true, isVisible: false })
    })

    expect(raf.cancel).toHaveBeenCalledTimes(1)
    expect(raf.pending()).toBe(0)

    act(() => {
      resizeObserverCallback?.([], {} as ResizeObserver)
    })

    expect(raf.request).toHaveBeenCalledTimes(1)

    act(() => {
      windowState.emit({ isMinimized: false, isVisible: true })
    })

    expect(raf.request).toHaveBeenCalledTimes(2)
  })

  it('suspends while unfocused and cancels every callback on unmount', () => {
    const raf = installRaf()
    $terminalTakeover.set(true)
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockReturnValue(rect(10, 20, 200, 100))

    mount.render(<Harness />)
    expect(raf.pending()).toBe(1)

    act(() => window.dispatchEvent(new Event('blur')))
    expect(raf.pending()).toBe(0)

    act(() => window.dispatchEvent(new Event('focus')))
    expect(raf.pending()).toBe(1)

    mount.unmount()
    expect(raf.pending()).toBe(0)

    act(() => {
      window.dispatchEvent(new Event('focus'))
      resizeObserverCallback?.([], {} as ResizeObserver)
      mutationObserverCallback?.([], {} as MutationObserver)
    })
    expect(raf.pending()).toBe(0)
  })

  it('hides the overlay but keeps its workspace mounted when the terminal tab becomes inactive', () => {
    const raf = installRaf()
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockReturnValue(rect(10, 20, 200, 100))
    $terminalTakeover.set(true)

    mount.render(<HiddenPaneHarness hidden={false} />)

    const overlay = mount.container!.lastElementChild as HTMLElement
    const workspace = mount.container!.querySelector('[data-testid="terminal-workspace"]')

    expect(overlay.style.visibility).toBe('visible')
    expect(overlay.style.opacity).toBe('1')
    expect(overlay.style.pointerEvents).toBe('auto')
    expect(workspace).not.toBeNull()
    expect(mutationObserveCalls.some(call => call.options?.attributeFilter?.includes(PANE_HIDDEN_ATTR))).toBe(true)

    // Let the initial changed-rect follow-up settle. The hidden-pane transition
    // must wake the observer from an otherwise idle state.
    act(() => {
      raf.runNext()
    })
    expect(raf.pending()).toBe(0)

    act(() => {
      mount.root!.render(<HiddenPaneHarness hidden />)
      mutationObserverCallback?.([], {} as MutationObserver)
    })
    expect(raf.pending()).toBe(1)

    act(() => {
      raf.runNext()
    })

    expect(overlay.style.visibility).toBe('hidden')
    expect(overlay.style.opacity).toBe('0')
    expect(overlay.style.pointerEvents).toBe('none')
    expect(mount.container!.querySelector('[data-testid="terminal-workspace"]')).toBe(workspace)

    act(() => {
      raf.runNext()
    })
    expect(raf.pending()).toBe(0)

    act(() => {
      mount.root!.render(<HiddenPaneHarness hidden={false} />)
      mutationObserverCallback?.([], {} as MutationObserver)
    })

    act(() => {
      raf.runNext()
    })

    expect(overlay.style.visibility).toBe('visible')
    expect(overlay.style.opacity).toBe('1')
    expect(overlay.style.pointerEvents).toBe('auto')
    expect(mount.container!.querySelector('[data-testid="terminal-workspace"]')).toBe(workspace)
  })

  it('hides the overlay on a tab switch that happens while the window is unfocused', () => {
    // The trap: the terminal is a tab in the main zone and the user clicks
    // another tab without the window being focused (or right as it blurs).
    // The rect chase is paused then — but visibility is correctness, not perf,
    // so the overlay must still stand down instead of covering the chat with
    // an opaque, pointer-interactive surface until something refocuses.
    installRaf()
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockReturnValue(rect(10, 20, 200, 100))
    $terminalTakeover.set(true)

    mount.render(<HiddenPaneHarness hidden={false} />)

    const overlay = mount.container!.lastElementChild as HTMLElement

    expect(overlay.style.visibility).toBe('visible')
    expect(overlay.style.pointerEvents).toBe('auto')

    act(() => {
      vi.mocked(document.hasFocus).mockReturnValue(false)
      window.dispatchEvent(new Event('blur'))
    })

    act(() => {
      mount.root!.render(<HiddenPaneHarness hidden />)
    })

    act(() => {
      mutationObserverCallback?.([], {} as MutationObserver)
    })

    expect(overlay.style.visibility).toBe('hidden')
    expect(overlay.style.opacity).toBe('0')
    expect(overlay.style.pointerEvents).toBe('none')
    // The PTY survives — only the overlay stands down.
    expect(mount.container!.querySelector('[data-testid="terminal-workspace"]')).not.toBeNull()
  })

  it('converts slot bounds from screen px to layout px under Webapp CSS zoom and remeasures on zoom changes', () => {
    const raf = installRaf()
    // The overlay is only measured while the terminal is open.
    $terminalTakeover.set(true)
    const zoom = installZoomBridge()

    let currentRect = rect(150, 375, 1125, 750)
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(() => currentRect)
    window.document.documentElement.style.setProperty('--browser-ui-scale', '1.25')

    try {
      mount.render(<Harness />)

      const overlay = mount.container!.lastElementChild as HTMLElement
      expect(overlay.style.top).toBe('120px')
      expect(overlay.style.left).toBe('300px')
      expect(overlay.style.width).toBe('900px')
      expect(overlay.style.height).toBe('600px')

      act(() => {
        raf.runNext()
      })
      expect(raf.pending()).toBe(0)

      // Live zoom change to 110%: IEEE-754 division (110 / 1.1 = 99.99999999999999)
      // must still snap cleanly, and zoom triggers take a settle pass even if the
      // first frame still reports the prior scale's rect (Blink 1-frame zoom lag).
      act(() => {
        zoom.fire()
      })
      expect(raf.pending()).toBe(1)

      // Frame 1 still has the pre-zoom rect; settle frame must still be scheduled.
      act(() => {
        raf.runNext()
      })
      expect(raf.pending()).toBe(1)

      window.document.documentElement.style.setProperty('--browser-ui-scale', '1.1')
      currentRect = rect(110, 330, 990, 660)

      act(() => {
        raf.runNext()
      })

      expect(overlay.style.top).toBe('100px')
      expect(overlay.style.left).toBe('300px')
      expect(overlay.style.width).toBe('900px')
      expect(overlay.style.height).toBe('600px')
    } finally {
      window.document.documentElement.style.removeProperty('--browser-ui-scale')
    }
  })

  it('covers the slot at 150% when the layout box only knows whole pixels (WebKit, no currentCSSZoom)', () => {
    installRaf()
    // The overlay is only measured while the terminal is open.
    $terminalTakeover.set(true)
    // A narrow right pane at 600,40 sized 333.4 x 500.3 layout px, measured at 150%. offsetWidth and
    // offsetHeight round to 333 x 500, so a factor taken from them (1.5009) is not the real 1.5.
    const slotRect = rect(60, 900, 500.1, 750.45)
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockReturnValue(slotRect)
    vi.spyOn(HTMLElement.prototype, 'offsetWidth', 'get').mockReturnValue(333)
    vi.spyOn(HTMLElement.prototype, 'offsetHeight', 'get').mockReturnValue(500)
    window.document.documentElement.style.setProperty('--browser-ui-scale', '1.5')

    try {
      mount.render(<Harness />)

      const overlay = mount.container!.lastElementChild as HTMLElement
      const px = (value: string) => Number.parseFloat(value) * 1.5
      const left = px(overlay.style.left)
      const top = px(overlay.style.top)
      expect(left).toBeLessThanOrEqual(slotRect.left)
      expect(top).toBeLessThanOrEqual(slotRect.top)
      expect(left + px(overlay.style.width)).toBeGreaterThanOrEqual(slotRect.right)
      expect(top + px(overlay.style.height)).toBeGreaterThanOrEqual(slotRect.bottom)
    } finally {
      window.document.documentElement.style.removeProperty('--browser-ui-scale')
    }
  })

  it('keeps the zoom settle pass when the zoom lands behind an already queued measure', () => {
    const raf = installRaf()
    // The overlay is only measured while the terminal is open.
    $terminalTakeover.set(true)
    const zoom = installZoomBridge()

    let currentRect = rect(150, 375, 1125, 750)
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(() => currentRect)
    window.document.documentElement.style.setProperty('--browser-ui-scale', '1.25')

    try {
      mount.render(<Harness />)

      const overlay = mount.container!.lastElementChild as HTMLElement
      act(() => {
        raf.runNext()
      })
      expect(raf.pending()).toBe(0)

      // A window resize queues a frame first; the zoom change arrives while it
      // waits, and a later resize must not take the zoom's place again.
      act(() => {
        window.dispatchEvent(new Event('resize'))
        zoom.fire()
        window.dispatchEvent(new Event('resize'))
      })
      expect(raf.pending()).toBe(1)

      // That frame still sees the pre-zoom rect, so only the zoom's settle pass
      // can pick up the new scale.
      act(() => {
        raf.runNext()
      })
      expect(raf.pending()).toBe(1)

      window.document.documentElement.style.setProperty('--browser-ui-scale', '1.1')
      currentRect = rect(110, 330, 990, 660)

      act(() => {
        raf.runNext()
      })

      expect(overlay.style.top).toBe('100px')
      expect(overlay.style.height).toBe('600px')
    } finally {
      window.document.documentElement.style.removeProperty('--browser-ui-scale')
    }
  })
})
