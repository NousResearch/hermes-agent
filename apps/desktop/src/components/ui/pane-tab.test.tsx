import { act, cleanup, createEvent, fireEvent, render, screen } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { setRuntimeI18nLocale, translateNow } from '@/i18n'

import { ContextMenu, ContextMenuTrigger, HERMES_CONTEXT_MENU_TRIGGER_ATTR } from './context-menu'
import { PaneTab, PaneTabLabel, PaneTabStrip } from './pane-tab'

afterEach(cleanup)

describe('PaneTab close gestures', () => {
  it('middle-click closes — pointer events only, no auxclick', () => {
    const onClose = vi.fn()
    render(
      <PaneTab onClose={onClose}>
        <PaneTabLabel>tab</PaneTabLabel>
      </PaneTab>
    )

    const tab = screen.getByText('tab')
    fireEvent.pointerDown(tab, { button: 1 })
    fireEvent.pointerUp(tab, { button: 1 })
    expect(onClose).toHaveBeenCalledTimes(1)
  })

  it('⌘-click preempts the shell drag/activate pointerdown handler', () => {
    const onClose = vi.fn()
    const onPointerDown = vi.fn()
    render(
      <PaneTab onClose={onClose} onPointerDown={onPointerDown}>
        <PaneTabLabel>tab</PaneTabLabel>
      </PaneTab>
    )

    fireEvent.pointerDown(screen.getByText('tab'), { button: 0, metaKey: true })
    expect(onClose).toHaveBeenCalledTimes(1)
    expect(onPointerDown).not.toHaveBeenCalled()
  })

  it('⌘-click swallows the follow-up activation click (capture phase)', () => {
    const onClose = vi.fn()
    const onActivate = vi.fn()
    render(
      <PaneTab onClose={onClose}>
        <PaneTabLabel as="button" onClick={onActivate}>
          tab
        </PaneTabLabel>
      </PaneTab>
    )

    fireEvent.click(screen.getByText('tab'), { button: 0, metaKey: true })
    expect(onActivate).not.toHaveBeenCalled()
  })

  it('plain left-click neither closes nor blocks activation', () => {
    const onClose = vi.fn()
    const onActivate = vi.fn()
    const onPointerDown = vi.fn()
    render(
      <PaneTab onClose={onClose} onPointerDown={onPointerDown}>
        <PaneTabLabel as="button" onClick={onActivate}>
          tab
        </PaneTabLabel>
      </PaneTab>
    )

    fireEvent.pointerDown(screen.getByText('tab'), { button: 0 })
    fireEvent.click(screen.getByText('tab'), { button: 0 })
    expect(onClose).not.toHaveBeenCalled()
    expect(onPointerDown).toHaveBeenCalledTimes(1)
    expect(onActivate).toHaveBeenCalledTimes(1)
  })

  it('does nothing without an onClose (uncloseable workspace tab)', () => {
    const onPointerDown = vi.fn()
    render(
      <PaneTab onPointerDown={onPointerDown}>
        <PaneTabLabel>tab</PaneTabLabel>
      </PaneTab>
    )

    fireEvent.pointerDown(screen.getByText('tab'), { button: 0, metaKey: true })
    expect(onPointerDown).toHaveBeenCalledTimes(1)
  })
})

describe('PaneTab hover close button', () => {
  it('clicking the ✕ closes without activating or dragging the tab', () => {
    const onClose = vi.fn()
    const onActivate = vi.fn()
    const onPointerDown = vi.fn()
    render(
      <PaneTab onClose={onClose} onPointerDown={onPointerDown}>
        <PaneTabLabel as="button" onClick={onActivate}>
          tab
        </PaneTabLabel>
      </PaneTab>
    )

    const close = screen.getByRole('button', { name: 'Close' })
    fireEvent.pointerDown(close, { button: 0 })
    fireEvent.click(close, { button: 0 })
    expect(onClose).toHaveBeenCalledTimes(1)
    expect(onActivate).not.toHaveBeenCalled()
    expect(onPointerDown).not.toHaveBeenCalled()
  })

  it('ignores a click on the ✕ whose press was on the tab, as a tap makes it', () => {
    const onClose = vi.fn()
    render(
      <PaneTab onClose={onClose}>
        <PaneTabLabel>tab</PaneTabLabel>
      </PaneTab>
    )

    const close = screen.getByRole('button', { name: 'Close' })
    fireEvent.pointerDown(screen.getByText('tab'), { button: 0 })
    fireEvent.click(close, { button: 0, detail: 1 })
    expect(onClose).not.toHaveBeenCalled()

    fireEvent.pointerDown(close, { button: 0 })
    fireEvent.click(close, { button: 0, detail: 1 })
    expect(onClose).toHaveBeenCalledTimes(1)

    // The tab may stay open, and then the next tap on it is a new press.
    fireEvent.pointerDown(screen.getByText('tab'), { button: 0 })
    fireEvent.click(close, { button: 0, detail: 1 })
    expect(onClose).toHaveBeenCalledTimes(1)

    // A screen reader's click: no press, detail 0.
    fireEvent.click(close, { detail: 0 })
    expect(onClose).toHaveBeenCalledTimes(2)
  })

  it.each([
    ['keeps the tab on the second tap of a double-tap', 'touch', [300], 0, 0],
    ['closes on a tap soon after one elsewhere on the tab', 'touch', [300], 60, 1],
    ['closes on a later tap', 'touch', [600], 0, 1],
    ['closes for a finger that keeps tapping', 'touch', [200, 400, 600], 0, 1],
    ['closes on a mouse click at any time', 'mouse', [300], 0, 1]
  ])('%s', (_name, pointerType, later, away, times) => {
    const onClose = vi.fn()
    render(
      <PaneTab onClose={onClose}>
        <PaneTabLabel>tab</PaneTabLabel>
      </PaneTab>
    )

    const send = (type: 'pointerDown' | 'pointerUp', target: HTMLElement, timeStamp: number, clientX: number) => {
      const event = createEvent[type](target, { button: 0, clientX, pointerType })
      Object.defineProperty(event, 'timeStamp', { value: timeStamp })
      fireEvent(target, event)
    }

    const close = screen.getByRole('button', { name: 'Close' })
    // A long first press: the time counts from its release.
    send('pointerDown', screen.getByText('tab'), 1000, 100)
    send('pointerUp', screen.getByText('tab'), 1400, 100)

    for (const ms of later) {
      send('pointerDown', close, 1400 + ms, 100 + away)
      send('pointerUp', close, 1400 + ms, 100 + away)
      fireEvent.click(close, { button: 0, detail: 1 })
    }

    expect(onClose).toHaveBeenCalledTimes(times)
  })

  it('marks the tab a finger opened for as long as it is in front', () => {
    const tab = (active: boolean) => (
      <PaneTab active={active} onClose={vi.fn()}>
        <PaneTabLabel>tab</PaneTabLabel>
      </PaneTab>
    )

    const { rerender } = render(tab(false))
    const root = screen.getByText('tab').closest('[data-closeable]')!

    const press = (pointerType: string) => {
      fireEvent.pointerDown(root, { button: 0, pointerType })
      fireEvent.pointerUp(root, { button: 0, pointerType })
    }

    press('touch')
    expect(root.hasAttribute('data-touched')).toBe(false)
    rerender(tab(true))
    expect(root.hasAttribute('data-touched')).toBe(true)
    press('mouse')
    expect(root.hasAttribute('data-touched')).toBe(false)

    press('touch')
    rerender(tab(false))
    // A touch that scrolls the row is cancelled. Something else opens the tab later.
    fireEvent.pointerDown(root, { button: 0, pointerType: 'touch' })
    fireEvent.pointerCancel(root, { pointerType: 'touch' })
    rerender(tab(true))
    expect(root.hasAttribute('data-touched')).toBe(false)
  })

  it('renders no ✕ without an onClose', () => {
    render(
      <PaneTab>
        <PaneTabLabel>tab</PaneTabLabel>
      </PaneTab>
    )

    expect(screen.queryByRole('button', { name: 'Close' })).toBeNull()
  })

  it('renders no ✕ on a vertical rail tab (middle/⌘-click only there)', () => {
    const onClose = vi.fn()
    render(
      <PaneTab onClose={onClose} vertical>
        <PaneTabLabel>tab</PaneTabLabel>
      </PaneTab>
    )

    expect(screen.queryByRole('button', { name: 'Close' })).toBeNull()
  })
})

describe('PaneTab under a context-menu trigger', () => {
  // The trigger's injected data-slot used to replace ours, so the close-width and
  // label-mask rules keyed on [data-slot='pane-tab'] stopped matching session tabs.
  it('keeps its own data-slot and the menu marker', () => {
    render(
      <ContextMenu>
        <ContextMenuTrigger asChild>
          <PaneTab onClose={vi.fn()}>
            <PaneTabLabel>tab</PaneTabLabel>
          </PaneTab>
        </ContextMenuTrigger>
      </ContextMenu>
    )

    const tab = screen.getByText('tab').closest('[data-closeable]')

    expect(tab?.getAttribute('data-slot')).toBe('pane-tab')
    expect(tab?.hasAttribute(HERMES_CONTEXT_MENU_TRIGGER_ATTR)).toBe(true)
  })
})

describe('PaneTabStrip horizontal overflow & scrolling', () => {
  // The strip measures overflow inside one animation frame per burst. jsdom's real rAF would
  // make these assertions racy, so queue frames and drive them by hand.
  let frames: Map<number, FrameRequestCallback>
  let nextFrameId: number

  beforeEach(() => {
    frames = new Map()
    nextFrameId = 1
    vi.stubGlobal('requestAnimationFrame', (callback: FrameRequestCallback) => {
      const id = nextFrameId++
      frames.set(id, callback)

      return id
    })
    vi.stubGlobal('cancelAnimationFrame', (id: number) => {
      frames.delete(id)
    })
  })

  afterEach(() => {
    vi.unstubAllGlobals()
  })

  function flushFrame() {
    act(() => {
      const batch = [...frames.values()]
      frames.clear()

      for (const callback of batch) {
        callback(0)
      }
    })
  }

  function stubOverflow(el: HTMLElement, { clientWidth, scrollLeft, scrollWidth }: { clientWidth: number; scrollLeft: number; scrollWidth: number }) {
    let currentLeft = scrollLeft
    Object.defineProperty(el, 'clientWidth', { configurable: true, value: clientWidth })
    Object.defineProperty(el, 'scrollWidth', { configurable: true, value: scrollWidth })
    Object.defineProperty(el, 'scrollLeft', {
      configurable: true,
      get: () => currentLeft,
      set: value => {
        const max = scrollWidth - clientWidth
        currentLeft = Math.max(-max, Math.min(max, value))
      }
    })
    el.scrollBy = vi.fn(({ left = 0 }: ScrollToOptions) => {
      el.scrollLeft += left
    }) as unknown as typeof el.scrollBy
  }

  it('translates vertical wheel events into horizontal scroll when tabs overflow', () => {
    render(
      <PaneTabStrip>
        <PaneTab active role="tab">
          <PaneTabLabel>Browser</PaneTabLabel>
        </PaneTab>
      </PaneTabStrip>
    )

    const list = screen.getByRole('tablist')
    stubOverflow(list, { clientWidth: 300, scrollLeft: 180, scrollWidth: 900 })
    fireEvent.scroll(list)

    fireEvent.wheel(list, { deltaX: 0, deltaY: -100 })
    expect(list.scrollLeft).toBe(80)
  })

  it('shows left/right scroll buttons only on overflowing edges and scrolls without dragging', () => {
    const onStripPointerDown = vi.fn()
    render(
      <PaneTabStrip onPointerDown={onStripPointerDown}>
        <PaneTab active role="tab">
          <PaneTabLabel>Browser</PaneTabLabel>
        </PaneTab>
      </PaneTabStrip>
    )

    const list = screen.getByRole('tablist')
    expect(screen.queryByRole('button', { name: 'Scroll tabs left' })).toBeNull()
    expect(screen.queryByRole('button', { name: 'Scroll tabs right' })).toBeNull()

    stubOverflow(list, { clientWidth: 300, scrollLeft: 200, scrollWidth: 900 })
    fireEvent.scroll(list)
    flushFrame()

    const leftBtn = screen.getByRole('button', { name: 'Scroll tabs left' })
    const rightBtn = screen.getByRole('button', { name: 'Scroll tabs right' })
    expect(list.getAttribute('data-overflow-left')).toBe('true')
    expect(list.getAttribute('data-overflow-right')).toBe('true')

    fireEvent.pointerDown(leftBtn)
    expect(onStripPointerDown).not.toHaveBeenCalled()

    fireEvent.click(leftBtn)
    expect(list.scrollLeft).toBeLessThan(200)
    expect(rightBtn).toBeTruthy()
  })

  it('keeps an overflowing tablist inside the drag region so empty strip space moves the window', () => {
    render(
      <PaneTabStrip titlebar>
        <PaneTab active role="tab">
          <PaneTabLabel>Browser</PaneTabLabel>
        </PaneTab>
      </PaneTabStrip>
    )

    const list = screen.getByRole('tablist')
    stubOverflow(list, { clientWidth: 300, scrollLeft: 0, scrollWidth: 900 })
    fireEvent.scroll(list)
    flushFrame()

    expect(list.className).not.toContain('[-webkit-app-region:no-drag]')
  })

  it("flips the overflow edges for Chromium's negative RTL scroll origin", () => {
    render(
      <PaneTabStrip>
        <PaneTab active role="tab">
          <PaneTabLabel>Browser</PaneTabLabel>
        </PaneTab>
      </PaneTabStrip>
    )

    const list = screen.getByRole('tablist')
    stubOverflow(list, { clientWidth: 300, scrollLeft: 0, scrollWidth: 900 })

    // The strip caches direction on mount; a document dir change invalidates it without a
    // getComputedStyle read on every scroll tick.
    const computedStyle = vi
      .spyOn(window, 'getComputedStyle')
      .mockReturnValue({ direction: 'rtl' } as CSSStyleDeclaration)
    globalThis.document.documentElement.dir = 'rtl'

    try {
      fireEvent.scroll(list)
      flushFrame()
    } finally {
      computedStyle.mockRestore()
      globalThis.document.documentElement.dir = ''
    }

    // 0 is the rightmost start in RTL: left/right swap, and only the left edge remains.
    expect(list.getAttribute('data-overflow-left')).toBe('true')
    expect(list.hasAttribute('data-overflow-right')).toBe(false)
  })

  it('coalesces a mutation and scroll burst into one measurement per frame without re-reading style', () => {
    let mutationCallback: MutationCallback = () => {}
    vi.stubGlobal(
      'MutationObserver',
      class {
        constructor(callback: MutationCallback) {
          mutationCallback = callback
        }

        observe(): void {}
        disconnect(): void {}
        takeRecords(): MutationRecord[] {
          return []
        }
      } as unknown as typeof MutationObserver
    )

    render(
      <PaneTabStrip>
        <PaneTab active role="tab">
          <PaneTabLabel>Browser</PaneTabLabel>
        </PaneTab>
      </PaneTabStrip>
    )

    const list = screen.getByRole('tablist')
    stubOverflow(list, { clientWidth: 300, scrollLeft: 200, scrollWidth: 900 })

    // Each measure pass reads scrollWidth once: count the passes.
    let measures = 0
    Object.defineProperty(list, 'scrollWidth', {
      configurable: true,
      get: () => {
        measures += 1

        return 900
      }
    })

    const computed = vi.spyOn(window, 'getComputedStyle')

    act(() => {
      for (let index = 0; index < 20; index += 1) {
        mutationCallback([], {} as MutationObserver)
        fireEvent.scroll(list)
      }
    })

    // Everything coalesced into a single queued frame, and the direction stayed cached.
    expect(frames.size).toBe(1)
    expect(computed.mock.calls.filter(([node]) => node === list)).toHaveLength(0)

    flushFrame()

    expect(measures).toBe(1)
    expect(list.getAttribute('data-overflow-left')).toBe('true')

    computed.mockRestore()
  })
})

describe('PaneTabStrip window drag', () => {
  it('marks only the titlebar strip as a drag container', () => {
    const tab = (
      <PaneTab>
        <PaneTabLabel>chat</PaneTabLabel>
      </PaneTab>
    )
    const { container, rerender } = render(<PaneTabStrip titlebar>{tab}</PaneTabStrip>)

    expect(container.firstElementChild!.getAttribute('data-window-drag')).toBe('')

    rerender(<PaneTabStrip>{tab}</PaneTabStrip>)
    expect(container.firstElementChild!.getAttribute('data-window-drag')).toBeNull()
  })
})

describe('truncated tab titles', () => {
  afterEach(() => {
    vi.useRealTimers()
  })

  it('reveals the full tab title on hover only when the label is cut off', () => {
    vi.useFakeTimers()
    const title = 'A stored session title that the strip cannot fit'

    render(
      <PaneTabStrip>
        <PaneTab>
          <PaneTabLabel>{title}</PaneTabLabel>
        </PaneTab>
      </PaneTabStrip>
    )

    const label = screen.getByText(title)

    Object.defineProperty(label, 'scrollWidth', { configurable: true, value: 420 })
    Object.defineProperty(label, 'clientWidth', { configurable: true, value: 120 })

    act(() => {
      fireEvent.pointerEnter(label)
      vi.advanceTimersByTime(400)
    })

    expect(screen.getByRole('tooltip').textContent).toContain(title)
  })

  it('stays quiet when the tab title already fits', () => {
    vi.useFakeTimers()
    const title = 'Short tab'

    render(
      <PaneTabStrip>
        <PaneTab>
          <PaneTabLabel>{title}</PaneTabLabel>
        </PaneTab>
      </PaneTabStrip>
    )

    const label = screen.getByText(title)

    Object.defineProperty(label, 'scrollWidth', { configurable: true, value: 80 })
    Object.defineProperty(label, 'clientWidth', { configurable: true, value: 80 })

    act(() => {
      fireEvent.pointerEnter(label)
      vi.advanceTimersByTime(400)
    })

    expect(screen.queryByRole('tooltip')).toBeNull()
  })
})

/** A controllable ResizeObserver: jsdom never lays out, so a test drives the
 *  box metrics itself and then reports the resize by hand. */
class ControllableResizeObserver {
  static all: ControllableResizeObserver[] = []

  readonly targets: Element[] = []

  constructor(private readonly callback: ResizeObserverCallback) {
    ControllableResizeObserver.all.push(this)
  }

  observe(target: Element) {
    this.targets.push(target)
  }

  unobserve() {}

  disconnect() {
    this.targets.length = 0
  }

  fire() {
    this.callback([], this as unknown as ResizeObserver)
  }
}

/** jsdom's MutationObserver fires on a microtask and never after an attribute
 *  write in the same tick; this one reports on demand. */
class ControllableMutationObserver {
  static all: ControllableMutationObserver[] = []

  readonly targets: Element[] = []

  constructor(private readonly callback: MutationCallback) {
    ControllableMutationObserver.all.push(this)
  }

  observe(target: Element) {
    this.targets.push(target)
  }

  disconnect() {
    this.targets.length = 0
  }

  takeRecords(): MutationRecord[] {
    return []
  }

  fire() {
    this.callback([], this as unknown as MutationObserver)
  }
}

describe('clipped tab title fade marker', () => {
  const realResizeObserver = globalThis.ResizeObserver
  const realMutationObserver = globalThis.MutationObserver

  beforeEach(() => {
    ControllableResizeObserver.all = []
    ControllableMutationObserver.all = []
    globalThis.ResizeObserver = ControllableResizeObserver as unknown as typeof ResizeObserver
    globalThis.MutationObserver = ControllableMutationObserver as unknown as typeof MutationObserver
  })

  afterEach(() => {
    globalThis.ResizeObserver = realResizeObserver
    globalThis.MutationObserver = realMutationObserver
    cleanup()
  })

  function setBox(el: HTMLElement, scrollWidth: number, clientWidth: number) {
    Object.defineProperty(el, 'scrollWidth', { configurable: true, value: scrollWidth })
    Object.defineProperty(el, 'clientWidth', { configurable: true, value: clientWidth })
  }

  function strip(label: ReactNode) {
    return (
      <PaneTabStrip>
        <PaneTab onClose={() => undefined} role="tab">
          {label}
        </PaneTab>
      </PaneTabStrip>
    )
  }

  function resizeObserving(node: Element) {
    const observer = ControllableResizeObserver.all.find(resize => resize.targets.includes(node))

    expect(observer).toBeTruthy()

    return observer!
  }

  const title = 'A stored session title the strip cannot fit'

  it('clears the marker once the title fits, so a fitting title stays fully opaque', () => {
    render(strip(<PaneTabLabel>{title}</PaneTabLabel>))

    const label = screen.getByText(title)
    const observer = resizeObserving(label)

    setBox(label, 420, 120)
    act(() => observer.fire())
    expect(label.getAttribute('data-truncated')).toBe('true')

    // A wider tab (or a shorter title) that now fits: the fade must go away.
    setBox(label, 120, 120)
    act(() => observer.fire())
    expect(label.hasAttribute('data-truncated')).toBe(false)
  })

  it('watches the owning tab so an active/inactive switch re-measures the bolder label', () => {
    render(strip(<PaneTabLabel>{title}</PaneTabLabel>))

    const label = screen.getByText(title)
    const tab = screen.getByRole('tab')
    const observer = ControllableMutationObserver.all.find(mutation => mutation.targets.includes(tab))

    // The heavier active weight widens the text without moving the box, so no resize fires.
    expect(observer).toBeTruthy()

    setBox(label, 420, 120)
    act(() => observer!.fire())

    expect(label.getAttribute('data-truncated')).toBe('true')
  })

  it('rebinds when OverflowTip swaps the label node in (empty → titled)', () => {
    const { rerender } = render(strip(<PaneTabLabel>{''}</PaneTabLabel>))

    rerender(strip(<PaneTabLabel>{title}</PaneTabLabel>))

    const label = screen.getByText(title)

    // The bare span (no tooltip) is replaced by the tooltip's own: the observers must follow it.
    const observer = resizeObserving(label)
    setBox(label, 420, 120)
    act(() => observer.fire())

    expect(label.getAttribute('data-truncated')).toBe('true')
  })
})

it('names its close button in the new language without being drawn again', () => {
  render(
    <PaneTab onClose={() => undefined}>
      <PaneTabLabel>tab</PaneTabLabel>
    </PaneTab>
  )

  const english = translateNow('common.close')

  try {
    act(() => setRuntimeI18nLocale('zh'))
    expect(translateNow('common.close')).not.toBe(english)
    expect(screen.getByRole('button', { name: translateNow('common.close') })).toBeTruthy()
  } finally {
    act(() => setRuntimeI18nLocale('en'))
  }
})
