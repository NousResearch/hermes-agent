import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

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

  it('⌘-click (metaKey + button 0) closes — the Mac middle-click equivalent', () => {
    const onClose = vi.fn()
    render(
      <PaneTab onClose={onClose}>
        <PaneTabLabel>tab</PaneTabLabel>
      </PaneTab>
    )

    fireEvent.pointerDown(screen.getByText('tab'), { button: 0, metaKey: true })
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
  function stubOverflow(
    el: HTMLElement,
    { clientWidth, scrollLeft, scrollWidth }: { clientWidth: number; scrollLeft: number; scrollWidth: number }
  ) {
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

    const computedStyle = vi
      .spyOn(window, 'getComputedStyle')
      .mockReturnValue({ direction: 'rtl' } as CSSStyleDeclaration)
    fireEvent.scroll(list)
    computedStyle.mockRestore()

    // 0 is the rightmost start in RTL: left/right swap, and only the left edge remains.
    expect(list.getAttribute('data-overflow-left')).toBe('true')
    expect(list.hasAttribute('data-overflow-right')).toBe(false)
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
