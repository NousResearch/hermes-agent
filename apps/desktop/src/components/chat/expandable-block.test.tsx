import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { ExpandableBlock } from './expandable-block'

// jsdom has no ResizeObserver and reports scrollHeight === 0, so the block
// never flips to `overflowing` on its own. Stub RO to fire immediately and
// force a tall scrollHeight on the observed node so the toggle mounts.
let scrollHeight = 400

class TestResizeObserver {
  constructor(private readonly callback: ResizeObserverCallback) {}

  observe(target: Element) {
    Object.defineProperty(target, 'scrollHeight', { configurable: true, value: scrollHeight })
    Object.defineProperty(target, 'clientWidth', { configurable: true, value: 200 })
    Object.defineProperty(target, 'scrollWidth', { configurable: true, value: 400 })
    Object.defineProperty(target, 'scrollLeft', { configurable: true, writable: true, value: 0 })
    this.callback([{ target } as ResizeObserverEntry], this as unknown as ResizeObserver)
  }

  unobserve() {}
  disconnect() {}
}

afterEach(() => {
  cleanup()
  scrollHeight = 400
  vi.unstubAllGlobals()
  delete window.document.documentElement.dataset.hermesDesktopHost
})

describe('ExpandableBlock', () => {
  it('updates the preview and toggle on an existing block when the preference changes', () => {
    vi.stubGlobal('ResizeObserver', TestResizeObserver)
    scrollHeight = 200
    const block = (collapse: 'compact' | 'off' | 'tall') => (
      <ExpandableBlock collapse={collapse}>
        <pre data-testid="code">code</pre>
      </ExpandableBlock>
    )
    const { rerender } = render(block('compact'))
    const scroller = screen.getByTestId('code').parentElement!

    expect(screen.getByRole('button', { name: 'Expand' })).toBeTruthy()
    rerender(block('tall'))
    expect(scroller.className).toContain('max-h-[20rem]')
    expect(screen.queryByRole('button')).toBeNull()
    rerender(block('off'))
    expect(scroller.className).toContain('max-h-none')
    expect(screen.queryByRole('button')).toBeNull()
    rerender(block('compact'))
    expect(screen.getByRole('button', { name: 'Expand' })).toBeTruthy()
  })

  it('keeps the horizontal cue but removes the vertical controls when folding is off', () => {
    vi.stubGlobal('ResizeObserver', TestResizeObserver)
    window.document.documentElement.dataset.hermesDesktopHost = 'browser'
    const { container } = render(
      <ExpandableBlock collapse="off">
        <pre>wide code</pre>
      </ExpandableBlock>
    )

    expect(container.querySelector('[data-slot="expandable-horizontal-fade"]')).not.toBeNull()
    expect(container.querySelector('[data-slot="expandable-bottom-fade"]')).toBeNull()
    expect(screen.queryByRole('button')).toBeNull()
  })

  it('shows a non-blocking horizontal cue until a wide block reaches its end', () => {
    window.document.documentElement.dataset.hermesDesktopHost = 'browser'
    vi.stubGlobal('ResizeObserver', TestResizeObserver)

    render(
      <ExpandableBlock>
        <pre data-testid="content">{'wide line\n'.repeat(2)}</pre>
      </ExpandableBlock>
    )

    const scroller = screen.getByTestId('content').parentElement!

    expect(scroller.getAttribute('data-horizontal-overflow')).toBe('')
    expect(
      screen
        .getByTestId('content')
        .parentElement?.parentElement?.querySelector('[data-slot="expandable-horizontal-fade"]')
    ).not.toBeNull()

    scroller.scrollLeft = 200
    fireEvent.scroll(scroller)

    expect(
      screen
        .getByTestId('content')
        .parentElement?.parentElement?.querySelector('[data-slot="expandable-horizontal-fade"]')
    ).toBeNull()
  })

  // Native Desktop draws no sideways cue on a wide block, as on main.
  it('draws no horizontal cue on a wide block in native Desktop', () => {
    vi.stubGlobal('ResizeObserver', TestResizeObserver)

    render(
      <ExpandableBlock>
        <pre data-testid="content">{'wide line\n'.repeat(2)}</pre>
      </ExpandableBlock>
    )

    const block = screen.getByTestId('content').parentElement!

    expect(block.hasAttribute('data-horizontal-overflow')).toBe(false)
    expect(block.parentElement?.querySelector('[data-slot="expandable-horizontal-fade"]')).toBeNull()
  })

  // HADESK-494: the gradient is an overflow cue, so once the last line is
  // visible (scrolled to the end) it must not keep dimming that line. The
  // chevron stays available so the block can still be expanded.
  it('lifts the collapsed bottom gradient once the last line is visible', () => {
    vi.stubGlobal('ResizeObserver', TestResizeObserver)

    render(
      <ExpandableBlock>
        <pre data-testid="content">{'line\n'.repeat(20)}</pre>
      </ExpandableBlock>
    )

    const scroller = screen.getByTestId('content').parentElement!
    const bottomFade = () => scroller.parentElement!.querySelector('[data-slot="expandable-bottom-fade"]')!

    expect(bottomFade().className).toContain('bg-linear-to-t')

    Object.defineProperty(scroller, 'clientHeight', { configurable: true, value: 120 })
    scroller.scrollTop = 280
    fireEvent.scroll(scroller)

    expect(bottomFade()).not.toBeNull()
    expect(bottomFade().className).not.toContain('bg-linear-to-t')
    expect(screen.getByRole('button', { name: 'Expand' })).toBeTruthy()

    scroller.scrollTop = 0
    fireEvent.scroll(scroller)

    expect(bottomFade().className).toContain('bg-linear-to-t')
  })

  // HADESK-575: an expanded block is at natural height, so a bottom fade would
  // sit over its final line. The control moves below the content instead.
  it('drops the bottom fade and height cap once expanded', () => {
    vi.stubGlobal('ResizeObserver', TestResizeObserver)

    const { container } = render(
      <ExpandableBlock>
        <pre data-testid="content">{'line\n'.repeat(20)}</pre>
      </ExpandableBlock>
    )

    const scroller = screen.getByTestId('content').parentElement!

    expect(container.querySelector('[data-slot="expandable-bottom-fade"]')).not.toBeNull()
    expect(scroller.className).toContain('max-h-[7.5rem]')

    fireEvent.click(screen.getByRole('button', { name: 'Expand' }))

    expect(scroller.className).toContain('max-h-none')
    expect(scroller.className).not.toContain('max-h-[7.5rem]')
    expect(container.querySelector('[data-slot="expandable-bottom-fade"]')).toBeNull()
    expect(container.querySelector('[data-slot="expandable-expanded-toggle"]')).not.toBeNull()
    expect(screen.getByRole('button', { name: 'Collapse' }).getAttribute('aria-expanded')).toBe('true')
  })
})
