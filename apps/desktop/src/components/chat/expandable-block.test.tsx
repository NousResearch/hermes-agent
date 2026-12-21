import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { ExpandableBlock } from './expandable-block'

// jsdom has no ResizeObserver and reports scrollHeight === 0, so the block
// never flips to `overflowing` on its own. Stub RO to fire immediately and
// force a tall scrollHeight on the observed node so the toggle mounts.
class TestResizeObserver {
  constructor(private readonly callback: ResizeObserverCallback) {}

  observe(target: Element) {
    Object.defineProperty(target, 'scrollHeight', { configurable: true, value: 400 })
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
  vi.unstubAllGlobals()
  delete window.document.documentElement.dataset.hermesDesktopHost
})

describe('ExpandableBlock', () => {
  it('still toggles expanded state when the compact control is clicked', () => {
    vi.stubGlobal('ResizeObserver', TestResizeObserver)

    render(
      <ExpandableBlock>
        <pre data-testid="content">{'line\n'.repeat(20)}</pre>
      </ExpandableBlock>
    )

    const toggle = screen.getByRole('button', { name: 'Expand' })
    expect(toggle.getAttribute('aria-expanded')).toBe('false')

    fireEvent.click(toggle)

    expect(screen.getByRole('button', { name: 'Collapse' }).getAttribute('aria-expanded')).toBe('true')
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

    // The expanded toggle lives below the relative wrapper (the scroller and its
    // sideways fade), so the fade's `inset-y-0` can never stretch over it, and
    // the chevron centers in its 1.75rem row.
    const relative = scroller.parentElement!
    const toggleRow = container.querySelector('[data-slot="expandable-expanded-toggle"]')!
    expect(toggleRow.previousElementSibling).toBe(relative)
    expect(relative.querySelector('[data-slot="expandable-expanded-toggle"]')).toBeNull()
    const toggle = screen.getByRole('button', { name: 'Collapse' })
    expect(toggle.className).toContain('items-center')
    expect(toggle.className).not.toContain('items-end')
  })
})
