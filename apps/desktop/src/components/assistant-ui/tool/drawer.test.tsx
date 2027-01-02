import { act, cleanup, render, screen } from '@testing-library/react'
import { useRef } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { DrawerSummary, TOOL_DRAWER_SUMMARY_CROSSFADE_MS, ToolDrawerBody } from './drawer'

beforeEach(() => {
  vi.useFakeTimers()
  vi.stubGlobal('requestAnimationFrame', (callback: FrameRequestCallback) =>
    window.setTimeout(() => callback(0), 0)
  )
  vi.stubGlobal('cancelAnimationFrame', (id: number) => window.clearTimeout(id))
})

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  vi.unstubAllGlobals()
  globalThis.document.documentElement.removeAttribute('data-renderer-animations-paused')
})

function BodyHarness({ open }: { open: boolean }) {
  const toggleRef = useRef<HTMLButtonElement>(null)

  return (
    <div>
      <button ref={toggleRef} type="button">
        Toggle
      </button>
      <ToolDrawerBody focusRef={toggleRef} open={open}>
        <button type="button">Inside</button>
        <p>Body content</p>
      </ToolDrawerBody>
    </div>
  )
}

const drawer = () => globalThis.document.querySelector<HTMLElement>('[data-slot="tool-drawer-body"]')

describe('ToolDrawerBody', () => {
  it('does not mount collapsed content', async () => {
    render(<BodyHarness open={false} />)

    expect(drawer()).toBeNull()
  })

  it('animates open from 0 and rests at auto', async () => {
    const { rerender } = render(<BodyHarness open={false} />)

    rerender(<BodyHarness open />)
    expect(drawer()?.getAttribute('data-drawer-phase')).toBe('opening')
    expect(drawer()?.hasAttribute('inert')).toBe(false)

    await act(() => vi.runAllTimers())
    expect(drawer()?.getAttribute('data-drawer-phase')).toBe('open')
    expect(drawer()?.style.height).toBe('auto')
    expect(drawer()?.style.transition).toBe('none')
  })

  it('keeps the body mounted while retracting, inert and hidden from AT', async () => {
    const { rerender } = render(<BodyHarness open={false} />)

    rerender(<BodyHarness open />)
    await act(() => vi.runAllTimers())

    rerender(<BodyHarness open={false} />)
    expect(drawer()?.getAttribute('data-drawer-phase')).toBe('closing')
    expect(drawer()?.hasAttribute('inert')).toBe(true)
    expect(drawer()?.getAttribute('aria-hidden')).toBe('true')

    await act(() => vi.runAllTimers())
    expect(drawer()).toBeNull()
  })

  it('reverses from the current frame when clicked mid-motion', async () => {
    const { rerender } = render(<BodyHarness open={false} />)

    rerender(<BodyHarness open />)
    vi.advanceTimersByTime(100)

    rerender(<BodyHarness open={false} />)
    expect(drawer()?.getAttribute('data-drawer-phase')).toBe('closing')

    rerender(<BodyHarness open />)
    expect(drawer()?.getAttribute('data-drawer-phase')).toBe('opening')

    await act(() => vi.runAllTimers())
    expect(drawer()?.getAttribute('data-drawer-phase')).toBe('open')
  })

  it('flushes the pinned resting height before collapsing so the curve runs to 0', async () => {
    const rect = vi.spyOn(Element.prototype, 'getBoundingClientRect').mockImplementation(
      () =>
        ({
          bottom: 120,
          height: 120,
          left: 0,
          right: 300,
          top: 0,
          width: 300,
          x: 0,
          y: 0,
          toJSON: () => ({})
        }) as DOMRect
    )
    const reflowHeights: string[] = []
    const offsetHeight = Object.getOwnPropertyDescriptor(HTMLElement.prototype, 'offsetHeight')!

    Object.defineProperty(HTMLElement.prototype, 'offsetHeight', {
      configurable: true,
      get(this: HTMLElement) {
        reflowHeights.push(this.style.height)

        return offsetHeight.get?.call(this) ?? 0
      }
    })

    try {
      const { rerender } = render(<BodyHarness open={false} />)

      rerender(<BodyHarness open />)
      await act(() => vi.runAllTimers())
      expect(drawer()?.style.height).toBe('auto')

      reflowHeights.length = 0
      rerender(<BodyHarness open={false} />)
      // Pinned to the painted height before the closing frame starts from it.
      expect(drawer()?.style.height).toBe('120px')
      expect(drawer()?.getAttribute('data-drawer-phase')).toBe('closing')

      await act(() => vi.advanceTimersByTime(0))
      expect(drawer()?.style.height).toBe('0px')
      // The browser resolved the pinned `120px` before being asked for 0, so
      // `auto → 0px` could not collapse into a single frame.
      expect(reflowHeights).toContain('120px')
    } finally {
      Object.defineProperty(HTMLElement.prototype, 'offsetHeight', offsetHeight)
      rect.mockRestore()
    }
  })

  it('hands focus back to the header toggle before the body becomes inert', async () => {
    const { rerender } = render(<BodyHarness open={false} />)

    rerender(<BodyHarness open />)
    const inside = screen.getByText('Inside')
    inside.focus()
    expect(globalThis.document.activeElement).toBe(inside)

    rerender(<BodyHarness open={false} />)

    expect(globalThis.document.activeElement).toBe(screen.getByText('Toggle'))
  })

  it('collapses synchronously when animations are paused', async () => {
    globalThis.document.documentElement.setAttribute('data-renderer-animations-paused', '')

    const { rerender } = render(<BodyHarness open={false} />)

    rerender(<BodyHarness open />)
    expect(drawer()?.style.transition).toBe('none')

    rerender(<BodyHarness open={false} />)
    expect(drawer()).toBeNull()
  })
})

describe('DrawerSummary', () => {
  it('crossfades from the old text to the new text over 160ms', async () => {
    const { rerender } = render(<DrawerSummary instant={false} text="Running 2 commands" />)

    expect(screen.getByText('Running 2 commands')).toBeTruthy()

    rerender(<DrawerSummary instant={false} text="Ran 2 commands" />)
    expect(screen.getByText('Running 2 commands')).toBeTruthy()

    await act(() => vi.advanceTimersByTime(TOOL_DRAWER_SUMMARY_CROSSFADE_MS / 2))
    expect(screen.getByText('Ran 2 commands')).toBeTruthy()
  })

  it('swaps instantly under reduced motion', async () => {
    const { rerender } = render(<DrawerSummary instant text="Running 2 commands" />)

    rerender(<DrawerSummary instant text="Ran 2 commands" />)
    expect(screen.getByText('Ran 2 commands')).toBeTruthy()
  })

  // HADESK-597: the sweeping highlight competed with the spinners beside the
  // running command, so the summary reads at a steady contrast.
  it('paints the summary at a steady contrast with no light sweep', () => {
    const { container } = render(<DrawerSummary instant={false} text="Running 2 commands" />)

    expect(container.querySelector('.shimmer')).toBeNull()
  })
})
