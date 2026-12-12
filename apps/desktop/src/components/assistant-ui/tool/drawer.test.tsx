import { act, cleanup, render, screen } from '@testing-library/react'
import { useRef } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import {
  drawerAnimationsPaused,
  drawerStyle,
  DrawerSummary,
  TOOL_DRAWER_CLOSE_OPACITY_MS,
  TOOL_DRAWER_HEIGHT_EASE,
  TOOL_DRAWER_HEIGHT_MS,
  TOOL_DRAWER_LANDED_MS,
  TOOL_DRAWER_OPACITY_EASE,
  TOOL_DRAWER_OPEN_OPACITY_DELAY_MS,
  TOOL_DRAWER_OPEN_OPACITY_MS,
  TOOL_DRAWER_SUMMARY_CROSSFADE_MS,
  ToolDrawerBody
} from './drawer'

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

describe('drawer motion contract', () => {
  it('locks the measured height and opacity curve', async () => {
    expect(TOOL_DRAWER_HEIGHT_MS).toBe(460)
    expect(TOOL_DRAWER_CLOSE_OPACITY_MS).toBe(380)
    expect(TOOL_DRAWER_OPEN_OPACITY_MS).toBe(300)
    expect(TOOL_DRAWER_OPEN_OPACITY_DELAY_MS).toBe(120)
    expect(TOOL_DRAWER_SUMMARY_CROSSFADE_MS).toBe(160)
    expect(TOOL_DRAWER_LANDED_MS).toBe(390)
    expect(TOOL_DRAWER_HEIGHT_EASE).toBe('cubic-bezier(0.45, 0, 0.25, 1)')
    expect(TOOL_DRAWER_OPACITY_EASE).toBe('cubic-bezier(0.4, 0, 0.6, 1)')
  })

  it('closes from a measured pixel height with the height curve and the 380ms opacity', async () => {
    expect(drawerStyle({ height: 284, instant: false, opacity: 1, phase: 'closing' })).toMatchObject({
      height: '284px',
      opacity: 1,
      overflow: 'hidden',
      transition: `height 460ms cubic-bezier(0.45, 0, 0.25, 1), opacity 380ms cubic-bezier(0.4, 0, 0.6, 1)`
    })
  })

  it('opens 0 → px on the height curve and fades the content in after 120ms', async () => {
    expect(drawerStyle({ height: 0, instant: false, opacity: 0, phase: 'opening' })).toMatchObject({
      height: '0px',
      opacity: 0,
      transition: `height 460ms cubic-bezier(0.45, 0, 0.25, 1), opacity 300ms ease-out 120ms`
    })
  })

  it('rests at auto with no transition and lands instantly under reduced motion', async () => {
    expect(drawerStyle({ height: 'auto', instant: false, opacity: 1, phase: 'open' })).toMatchObject({
      height: 'auto',
      opacity: 1,
      transition: 'none'
    })

    expect(drawerStyle({ height: 0, instant: true, opacity: 0, phase: 'closing' })).toMatchObject({
      height: '0px',
      opacity: 0,
      transition: 'none'
    })
  })

  it('reports reduced motion through the paused attribute as well as the media query', async () => {
    expect(drawerAnimationsPaused()).toBe(false)
    globalThis.document.documentElement.setAttribute('data-renderer-animations-paused', '')
    expect(drawerAnimationsPaused()).toBe(true)
  })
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

  it('lands the outgoing content at 390ms, before the 460ms height finishes', async () => {
    const { rerender } = render(<BodyHarness open={false} />)

    rerender(<BodyHarness open />)
    await act(() => vi.runAllTimers())

    rerender(<BodyHarness open={false} />)
    await act(() => vi.advanceTimersByTime(TOOL_DRAWER_LANDED_MS - 1))
    expect(drawer()?.hasAttribute('data-drawer-landed')).toBe(false)

    await act(() => vi.advanceTimersByTime(1))
    expect(drawer()?.hasAttribute('data-drawer-landed')).toBe(true)

    await act(() => vi.advanceTimersByTime(TOOL_DRAWER_HEIGHT_MS - TOOL_DRAWER_LANDED_MS))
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
