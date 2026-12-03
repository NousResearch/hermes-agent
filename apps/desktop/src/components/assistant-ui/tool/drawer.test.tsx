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
  document.documentElement.removeAttribute('data-renderer-animations-paused')
})

describe('drawer motion contract', () => {
  it('locks the measured height and opacity curve', () => {
    expect(TOOL_DRAWER_HEIGHT_MS).toBe(460)
    expect(TOOL_DRAWER_CLOSE_OPACITY_MS).toBe(380)
    expect(TOOL_DRAWER_OPEN_OPACITY_MS).toBe(300)
    expect(TOOL_DRAWER_OPEN_OPACITY_DELAY_MS).toBe(120)
    expect(TOOL_DRAWER_SUMMARY_CROSSFADE_MS).toBe(160)
    expect(TOOL_DRAWER_LANDED_MS).toBe(390)
    expect(TOOL_DRAWER_HEIGHT_EASE).toBe('cubic-bezier(0.45, 0, 0.25, 1)')
    expect(TOOL_DRAWER_OPACITY_EASE).toBe('cubic-bezier(0.4, 0, 0.6, 1)')
  })

  it('closes from a measured pixel height with the height curve and the 380ms opacity', () => {
    expect(drawerStyle({ height: 284, instant: false, opacity: 1, phase: 'closing' })).toMatchObject({
      height: '284px',
      opacity: 1,
      overflow: 'hidden',
      transition: `height 460ms cubic-bezier(0.45, 0, 0.25, 1), opacity 380ms cubic-bezier(0.4, 0, 0.6, 1)`
    })
  })

  it('opens 0 → px on the height curve and fades the content in after 120ms', () => {
    expect(drawerStyle({ height: 0, instant: false, opacity: 0, phase: 'opening' })).toMatchObject({
      height: '0px',
      opacity: 0,
      transition: `height 460ms cubic-bezier(0.45, 0, 0.25, 1), opacity 300ms ease-out 120ms`
    })
  })

  it('rests at auto with no transition and lands instantly under reduced motion', () => {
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

  it('reports reduced motion through the paused attribute as well as the media query', () => {
    expect(drawerAnimationsPaused()).toBe(false)
    document.documentElement.setAttribute('data-renderer-animations-paused', '')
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

const drawer = () => document.querySelector<HTMLElement>('[data-slot="tool-drawer-body"]')

describe('ToolDrawerBody', () => {
  it('does not mount collapsed content', () => {
    render(<BodyHarness open={false} />)

    expect(drawer()).toBeNull()
  })

  it('animates open from 0 and rests at auto', () => {
    const { rerender } = render(<BodyHarness open={false} />)

    rerender(<BodyHarness open />)
    expect(drawer()?.getAttribute('data-drawer-phase')).toBe('opening')
    expect(drawer()?.hasAttribute('inert')).toBe(false)

    act(() => vi.runAllTimers())
    expect(drawer()?.getAttribute('data-drawer-phase')).toBe('open')
    expect(drawer()?.style.height).toBe('auto')
    expect(drawer()?.style.transition).toBe('none')
  })

  it('keeps the body mounted while retracting, inert and hidden from AT', () => {
    const { rerender } = render(<BodyHarness open={false} />)

    rerender(<BodyHarness open />)
    act(() => vi.runAllTimers())

    rerender(<BodyHarness open={false} />)
    expect(drawer()?.getAttribute('data-drawer-phase')).toBe('closing')
    expect(drawer()?.hasAttribute('inert')).toBe(true)
    expect(drawer()?.getAttribute('aria-hidden')).toBe('true')

    act(() => vi.runAllTimers())
    expect(drawer()).toBeNull()
  })

  it('lands the outgoing content at 390ms, before the 460ms height finishes', () => {
    const { rerender } = render(<BodyHarness open={false} />)

    rerender(<BodyHarness open />)
    act(() => vi.runAllTimers())

    rerender(<BodyHarness open={false} />)
    act(() => vi.advanceTimersByTime(TOOL_DRAWER_LANDED_MS - 1))
    expect(drawer()?.hasAttribute('data-drawer-landed')).toBe(false)

    act(() => vi.advanceTimersByTime(1))
    expect(drawer()?.hasAttribute('data-drawer-landed')).toBe(true)

    act(() => vi.advanceTimersByTime(TOOL_DRAWER_HEIGHT_MS - TOOL_DRAWER_LANDED_MS))
    expect(drawer()).toBeNull()
  })

  it('reverses from the current frame when clicked mid-motion', () => {
    const { rerender } = render(<BodyHarness open={false} />)

    rerender(<BodyHarness open />)
    vi.advanceTimersByTime(100)

    rerender(<BodyHarness open={false} />)
    expect(drawer()?.getAttribute('data-drawer-phase')).toBe('closing')

    rerender(<BodyHarness open />)
    expect(drawer()?.getAttribute('data-drawer-phase')).toBe('opening')

    act(() => vi.runAllTimers())
    expect(drawer()?.getAttribute('data-drawer-phase')).toBe('open')
  })

  it('hands focus back to the header toggle before the body becomes inert', () => {
    const { rerender } = render(<BodyHarness open={false} />)

    rerender(<BodyHarness open />)
    const inside = screen.getByText('Inside')
    inside.focus()
    expect(document.activeElement).toBe(inside)

    rerender(<BodyHarness open={false} />)

    expect(document.activeElement).toBe(screen.getByText('Toggle'))
  })

  it('collapses synchronously when animations are paused', () => {
    document.documentElement.setAttribute('data-renderer-animations-paused', '')

    const { rerender } = render(<BodyHarness open={false} />)

    rerender(<BodyHarness open />)
    expect(drawer()?.style.transition).toBe('none')

    rerender(<BodyHarness open={false} />)
    expect(drawer()).toBeNull()
  })
})

describe('DrawerSummary', () => {
  it('crossfades from the old text to the new text over 160ms', () => {
    const { rerender } = render(<DrawerSummary instant={false} live={false} text="Running 2 commands" />)

    expect(screen.getByText('Running 2 commands')).toBeTruthy()

    rerender(<DrawerSummary instant={false} live={false} text="Ran 2 commands" />)
    expect(screen.getByText('Running 2 commands')).toBeTruthy()

    act(() => vi.advanceTimersByTime(TOOL_DRAWER_SUMMARY_CROSSFADE_MS / 2))
    expect(screen.getByText('Ran 2 commands')).toBeTruthy()
  })

  it('swaps instantly under reduced motion', () => {
    const { rerender } = render(<DrawerSummary instant live={false} text="Running 2 commands" />)

    rerender(<DrawerSummary instant live={false} text="Ran 2 commands" />)
    expect(screen.getByText('Ran 2 commands')).toBeTruthy()
  })
})
