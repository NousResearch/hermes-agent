/**
 * Live-behavior test for FloatingPanes: mounts the REAL component into a real
 * DOM and drives real pointer/resize events. This is the closest thing to
 * "running it" without an Electron main process — it exercises the rendered
 * element's computed geometry, not the pure geometry module (that's
 * floating-rect.test.ts).
 */

import { act } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { PORTAL_WORKSPACE_INSET_TOP, TITLEBAR_HEIGHT } from '@/app/shell/titlebar'
import type { registry as contributionRegistry } from '@/contrib/registry'
import { reactRoot } from '@/test/react-root'

import type { FloatingPanes as FloatingPanesComponent } from './floating-panes'

let registry: typeof contributionRegistry
let FloatingPanes: typeof FloatingPanesComponent

const mount = reactRoot()
let disposers: (() => void)[] = []

const card = () => document.querySelector<HTMLElement>('[data-floating-pane="hud"]')

const grab = () => card()!.querySelector('header')!

/** jsdom has no real pointer events; PointerEvent falls back to MouseEvent.
 *  A real pointer holds the primary button through down/move (buttons = 1) and
 *  releases it on up (buttons = 0); `buttons` and `pointerId` can be overridden
 *  to model a lost press or a second pointer. */
function pointer(
  target: Element,
  type: string,
  x: number,
  y: number,
  { buttons, pointerId = 1 }: { buttons?: number; pointerId?: number } = {}
) {
  const event = new MouseEvent(type, {
    bubbles: true,
    button: 0,
    buttons: buttons ?? (type === 'pointerup' || type === 'pointercancel' ? 0 : 1),
    clientX: x,
    clientY: y
  })

  Object.defineProperty(event, 'pointerId', { value: pointerId })

  act(() => {
    target.dispatchEvent(event)
  })
}

function resizeWindow(width: number, height: number) {
  Object.defineProperty(window, 'innerWidth', { configurable: true, value: width, writable: true })
  Object.defineProperty(window, 'innerHeight', { configurable: true, value: height, writable: true })

  act(() => {
    window.dispatchEvent(new Event('resize'))
  })
}

function registerHud(data: Record<string, unknown>) {
  disposers.push(
    registry.register({
      area: 'panes',
      data,
      id: 'hud',
      render: () => <p data-testid="hud-body">live</p>,
      title: 'HUD'
    })
  )
}

describe('FloatingPanes (live DOM)', () => {
  beforeEach(async () => {
    vi.resetModules()
    window.localStorage.clear()
    registry = (await import('@/contrib/registry')).registry
    FloatingPanes = (await import('./floating-panes')).FloatingPanes
    resizeWindow(1440, 900)
    // setPointerCapture / releasePointerCapture don't exist in jsdom.
    Element.prototype.setPointerCapture = vi.fn()
    Element.prototype.releasePointerCapture = vi.fn()
  })

  afterEach(() => {
    mount.unmount()
    disposers.forEach(dispose => dispose())
    disposers = []
  })

  it('mounts a fixed card in the anchored corner with the pane body inside', () => {
    registerHud({ anchor: 'top-right', height: '132px', placement: 'floating', width: '224px' })
    mount.render(<FloatingPanes />)

    const el = card()!

    expect(el).toBeTruthy()
    // 1440 - 224 - 12 margin = 1204; the (redesigned) titlebar band + 12 margin.
    expect(el.style.left).toBe('1204px')
    expect(el.style.top).toBe(`${PORTAL_WORKSPACE_INSET_TOP + 12}px`)
    expect(el.style.width).toBe('224px')
    expect(document.querySelector('[data-testid="hud-body"]')?.textContent).toBe('live')
  })

  it('clears the classic band when the redesign is rolled back', async () => {
    // Imported after resetModules, so it is the instance FloatingPanes reads.
    const { $shellChoice } = await import('@/store/shell-variant')

    $shellChoice.set(false)
    registerHud({ anchor: 'top-right', height: '132px', placement: 'floating', width: '224px' })
    mount.render(<FloatingPanes />)

    expect(card()!.style.top).toBe(`${TITLEBAR_HEIGHT + 12}px`)
  })

  it('renders nothing for a non-floating placement', () => {
    registerHud({ placement: 'right', width: '224px' })
    mount.render(<FloatingPanes />)

    expect(card()).toBeNull()
  })

  it('moves with a real pointer drag on the header', () => {
    registerHud({ anchor: 'top-left', height: '132px', placement: 'floating', width: '224px' })
    mount.render(<FloatingPanes />)

    expect(card()!.style.left).toBe('12px')

    pointer(grab(), 'pointerdown', 100, 100)
    pointer(grab(), 'pointermove', 260, 240)
    pointer(grab(), 'pointerup', 260, 240)

    expect(card()!.style.left).toBe('172px')
    expect(card()!.style.top).toBe(`${PORTAL_WORKSPACE_INSET_TOP + 12 + 140}px`)
  })

  it('persists the dragged position across a remount', () => {
    registerHud({ anchor: 'top-left', height: '132px', placement: 'floating', width: '224px' })
    mount.render(<FloatingPanes />)

    pointer(grab(), 'pointerdown', 100, 100)
    pointer(grab(), 'pointermove', 300, 300)
    pointer(grab(), 'pointerup', 300, 300)

    const moved = card()!.style.left

    mount.unmount()
    mount.render(<FloatingPanes />)

    expect(card()!.style.left).toBe(moved)
  })

  it('rides the right edge when the window shrinks', () => {
    registerHud({ anchor: 'top-right', height: '132px', placement: 'floating', width: '224px' })
    mount.render(<FloatingPanes />)

    expect(card()!.style.left).toBe('1204px')

    resizeWindow(1000, 700)

    // Tracks the edge: 1000 - 224 - 12 = 764.
    expect(card()!.style.left).toBe('764px')
  })

  it('never lets a drag push the card under the titlebar', () => {
    registerHud({ anchor: 'top-left', height: '132px', placement: 'floating', width: '224px' })
    mount.render(<FloatingPanes />)

    pointer(grab(), 'pointerdown', 100, 100)
    pointer(grab(), 'pointermove', 100, -900)
    pointer(grab(), 'pointerup', 100, -900)
    expect(Number.parseFloat(card()!.style.top)).toBeGreaterThanOrEqual(PORTAL_WORKSPACE_INSET_TOP)
  })

  it('collapses to the header and drops the body, and does not drag from the button', () => {
    registerHud({ anchor: 'top-left', height: '132px', placement: 'floating', width: '224px' })
    mount.render(<FloatingPanes />)

    const before = card()!.style.left
    const toggle = card()!.querySelector('button')!

    // The button is inside the drag handle — [data-floating-no-drag] must
    // stop it starting a drag.
    pointer(toggle, 'pointerdown', 100, 100)
    pointer(grab(), 'pointermove', 400, 400)
    pointer(grab(), 'pointerup', 400, 400)

    expect(card()!.style.left).toBe(before)

    act(() => {
      toggle.click()
    })

    expect(document.querySelector('[data-testid="hud-body"]')).toBeNull()
    expect(card()!.style.height).toBe('')
  })

  it('stops moving after a system cancel, and keeps where the pane was', () => {
    registerHud({ anchor: 'top-left', height: '132px', placement: 'floating', width: '224px' })
    mount.render(<FloatingPanes />)

    pointer(grab(), 'pointerdown', 100, 100)
    pointer(grab(), 'pointermove', 260, 240)
    pointer(grab(), 'pointercancel', 260, 240)
    pointer(grab(), 'pointermove', 600, 600)

    expect(card()!.style.left).toBe('172px')
    expect(Element.prototype.releasePointerCapture).toHaveBeenCalledWith(1)
  })

  it('ends the drag through the normal release when a move arrives with no button held', async () => {
    // Imported after resetModules, so it is the instance FloatingPanes writes through.
    const { modeLayout } = await import('@/store/interface-mode')
    const write = vi.spyOn(modeLayout, 'write')

    registerHud({ anchor: 'top-left', height: '132px', placement: 'floating', width: '224px' })
    mount.render(<FloatingPanes />)

    pointer(grab(), 'pointerdown', 100, 100)
    pointer(grab(), 'pointermove', 260, 240)
    pointer(grab(), 'pointermove', 500, 500, { buttons: 0 })
    pointer(grab(), 'pointermove', 600, 600)

    expect(card()!.style.left).toBe('172px')
    // The shared end handler ran: capture released, position written out.
    expect(Element.prototype.releasePointerCapture).toHaveBeenCalledWith(1)
    expect(write).toHaveBeenCalledWith(expect.any(String), expect.stringContaining('"x":172'))
  })

  it('does not let a second pointer drive, end or steal the drag', () => {
    registerHud({ anchor: 'top-left', height: '132px', placement: 'floating', width: '224px' })
    mount.render(<FloatingPanes />)

    pointer(grab(), 'pointerdown', 100, 100, { pointerId: 1 })
    pointer(grab(), 'pointermove', 400, 400, { pointerId: 2 })
    expect(card()!.style.left).toBe('12px')

    pointer(grab(), 'pointerdown', 400, 400, { pointerId: 2 })
    pointer(grab(), 'pointerup', 400, 400, { pointerId: 2 })
    expect(Element.prototype.releasePointerCapture).not.toHaveBeenCalled()

    pointer(grab(), 'pointermove', 260, 240, { pointerId: 1 })
    expect(card()!.style.left).toBe('172px')

    pointer(grab(), 'pointerup', 260, 240, { pointerId: 1 })
    expect(Element.prototype.releasePointerCapture).toHaveBeenCalledWith(1)
  })

  it('renders one card per floating contribution', () => {
    registerHud({ anchor: 'top-left', placement: 'floating', width: '224px' })
    disposers.push(
      registry.register({
        area: 'panes',
        data: { anchor: 'bottom-right', placement: 'floating', width: '200px' },
        id: 'hud2',
        render: () => null,
        title: 'HUD 2'
      })
    )

    mount.render(<FloatingPanes />)

    expect(document.querySelectorAll('[data-floating-pane]').length).toBe(2)
  })
})
