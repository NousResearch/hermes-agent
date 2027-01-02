// @vitest-environment jsdom
import { renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { useHudClickThrough } from './click-through'

function stubHud() {
  const setIgnoreMouse = vi.fn()
  let cursorFeed: ((point: { x: number; y: number } | null) => void) | null = null
  const onCursor = vi.fn((callback: (point: { x: number; y: number } | null) => void) => {
    cursorFeed = callback

    return () => {
      cursorFeed = null
    }
  })
  ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = {
    hud: { onCursor, setIgnoreMouse }
  }

  return { pushCursor: (point: { x: number; y: number } | null) => cursorFeed?.(point), setIgnoreMouse }
}

function mountShell() {
  const shell = document.createElement('div')
  shell.setAttribute('data-hud-shell', '')
  document.body.append(shell)
  renderHook(() => useHudClickThrough({ current: shell }))

  return shell
}

describe('useHudClickThrough', () => {
  beforeEach(() => {
    document.body.innerHTML = ''
  })

  afterEach(() => {
    delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
  })

  it('stays solid until the pointer has been seen', () => {
    const { setIgnoreMouse } = stubHud()
    mountShell()

    // No pointer observation yet: the window must not arm click-through on a
    // guess, or a HUD opened under a stationary cursor swallows its first click.
    expect(setIgnoreMouse.mock.calls.every(([ignore]) => ignore === false)).toBe(true)
  })

  it('goes click-through once the pointer is known to be over dead space', () => {
    const { setIgnoreMouse } = stubHud()

    // jsdom has no layout, so the hit test is stubbed: outside the shell the
    // document body is what a real hit test reports — the "nothing painted
    // here" answer the click-through decision is built on.
    document.elementFromPoint = () => document.body

    mountShell()
    window.dispatchEvent(new MouseEvent('mousemove', { clientX: 900, clientY: 900 }))

    expect(setIgnoreMouse).toHaveBeenLastCalledWith(true)
  })

  // A known departure hands the window back; only startup uncertainty stays
  // solid. Each departure signal gets its own case because they arrive
  // through different couriers.
  it.each([
    ['blur', () => window.dispatchEvent(new Event('blur'))],
    ['mouseleave', () => document.dispatchEvent(new Event('mouseleave'))]
  ])('hands the window back on %s after the pointer was over the bar', (_name, depart) => {
    const { setIgnoreMouse } = stubHud()
    const shell = mountShell()
    const bar = document.createElement('div')
    shell.append(bar)
    document.elementFromPoint = () => bar

    window.dispatchEvent(new MouseEvent('mousemove', { clientX: 10, clientY: 10 }))
    expect(setIgnoreMouse).toHaveBeenLastCalledWith(false)

    depart()
    expect(setIgnoreMouse).toHaveBeenLastCalledWith(true)
  })

  it('hands the window back on an explicit null cursor update', () => {
    const { pushCursor, setIgnoreMouse } = stubHud()
    const shell = mountShell()
    const bar = document.createElement('div')
    shell.append(bar)
    document.elementFromPoint = () => bar

    pushCursor({ x: 10, y: 10 })
    expect(setIgnoreMouse).toHaveBeenLastCalledWith(false)

    // The native feed's off-window null is a known departure, not the
    // startup-unknown state — it must not pin the window solid.
    pushCursor(null)
    expect(setIgnoreMouse).toHaveBeenLastCalledWith(true)
  })

  it('treats an explicit null before any point as a known departure', () => {
    const { pushCursor, setIgnoreMouse } = stubHud()
    mountShell()

    pushCursor(null)
    expect(setIgnoreMouse).toHaveBeenLastCalledWith(true)
  })
})
