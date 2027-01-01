// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { useRef } from 'react'
import { createPortal } from 'react-dom'
import { afterEach, describe, expect, it } from 'vitest'

import { useComposerSurfaceFocus } from './hooks/use-composer-surface-focus'

afterEach(cleanup)

function Harness({
  disableButton = false,
  portal = true,
  showButton = true,
  showPortalMenu = false
}: {
  disableButton?: boolean
  portal?: boolean
  showButton?: boolean
  showPortalMenu?: boolean
}) {
  const dockRef = useRef<HTMLDivElement | null>(null)
  const surfaceRef = useRef<HTMLDivElement | null>(null)
  const focusHandlers = useComposerSurfaceFocus({ dockRef, portal, surfaceRef })

  return (
    <div data-slot="composer-dock" ref={dockRef}>
      <div data-slot="composer-surface" ref={surfaceRef} {...focusHandlers}>
        {showButton && (
          <button disabled={disableButton} type="button">
            Talk
          </button>
        )}
        {showPortalMenu &&
          createPortal(
            <button type="button">Portaled menu item</button>,
            globalThis.document.body
          )}
      </div>
      <button type="button">Outside</button>
    </div>
  )
}

describe('useComposerSurfaceFocus', () => {
  it('sets and clears data-surface-focused on real DOM focus and blur', () => {
    const { container } = render(<Harness />)
    const dock = container.querySelector('[data-slot="composer-dock"]')!
    const talk = screen.getByRole('button', { name: 'Talk' })
    const outside = screen.getByRole('button', { name: 'Outside' })

    expect(dock.hasAttribute('data-surface-focused')).toBe(false)

    talk.focus()
    expect(dock.hasAttribute('data-surface-focused')).toBe(true)

    fireEvent.blur(talk, { relatedTarget: outside })
    expect(dock.hasAttribute('data-surface-focused')).toBe(false)
  })

  it('ignores focus bubbling from React portals outside the composer DOM subtree', () => {
    const { container } = render(<Harness showPortalMenu />)
    const dock = container.querySelector('[data-slot="composer-dock"]')!
    const menuItem = screen.getByRole('button', { name: 'Portaled menu item' })

    menuItem.focus()
    expect(dock.hasAttribute('data-surface-focused')).toBe(false)
  })

  it('clears data-surface-focused when the focused control is removed or disabled without blur', async () => {
    const { container, rerender } = render(<Harness />)
    const dock = container.querySelector('[data-slot="composer-dock"]')!
    const talk = screen.getByRole('button', { name: 'Talk' })

    talk.focus()
    expect(dock.hasAttribute('data-surface-focused')).toBe(true)

    // Removing the focused node (like swapping to PortalVoiceStrip) drops focus to body with no React onBlur.
    rerender(<Harness showButton={false} />)
    await waitFor(() => expect(dock.hasAttribute('data-surface-focused')).toBe(false))

    rerender(<Harness showButton />)
    screen.getByRole('button', { name: 'Talk' }).focus()
    expect(dock.hasAttribute('data-surface-focused')).toBe(true)

    // Disabling the focused node removes it from activeElement without React onBlur in browsers.
    rerender(<Harness disableButton showButton />)
    await waitFor(() => expect(dock.hasAttribute('data-surface-focused')).toBe(false))
  })

  it('re-syncs data-surface-focused when portal mode flips while focused', () => {
    const { container, rerender } = render(<Harness portal={false} />)
    const dock = container.querySelector('[data-slot="composer-dock"]')!

    screen.getByRole('button', { name: 'Talk' }).focus()
    expect(dock.hasAttribute('data-surface-focused')).toBe(false)

    rerender(<Harness portal />)
    expect(dock.hasAttribute('data-surface-focused')).toBe(true)

    rerender(<Harness portal={false} />)
    expect(dock.hasAttribute('data-surface-focused')).toBe(false)
  })
})
