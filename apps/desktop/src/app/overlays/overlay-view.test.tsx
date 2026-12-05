import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { Dialog, DialogContent, DialogTitle, DialogTrigger } from '@/components/ui/dialog'
import type { HermesConnection } from '@/global'
import { $connection } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'

import { OverlayView } from './overlay-view'

afterEach(() => {
  cleanup()
  $connection.set(null)
  $shellChoice.set(null)
})

function renderOverlay() {
  $shellChoice.set(false)
  return render(
    <OverlayView edgeBadge={<span>Search</span>} onClose={vi.fn()}>
      <div>content</div>
    </OverlayView>
  )
}

describe('OverlayView responsive frame', () => {
  // Narrow screens drop the horizontal inset so Settings/Cron/Command Center
  // span the full width; the vertical inset stays, so the card keeps its
  // original top/bottom clearance.
  it('is full-width at the narrow overlay breakpoint and inset on every side above it', () => {
    const { container } = renderOverlay()
    const surface = container.querySelector('[data-overlay-surface]') as HTMLElement

    expect(surface.className).toContain('px-0')
    expect(surface.className).toContain('py-[calc(var(--titlebar-height)+0.625rem)]')
    expect(surface.className).toContain('min-[47.5rem]:p-[calc(var(--titlebar-height)+0.875rem)]')
    expect(surface.className).not.toContain('sm:p-')
  })

  it('squares the card corners at the narrow breakpoint and keeps its border', () => {
    const { container } = renderOverlay()
    const card = container.querySelector('[data-glass-raised]') as HTMLElement

    expect(card.className).toContain('rounded-none')
    expect(card.className).toContain('min-[47.5rem]:rounded-xl')
    expect(card.className).not.toContain('border-0')
  })

  // The vertical inset is back, so the badge has room above the card top and
  // must not be hidden.
  it('keeps the edge badge visible at the narrow breakpoint', () => {
    const { getByText } = renderOverlay()
    const badge = getByText('Search')

    expect(badge.parentElement?.className).not.toContain('max-[47.5rem]:hidden')
  })
})

const withNativeControls = (nativeOverlayWidth: number) =>
  $connection.set({
    isFullscreen: false,
    nativeOverlayWidth,
    windowButtonPosition: null
  } as HermesConnection)

it('keeps full-page destinations open on background clicks and closes explicitly', () => {
  $shellChoice.set(true)
  const close = vi.fn()
  const { container } = render(<OverlayView onClose={close}>Settings</OverlayView>)
  const surface = container.querySelector('[data-overlay-surface]')!

  fireEvent.click(surface)
  expect(close).not.toHaveBeenCalled()
  // No window band and no page toolbar: the card starts at the frame's top edge.
  expect(container.querySelector('[data-slot="page-toolbar"]')).toBeNull()
  fireEvent.keyDown(window, { key: 'Escape' })
  expect(close).toHaveBeenCalledOnce()
})

it('restores backdrop dismissal when switching back to the classic layout', () => {
  $shellChoice.set(true)
  const close = vi.fn()
  const { container } = render(<OverlayView onClose={close}>Settings</OverlayView>)

  act(() => $shellChoice.set(false))
  expect(screen.queryByRole('button', { name: 'Back' })).toBeNull()
  expect(screen.getByRole('button', { name: 'Close' })).toBeTruthy()
  fireEvent.click(container.querySelector('[data-overlay-surface]')!)
  expect(close).toHaveBeenCalledOnce()
})

it('dismisses a nested dialog before the page and restores its trigger focus', async () => {
  $shellChoice.set(true)
  const close = vi.fn()
  render(
    <OverlayView onClose={close}>
      <Dialog>
        <DialogTrigger>Confirm action</DialogTrigger>
        <DialogContent aria-describedby={undefined}>
          <DialogTitle>Confirmation</DialogTitle>
          <button>Continue</button>
        </DialogContent>
      </Dialog>
    </OverlayView>
  )
  const trigger = screen.getByRole('button', { name: 'Confirm action' })
  trigger.focus()
  fireEvent.click(trigger)
  expect(screen.getByRole('dialog')).toBeTruthy()
  fireEvent.keyDown(document.activeElement!, { key: 'Escape' })
  expect(screen.queryByRole('dialog')).toBeNull()
  expect(close).not.toHaveBeenCalled()
  await vi.waitFor(() => expect(document.activeElement).toBe(trigger))
  fireEvent.keyDown(trigger, { key: 'Escape' })
  expect(close).toHaveBeenCalledOnce()
})

it('moves keyboard focus into the page on mount and hands it back on close (redesign)', () => {
  $shellChoice.set(true)
  // Stand in for the background the page covers: the chat composer and the live global-nav rail.
  const background = render(<button>Background</button>).getByRole('button')
  background.focus()
  expect(document.activeElement).toBe(background)

  const { container, unmount } = render(<OverlayView onClose={() => undefined}>Settings</OverlayView>)
  const surface = container.querySelector('[data-overlay-surface]')!

  expect(document.activeElement).toBe(surface)
  expect(surface.getAttribute('tabindex')).toBe('-1')

  unmount()
  expect(document.activeElement).toBe(background)
})

it('leaves focus on a control that autofocused itself inside the page (redesign)', () => {
  $shellChoice.set(true)
  render(
    <OverlayView onClose={() => undefined}>
      <input aria-label="Search" autoFocus />
    </OverlayView>
  )

  expect(document.activeElement).toBe(screen.getByLabelText('Search'))
})

it('never moves focus in the classic card', () => {
  $shellChoice.set(false)
  const background = render(<button>Background</button>).getByRole('button')
  background.focus()

  const { container } = render(<OverlayView onClose={() => undefined}>Settings</OverlayView>)
  const surface = container.querySelector('[data-overlay-surface]')!

  expect(document.activeElement).toBe(background)
  expect(surface.getAttribute('tabindex')).toBeNull()
})

// The regression: on Windows/Linux the native min/max/close overlay holds the window's top-right
// corner. The redesign page runs flush to that corner, so its floating close landed on the native X
// because the shell publishes --titlebar-tools-right only to its own subtree, and the overlay (a
// sibling of that subtree) read 0. The overlay root re-pins the real footprint instead.
it('clears the native caption buttons in the redesign page (Windows/Linux)', () => {
  $shellChoice.set(true)
  withNativeControls(144)
  const { container } = render(<OverlayView onClose={() => undefined}>Settings</OverlayView>)
  const surface = container.querySelector<HTMLElement>('[data-overlay-surface]')!

  expect(surface.style.getPropertyValue('--window-controls-right')).toBe('144px')
})

it('reserves nothing where the platform paints no native caption buttons (macOS lights sit at the start, web has no titlebar)', () => {
  $shellChoice.set(true)
  withNativeControls(0)
  const { container } = render(<OverlayView onClose={() => undefined}>Settings</OverlayView>)
  const surface = container.querySelector<HTMLElement>('[data-overlay-surface]')!

  // max(--portal-space-tight, 0px) leaves the close exactly where it is today.
  expect(surface.style.getPropertyValue('--window-controls-right')).toBe('0px')
})
