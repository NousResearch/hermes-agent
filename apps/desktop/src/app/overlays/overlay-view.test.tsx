import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { useLayoutEffect, useRef } from 'react'
import { afterEach, expect, it, vi } from 'vitest'

import { Dialog, DialogContent, DialogTitle, DialogTrigger } from '@/components/ui/dialog'
import type { HermesConnection } from '@/global'
import { $connection } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'

import { $widthClass } from '../redesign/breakpoints'
import { $openSheet, $shellSheet } from '../shell/shell-sheet'

import { OverlayView } from './overlay-view'

afterEach(() => {
  cleanup()
  $connection.set(null)
  $shellChoice.set(null)
  $shellSheet.set(null)
  $widthClass.set('wide')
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
  fireEvent.keyDown(globalThis.document.activeElement!, { key: 'Escape' })
  expect(screen.queryByRole('dialog')).toBeNull()
  expect(close).not.toHaveBeenCalled()
  await vi.waitFor(() => expect(globalThis.document.activeElement).toBe(trigger))
  fireEvent.keyDown(trigger, { key: 'Escape' })
  expect(close).toHaveBeenCalledOnce()
})

it('moves keyboard focus into the page on mount and hands it back on close (redesign)', () => {
  $shellChoice.set(true)
  // Stand in for the background the page covers: the chat composer and the live global-nav rail.
  const background = render(<button>Background</button>).getByRole('button')
  background.focus()
  expect(globalThis.document.activeElement).toBe(background)

  const { container, unmount } = render(<OverlayView onClose={() => undefined}>Settings</OverlayView>)
  const surface = container.querySelector('[data-overlay-surface]')!

  expect(globalThis.document.activeElement).toBe(surface)
  expect(surface.getAttribute('tabindex')).toBe('-1')

  unmount()
  expect(globalThis.document.activeElement).toBe(background)
})

it('leaves focus on a control that autofocused itself inside the page (redesign)', () => {
  $shellChoice.set(true)
  render(
    <OverlayView onClose={() => undefined}>
      <input aria-label="Search" autoFocus />
    </OverlayView>
  )

  expect(globalThis.document.activeElement).toBe(screen.getByLabelText('Search'))
})

it('never moves focus in the classic card', () => {
  $shellChoice.set(false)
  const background = render(<button>Background</button>).getByRole('button')
  background.focus()

  const { container } = render(<OverlayView onClose={() => undefined}>Settings</OverlayView>)
  const surface = container.querySelector('[data-overlay-surface]')!

  expect(globalThis.document.activeElement).toBe(background)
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

it('reserves the renderer-drawn cluster in rem so a page scales with the app font', () => {
  $shellChoice.set(true)
  $connection.set({
    customWindowControls: true,
    isFullscreen: false,
    nativeOverlayWidth: 144,
    windowButtonPosition: null
  } as HermesConnection)
  const { container } = render(<OverlayView onClose={() => undefined}>Settings</OverlayView>)
  const surface = container.querySelector<HTMLElement>('[data-overlay-surface]')!

  // Same 144 CSS px at the default 16px root, but the string scales with the DOM cluster.
  expect(surface.style.getPropertyValue('--window-controls-right')).toBe('calc(3 * 2.875rem + 0.375rem + 1px)')

  // Fullscreen hides the cluster; a page takes the whole width again.
  $connection.set({
    customWindowControls: true,
    isFullscreen: true,
    nativeOverlayWidth: 0,
    windowButtonPosition: null
  } as HermesConnection)
  const fullscreen = render(<OverlayView onClose={() => undefined}>Settings</OverlayView>)
  const fullscreenSurface = fullscreen.container.querySelector<HTMLElement>('[data-overlay-surface]')!

  expect(fullscreenSurface.style.getPropertyValue('--window-controls-right')).toBe('0px')
  fullscreen.unmount()
})

it('reserves nothing where the platform paints no native caption buttons (macOS lights sit at the start, web has no titlebar)', () => {
  $shellChoice.set(true)
  withNativeControls(0)
  const { container } = render(<OverlayView onClose={() => undefined}>Settings</OverlayView>)
  const surface = container.querySelector<HTMLElement>('[data-overlay-surface]')!

  // max(--portal-space-tight, 0px) leaves the close exactly where it is today.
  expect(surface.style.getPropertyValue('--window-controls-right')).toBe('0px')
})

it('marks the classic titlebar as drag chrome and carves its floating badge out', () => {
  $shellChoice.set(false)
  const { container } = render(
    <OverlayView edgeBadge={<button type="button">Search settings</button>} onClose={() => undefined}>
      Settings
    </OverlayView>
  )
  const band = container.querySelector<HTMLElement>('[data-window-drag]')
  const badge = screen.getByRole('button', { name: 'Search settings' }).parentElement!

  expect(band).not.toBeNull()
  expect(badge.className).toContain('[-webkit-app-region:no-drag]')
  expect(band!.contains(badge)).toBe(false)
})


it('opens a compact page with one navigation row before its content, Back kept separate (HADESK-999)', () => {
  $shellChoice.set(true)
  $widthClass.set('compact')
  const back = vi.fn()
  const close = vi.fn()
  const { container } = render(
    <OverlayView onBack={back} onClose={close}>
      <h1>Machines</h1>
    </OverlayView>
  )
  const row = container.querySelector<HTMLElement>('[data-slot="overlay-chrome-compact"]')!
  const toggles = row.querySelectorAll<HTMLButtonElement>('[data-slot="compact-nav-toggle"]')

  expect(row).not.toBeNull()
  expect(toggles).toHaveLength(1)
  expect(toggles[0].getAttribute('aria-expanded')).toBe('false')
  expect(toggles[0].getAttribute('aria-label')).toBe('Show sidebar')

  // Back sits beside the menu but is its own control: it navigates and never opens nav.
  const backButton = row.querySelector<HTMLButtonElement>('[data-slot="overlay-back"]')!
  fireEvent.click(backButton)
  expect(back).toHaveBeenCalledOnce()
  expect($shellSheet.get()).toBeNull()

  fireEvent.click(toggles[0])
  expect($openSheet.get()).toBe('nav')
  expect(toggles[0].getAttribute('aria-expanded')).toBe('true')
  expect(close).not.toHaveBeenCalled()
})

it('draws no compact navigation row at medium and wide widths', () => {
  $shellChoice.set(true)
  $widthClass.set('medium')
  const { container } = render(<OverlayView onClose={() => undefined}>Settings</OverlayView>)

  expect(container.querySelector('[data-slot="overlay-chrome-compact"]')).toBeNull()
  expect(container.querySelector('[data-slot="compact-nav-toggle"]')).toBeNull()
})

it('defers overlay container focus until passive effects with preventScroll', () => {
  $shellChoice.set(true)
  let focusedDuringLayout = false
  const focusSpy = vi.spyOn(HTMLDivElement.prototype, 'focus')

  function ParentProbe() {
    useLayoutEffect(() => {
      focusedDuringLayout = globalThis.document.activeElement?.hasAttribute('data-overlay-surface') ?? false
    }, [])

    return <OverlayView onClose={() => undefined}>Settings</OverlayView>
  }

  const { container } = render(<ParentProbe />)
  const surface = container.querySelector('[data-overlay-surface]')!

  expect(focusedDuringLayout).toBe(false)
  expect(globalThis.document.activeElement).toBe(surface)
  expect(focusSpy).toHaveBeenCalledWith({ preventScroll: true })
  focusSpy.mockRestore()
})

it('returns focus to the rail opener before a covered region restores composer focus in useLayoutEffect', () => {
  $shellChoice.set(true)

  function Shell({ open }: { open: boolean }) {
    const composerRef = useRef<HTMLInputElement>(null)
    // Mirrors useFocusReturn in route-cover.tsx:45-56: on uncover, grabs focus if activeElement is body.
    useLayoutEffect(() => {
      const active = globalThis.document.activeElement
      if (!open && composerRef.current && (!active || active === globalThis.document.body)) {
        composerRef.current.focus({ preventScroll: true })
      }
    }, [open])

    return (
      <>
        <button type="button">Routines</button>
        <input aria-label="Composer" ref={composerRef} />
        {open && <OverlayView onClose={() => undefined}>Routines page</OverlayView>}
      </>
    )
  }

  const { rerender } = render(<Shell open={false} />)
  const rail = screen.getByRole('button', { name: 'Routines' })
  rail.focus()

  rerender(<Shell open />)
  expect(globalThis.document.activeElement?.hasAttribute('data-overlay-surface')).toBe(true)

  rerender(<Shell open={false} />)
  expect(globalThis.document.activeElement).toBe(rail)
})
