import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import type * as React from 'react'
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest'

import { ContextMenu, ContextMenuContent, ContextMenuItem, ContextMenuTrigger } from './context-menu'
import { Dialog, DialogContent, DialogTitle } from './dialog'
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from './dropdown-menu'

beforeAll(() => {
  Element.prototype.hasPointerCapture ??= () => false
  Element.prototype.releasePointerCapture ??= () => undefined
  Element.prototype.scrollIntoView ??= () => undefined
})

afterEach(() => {
  cleanup()
  globalThis.document.body.removeAttribute('data-hermes-drag-lock')
})

describe('MenuBackdropScrim for top-level DropdownMenu', () => {
  it('mounts a scrim and drag-lock attr without setting body class, pointer-events, data-scroll-locked, or root aria-hidden', async () => {
    const onOpenChange = vi.fn()
    const { container, rerender } = render(
      <DropdownMenu onOpenChange={onOpenChange} open>
        <DropdownMenuContent>
          <DropdownMenuItem>Action</DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>
    )

    const scrim = globalThis.document.querySelector('[data-slot="menu-backdrop-scrim"]')
    expect(scrim).not.toBeNull()
    expect(globalThis.document.body.hasAttribute('data-hermes-drag-lock')).toBe(true)
    expect(globalThis.document.body.className).toBe('')
    expect(globalThis.document.body.style.pointerEvents).toBe('')
    expect(globalThis.document.body.hasAttribute('data-scroll-locked')).toBe(false)
    expect(container.getAttribute('aria-hidden')).toBe('true')

    // Radix DismissableLayer attaches its document pointerdown listener after a macrotask.
    await new Promise(resolve => window.setTimeout(resolve, 0))

    // Pressing the scrim cancels default focus/click-through and dismisses the menu.
    const down = new PointerEvent('pointerdown', { bubbles: true, cancelable: true, pointerType: 'mouse' })
    scrim!.dispatchEvent(down)
    expect(down.defaultPrevented).toBe(true)
    expect(onOpenChange).toHaveBeenCalledWith(false)

    // Wheel over the scrim is blocked so background panes stay put while open.
    const wheel = new WheelEvent('wheel', { bubbles: true, cancelable: true, deltaY: 40 })
    scrim!.dispatchEvent(wheel)
    expect(wheel.defaultPrevented).toBe(true)

    // Tab stays trapped inside the menu while open.
    const menu = screen.getByRole('menu')
    const tab = new KeyboardEvent('keydown', { bubbles: true, cancelable: true, key: 'Tab' })
    menu.dispatchEvent(tab)
    expect(tab.defaultPrevented).toBe(true)

    // Closing removes both the scrim and the drag-lock class.
    rerender(
      <DropdownMenu onOpenChange={onOpenChange} open={false}>
        <DropdownMenuContent>
          <DropdownMenuItem>Action</DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>
    )
    expect(globalThis.document.querySelector('[data-slot="menu-backdrop-scrim"]')).toBeNull()
    expect(globalThis.document.body.hasAttribute('data-hermes-drag-lock')).toBe(false)
  })

  it('omits the scrim and drag-lock attr when modal={false}', () => {
    render(
      <DropdownMenu modal={false} open>
        <DropdownMenuContent>
          <DropdownMenuItem>Action</DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>
    )

    expect(globalThis.document.querySelector('[data-slot="menu-backdrop-scrim"]')).toBeNull()
    expect(globalThis.document.body.hasAttribute('data-hermes-drag-lock')).toBe(false)
  })

  it('keeps Radix modal lock inside a Dialog where the shell creates a fixed containing block', () => {
    render(
      <Dialog open>
        <DialogContent aria-describedby={undefined}>
          <DialogTitle>Test</DialogTitle>
          <DropdownMenu open>
            <DropdownMenuContent>
              <DropdownMenuItem>Inside</DropdownMenuItem>
            </DropdownMenuContent>
          </DropdownMenu>
        </DialogContent>
      </Dialog>
    )

    expect(globalThis.document.querySelector('[data-slot="menu-backdrop-scrim"]')).toBeNull()
    fireEvent.keyDown(screen.getByRole('menu'), { key: 'Escape' })
  })

  it('ignores outside focusin while a scrim-backed DropdownMenu is open (matching MenuRootContentModal)', () => {
    const onOpenChange = vi.fn()
    render(
      <DropdownMenu onOpenChange={onOpenChange} open>
        <DropdownMenuContent>
          <DropdownMenuItem>Action</DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>
    )

    const outside = globalThis.document.createElement('button')
    globalThis.document.body.append(outside)
    fireEvent.focusIn(outside)
    expect(onOpenChange).not.toHaveBeenCalled()
    outside.remove()
  })

  it('closes on Escape and returns focus to trigger while keeping typing off a background input', async () => {
    const bgInput = globalThis.document.createElement('input')
    globalThis.document.body.append(bgInput)
    const onBgKey = vi.fn()
    bgInput.addEventListener('keydown', onBgKey)

    render(
      <DropdownMenu>
        <DropdownMenuTrigger asChild>
          <button type="button">Menu</button>
        </DropdownMenuTrigger>
        <DropdownMenuContent>
          <DropdownMenuItem>Action</DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>
    )

    const trigger = screen.getByRole('button', { name: 'Menu' })
    trigger.focus()
    fireEvent.keyDown(trigger, { key: 'Enter' })

    const menu = screen.getByRole('menu')
    expect(menu.contains(globalThis.document.activeElement)).toBe(true)
    expect(globalThis.document.activeElement).not.toBe(bgInput)

    fireEvent.keyDown(globalThis.document.activeElement!, { key: 'a' })
    expect(onBgKey).not.toHaveBeenCalled()

    fireEvent.keyDown(menu, { key: 'Escape' })
    expect(screen.queryByRole('menu')).toBeNull()
    await waitFor(() => expect(globalThis.document.activeElement).toBe(trigger))
    bgInput.remove()
  })

  it('blocks contextmenu on scrim for right-click on another row, traps Tab, and closes ContextMenu on Escape', async () => {
    const onOtherRowContext = vi.fn()
    render(
      <>
        <ContextMenu>
          <ContextMenuTrigger>
            <div>Row 1</div>
          </ContextMenuTrigger>
          <ContextMenuContent>
            <ContextMenuItem>Rename</ContextMenuItem>
          </ContextMenuContent>
        </ContextMenu>
        <div onContextMenu={onOtherRowContext}>Row 2</div>
      </>
    )

    fireEvent.contextMenu(screen.getByText('Row 1'))
    const menu = await screen.findByRole('menu')
    const scrim = globalThis.document.querySelector('[data-slot="menu-backdrop-scrim"]')
    expect(scrim).not.toBeNull()
    expect(globalThis.document.body.hasAttribute('data-hermes-drag-lock')).toBe(true)

    const tab = new KeyboardEvent('keydown', { bubbles: true, cancelable: true, key: 'Tab' })
    menu.dispatchEvent(tab)
    expect(tab.defaultPrevented).toBe(true)

    await new Promise(resolve => window.setTimeout(resolve, 0))
    const ctx = new MouseEvent('contextmenu', { bubbles: true, cancelable: true })
    scrim!.dispatchEvent(ctx)
    expect(ctx.defaultPrevented).toBe(true)
    expect(onOtherRowContext).not.toHaveBeenCalled()

    const rightDown = new PointerEvent('pointerdown', { bubbles: true, button: 2, cancelable: true, pointerType: 'mouse' })
    scrim!.dispatchEvent(rightDown)
    expect(rightDown.defaultPrevented).toBe(true)
    expect(screen.queryByRole('menu')).toBeNull()
    expect(globalThis.document.body.hasAttribute('data-hermes-drag-lock')).toBe(false)

    // Reopen with focus on a trigger button and confirm Escape closes and returns focus.
    const opener = globalThis.document.createElement('button')
    globalThis.document.body.append(opener)
    opener.focus()
    fireEvent.contextMenu(screen.getByText('Row 1'))
    const reopened = await screen.findByRole('menu')
    fireEvent.keyDown(reopened, { key: 'Escape' })
    expect(screen.queryByRole('menu')).toBeNull()
    await waitFor(() => expect(globalThis.document.activeElement).toBe(opener))
    opener.remove()
  })

  it('hides background siblings with aria-hidden while preserving aria-live regions and restores on close', async () => {
    const { container } = render(
      <>
        <div data-testid="bg-root">
          <span>Background</span>
          <div aria-live="polite" data-testid="live-region">
            Status
          </div>
        </div>
        <div data-testid="bg-sibling">Other</div>
        <DropdownMenu>
          <DropdownMenuTrigger>Open</DropdownMenuTrigger>
          <DropdownMenuContent>
            <DropdownMenuItem>Item</DropdownMenuItem>
          </DropdownMenuContent>
        </DropdownMenu>
      </>
    )
    const bgSibling = screen.getByTestId('bg-sibling')
    const liveRegion = screen.getByTestId('live-region')
    const bgText = screen.getByText('Background')

    fireEvent.pointerDown(screen.getByRole('button', { name: 'Open' }))
    const menu = await screen.findByRole('menu')
    expect(bgSibling.getAttribute('aria-hidden')).toBe('true')
    expect(bgText.getAttribute('aria-hidden')).toBe('true')
    expect(liveRegion.getAttribute('aria-hidden')).toBeNull()
    expect(menu.closest('[aria-hidden="true"]')).toBeNull()
    expect(container).toBeDefined()

    fireEvent.keyDown(menu, { key: 'Escape' })
    await waitFor(() => expect(screen.queryByRole('menu')).toBeNull())
    expect(bgSibling.getAttribute('aria-hidden')).toBeNull()
    expect(bgText.getAttribute('aria-hidden')).toBeNull()
  })

  it('keeps native modal lock when DropdownMenuContent uses an explicit non-body portalContainer outside dialog context', async () => {
    const host = globalThis.document.createElement('div')
    globalThis.document.body.append(host)
    render(
      <DropdownMenu open portalContainer={host}>
        <DropdownMenuTrigger>Open</DropdownMenuTrigger>
        <DropdownMenuContent portalContainer={host}>
          <DropdownMenuItem>Inside dialog</DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>
    )

    await screen.findByRole('menu')
    expect(globalThis.document.querySelector('[data-slot="menu-backdrop-scrim"]')).toBeNull()
    expect(globalThis.document.body.hasAttribute('data-hermes-drag-lock')).toBe(false)
    expect(globalThis.document.body.style.pointerEvents).toBe('none')
    host.remove()
  })

  it('places ContextMenu scrim below --z-modal-popover and cycles Tab across multiple focusables', async () => {
    const { cycleContainerTabFocus } = await import('./menu-scrim')
    render(
      <ContextMenu>
        <ContextMenuTrigger>
          <div>Target</div>
        </ContextMenuTrigger>
        <ContextMenuContent>
          <ContextMenuItem>Action</ContextMenuItem>
        </ContextMenuContent>
      </ContextMenu>
    )
    fireEvent.contextMenu(screen.getByText('Target'))
    const menu = await screen.findByRole('menu')
    const scrim = globalThis.document.querySelector('[data-slot="menu-backdrop-scrim"]')!
    expect(scrim.className).toContain('z-[calc(var(--z-modal-popover)-1)]')

    fireEvent.keyDown(menu, { key: 'Escape' })
    await waitFor(() => expect(screen.queryByRole('menu')).toBeNull())

    const box = globalThis.document.createElement('div')
    const input = globalThis.document.createElement('input')
    const btn = globalThis.document.createElement('button')
    box.append(input, btn)
    globalThis.document.body.append(box)
    input.focus()

    let prevented = false
    cycleContainerTabFocus({
      currentTarget: box,
      defaultPrevented: false,
      key: 'Tab',
      preventDefault: () => {
        prevented = true
      },
      shiftKey: false
    } as unknown as React.KeyboardEvent<HTMLElement>)
    expect(prevented).toBe(false)

    btn.focus()
    cycleContainerTabFocus({
      currentTarget: box,
      defaultPrevented: false,
      key: 'Tab',
      preventDefault: () => {
        prevented = true
      },
      shiftKey: false
    } as unknown as React.KeyboardEvent<HTMLElement>)
    expect(prevented).toBe(true)
    expect(globalThis.document.activeElement).toBe(input)
    box.remove()
  })

  it('releases sibling aria-hidden before onSelect runs and re-acquires on defaultPrevented', () => {
    let ariaHiddenDuringKeepOpen: string | null = 'unset'
    let ariaHiddenDuringClose: string | null = 'unset'

    const { container } = render(
      <DropdownMenu defaultOpen>
        <DropdownMenuTrigger>Open</DropdownMenuTrigger>
        <DropdownMenuContent>
          <DropdownMenuItem
            onSelect={event => {
              ariaHiddenDuringKeepOpen = container.getAttribute('aria-hidden')
              event.preventDefault()
            }}
          >
            Stay open
          </DropdownMenuItem>
          <DropdownMenuItem
            onSelect={() => {
              ariaHiddenDuringClose = container.getAttribute('aria-hidden')
            }}
          >
            Close and act
          </DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>
    )

    expect(container.getAttribute('aria-hidden')).toBe('true')
    fireEvent.click(screen.getByRole('menuitem', { name: 'Stay open' }))
    expect(ariaHiddenDuringKeepOpen).toBeNull()
    expect(container.getAttribute('aria-hidden')).toBe('true')

    fireEvent.click(screen.getByRole('menuitem', { name: 'Close and act' }))
    expect(ariaHiddenDuringClose).toBeNull()
    expect(container.getAttribute('aria-hidden')).toBeNull()
  })

  it('restores sibling aria-hidden after a concurrent Radix hideOthers removes data-aria-hidden', async () => {
    const { container, unmount } = render(
      <DropdownMenu defaultOpen>
        <DropdownMenuTrigger>Open</DropdownMenuTrigger>
        <DropdownMenuContent>
          <DropdownMenuItem>Item</DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>
    )

    expect(container.getAttribute('aria-hidden')).toBe('true')
    container.setAttribute('data-aria-hidden', 'true')
    unmount()
    expect(container.getAttribute('aria-hidden')).toBe('true')

    container.removeAttribute('data-aria-hidden')
    await waitFor(() => expect(container.getAttribute('aria-hidden')).toBeNull())
  })
})
