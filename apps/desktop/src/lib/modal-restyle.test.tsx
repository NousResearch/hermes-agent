import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { Command } from 'cmdk'
import { Dialog as RadixDialog } from 'radix-ui'
import { useState } from 'react'
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest'

import { BootFailureModal } from '@/components/boot-failure-modal'
import { ConfirmDialog } from '@/components/ui/confirm-dialog'
import { ContextMenu, ContextMenuContent, ContextMenuItem, ContextMenuTrigger } from '@/components/ui/context-menu'
import { Dialog, DialogContent, DialogTitle, DialogTrigger } from '@/components/ui/dialog'
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from '@/components/ui/dropdown-menu'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Sheet, SheetContent, SheetTitle } from '@/components/ui/sheet'
import { I18nProvider } from '@/i18n/context'

const doc = () => globalThis.document

beforeAll(() => {
  if (!Element.prototype.scrollIntoView) {
    Element.prototype.scrollIntoView = () => {}
  }
})

async function flush() {
  await act(async () => {
    await new Promise<void>(resolve => window.setTimeout(resolve, 10))
  })
}

function dispatchOutsidePointerDown(target: EventTarget = doc().body) {
  const Ctor = window.PointerEvent ?? window.MouseEvent
  target.dispatchEvent(
    new Ctor('pointerdown', {
      bubbles: true,
      button: 0,
      cancelable: true,
      ctrlKey: false,
      pointerType: 'mouse'
    } as PointerEventInit)
  )
  target.dispatchEvent(new MouseEvent('click', { bubbles: true, button: 0, cancelable: true }))
}

afterEach(() => {
  cleanup()

  for (const node of doc().querySelectorAll('span[data-radix-focus-guard]')) {
    node.remove()
  }

  doc().body.style.pointerEvents = ''
  doc().body.removeAttribute('data-scroll-locked')
  doc().body.removeAttribute('aria-hidden')
})

describe('modal restyle runtime invariants', () => {
  it('routes nested @radix-ui/react-focus-guards (radix-ui 1.2.0 and cmdk -> react-dialog 1.2.0 -> 1.1.6) through the local shim in Vitest', () => {
    const dialog = render(
      <RadixDialog.Root open>
        <RadixDialog.Portal>
          <RadixDialog.Content aria-describedby={undefined}>
            <RadixDialog.Title>Direct Radix</RadixDialog.Title>
          </RadixDialog.Content>
        </RadixDialog.Portal>
      </RadixDialog.Root>
    )
    const start1 = doc().querySelectorAll<HTMLSpanElement>('span[data-radix-focus-guard]')[0]!
    expect(start1.tabIndex).toBe(0)
    // Radix Dialog's hideOthers marks body siblings (including focus guards) with aria-hidden while open.
    expect(start1.getAttribute('aria-hidden')).toBe('true')
    dialog.unmount()
    expect(start1.isConnected).toBe(true)
    expect(start1.tabIndex).toBe(-1)
    expect(start1.getAttribute('aria-hidden')).toBe('true')

    const cmd = render(
      <Command.Dialog label="Cmdk" open>
        <Command.List />
      </Command.Dialog>
    )
    const start2 = doc().querySelectorAll<HTMLSpanElement>('span[data-radix-focus-guard]')[0]!
    expect(start2).toBe(start1)
    expect(start2.tabIndex).toBe(0)
    cmd.unmount()
    expect(start2.isConnected).toBe(true)
    expect(start2.tabIndex).toBe(-1)
  })

  it('sets inline pointer-events lock even on a modal Dialog rendered without DialogOverlay (no scroll lock)', async () => {
    render(
      <RadixDialog.Root open>
        <RadixDialog.Portal>
          <RadixDialog.Content aria-describedby={undefined}>
            <RadixDialog.Title>No overlay</RadixDialog.Title>
          </RadixDialog.Content>
        </RadixDialog.Portal>
      </RadixDialog.Root>
    )
    await flush()

    expect(doc().body.hasAttribute('data-scroll-locked')).toBe(false)
    expect(doc().body.style.pointerEvents).toBe('none')
    expect(doc().body.matches("[style*='pointer-events: none']")).toBe(true)
  })

  it('hides background with aria-hidden, keeps native Tab trapping, and returns focus to trigger on Escape', async () => {
    function Harness() {
      return (
        <I18nProvider configClient={null} initialLocale="en">
          <Dialog>
            <div data-testid="bg-root">
              <DialogTrigger asChild>
                <button type="button">Open modal</button>
              </DialogTrigger>
            </div>
            <DialogContent aria-describedby={undefined} showCloseButton={false}>
              <DialogTitle>Modal</DialogTitle>
              <button type="button">First</button>
              <button type="button">Second</button>
            </DialogContent>
          </Dialog>
        </I18nProvider>
      )
    }

    const { container } = render(<Harness />)
    const trigger = screen.getByRole('button', { name: 'Open modal' })
    trigger.focus()
    fireEvent.click(trigger)
    await flush()

    expect(container.getAttribute('aria-hidden')).toBe('true')
    const first = screen.getByRole('button', { name: 'First' })
    const second = screen.getByRole('button', { name: 'Second' })
    expect(doc().activeElement).toBe(first)

    // Tab forward past the last button wraps to the first; Shift+Tab wraps back to the last.
    second.focus()
    fireEvent.keyDown(second, { key: 'Tab' })
    expect(doc().activeElement).toBe(first)
    fireEvent.keyDown(first, { key: 'Tab', shiftKey: true })
    expect(doc().activeElement).toBe(second)

    // Both Radix focus guards are active tab stops wrapping the document for FocusScope cycling.
    const guards = [...doc().querySelectorAll<HTMLSpanElement>('span[data-radix-focus-guard]')]
    expect(guards.length).toBeGreaterThanOrEqual(2)
    expect(guards.every(g => g.tabIndex === 0)).toBe(true)

    fireEvent.keyDown(first, { key: 'Escape' })
    await flush()

    expect(screen.queryByRole('dialog')).toBeNull()
    expect(container.getAttribute('aria-hidden')).toBeNull()
    expect(doc().activeElement).toBe(trigger)
  })

  it('closes only the top layer on outside pointerdown for dialog-in-dialog and menu-in-dialog', async () => {
    const outerChange = vi.fn()
    const innerChange = vi.fn()

    function NestedDialogs() {
      const [outer, setOuter] = useState(true)
      const [inner, setInner] = useState(true)

      return (
        <I18nProvider configClient={null} initialLocale="en">
          <Dialog
            onOpenChange={next => {
              outerChange(next)
              setOuter(next)
            }}
            open={outer}
          >
            <DialogContent aria-describedby={undefined} showCloseButton={false}>
              <DialogTitle>Outer</DialogTitle>
              <Dialog
                onOpenChange={next => {
                  innerChange(next)
                  setInner(next)
                }}
                open={inner}
              >
                <DialogContent aria-describedby={undefined} showCloseButton={false}>
                  <DialogTitle>Inner</DialogTitle>
                </DialogContent>
              </Dialog>
            </DialogContent>
          </Dialog>
        </I18nProvider>
      )
    }

    const d = render(<NestedDialogs />)
    await flush()
    dispatchOutsidePointerDown(doc().body)
    await flush()

    expect(innerChange).toHaveBeenCalledWith(false)
    expect(outerChange).not.toHaveBeenCalled()
    expect(doc().body.style.pointerEvents).toBe('none')
    d.unmount()

    const dialogChange = vi.fn()
    const menuChange = vi.fn()

    function MenuInDialog() {
      const [dialogOpen, setDialogOpen] = useState(true)
      const [menuOpen, setMenuOpen] = useState(true)

      return (
        <I18nProvider configClient={null} initialLocale="en">
          <Dialog
            onOpenChange={next => {
              dialogChange(next)
              setDialogOpen(next)
            }}
            open={dialogOpen}
          >
            <DialogContent aria-describedby={undefined} showCloseButton={false}>
              <DialogTitle>Host dialog</DialogTitle>
              <DropdownMenu
                onOpenChange={next => {
                  menuChange(next)
                  setMenuOpen(next)
                }}
                open={menuOpen}
              >
                <DropdownMenuTrigger asChild>
                  <button type="button">Menu</button>
                </DropdownMenuTrigger>
                <DropdownMenuContent>
                  <DropdownMenuItem>Action</DropdownMenuItem>
                </DropdownMenuContent>
              </DropdownMenu>
            </DialogContent>
          </Dialog>
        </I18nProvider>
      )
    }

    render(<MenuInDialog />)
    await flush()
    dispatchOutsidePointerDown(doc().body)
    await flush()

    expect(menuChange).toHaveBeenCalledWith(false)
    expect(dialogChange).not.toHaveBeenCalled()
    expect(doc().body.style.pointerEvents).toBe('none')
  })

  it('locks body inline pointer-events and hides background across every open modal layer (including BootFailureModal without scroll lock)', async () => {
    const boot = render(
      <BootFailureModal onDismiss={vi.fn()} title="Boot error">
        <div>Failed</div>
      </BootFailureModal>
    )
    await flush()
    expect(doc().body.hasAttribute('data-scroll-locked')).toBe(false)
    expect(doc().body.style.pointerEvents).toBe('none')
    expect(boot.container.getAttribute('aria-hidden')).toBe('true')
    boot.unmount()

    const dlg = render(
      <I18nProvider configClient={null} initialLocale="en">
        <Dialog open>
          <DialogContent aria-describedby={undefined} showCloseButton={false}>
            <DialogTitle>Dialog</DialogTitle>
          </DialogContent>
        </Dialog>
      </I18nProvider>
    )
    await flush()
    expect(doc().body.style.pointerEvents).toBe('none')
    expect(dlg.container.getAttribute('aria-hidden')).toBe('true')
    dlg.unmount()

    const menu = render(
      <I18nProvider configClient={null} initialLocale="en">
        <DropdownMenu open>
          <DropdownMenuTrigger asChild>
            <button type="button">Trigger</button>
          </DropdownMenuTrigger>
          <DropdownMenuContent>
            <DropdownMenuItem>Item</DropdownMenuItem>
          </DropdownMenuContent>
        </DropdownMenu>
      </I18nProvider>
    )
    await flush()
    expect(doc().body.style.pointerEvents).toBe('none')
    expect(menu.container.getAttribute('aria-hidden')).toBe('true')
    menu.unmount()

    const confirm = render(
      <I18nProvider configClient={null} initialLocale="en">
        <ConfirmDialog confirmLabel="Delete" onClose={vi.fn()} onConfirm={vi.fn()} open title="Delete item" />
      </I18nProvider>
    )
    await flush()
    expect(doc().body.style.pointerEvents).toBe('none')
    expect(confirm.container.getAttribute('aria-hidden')).toBe('true')
    confirm.unmount()

    const sheet = render(
      <I18nProvider configClient={null} initialLocale="en">
        <Sheet modal open>
          <SheetContent showCloseButton={false} side="right">
            <SheetTitle>Panel</SheetTitle>
          </SheetContent>
        </Sheet>
      </I18nProvider>
    )
    await flush()
    expect(doc().body.style.pointerEvents).toBe('none')
    expect(sheet.container.getAttribute('aria-hidden')).toBe('true')
    sheet.unmount()

    const select = render(
      <I18nProvider configClient={null} initialLocale="en">
        <Select defaultOpen value="a">
          <SelectTrigger aria-label="Choice">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value="a">Alpha</SelectItem>
          </SelectContent>
        </Select>
      </I18nProvider>
    )
    await flush()
    expect(doc().body.style.pointerEvents).toBe('none')
    expect(select.container.getAttribute('aria-hidden')).toBe('true')
    select.unmount()

    const ctx = render(
      <I18nProvider configClient={null} initialLocale="en">
        <ContextMenu>
          <ContextMenuTrigger asChild>
            <div data-testid="ctx-row">Row</div>
          </ContextMenuTrigger>
          <ContextMenuContent>
            <ContextMenuItem>Rename</ContextMenuItem>
          </ContextMenuContent>
        </ContextMenu>
      </I18nProvider>
    )
    fireEvent.contextMenu(screen.getByTestId('ctx-row'))
    await flush()
    expect(doc().body.style.pointerEvents).toBe('none')
    expect(ctx.container.getAttribute('aria-hidden')).toBe('true')
    ctx.unmount()
  })
})
