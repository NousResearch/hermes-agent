import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { type ReactNode, useState } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $widthClass } from '@/app/redesign/breakpoints'
import { PANE_TOGGLE_REVEAL_EVENT } from '@/components/pane-shell'
import { $narrowOverlayPaneIds } from '@/components/pane-shell/narrow-overlay-state'
import { group, split } from '@/components/pane-shell/tree/model'
import { KeepAlivePanes } from '@/components/pane-shell/tree/renderer/keep-alive-panes'
import { NarrowOverlays } from '@/components/pane-shell/tree/renderer/narrow-overlays'
import { $hiddenTreePanes, $layoutTree, $narrowViewport } from '@/components/pane-shell/tree/store'
import { Dialog, DialogContent, DialogTitle, DialogTrigger } from '@/components/ui/dialog'
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover'
import { registry } from '@/contrib/registry'
import { ESCAPE_PRIORITY, pushEscapeLayer } from '@/lib/escape-layers'
import { $shellChoice } from '@/store/shell-variant'

import { $openSheet, $shellSheet } from './shell-sheet'
import { ShellSheetController } from './shell-sheet-view'

const disposers: (() => void)[] = []
let sessionsBody: ReactNode
let outsideBody: ReactNode

beforeEach(() => {
  sessionsBody = null
  outsideBody = null
  window.localStorage.clear()
  $shellChoice.set(null)
  $widthClass.set('medium')
  $narrowViewport.set(true)
  $hiddenTreePanes.set(new Set())

  for (const id of ['sessions', 'files', 'bots', 'workspace']) {
    disposers.push(
      registry.register({
        area: 'panes',
        data: {
          collapsible: id !== 'workspace',
          lifecycleKeepAlive: id === 'files',
          placement: id === 'sessions' ? 'left' : 'right'
        },
        id,
        render: () =>
          id === 'sessions' && sessionsBody ? (
            sessionsBody
          ) : (
            <>
              <button type="button">{id} first</button>
              <button type="button">{id} last</button>
            </>
          ),
        title: id
      })
    )
  }

  $layoutTree.set(split('row', [group(['sessions']), group(['workspace']), group(['files'])]))
  // jsdom has no layout; expose the mounted controls to the production visibility filter.
  vi.spyOn(HTMLElement.prototype, 'offsetParent', 'get').mockReturnValue(globalThis.document.body)
})

afterEach(() => {
  cleanup()
  $shellSheet.set(null)
  $narrowOverlayPaneIds.set(new Set())
  $narrowViewport.set(false)
  $layoutTree.set(null)
  $widthClass.set('wide')
  $shellChoice.set(null)
  disposers.splice(0).forEach(dispose => dispose())
  vi.restoreAllMocks()
  delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
})

function SheetShell() {
  return (
    <MemoryRouter>
      <button type="button">Show sidebar</button>
      <textarea aria-label="Message" defaultValue="untouched draft" />
      {outsideBody}
      <KeepAlivePanes>
        <NarrowOverlays />
        <button type="button">Covered workspace control</button>
        <ShellSheetController />
      </KeepAlivePanes>
    </MemoryRouter>
  )
}

function revealPane(id: string) {
  act(() => {
    window.dispatchEvent(new CustomEvent(PANE_TOGGLE_REVEAL_EVENT, { detail: { id, mode: 'open' } }))
  })
}

function ProgrammaticModal() {
  const [open, setOpen] = useState(false)

  return (
    <>
      <button onClick={() => setOpen(true)} type="button">
        Open programmatic modal
      </button>
      <Dialog onOpenChange={setOpen} open={open}>
        <DialogContent aria-describedby={undefined} showCloseButton={false}>
          <DialogTitle>Programmatic modal</DialogTitle>
          <input aria-label="First setting" />
          <input aria-label="Second setting" />
        </DialogContent>
      </Dialog>
    </>
  )
}

describe('narrow sheet focus containment', () => {
  it('does not yield to an unrelated nonmodal portal or the covered composer', async () => {
    outsideBody = (
      <Popover open>
        <PopoverContent aria-label="Unrelated workspace popover">
          <input aria-label="Unrelated setting" />
          <input aria-label="Another unrelated setting" />
        </PopoverContent>
      </Popover>
    )
    render(<SheetShell />)
    revealPane('sessions')
    await act(() => new Promise<void>(resolve => requestAnimationFrame(() => resolve())))

    for (const name of ['Unrelated setting', 'Message']) {
      const outside = screen.getByRole('textbox', { name })
      outside.focus()
      expect(fireEvent.keyDown(outside, { key: 'Tab' })).toBe(false)
      expect(globalThis.document.activeElement).toBe(screen.getByRole('button', { name: 'sessions first' }))
    }
  })

  it('follows ownership through nested nonmodal portals', async () => {
    sessionsBody = (
      <Popover>
        <PopoverTrigger>Outer options</PopoverTrigger>
        <PopoverContent aria-label="Outer options">
          <Popover>
            <PopoverTrigger>Inner options</PopoverTrigger>
            <PopoverContent aria-label="Inner options">
              <input aria-label="First nested setting" />
              <input aria-label="Second nested setting" />
            </PopoverContent>
          </Popover>
        </PopoverContent>
      </Popover>
    )
    render(<SheetShell />)
    revealPane('sessions')
    await act(() => new Promise<void>(resolve => requestAnimationFrame(() => resolve())))
    fireEvent.click(screen.getByRole('button', { name: 'Outer options' }))
    fireEvent.click(await screen.findByRole('button', { name: 'Inner options' }))
    const first = await screen.findByRole('textbox', { name: 'First nested setting' })
    first.focus()
    expect(fireEvent.keyDown(first, { key: 'Tab' })).toBe(true)
    expect(globalThis.document.activeElement).toBe(first)
  })

  it('updates modal ownership when a zone switches panes without changing the sheet kind', () => {
    $layoutTree.set(split('row', [group(['sessions']), group(['workspace']), group(['files', 'bots'])]))
    render(<SheetShell />)
    revealPane('files')
    const host = screen.getByRole('button', { name: 'files first' }).closest('[data-pane-host]')!
    fireEvent.keyDown(window, { key: 'Escape' })
    host.id = 'existing-kept-host-id'
    revealPane('files')
    expect(screen.getByRole('dialog', { name: 'files' }).getAttribute('aria-owns')).toBe('existing-kept-host-id')
    const reopened = screen.getByRole('dialog', { name: 'files' })
    revealPane('bots')
    expect($openSheet.get()).toBe('pane')
    expect(screen.getByRole('dialog', { name: 'bots' })).toBe(reopened)
    expect(reopened.getAttribute('aria-owns')).toBeNull()
    expect(host.id).toBe('existing-kept-host-id')
  })

  it('yields to an active nested Radix modal scope without a Trigger', async () => {
    sessionsBody = <ProgrammaticModal />
    render(<SheetShell />)
    revealPane('sessions')
    await act(() => new Promise<void>(resolve => requestAnimationFrame(() => resolve())))
    fireEvent.click(screen.getByRole('button', { name: 'Open programmatic modal' }))
    const first = await screen.findByRole('textbox', { name: 'First setting' })

    first.focus()
    expect(fireEvent.keyDown(first, { key: 'Tab' })).toBe(true)
    expect(globalThis.document.activeElement).toBe(first)
  })

  it('owns the kept body in the modal accessibility tree and restores temporary IDs on close', () => {
    render(<SheetShell />)
    revealPane('files')
    const dialog = screen.getByRole('dialog', { name: 'files' })
    const host = screen.getByRole('button', { name: 'files first' }).closest('[data-pane-host]')!
    expect(host.id).not.toBe('')
    expect(dialog.getAttribute('aria-owns')?.split(/\s+/)).toContain(host.id)
    fireEvent.keyDown(window, { key: 'Escape' })
    expect(host.id).toBe('')
    expect(dialog.getAttribute('aria-owns')).toBeNull()
    expect(dialog.getAttribute('aria-label')).toBeNull()
  })

  it.each(['sessions', 'files'])('names the %s modal from its pane contribution', id => {
    render(<SheetShell />)
    revealPane(id)
    expect(screen.getByRole('dialog', { name: id })).toBe(globalThis.document.querySelector('[data-narrow-overlay]'))
  })

  it.each([false, true])('bridges split chrome/body with an intervening workspace control (reverse=%s)', reverse => {
    $layoutTree.set(split('row', [group(['sessions']), group(['workspace']), group(['files', 'bots'])]))
    render(<SheetShell />)
    revealPane('files')
    const chrome = screen.getByRole('tab', { name: 'files' })
    const bodyFirst = screen.getByRole('button', { name: 'files first' })
    const host = bodyFirst.closest('[data-pane-host]')!
    const parent = host.parentElement
    const start = reverse ? bodyFirst : chrome
    act(() => start.focus())

    expect(fireEvent.keyDown(start, { key: 'Tab', shiftKey: reverse })).toBe(false)
    expect(globalThis.document.activeElement).toBe(reverse ? chrome : bodyFirst)
    expect(host.parentElement).toBe(parent)
    expect(chrome.closest('[data-narrow-overlay]')!.contains(host)).toBe(false)
  })

  it.each(['modal dialog', 'nonmodal dialog', 'nonmodal popover'])(
    'does not steal interior Tab from an owned Radix %s',
    async kind => {
      sessionsBody =
        kind !== 'nonmodal popover' ? (
          <Dialog modal={kind === 'modal dialog'}>
            <DialogTrigger>Appearance</DialogTrigger>
            <DialogContent aria-describedby={undefined} showCloseButton={false}>
              <DialogTitle>Project appearance</DialogTitle>
              <input aria-label="First setting" />
              <input aria-label="Second setting" />
            </DialogContent>
          </Dialog>
        ) : (
          <Popover>
            <PopoverTrigger>Appearance</PopoverTrigger>
            <PopoverContent aria-label="Project appearance">
              <input aria-label="First setting" />
              <input aria-label="Second setting" />
            </PopoverContent>
          </Popover>
        )
      render(<SheetShell />)
      revealPane('sessions')
      await act(() => new Promise<void>(resolve => requestAnimationFrame(() => resolve())))
      fireEvent.click(screen.getByRole('button', { name: 'Appearance' }))
      const first = await screen.findByRole('textbox', { name: 'First setting' })
      first.focus()
      expect(fireEvent.keyDown(first, { key: 'Tab' })).toBe(true)
      expect(globalThis.document.activeElement).toBe(first)
    }
  )

  it('leaves a Tab already handled by a nested control alone', () => {
    render(<SheetShell />)
    revealPane('sessions')
    const last = screen.getByRole('button', { name: 'sessions last' })
    last.focus()
    const event = new KeyboardEvent('keydown', { bubbles: true, cancelable: true, key: 'Tab' })
    event.preventDefault()
    fireEvent(last, event)
    expect(globalThis.document.activeElement).toBe(last)
  })

  it('wraps to the active zone tab rather than a tab excluded from keyboard order', () => {
    $layoutTree.set(split('row', [group(['sessions', 'bots']), group(['workspace'])]))
    render(<SheetShell />)
    revealPane('bots')
    const activeTab = screen.getByRole('tab', { name: 'bots' })
    expect(activeTab.tabIndex).toBe(0)
    const inactiveTab = screen.getByRole('tab', { name: 'sessions' })
    expect(inactiveTab.tabIndex).toBe(-1)
    const last = screen.getByRole('button', { name: 'bots last' })
    last.focus()

    expect(fireEvent.keyDown(last, { key: 'Tab' })).toBe(false)
    expect(globalThis.document.activeElement).toBe(activeTab)
  })

  it.each(['sessions', 'files'])(
    'enters and restores focus for the modal %s sheet without closing a higher layer',
    async id => {
      render(<SheetShell />)
      const opener = screen.getByRole('button', { name: 'Show sidebar' })
      opener.focus()
      revealPane(id)
      await act(() => new Promise<void>(resolve => requestAnimationFrame(() => resolve())))
      const surface = globalThis.document.querySelector<HTMLElement>('[data-narrow-overlay]')!
      expect(surface.getAttribute('role')).toBe('dialog')
      expect(surface.getAttribute('aria-modal')).toBe('true')
      expect(globalThis.document.activeElement).toBe(surface)
      const first = screen.getByRole('button', { name: `${id} first` })
      const last = screen.getByRole('button', { name: `${id} last` })
      first.focus()
      expect(fireEvent.keyDown(first, { key: 'Tab', shiftKey: true })).toBe(false)
      expect(globalThis.document.activeElement).toBe(last)
      // Interior Tab belongs to the browser, not the sheet's boundary handler.
      first.focus()
      expect(fireEvent.keyDown(first, { key: 'Tab' })).toBe(true)
      const release = pushEscapeLayer(ESCAPE_PRIORITY.overlay)
      fireEvent.keyDown(window, { key: 'Escape' })
      expect($openSheet.get()).not.toBeNull()
      release()

      fireEvent.keyDown(window, { key: 'Escape' })
      expect($openSheet.get()).toBeNull()
      expect(globalThis.document.activeElement).toBe(opener)
      expect(surface.getAttribute('role')).toBeNull()
      expect(surface.getAttribute('aria-modal')).toBeNull()
      expect(fireEvent.keyDown(opener, { key: 'Tab' })).toBe(true)
    }
  )

  it('restores focus after the Sessions scrim closes the sheet', async () => {
    render(<SheetShell />)
    const opener = screen.getByRole('button', { name: 'Show sidebar' })
    opener.focus()
    revealPane('sessions')
    await act(() => new Promise<void>(resolve => requestAnimationFrame(() => resolve())))
    const scrim = globalThis.document.querySelector<HTMLElement>('[data-narrow-overlay-backdrop]')!
    fireEvent.pointerDown(scrim, { button: 0, pointerId: 1 })
    fireEvent.pointerUp(scrim, { button: 0, pointerId: 1 })
    expect($openSheet.get()).toBeNull()
    expect(globalThis.document.activeElement).toBe(opener)
  })

  it('leaves a classic native non-modal overlay untrapped', () => {
    $shellChoice.set(false)
    Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: {} })
    $layoutTree.set(split('row', [group(['sessions']), group(['workspace'])]))
    $narrowViewport.set(true)
    render(<SheetShell />)
    revealPane('sessions')
    expect($openSheet.get()).toBeNull()
    expect(globalThis.document.querySelector('[data-narrow-overlay-backdrop]')).toBeNull()
    const surface = globalThis.document.querySelector<HTMLElement>('[data-narrow-overlay]')!
    expect(surface.getAttribute('role')).toBeNull()
    expect(surface.getAttribute('aria-modal')).toBeNull()
    const last = screen.getByRole('button', { name: 'sessions last' })
    last.focus()
    expect(fireEvent.keyDown(last, { key: 'Tab' })).toBe(true)
    screen.getByRole('textbox', { name: 'Message' }).focus()
    expect(globalThis.document.activeElement).toBe(screen.getByRole('textbox', { name: 'Message' }))
  })

  it('contains the sibling tool sheet including its stable pane body', () => {
    render(<SheetShell />)
    revealPane('files')
    expect($openSheet.get()).toBe('pane')
    expect(globalThis.document.querySelector('[data-narrow-overlay-backdrop]')).not.toBeNull()
    const surface = globalThis.document.querySelector<HTMLElement>('[data-narrow-overlay]')!
    const first = screen.getByRole('button', { name: 'files first' })
    const last = screen.getByRole('button', { name: 'files last' })
    expect(surface.contains(last)).toBe(false)
    last.focus()

    expect(fireEvent.keyDown(last, { key: 'Tab' })).toBe(false)
    expect(globalThis.document.activeElement).toBe(first)
    expect(fireEvent.keyDown(first, { key: 'Tab', shiftKey: true })).toBe(false)
    expect(globalThis.document.activeElement).toBe(last)
  })

  it('wraps Shift+Tab from the Sessions surface used for initial focus', async () => {
    render(<SheetShell />)
    const opener = screen.getByRole('button', { name: 'Show sidebar' })
    opener.focus()
    revealPane('sessions')
    await act(() => new Promise<void>(resolve => requestAnimationFrame(() => resolve())))
    const surface = globalThis.document.querySelector<HTMLElement>('[data-narrow-overlay]')!
    expect(globalThis.document.activeElement).toBe(surface)

    expect(fireEvent.keyDown(surface, { key: 'Tab', shiftKey: true })).toBe(false)
    expect(globalThis.document.activeElement).toBe(screen.getByRole('button', { name: 'sessions last' }))
  })

  it('wraps Tab from the last Sessions control before it reaches the covered chat', () => {
    render(<SheetShell />)
    revealPane('sessions')
    expect($openSheet.get()).toBe('sessions')
    expect(globalThis.document.querySelector('[data-narrow-overlay-backdrop]')).not.toBeNull()
    const first = screen.getByRole('button', { name: 'sessions first' })
    const last = screen.getByRole('button', { name: 'sessions last' })
    last.focus()

    expect(fireEvent.keyDown(last, { key: 'Tab' })).toBe(false)
    expect(globalThis.document.activeElement).toBe(first)
    expect((screen.getByRole('textbox', { name: 'Message' }) as HTMLTextAreaElement).value).toBe('untouched draft')
  })
})
