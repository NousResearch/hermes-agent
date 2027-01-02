import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { Dialog, DialogContent, DialogTitle } from '@/components/ui/dialog'
import { Sheet, SheetContent } from '@/components/ui/sheet'
import { I18nProvider } from '@/i18n'

import { WindowControls } from './window-controls'

const windowControls = {
  close: vi.fn(),
  custom: true,
  minimize: vi.fn(),
  toggleMaximize: vi.fn()
}

const desktopWindow = window as unknown as { hermesDesktop?: Window['hermesDesktop'] }
const originalHermesDesktop = desktopWindow.hermesDesktop

function renderControls(isMaximized = false, path = '/', isFullscreen = false) {
  return render(
    <MemoryRouter initialEntries={[path]}>
      <WindowControls isFullscreen={isFullscreen} isMaximized={isMaximized} />
    </MemoryRouter>
  )
}

afterEach(() => {
  cleanup()
  vi.clearAllMocks()

  if (originalHermesDesktop) {
    desktopWindow.hermesDesktop = originalHermesDesktop
  } else {
    delete desktopWindow.hermesDesktop
  }
})

/** Radix's DismissableLayer attaches its document-level outside-pointerdown listener inside a
 *  `window.setTimeout(..., 0)`. A test that fires the press in the same task proves nothing; flush
 *  the macrotask first so the listener the real app races is actually installed. */
async function flushRadixDismissableLayer() {
  await act(async () => {
    const { promise, resolve } = Promise.withResolvers<void>()
    setTimeout(resolve, 0)
    await promise
  })
}

function press(button: Element) {
  fireEvent.pointerDown(button)
  fireEvent.mouseDown(button)
  fireEvent.pointerUp(button)
  fireEvent.mouseUp(button)
  fireEvent.click(button)
}

describe('WindowControls', () => {
  it('routes minimize, maximize and close through the desktop bridge', () => {
    desktopWindow.hermesDesktop = { windowControls } as unknown as Window['hermesDesktop']

    renderControls()

    fireEvent.click(screen.getByRole('button', { name: 'Minimize window' }))
    fireEvent.click(screen.getByRole('button', { name: 'Maximize window' }))
    fireEvent.click(screen.getByRole('button', { name: 'Close window' }))

    // Argument-free on purpose: contextBridge structured-clones arguments and a
    // React SyntheticEvent is not cloneable, so passing the event would throw
    // before the IPC send and the buttons would silently do nothing.
    expect(windowControls.minimize).toHaveBeenCalledExactlyOnceWith()
    expect(windowControls.toggleMaximize).toHaveBeenCalledExactlyOnceWith()
    expect(windowControls.close).toHaveBeenCalledExactlyOnceWith()
  })

  it('exposes restore semantics while maximized', () => {
    desktopWindow.hermesDesktop = { windowControls } as unknown as Window['hermesDesktop']

    renderControls(true)

    expect(screen.getByRole('button', { name: 'Restore window' })).toBeTruthy()
  })

  it('stays hidden while the BrowserWindow is fullscreen', () => {
    desktopWindow.hermesDesktop = { windowControls } as unknown as Window['hermesDesktop']

    renderControls(false, '/', true)

    expect(screen.queryByLabelText('Window controls')).toBeNull()
  })

  it('keeps the cluster above every sheet layer, clickable and outside the drag region', () => {
    desktopWindow.hermesDesktop = { windowControls } as unknown as Window['hermesDesktop']

    renderControls()

    const cluster = screen.getByLabelText('Window controls')

    // Radix modal sheets put pointer-events:none on <body>; the cluster opts back in.
    expect(cluster.className).toContain('pointer-events-auto')
    // Above --z-modal (sheets/dialogs) and the Radix sheet portal.
    expect(cluster.className).toContain('z-(--z-window-controls)')
    // Window drag must not eat the press or a double-click.
    expect(cluster.className).toContain('[-webkit-app-region:no-drag]')
  })

  it('keeps the native caption order under a right-to-left document direction', () => {
    desktopWindow.hermesDesktop = { windowControls } as unknown as Window['hermesDesktop']
    const html = window.document.documentElement
    const previousDir = html.getAttribute('dir')
    html.setAttribute('dir', 'rtl')

    try {
      renderControls()

      const cluster = screen.getByLabelText('Window controls')

      // A flex row mirrors its main axis with the inherited direction, so under
      // <html dir="rtl"> the self-drawn - □ × cluster would read close, maximize, minimize
      // instead of the native minimize, maximize, close. jsdom does not compute flex layout,
      // so the direction pin itself is the observable contract the visual order follows.
      expect(cluster.getAttribute('dir')).toBe('ltr')

      const readingOrder = Array.from(
        window.document.body.querySelectorAll<HTMLButtonElement>('[data-window-controls] button')
      ).map(button => button.getAttribute('aria-label'))

      expect(readingOrder).toEqual(['Minimize window', 'Maximize window', 'Close window'])
    } finally {
      if (previousDir === null) {
        html.removeAttribute('dir')
      } else {
        html.setAttribute('dir', previousDir)
      }
    }
  })

  // The utility class above is the first line; this is the cascade contract. Windows/Linux
  // hit-test drag regions before the page, so the cluster and each button must declare
  // no-drag in plain CSS too — a future utility change must not reopen the dead - □ × bug.
  it('declares the cluster and its buttons as no-drag in global CSS', () => {
    const css = readFileSync(resolve(process.cwd(), 'src', 'styles.css'), 'utf8')

    expect(css).toMatch(
      /\[data-window-controls\],\s*\[data-window-controls\] button\s*\{\s*-webkit-app-region: no-drag;/
    )
  })

  it('returns nothing where the desktop bridge is absent (browser/webapp host)', () => {
    delete desktopWindow.hermesDesktop

    const { container } = renderControls()

    expect(container.querySelector('[data-window-controls]')).toBeNull()
    expect(window.document.body.querySelector('[data-window-controls]')).toBeNull()
  })

  it('keeps the caption buttons live over a modal Sheet after Radix installs its outside listener', async () => {
    desktopWindow.hermesDesktop = { windowControls } as unknown as Window['hermesDesktop']
    const onOpenChange = vi.fn()

    const { container } = render(
      <I18nProvider>
        <Sheet modal onOpenChange={onOpenChange} open>
          <SheetContent showCloseButton={false} side="right">
            <div>Open routine</div>
          </SheetContent>
        </Sheet>
        <WindowControls isFullscreen={false} isMaximized={false} />
      </I18nProvider>
    )

    // DismissableLayer registers its outside pointerdown listener inside setTimeout(..., 0).
    await flushRadixDismissableLayer()

    const seen: string[] = []
    const capture = () => seen.push('capture')
    const bubble = () => seen.push('bubble')

    window.document.addEventListener('pointerdown', capture, { capture: true })
    window.document.addEventListener('pointerdown', bubble)

    try {
      for (const name of ['Minimize window', 'Maximize window', 'Close window']) {
        const button = window.document.body.querySelector<HTMLButtonElement>(`[aria-label="${name}"]`)

        expect(button).not.toBeNull()
        press(button!)
      }
    } finally {
      window.document.removeEventListener('pointerdown', capture, true)
      window.document.removeEventListener('pointerdown', bubble)
    }

    expect(windowControls.minimize).toHaveBeenCalledOnce()
    expect(windowControls.toggleMaximize).toHaveBeenCalledOnce()
    expect(windowControls.close).toHaveBeenCalledOnce()
    expect(onOpenChange).not.toHaveBeenCalled()

    // Radix listens on document in the BUBBLE phase. The document capture spy still sees the press,
    // but the cluster's native stopImmediatePropagation at React's #root bubble listener keeps it
    // from ever reaching document bubble, where DismissableLayer would dismiss the sheet.
    expect(seen).toEqual(['capture', 'capture', 'capture'])
  })

  it('keeps the caption buttons live over a modal Dialog after Radix installs its outside listener', async () => {
    desktopWindow.hermesDesktop = { windowControls } as unknown as Window['hermesDesktop']
    const onOpenChange = vi.fn()

    const { container } = render(
      <I18nProvider>
        <Dialog onOpenChange={onOpenChange} open>
          <DialogContent aria-describedby={undefined}>
            <DialogTitle>Settings</DialogTitle>
            <div>Dialog body</div>
          </DialogContent>
        </Dialog>
        <WindowControls isFullscreen={false} isMaximized={false} />
      </I18nProvider>
    )

    await flushRadixDismissableLayer()

    // The modal layer disables pointer events on the body; the cluster opts back in.
    expect(window.document.body.style.pointerEvents).toBe('none')

    for (const name of ['Minimize window', 'Maximize window', 'Close window']) {
      const button = window.document.body.querySelector<HTMLButtonElement>(`[aria-label="${name}"]`)

      expect(button).not.toBeNull()
      press(button!)
    }

    expect(windowControls.minimize).toHaveBeenCalledOnce()
    expect(windowControls.toggleMaximize).toHaveBeenCalledOnce()
    expect(windowControls.close).toHaveBeenCalledOnce()
    expect(onOpenChange).not.toHaveBeenCalled()
  })

  it('stops pointerdown propagation without cancelling the click', () => {
    desktopWindow.hermesDesktop = { windowControls } as unknown as Window['hermesDesktop']
    renderControls()
    const event = new MouseEvent('pointerdown', { bubbles: true, cancelable: true })

    const button = screen.getByRole('button', { name: 'Maximize window' })
    fireEvent(button, event)
    fireEvent.click(button)

    // preventDefault on pointerdown kills the synthesized click under WSLg's
    // RAIL compositor, so the button must NOT cancel the default — only stop
    // propagation so the drag region doesn't swallow the press.
    expect(event.defaultPrevented).toBe(false)
    expect(windowControls.toggleMaximize).toHaveBeenCalledOnce()
  })
})
