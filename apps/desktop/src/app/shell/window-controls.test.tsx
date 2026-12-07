import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'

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

  it('draws a 138 × 34 transparent cluster above every sheet layer', () => {
    desktopWindow.hermesDesktop = { windowControls } as unknown as Window['hermesDesktop']

    renderControls()

    const cluster = screen.getByLabelText('Window controls')

    // 3 × 46px = 138px wide, 34px tall, no opaque paint: the sheet or top band
    // shows through beneath the buttons.
    expect(cluster.className).toContain('h-[2.125rem]')
    expect(cluster.className).toContain('w-[8.625rem]')
    expect(cluster.className).toContain('bg-transparent')
    // Radix modal sheets put pointer-events:none on <body>; the cluster opts back in.
    expect(cluster.className).toContain('pointer-events-auto')
    // Above --z-modal (sheets/dialogs) and the Radix sheet portal.
    expect(cluster.className).toContain('z-(--z-window-controls)')
  })

  it('stays clickable over an open modal Sheet without dismissing it', () => {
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

    // Radix's modal layer disables pointer events on the whole document body.
    expect(window.document.body.style.pointerEvents).toBe('none')

    // Radix's hideOthers marks the app container aria-hidden, so query the DOM directly.
    for (const name of ['Minimize window', 'Maximize window']) {
      const button = container.querySelector<HTMLButtonElement>(`[aria-label="${name}"]`)

      expect(button).not.toBeNull()
      fireEvent.pointerDown(button!)
      fireEvent.click(button!)
    }

    const close = container.querySelector<HTMLButtonElement>('[aria-label="Close window"]')

    expect(close).not.toBeNull()
    fireEvent.pointerDown(close!)
    fireEvent.click(close!)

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
