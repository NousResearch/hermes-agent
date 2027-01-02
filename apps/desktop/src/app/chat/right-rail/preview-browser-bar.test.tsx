import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $expandedPane } from '@/components/pane-shell/tree/expanded-pane'
import { $shellChoice } from '@/store/shell-variant'

import { normalizePreviewAddress } from './preview-address'
import { PreviewBrowserBar } from './preview-browser-bar'
const baseProps = {
  canGoBack: false,
  canGoForward: false,
  consoleOpen: false,
  devToolsOpen: false,
  loading: false,
  onBack: vi.fn(),
  onForward: vi.fn(),
  onNavigate: vi.fn(),
  onPopOut: vi.fn(),
  onReload: vi.fn(),
  onToggleConsole: vi.fn(),
  onToggleDevTools: vi.fn(),
  url: 'https://example.com'
}

function address(rendered: ReturnType<typeof render>) {
  return rendered.getByRole('textbox', { name: 'Address' }) as HTMLInputElement
}

const desktopWindow = window as unknown as { hermesDesktop?: Window['hermesDesktop'] }

function installBridge(writeClipboard: ReturnType<typeof vi.fn>) {
  desktopWindow.hermesDesktop = { writeClipboard } as unknown as Window['hermesDesktop']
}

beforeEach(() => {
  $shellChoice.set(false)
})

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
  $shellChoice.set(null)
  delete desktopWindow.hermesDesktop
})

describe('normalizePreviewAddress', () => {
  it('passes through http and https URLs', () => {
    expect(normalizePreviewAddress('https://example.com/path')).toBe('https://example.com/path')
    expect(normalizePreviewAddress('http://localhost:3000/')).toBe('http://localhost:3000/')
  })

  it('gives a bare host https and a loopback host http', () => {
    expect(normalizePreviewAddress('example.com')).toBe('https://example.com')
    expect(normalizePreviewAddress('localhost:5173')).toBe('http://localhost:5173')
    expect(normalizePreviewAddress('127.0.0.1:8080/app')).toBe('http://127.0.0.1:8080/app')
  })

  it('rejects empty input', () => {
    expect(normalizePreviewAddress('')).toBeNull()
    expect(normalizePreviewAddress('   ')).toBeNull()
  })

  // This is a browser: the schemes a browser navigates to all work, and the
  // user already owns the machine, so `file://` is theirs to open.
  it('passes through the other schemes a browser can navigate', () => {
    expect(normalizePreviewAddress('about:blank')).toBe('about:blank')
    expect(normalizePreviewAddress('file:///etc/hosts')).toBe('file:///etc/hosts')
    expect(normalizePreviewAddress('view-source:https://example.com')).toBe('view-source:https://example.com')
  })

  // These EXECUTE in the guest partition instead of navigating it — an address
  // bar is not an eval box, and no shipping browser honors them here either.
  it('rejects script-bearing schemes', () => {
    expect(normalizePreviewAddress('javascript:alert(1)')).toBeNull()
    expect(normalizePreviewAddress('data:text/html,evil')).toBeNull()
    expect(normalizePreviewAddress('JavaScript:alert(1)')).toBeNull()
  })

  it('rejects strings that are not addresses at all', () => {
    expect(normalizePreviewAddress('://broken')).toBeNull()
    expect(normalizePreviewAddress('http://')).toBeNull()
  })

  it('trims whitespace before validating', () => {
    expect(normalizePreviewAddress('  https://example.com  ')).toBe('https://example.com')
  })
})

describe('PreviewBrowserBar', () => {
  it('names the site asking for a password, then the page on screen again', () => {
    const asking = 'https://next.test/end'
    const rendered = render(<PreviewBrowserBar {...baseProps} signInUrl={asking} />)
    expect(address(rendered).value).toBe(asking)

    rendered.rerender(<PreviewBrowserBar {...baseProps} />)
    expect(address(rendered).value).toBe(baseProps.url)
  })

  it('keeps an address typed during a prompt, and drops it when its load ends without a page', () => {
    const rendered = render(<PreviewBrowserBar {...baseProps} loading signInUrl="https://asking.test/" />)
    fireEvent.focus(address(rendered))
    fireEvent.change(address(rendered), { target: { value: 'https://other.test/' } })
    fireEvent.keyDown(address(rendered), { key: 'Enter' })

    rendered.rerender(<PreviewBrowserBar {...baseProps} loading />)
    expect(address(rendered).value).toBe('https://other.test/')

    rendered.rerender(<PreviewBrowserBar {...baseProps} loadFailed />)
    expect(address(rendered).value).toBe('https://other.test/')

    rendered.rerender(<PreviewBrowserBar {...baseProps} />)
    expect(address(rendered).value).toBe(baseProps.url)
  })

  it('names the asking site after a typed address redirects to the one already on screen', () => {
    const rendered = render(<PreviewBrowserBar {...baseProps} />)
    fireEvent.focus(address(rendered))
    fireEvent.change(address(rendered), { target: { value: 'https://start.test/' } })
    fireEvent.keyDown(address(rendered), { key: 'Enter' })
    expect(address(rendered).value).toBe('https://start.test/')

    rendered.rerender(<PreviewBrowserBar {...baseProps} signInUrl={baseProps.url} />)
    expect(address(rendered).value).toBe(baseProps.url)
  })

  it('offers saved logins only for the native browser surface', () => {
    const view = render(<PreviewBrowserBar {...baseProps} tabId="preview" />)
    expect(view.container.querySelector('[data-slot="preview-vault-button"]')).not.toBeNull()

    view.rerender(<PreviewBrowserBar {...baseProps} nativeControls={false} tabId="preview" />)
    expect(view.container.querySelector('[data-slot="preview-vault-button"]')).toBeNull()
    expect(view.getByRole('textbox', { name: 'Address' })).toBeTruthy()
    expect(view.getByRole('button', { name: 'Reload page' })).toBeTruthy()
  })

  it.each([
    [1, 'Open uBlock Origin Lite controls — 1 blocked request on this page', '1'],
    [127, 'Open uBlock Origin Lite controls — 127 blocked requests on this page', '99+']
  ])('shows the blocked-request badge and accessible count label for %s', (count, label, badge) => {
    const rendered = render(
      <PreviewBrowserBar {...baseProps} blockedRequestCount={count} onOpenUblockPopup={vi.fn()} />
    )

    expect(rendered.getByRole('button', { name: label })).toBeTruthy()
    expect(rendered.getByRole('button', { name: label }).textContent).toContain(badge)
  })

  it('disables back and forward when there is no history', () => {
    const rendered = render(<PreviewBrowserBar {...baseProps} />)

    expect((rendered.getByRole('button', { name: 'Back' }) as HTMLButtonElement).disabled).toBe(true)
    expect((rendered.getByRole('button', { name: 'Forward' }) as HTMLButtonElement).disabled).toBe(true)
  })

  it.each([
    ['Back', 'onBack'],
    ['Forward', 'onForward'],
    ['Reload page', 'onReload'],
    ['Pop out', 'onPopOut']
  ] as const)('fires %s', (label, handler) => {
    const spy = vi.fn()
    const rendered = render(<PreviewBrowserBar {...baseProps} canGoBack canGoForward {...{ [handler]: spy }} />)

    fireEvent.click(rendered.getByRole('button', { name: label }))

    expect(spy).toHaveBeenCalledOnce()
  })

  // #92500: the pane fills the layout with no strip ✕ in reach, so the bar's
  // close is not optional chrome — but embedders that never pass the verb
  // (the popped-out Browser shell) must not grow a dead button either.
  it('renders no close control when no close verb is supplied', () => {
    const rendered = render(<PreviewBrowserBar {...baseProps} />)

    expect(rendered.queryByRole('button', { name: 'Close' })).toBeNull()
  })

  it('toggles the console and DevTools, and labels them by current state', () => {
    const onToggleConsole = vi.fn()
    const onToggleDevTools = vi.fn()

    const rendered = render(
      <PreviewBrowserBar {...baseProps} onToggleConsole={onToggleConsole} onToggleDevTools={onToggleDevTools} />
    )

    fireEvent.click(rendered.getByRole('button', { name: 'Show preview console' }))
    fireEvent.click(rendered.getByRole('button', { name: 'Open preview DevTools' }))

    expect(onToggleConsole).toHaveBeenCalledOnce()
    expect(onToggleDevTools).toHaveBeenCalledOnce()

    rendered.rerender(<PreviewBrowserBar {...baseProps} consoleOpen devToolsOpen />)

    expect(rendered.getByRole('button', { name: 'Hide preview console' }).getAttribute('aria-pressed')).toBe('true')
    expect(rendered.getByRole('button', { name: 'Hide preview DevTools' }).getAttribute('aria-pressed')).toBe('true')
  })

  it('shows the live url while idle and follows it as the page navigates', () => {
    const rendered = render(<PreviewBrowserBar {...baseProps} />)

    expect(address(rendered).value).toBe('https://example.com')

    rendered.rerender(<PreviewBrowserBar {...baseProps} url="https://example.com/next" />)

    expect(address(rendered).value).toBe('https://example.com/next')
  })

  // The page can navigate itself (redirect, pushState) while the user is
  // mid-address; their keystrokes must survive it.
  it('does not clobber the draft while the user is typing', () => {
    const rendered = render(<PreviewBrowserBar {...baseProps} />)
    const input = address(rendered)

    fireEvent.focus(input)
    fireEvent.change(input, { target: { value: 'example.org/docs' } })
    rendered.rerender(<PreviewBrowserBar {...baseProps} url="https://example.com/redirected" />)

    expect(address(rendered).value).toBe('example.org/docs')
  })

  // Committing used to drop the field back to `url` — the page you were
  // LEAVING — so the address you typed flashed away and came back once the
  // load landed. What you asked for stays put until the page actually moves.
  it('normalizes and navigates on Enter, and holds the address it asked for', () => {
    const onNavigate = vi.fn()
    const rendered = render(<PreviewBrowserBar {...baseProps} onNavigate={onNavigate} />)
    const input = address(rendered)

    fireEvent.focus(input)
    fireEvent.change(input, { target: { value: 'localhost:5173' } })
    fireEvent.keyDown(input, { key: 'Enter' })

    expect(onNavigate).toHaveBeenCalledWith('http://localhost:5173')
    expect(address(rendered).value).toBe('http://localhost:5173')
  })

  // A redirect means the address you asked for is no longer the truth.
  it('releases the asked-for address once the page lands somewhere', () => {
    const rendered = render(<PreviewBrowserBar {...baseProps} />)
    const input = address(rendered)

    fireEvent.focus(input)
    fireEvent.change(input, { target: { value: 'example.org' } })
    fireEvent.keyDown(input, { key: 'Enter' })
    rendered.rerender(<PreviewBrowserBar {...baseProps} url="https://www.example.org/home" />)

    expect(address(rendered).value).toBe('https://www.example.org/home')
  })

  // Re-focusing mid-flight must offer what is on screen to edit, not resurrect
  // the address of the page being left behind.
  it('hands the in-flight address to the field on re-focus', () => {
    const rendered = render(<PreviewBrowserBar {...baseProps} />)
    const input = address(rendered)

    fireEvent.focus(input)
    fireEvent.change(input, { target: { value: 'example.org' } })
    fireEvent.keyDown(input, { key: 'Enter' })
    fireEvent.blur(input)
    fireEvent.focus(input)

    expect(address(rendered).value).toBe('https://example.org')
  })

  it('refuses to navigate to a script-bearing scheme and marks the field invalid', () => {
    const onNavigate = vi.fn()
    const rendered = render(<PreviewBrowserBar {...baseProps} onNavigate={onNavigate} />)
    const input = address(rendered)

    fireEvent.focus(input)
    fireEvent.change(input, { target: { value: 'javascript:alert(1)' } })

    expect(address(rendered).getAttribute('aria-invalid')).toBe('true')

    fireEvent.keyDown(input, { key: 'Enter' })

    expect(onNavigate).not.toHaveBeenCalled()
  })

  it('leaves an empty field unflagged', () => {
    const rendered = render(<PreviewBrowserBar {...baseProps} />)
    const input = address(rendered)

    fireEvent.focus(input)
    fireEvent.change(input, { target: { value: '' } })

    expect(address(rendered).getAttribute('aria-invalid')).toBeNull()
  })

  it('reverts the draft on Escape', () => {
    const onNavigate = vi.fn()
    const rendered = render(<PreviewBrowserBar {...baseProps} onNavigate={onNavigate} />)
    const input = address(rendered)

    fireEvent.focus(input)
    fireEvent.change(input, { target: { value: 'example.org' } })
    fireEvent.keyDown(input, { key: 'Escape' })

    expect(onNavigate).not.toHaveBeenCalled()
    expect(address(rendered).value).toBe('https://example.com')
  })

  it('copies the new address after the page navigates', async () => {
    const writeClipboard = vi.fn().mockResolvedValue(undefined)

    installBridge(writeClipboard)
    const rendered = render(<PreviewBrowserBar {...baseProps} />)

    rendered.rerender(<PreviewBrowserBar {...baseProps} url="https://example.com/next" />)
    fireEvent.click(screen.getByRole('button', { name: 'Copy URL' }))

    await waitFor(() => expect(writeClipboard).toHaveBeenCalledWith('https://example.com/next'))
  })

  it('shows Open in browser when only the external handler is provided', () => {
    const onOpenExternal = vi.fn()

    const rendered = render(<PreviewBrowserBar {...baseProps} onOpenExternal={onOpenExternal} onPopOut={undefined} />)

    expect(rendered.getByRole('button', { name: 'Open in browser' })).toBeTruthy()
    expect(rendered.queryByRole('button', { name: 'Pop out' })).toBeNull()

    fireEvent.click(rendered.getByRole('button', { name: 'Open in browser' }))

    expect(onOpenExternal).toHaveBeenCalledOnce()
  })

  it('prefers pop-out over open-in-browser when both handlers are provided', () => {
    const rendered = render(<PreviewBrowserBar {...baseProps} onOpenExternal={vi.fn()} />)

    expect(rendered.getByRole('button', { name: 'Pop out' })).toBeTruthy()
    expect(rendered.queryByRole('button', { name: 'Open in browser' })).toBeNull()
  })

  it('shows Pop in when the window is already popped out', () => {
    const onPopIn = vi.fn()
    const rendered = render(<PreviewBrowserBar {...baseProps} onPopIn={onPopIn} onPopOut={undefined} />)

    expect(rendered.getByRole('button', { name: 'Pop in' })).toBeTruthy()
    expect(rendered.queryByRole('button', { name: 'Pop out' })).toBeNull()
    expect(rendered.queryByRole('button', { name: 'Open in browser' })).toBeNull()

    fireEvent.click(rendered.getByRole('button', { name: 'Pop in' }))

    expect(onPopIn).toHaveBeenCalledOnce()
  })

  it('keeps the popup and dashboard actions separate', async () => {
    const onOpenUblockPopup = vi.fn().mockResolvedValue(undefined)
    const onOpenUblockDashboard = vi.fn()
    const rendered = render(
      <PreviewBrowserBar
        {...baseProps}
        onOpenUblockDashboard={onOpenUblockDashboard}
        onOpenUblockPopup={onOpenUblockPopup}
      />
    )

    expect(rendered.getByRole('button', { name: 'uBlock Origin Lite is enabled — open controls' })).toBeTruthy()
    expect(rendered.getByRole('button', { name: 'Open uBlock Origin Lite controls' })).toBeTruthy()

    fireEvent.click(rendered.getByRole('button', { name: 'Open uBlock Origin Lite controls' }))
    fireEvent.click(rendered.getByRole('button', { name: 'uBlock Origin Lite is enabled — open controls' }))

    await waitFor(() => expect(onOpenUblockPopup).toHaveBeenCalledOnce())
    expect(onOpenUblockDashboard).toHaveBeenCalledOnce()
  })

  it('opens the popup without changing the current Preview address', async () => {
    const onOpenUblockPopup = vi.fn().mockResolvedValue(undefined)
    const rendered = render(<PreviewBrowserBar {...baseProps} onOpenUblockPopup={onOpenUblockPopup} />)

    fireEvent.click(rendered.getByRole('button', { name: 'Open uBlock Origin Lite controls' }))

    await waitFor(() => expect(onOpenUblockPopup).toHaveBeenCalledOnce())
    expect(address(rendered).value).toBe('https://example.com')
  })

  it('shows a localized retry state when opening the popup is rejected', async () => {
    const onOpenUblockPopup = vi.fn().mockRejectedValue(new Error('native failure'))
    render(<PreviewBrowserBar {...baseProps} onOpenUblockPopup={onOpenUblockPopup} />)

    fireEvent.click(screen.getByRole('button', { name: 'Open uBlock Origin Lite controls' }))

    await waitFor(() => expect(screen.getByText('Could not open uBlock controls')).toBeTruthy())
    expect(screen.getByRole('button', { name: 'Retry uBlock controls' })).toBeTruthy()
  })
})

// A page's tab ✕ rides the strip, but a lone page (or a hidden strip) must
// still have a close in reach: the redesigned bar keeps one beside the address.
describe('browser bar close control', () => {
  it('closes the page from the bar in the portal shell', () => {
    $shellChoice.set(true)
    const onClose = vi.fn()
    const rendered = render(<PreviewBrowserBar {...baseProps} onClose={onClose} />)

    fireEvent.click(rendered.getByLabelText('Close'))

    expect(onClose).toHaveBeenCalledTimes(1)
  })

  it('keeps the classic bar close control', () => {
    $shellChoice.set(false)
    const onClose = vi.fn()
    const rendered = render(<PreviewBrowserBar {...baseProps} onClose={onClose} />)

    fireEvent.click(rendered.getByLabelText('Close'))

    expect(onClose).toHaveBeenCalledTimes(1)
  })
})

describe('page zoom', () => {
  const change = vi.fn()

  it('shows the percent as a reset button only when the page is not at 100%', () => {
    $shellChoice.set(true)
    const view = render(<PreviewBrowserBar {...baseProps} zoom={{ change, percent: 100 }} />)

    expect(screen.queryByRole('button', { name: /Reset zoom/ })).toBeNull()

    view.rerender(<PreviewBrowserBar {...baseProps} zoom={{ change, percent: 125 }} />)
    fireEvent.click(screen.getByRole('button', { name: 'Reset zoom (125%)' }))

    expect(change).toHaveBeenCalledWith('zoom-reset')
  })

  it('steps from the more-actions menu, which has no zoom row without a page zoom', async () => {
    $shellChoice.set(true)
    const view = render(<PreviewBrowserBar {...baseProps} zoom={{ change, percent: 100 }} />)

    fireEvent.keyDown(screen.getByRole('button', { name: 'More actions' }), { key: 'Enter' })
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Zoom in' }))

    expect(change).toHaveBeenCalledWith('zoom-in')
    // Stays open for the next step.
    expect(screen.getByRole('menuitem', { name: 'Zoom out' })).toBeTruthy()

    view.rerender(<PreviewBrowserBar {...baseProps} />)
    expect(screen.queryByRole('menuitem', { name: 'Zoom in' })).toBeNull()
  })
})

describe('browser bar expand control', () => {
  it('Escape in the address field gives the address back and is not passed on to restore the page', () => {
    const rendered = render(<PreviewBrowserBar {...baseProps} tabId="url:browser-1" />)
    const input = address(rendered)
    fireEvent.focus(input)
    fireEvent.change(input, { target: { value: 'half typed' } })

    while (input.value === 'half typed') {
      // `false`: the key was used, so the window's Escape handlers leave the page expanded.
      expect(fireEvent.keyDown(input, { key: 'Escape' })).toBe(false)
    }

    expect(input.value).toBe('https://example.com')
  })

  it('fills the workspace and restores from one button, and is not in the classic bar or on a file', () => {
    $shellChoice.set(true)
    const rendered = render(<PreviewBrowserBar {...baseProps} tabId="url:browser-1" />)

    fireEvent.click(rendered.getByRole('button', { name: 'Fill the workspace' }))
    expect($expandedPane.get()).toBe('preview-tile:url:browser-1')
    fireEvent.click(rendered.getByRole('button', { name: 'Restore size' }))
    expect($expandedPane.get()).toBeNull()

    rendered.rerender(<PreviewBrowserBar {...baseProps} tabId="file:/work/a.html" />)
    expect(rendered.queryByRole('button', { name: 'Fill the workspace' })).toBeNull()

    $shellChoice.set(false)
    rendered.rerender(<PreviewBrowserBar {...baseProps} tabId="url:browser-1" />)
    expect(rendered.queryByRole('button', { name: 'Fill the workspace' })).toBeNull()
  })
})
