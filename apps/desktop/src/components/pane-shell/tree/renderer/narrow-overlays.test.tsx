import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, beforeAll, beforeEach, describe, expect, it, onTestFinished, vi } from 'vitest'

import { PANE_TOGGLE_REVEAL_EVENT } from '@/components/pane-shell'
import { $narrowOverlayPaneIds } from '@/components/pane-shell/narrow-overlay-state'
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from '@/components/ui/dropdown-menu'
import { registry } from '@/contrib/registry'
import type { HermesConnection } from '@/global'
import { handleApprovalKey } from '@/lib/keybinds/approval-keys'
import { setEdgeHoverReveal } from '@/store/edge-hover-reveal'
import { $paneStates, setPaneWidthOverride } from '@/store/panes'
import { $connection } from '@/store/session'
import { _resetUserSessionOpenForTests, noteUserSessionOpen } from '@/store/session-open-intent'
import { $shellChoice } from '@/store/shell-variant'
import { stubMenuDomApis, stubResizeObserver } from '@/test/jsdom'

import { group, split } from '../model'
import { $hiddenTreePanes, $layoutTree, $narrowViewport, declareDefaultTree } from '../store'

import { NarrowOverlays, narrowOverlayWidth, revealsOnHover } from './narrow-overlays'

// Ground truth for "the Bots tab is still visible when the sessions sidebar
// collapses on a narrow window". A collapsible pane DOCKED into the sessions
// zone (SESSIONS | BOTS) must leave the grid with the zone, and the narrow
// edge overlay must mirror the zone's tab strip so the docked pane stays
// reachable — not just the zone's first pane.

beforeAll(() => {
  stubResizeObserver()
})

const disposers: (() => void)[] = []

const registerPane = (id: string, title: string, data: Record<string, unknown>, body: ReactNode) => {
  disposers.push(
    registry.register({
      area: 'panes',
      data,
      id,
      render: () => <div data-testid={`${id}-body`}>{body}</div>,
      title
    })
  )
}

beforeEach(() => {
  window.localStorage.clear()
  setEdgeHoverReveal(true)
  $hiddenTreePanes.set(new Set())

  registerPane(
    'sessions',
    'sessions',
    { collapsible: true, placement: 'left', width: '237px', revealAliases: ['chat-sidebar'] },
    'session rows'
  )
  registerPane('bots', 'Bots', { collapsible: true, placement: 'left', width: '260px' }, 'bot roster')
  registerPane('workspace', 'workspace', { placement: 'main', uncloseable: true }, 'chat')

  declareDefaultTree(split('row', [group(['sessions', 'bots']), group(['workspace'])]))
  $narrowViewport.set(true)
})

afterEach(() => {
  cleanup()
  setEdgeHoverReveal(true)
  $narrowViewport.set(false)
  $layoutTree.set(null)
  $connection.set(null)
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
  delete window.document.documentElement.dataset.hermesDesktopHost
  delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
  disposers.splice(0).forEach(dispose => dispose())
})

const revealPane = (id: string) => {
  act(() => {
    window.dispatchEvent(new CustomEvent(PANE_TOGGLE_REVEAL_EVENT, { detail: { id, mode: 'open' } }))
  })
}

const overlayTab = (paneId: string) =>
  globalThis.document.querySelector<HTMLElement>(`[data-narrow-overlay-tab="${paneId}"]`)

it('reveals a pane unhidden by the same user action before React rerenders', () => {
  $hiddenTreePanes.set(new Set(['sessions']))
  render(<NarrowOverlays />)
  act(() => {
    $hiddenTreePanes.set(new Set())
    window.dispatchEvent(new CustomEvent(PANE_TOGGLE_REVEAL_EVENT, { detail: { id: 'sessions', mode: 'open' } }))
  })
  expect(globalThis.document.querySelector('[data-narrow-overlay="sessions"]')).not.toBeNull()
})

// The page the browser-hosted Desktop serves (its bridge writes this marker).
const asBrowserHost = () => {
  window.document.documentElement.dataset.hermesDesktopHost = 'browser'
}

// Native Desktop: the Electron preload's bridge exists and no browser marker is set.
const asNativeDesktop = () => {
  ;(window as unknown as { hermesDesktop?: unknown }).hermesDesktop = {}
}

it('dismisses a Radix menu before its drawer and leaves the next Back to history', () => {
  asBrowserHost()
  stubMenuDomApis()
  const watchers = new Set<FakeCloseWatcher>()
  class FakeCloseWatcher {
    onclose: (() => void) | null = null
    destroy = () => watchers.delete(this)

    constructor() {
      watchers.add(this)
    }
  }

  const requestClose = () => {
    const [watcher] = watchers

    if (!watcher) {
      return false
    }

    act(() => {
      watcher.destroy() // A native CloseWatcher is spent before its close event fires.
      watcher.onclose?.()
    })

    return true
  }

  vi.stubGlobal('CloseWatcher', FakeCloseWatcher)
  registerPane(
    'files',
    'files',
    { collapsible: true, placement: 'right' },
    <DropdownMenu>
      <DropdownMenuTrigger>File actions</DropdownMenuTrigger>
      <DropdownMenuContent>
        <DropdownMenuItem>Rename</DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  )
  $layoutTree.set(split('row', [group(['sessions']), group(['workspace']), group(['files'])]))
  const { queryByTestId } = render(<NarrowOverlays />)
  expect(watchers.size).toBe(0)

  revealPane('files')
  fireEvent.pointerDown(screen.getByRole('button', { name: 'File actions' }), { button: 0, ctrlKey: false })
  expect(screen.getByRole('menu')).toBeTruthy()
  const [firstWatcher] = watchers

  expect(requestClose()).toBe(true)
  expect(queryByTestId('files-body')).not.toBeNull()
  expect(screen.queryByRole('menu')).toBeNull()
  expect(watchers.size).toBe(1)
  expect(watchers.has(firstWatcher)).toBe(false)

  expect(requestClose()).toBe(true)
  expect(queryByTestId('files-body')).toBeNull()
  expect(requestClose()).toBe(false)

  revealPane('sessions')
  expect(requestClose()).toBe(true)
  expect(queryByTestId('sessions-body')).toBeNull()

  revealPane('sessions')
  act(() => {
    window.dispatchEvent(new CustomEvent(PANE_TOGGLE_REVEAL_EVENT, { detail: { id: 'sessions', mode: 'close' } }))
  })
  expect(watchers.size).toBe(0)
})

it('closes the drawer on Back without answering an approval waiting behind it', () => {
  asBrowserHost()
  const watcher = { onclose: null as (() => void) | null, destroy: vi.fn() }
  vi.stubGlobal(
    'CloseWatcher',
    class {
      constructor() {
        return watcher
      }
    }
  )
  // The app's shortcut listener sees every key before the drawer does.
  const onKeyDown = (event: KeyboardEvent) => void handleApprovalKey(event)
  window.addEventListener('keydown', onKeyDown, true)
  onTestFinished(() => window.removeEventListener('keydown', onKeyDown, true))
  const deny = vi.fn()

  const { queryByTestId } = render(
    <>
      <div data-approval-stack="">
        <div data-stack-active="true">
          <button data-approval-deny="" onClick={deny}>
            Deny
          </button>
        </div>
      </div>
      <NarrowOverlays />
    </>
  )

  revealPane('sessions')
  act(() => watcher.onclose?.())
  expect(deny).not.toHaveBeenCalled()
  expect(queryByTestId('sessions-body')).toBeNull()

  // The card is live: Escape with nothing open still denies it.
  fireEvent.keyDown(window.document.body, { key: 'Escape' })
  expect(deny).toHaveBeenCalledTimes(1)
})

describe('narrow overlay in native Desktop', () => {
  // A narrow native window keeps main's overlay: no full-window backdrop, so a
  // click outside a pinned overlay reaches the app under it and the overlay
  // stays open until Escape, the toggle or the edge hover closes it.
  it('puts no outside-click backdrop over the app and keeps a pinned overlay open', () => {
    asNativeDesktop()
    // Classic's native overlay; the redesign draws a sheet with a scrim on every host (below).
    $shellChoice.set(false)
    onTestFinished(() => $shellChoice.set(null))
    declareDefaultTree(split('row', [group(['sessions', 'bots']), group(['workspace'])]))
    $narrowViewport.set(true)
    render(<NarrowOverlays />)
    revealPane('sessions')

    expect(globalThis.document.querySelector('[data-narrow-overlay-backdrop]')).toBeNull()
    expect(globalThis.document.querySelector('[data-narrow-overlay="sessions"]')).not.toBeNull()
  })

  // Closing the sessions sidebar (⌘B's setter in a narrow window) closes the
  // overlay only when it shows that pane, as on main; a zone mate it shows
  // instead (Bots) stays open.
  it('closes only the named pane, not the zone mate the overlay shows', () => {
    asNativeDesktop()
    const { queryByTestId } = render(<NarrowOverlays />)
    revealPane('bots')
    act(() =>
      window.dispatchEvent(new CustomEvent(PANE_TOGGLE_REVEAL_EVENT, { detail: { id: 'chat-sidebar', mode: 'close' } }))
    )
    expect(queryByTestId('bots-body')).toBeTruthy()

    act(() =>
      window.dispatchEvent(new CustomEvent(PANE_TOGGLE_REVEAL_EVENT, { detail: { id: 'bots', mode: 'close' } }))
    )
    expect(queryByTestId('bots-body')).toBeNull()
  })
})

describe('edge hover reveal setting', () => {
  const edgeStrip = (side: 'left' | 'right') =>
    globalThis.document.querySelector<HTMLElement>(`[data-narrow-overlay-edge="${side}"]`)
  const overlay = (paneId: string) =>
    globalThis.document.querySelector<HTMLElement>(`[data-narrow-overlay="${paneId}"]`)

  const renderWithBothEdges = () => {
    registerPane('files', 'files', { collapsible: true, placement: 'right', width: '260px' }, 'files')
    $layoutTree.set(split('row', [group(['sessions']), group(['workspace']), group(['files'])]))
    render(<NarrowOverlays />)
  }

  it('keeps the edge-hover reveal on by default for both sidebars', () => {
    renderWithBothEdges()

    expect(edgeStrip('left')).not.toBeNull()
    expect(edgeStrip('right')).not.toBeNull()

    fireEvent.mouseEnter(edgeStrip('left')!)
    expect(overlay('sessions')).not.toBeNull()

    fireEvent.mouseEnter(edgeStrip('right')!)
    expect(overlay('files')).not.toBeNull()
  })

  it('suppresses both edge strips when the setting is off and still honors explicit reveals', () => {
    setEdgeHoverReveal(false)
    renderWithBothEdges()

    expect(edgeStrip('left')).toBeNull()
    expect(edgeStrip('right')).toBeNull()
    expect(overlay('sessions')).toBeNull()

    revealPane('sessions')
    expect(overlay('sessions')).not.toBeNull()
    revealPane('files')
    expect(overlay('files')).not.toBeNull()
  })

  it('offers no edge reveal on a touchscreen in the redesign regardless of the setting', () => {
    expect(revealsOnHover(true, true, true)).toBe(false)
    expect(revealsOnHover(true, true, false)).toBe(false)
    expect(revealsOnHover(false, true, true)).toBe(true)
    expect(revealsOnHover(true, false, false)).toBe(false)
  })
})

describe('narrow overlay of a stacked zone', () => {
  it('dismisses an outside tap while preserving inside controls and cancelled gestures', () => {
    asBrowserHost()
    render(<NarrowOverlays />)
    revealPane('sessions')
    fireEvent.pointerDown(overlayTab('bots')!, { button: 0 })
    expect(overlayTab('bots')?.getAttribute('aria-selected')).toBe('true')

    const backdrop = globalThis.document.querySelector<HTMLElement>('[data-narrow-overlay-backdrop]')!
    expect(backdrop).not.toBeNull()
    fireEvent.pointerDown(backdrop, { pointerId: 1, button: 0, clientX: 300, clientY: 200 })
    fireEvent.pointerCancel(backdrop, { pointerId: 1 })
    fireEvent.pointerUp(backdrop, { pointerId: 1, button: 0, clientX: 300, clientY: 200 })
    expect(overlayTab('bots')).not.toBeNull()

    fireEvent.pointerDown(backdrop, { pointerId: 2, button: 0, clientX: 300, clientY: 200 })
    fireEvent.pointerUp(backdrop, { pointerId: 2, button: 0, clientX: 300, clientY: 200 })
    expect(globalThis.document.querySelector('[data-narrow-overlay]')).toBeNull()
    expect($narrowOverlayPaneIds.get().size).toBe(0)
  })

  it('closes the visible zone mate through the sessions sidebar alias', () => {
    asBrowserHost()
    const { queryByTestId } = render(<NarrowOverlays />)
    revealPane('bots')
    expect(queryByTestId('bots-body')).toBeTruthy()
    act(() =>
      window.dispatchEvent(new CustomEvent(PANE_TOGGLE_REVEAL_EVENT, { detail: { id: 'chat-sidebar', mode: 'close' } }))
    )
    expect(queryByTestId('bots-body')).toBeNull()
    expect($narrowOverlayPaneIds.get().size).toBe(0)
  })
  it('publishes visible zone mates and clears them when Escape closes the overlay', () => {
    const view = render(<NarrowOverlays />)
    expect($narrowOverlayPaneIds.get().size).toBe(0)
    revealPane('sessions')
    expect([...$narrowOverlayPaneIds.get()]).toEqual(expect.arrayContaining(['sessions', 'bots', 'chat-sidebar']))
    fireEvent.keyDown(window, { key: 'Escape' })
    expect($narrowOverlayPaneIds.get().size).toBe(0)
    revealPane('bots')
    view.unmount()
    expect($narrowOverlayPaneIds.get().size).toBe(0)
  })

  it('reserves the browser touch titlebar above overlay tabs', () => {
    window.document.documentElement.dataset.hermesDesktopHost = 'browser'
    // Classic's pointer band is the compact one; the redesign's 60px band already fits touch.
    $shellChoice.set(false)
    onTestFinished(() => $shellChoice.set(null))
    // The shell flip re-homes the layout; declare the zone again for the classic shell.
    declareDefaultTree(split('row', [group(['sessions', 'bots']), group(['workspace'])]))

    const overlayInset = (touch: boolean) => {
      vi.stubGlobal(
        'matchMedia',
        vi.fn().mockReturnValue({ matches: touch, addEventListener: vi.fn(), removeEventListener: vi.fn() })
      )
      $narrowViewport.set(true)
      const { container, unmount } = render(<NarrowOverlays />)
      revealPane('sessions')
      const inset = parseFloat(container.querySelector<HTMLElement>('[data-narrow-overlay]')!.style.paddingTop)
      unmount()

      return inset
    }

    // The touch titlebar is taller than the pointer one; the tabs clear it.
    expect(overlayInset(true)).toBeGreaterThan(overlayInset(false))
  })
  it('mirrors the zone tab strip so every stacked collapsible stays reachable', () => {
    const { getByTestId, queryByTestId } = render(<NarrowOverlays />)

    revealPane('sessions')

    // Both zone-mates surface as tabs; the revealed pane's body is on screen.
    expect(overlayTab('sessions')).toBeTruthy()
    expect(overlayTab('bots')).toBeTruthy()
    expect(getByTestId('sessions-body')).toBeTruthy()
    expect(queryByTestId('bots-body')).toBeNull()

    // Clicking the BOTS tab swaps the overlay to the docked pane.
    fireEvent.pointerDown(overlayTab('bots')!, { button: 0 })
    expect(getByTestId('bots-body')).toBeTruthy()
    expect(queryByTestId('sessions-body')).toBeNull()
  })

  it('focuses zone tabs without switching until keyboard activation and retains tab focus', () => {
    const { getByTestId, queryByTestId } = render(<NarrowOverlays />)
    revealPane('sessions')
    const sessions = overlayTab('sessions')!
    const bots = overlayTab('bots')!
    act(() => sessions.focus())

    expect(sessions.tabIndex).toBe(0)
    expect(bots.tabIndex).toBe(-1)
    fireEvent.keyDown(sessions, { key: 'ArrowRight' })
    expect(globalThis.document.activeElement).toBe(bots)
    expect(getByTestId('sessions-body')).toBeTruthy()
    expect(queryByTestId('bots-body')).toBeNull()
    fireEvent.keyDown(bots, { key: 'Enter' })
    expect(getByTestId('bots-body')).toBeTruthy()
    expect(queryByTestId('sessions-body')).toBeNull()
    expect(globalThis.document.activeElement).toBe(overlayTab('bots'))
  })

  it('keeps the stripless form for a zone with a single collapsible', () => {
    // Direct set: declareDefaultTree only ADOPTS into an existing tree — it
    // would keep the beforeEach zone (with bots) instead of replacing it.
    $layoutTree.set(split('row', [group(['sessions']), group(['workspace'])]))

    const { getByTestId } = render(<NarrowOverlays />)

    revealPane('sessions')

    expect(getByTestId('sessions-body')).toBeTruthy()
    expect(overlayTab('sessions')).toBeNull()
  })

  it('pads the overlay below the native window controls on macOS', () => {
    // Classic shell: the SESSIONS tab strip must stay below the 34px native traffic-light band (#110033).
    $shellChoice.set(false)
    onTestFinished(() => $shellChoice.set(null))
    declareDefaultTree(split('row', [group(['sessions', 'bots']), group(['workspace'])]))
    $narrowViewport.set(true)
    Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: {} })
    $connection.set({ windowButtonPosition: { x: 24, y: 0 } } as never)
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockReturnValue({
      bottom: 800,
      height: 800,
      left: 0,
      right: 237,
      toJSON: () => ({}),
      top: 0,
      width: 237,
      x: 0,
      y: 0
    } as DOMRect)

    render(<NarrowOverlays />)
    revealPane('sessions')

    // Controls rect = { x: 0, y: 0, width: 24 + 58, height: 34 }. The redesign's sheet starts under
    // its whole 60px band (where Electron seats the lights), past the controls' overlap.
    const overlay = globalThis.document.querySelector<HTMLElement>('[data-narrow-overlay="sessions"]')
    expect(parseFloat(overlay!.style.paddingTop)).toBeGreaterThanOrEqual(34)
    // The reserved band stays a window-drag target, as in a docked TreeGroup.
    const dragSpacer = overlay?.querySelector<HTMLElement>('[aria-hidden="true"]')
    expect(dragSpacer).not.toBeNull()
    expect(dragSpacer?.style.height).toBe('34px')
  })

  it('honors the user drag width, not the declared width, when the zone collapsed', () => {
    // The sash writes a widthOverride per shown pane of the zone; the overlay
    // must size from the same resolution the docked zone uses (fixedTrackSize
    // = declared max() refined by overrides), not from data.width alone.
    // jsdom's CSSOM drops the min() wrapper from style.width, so the rendered
    // width is unobservable here — assert the overlay's own resolution
    // (narrowOverlayWidth, the pure helper the component styles from) against
    // the live tree + store the mounted overlay saw.
    setPaneWidthOverride('sessions', 170)
    setPaneWidthOverride('bots', 170)

    const { container } = render(<NarrowOverlays />)

    revealPane('bots')

    const overlay = container.querySelector<HTMLElement>('[data-narrow-overlay]')
    expect(overlay).toBeTruthy()

    const tree = $layoutTree.get()!
    const bots = registry.getArea('panes').find(p => p.id === 'bots')!

    const width = narrowOverlayWidth(
      {
        paneFor: id => registry.getArea('panes').find(p => p.id === id),
        paneGone: () => false,
        overrides: $paneStates.get()
      },
      tree,
      bots
    )

    // The user dragged the zone to 170px; the declared 260px must lose.
    expect(width).toBe('170px')
    expect(width).not.toBe('260px')

    // And the seamless fallback: without a tree the declared width still
    // sizes the overlay.
    expect(narrowOverlayWidth({ paneFor: () => undefined, paneGone: () => false, overrides: {} }, null, bots)).toBe(
      '260px'
    )
  })
})

describe('narrow overlay in the redesign', () => {
  // Below wide the redesign shows the chat sidebar as a sheet: a scrim a tap dismisses, on native
  // Desktop too, the panel starting under the band, sized by its sheet token.
  it('is a sheet with a dismissing scrim on every host', () => {
    asNativeDesktop()
    render(<NarrowOverlays />)
    revealPane('sessions')

    const sheet = globalThis.document.querySelector<HTMLElement>('[data-narrow-overlay="sessions"]')
    expect(sheet?.dataset.narrowOverlaySide).toBe('left')
    expect(sheet?.style.width).toBe('var(--portal-sheet-panel-width)')
    expect(sheet?.style.paddingTop).toBe('6px')
    const scrim = globalThis.document.querySelector<HTMLElement>('[data-narrow-overlay-backdrop]')
    expect(scrim).not.toBeNull()
    fireEvent.pointerDown(scrim!, { button: 0, pointerId: 1 })
    fireEvent.pointerUp(scrim!, { button: 0, pointerId: 1 })
    expect(globalThis.document.querySelector('[data-narrow-overlay]')).toBeNull()
  })

  it('keeps a plugin pane’s declared width in its sheet, within the room a sheet may take', () => {
    registerPane('plugin:notes', 'Notes', { collapsible: true, placement: 'left', width: '420px' }, 'notes')
    $layoutTree.set(split('row', [group(['sessions']), group(['plugin:notes']), group(['workspace'])]))
    render(<NarrowOverlays />)

    revealPane('plugin:notes')
    expect(globalThis.document.querySelector<HTMLElement>('[data-narrow-overlay="plugin:notes"]')?.style.width).toBe(
      'min(420px, var(--portal-sheet-panel-max-width))'
    )

    revealPane('sessions')
    expect(globalThis.document.querySelector<HTMLElement>('[data-narrow-overlay="sessions"]')?.style.width).toBe(
      'var(--portal-sheet-panel-width)'
    )
  })

  it('closes on Escape and on an explicit close', () => {
    render(<NarrowOverlays />)
    revealPane('sessions')
    fireEvent.keyDown(window, { key: 'Escape' })
    expect(globalThis.document.querySelector('[data-narrow-overlay]')).toBeNull()

    revealPane('sessions')
    act(() => {
      window.dispatchEvent(new CustomEvent(PANE_TOGGLE_REVEAL_EVENT, { detail: { id: 'chat-sidebar', mode: 'close' } }))
    })
    expect(globalThis.document.querySelector('[data-narrow-overlay]')).toBeNull()
  })
})

// The drawer is the only way to reach the session list on a narrow viewport,
// so it must get out of the way once a chat is chosen — including the case the
// review called out: the chosen chat is already on screen (a tile, or main), so
// $activeSessionId never changes even though the person did open a session.
describe('narrow overlay and an explicit session open', () => {
  beforeEach(() => {
    _resetUserSessionOpenForTests()
  })

  afterEach(() => {
    _resetUserSessionOpenForTests()
  })

  it('still opens normally after a dismissal', () => {
    asNativeDesktop()
    const { queryByTestId } = render(<NarrowOverlays />)

    revealPane('sessions')
    act(() => noteUserSessionOpen())
    expect(queryByTestId('sessions-body')).toBeNull()

    revealPane('sessions')
    expect(queryByTestId('sessions-body')).toBeTruthy()
  })

  it('leaves a pinned Classic overlay open on session open while dismissing the Portal drawer', () => {
    asNativeDesktop()
    $shellChoice.set(false)
    onTestFinished(() => $shellChoice.set(null))
    declareDefaultTree(split('row', [group(['sessions', 'bots']), group(['workspace'])]))
    $narrowViewport.set(true)
    const { queryByTestId } = render(<NarrowOverlays />)

    revealPane('sessions')
    expect(queryByTestId('sessions-body')).toBeTruthy()

    act(() => noteUserSessionOpen())
    expect(queryByTestId('sessions-body')).toBeTruthy()
  })

  it('does not dismiss an already-revealed drawer when subscribing after a prior session open', () => {
    asNativeDesktop()
    noteUserSessionOpen()
    $shellChoice.set(false)
    onTestFinished(() => $shellChoice.set(null))
    declareDefaultTree(split('row', [group(['sessions', 'bots']), group(['workspace'])]))
    $narrowViewport.set(true)
    const { queryByTestId } = render(<NarrowOverlays />)

    // Reveal while Classic is active, then switch to Portal so the Portal listener effect subscribes
    // while `reveal` is already non-null and `$userSessionOpenRevision` is already > launch.
    revealPane('sessions')
    expect(queryByTestId('sessions-body')).toBeTruthy()

    act(() => {
      $shellChoice.set(true)
      $narrowViewport.set(true)
      $layoutTree.set(split('row', [group(['sessions', 'bots']), group(['workspace'])]))
    })

    expect(queryByTestId('sessions-body')).toBeTruthy()
  })
})

// A revealed sheet spans the full viewport height, including the top-right corner the Windows/
// Linux renderer-drawn - □ × cluster occupies. That cluster is a live DOM target: a drag spacer
// here would make the OS swallow its hover/press before the page ever sees it.
describe('narrow overlay window-controls drag spacer', () => {
  const VIEWPORT = { bottom: 768, height: 768, left: 0, right: 1024, top: 0, width: 1024, x: 0, y: 0 } as DOMRect

  function revealWithSpacer() {
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(() => VIEWPORT)
    render(<NarrowOverlays />)
    revealPane('sessions')

    return globalThis.document.querySelector<HTMLElement>('[data-narrow-overlay="sessions"]')!
  }

  it('keeps the renderer-drawn cluster free of a drag spacer', () => {
    asNativeDesktop()
    $connection.set({
      customWindowControls: true,
      isFullscreen: false,
      nativeChrome: { end: 144, start: 0, top: 34 },
      nativeOverlayWidth: 144,
      windowButtonPosition: null
    } as unknown as HermesConnection)

    const overlay = revealWithSpacer()

    expect(overlay.querySelector('[data-window-controls-drag]')).toBeNull()
  })

  it('keeps the drag spacer under native macOS traffic lights', () => {
    asNativeDesktop()
    $connection.set({
      customWindowControls: false,
      isFullscreen: false,
      nativeChrome: null,
      nativeOverlayWidth: 0,
      windowButtonPosition: { x: 11, y: 23 }
    } as unknown as HermesConnection)

    const overlay = revealWithSpacer()

    expect(overlay.querySelector('[data-window-controls-drag]')).not.toBeNull()
  })
})
