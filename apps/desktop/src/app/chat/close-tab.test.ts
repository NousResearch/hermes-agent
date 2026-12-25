// @vitest-environment jsdom
import { atom } from 'nanostores'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const closeFocusedTreeTab = vi.fn(() => false)
const togglePaneReveal = vi.fn()
const nextSessionTileForWorkspace = vi.fn<() => null | string>(() => null)
const closeSessionTile = vi.fn()
const requestFreshSession = vi.fn()
const { runtimeSessionOwner, sessionTilesAtom } = await vi.hoisted(async () => {
  const { atom: createAtom } = await import('nanostores')

  return {
    runtimeSessionOwner: vi.fn<(sessionId?: null | string) => unknown>(() => undefined),
    sessionTilesAtom: createAtom<
      Array<{
        ownerProfile?: string
        ownerRoute?: { connectionId: string; profile: string }
        runtimeId?: string
        storedSessionId: string
      }>
    >([])
  }
})

const closeActiveTerminal = vi.fn()

vi.mock('@/app/right-sidebar/terminal/terminals', () => ({
  closeActiveTerminal: () => closeActiveTerminal()
}))

vi.mock('@/components/pane-shell', () => ({
  togglePaneReveal: (...args: unknown[]) => togglePaneReveal(...args)
}))

vi.mock('@/components/pane-shell/tree/close-focused-tab', () => ({
  closeFocusedTreeTab: () => closeFocusedTreeTab()
}))

vi.mock('@/components/pane-shell/tree/store', () => ({
  // preview.ts stamps explicit opens against the focused tree group.
  $activeTreeGroup: atom(null),
  $collapsedTreeSides: atom(new Set()),
  $dismissedPanes: atom(new Set()),
  $hiddenTreePanes: atom(new Set()),
  $layoutTree: atom(null),
  $narrowViewport: atom(false),
  dismissTreePane: () => {},
  isPaneVisible: () => false,
  setTreeSideCollapsed: () => {}
}))

vi.mock('@/store/session-states', () => ({
  $sessionTiles: sessionTilesAtom,
  closeSessionTile: (...args: unknown[]) => closeSessionTile(...args),
  nextSessionTileForWorkspace: () => nextSessionTileForWorkspace(),
  runtimeSessionOwner: (sessionId?: null | string) => runtimeSessionOwner(sessionId)
}))

vi.mock('@/store/profile', () => ({
  // The layout store reads the sidebar's profile scope; this suite only cares
  // about the fresh-session call.
  $showAllProfiles: atom(false),
  requestFreshSession: () => requestFreshSession(),
  setShowAllProfiles: () => {}
}))

import { $panesWithCloser, paneCloser, registerPaneCloser } from '@/components/pane-shell/tree/pane-handlers'
import { closeRightRail } from '@/store/preview'
import { $activeSessionId, $selectedStoredSessionId } from '@/store/session'

import { promoteSessionToMain } from '../open-session'
import { $workspaceIsPage } from '../routes'

import { bindWorkspaceCloser, closeActiveTab, closeWorkspaceTab } from './close-tab'

/** Main is holding a loaded chat and nothing else is stacked with it. */
function loadedMainOnly() {
  $selectedStoredSessionId.set('stored-a')
  $activeSessionId.set('runtime-a')
}

beforeEach(() => {
  vi.stubGlobal('document', { activeElement: null })
  closeRightRail()
  window.localStorage.clear()
  $selectedStoredSessionId.set(null)
  $activeSessionId.set(null)
  $workspaceIsPage.set(false)
  closeFocusedTreeTab.mockReturnValue(false)
  nextSessionTileForWorkspace.mockReturnValue(null)
  sessionTilesAtom.set([])
  runtimeSessionOwner.mockReturnValue(undefined)
  vi.clearAllMocks()
})

afterEach(() => {
  vi.unstubAllGlobals()
  closeRightRail()
  window.localStorage.clear()
})

/**
 * The main tab's own close. The workspace pane can never leave the tree, so
 * every answer here is about what FILLS it — a stacked session, or an empty
 * draft. The gesture used to dead-end whenever main was the only tab.
 */
describe('closeWorkspaceTab', () => {
  it('shifts the next stacked session into main', () => {
    loadedMainOnly()
    nextSessionTileForWorkspace.mockReturnValue('stored-b')
    const load = vi.fn()

    expect(closeWorkspaceTab(load)).toBe(true)
    expect(closeSessionTile).toHaveBeenCalledWith('stored-b')
    expect(load).toHaveBeenCalledWith('stored-b')
    // Promotion refills main — it must not ALSO blank it.
    expect(requestFreshSession).not.toHaveBeenCalled()
  })

  it('captures and forwards a promoted remote tile owner before closing the tile', () => {
    loadedMainOnly()
    const miniOwner = { connectionId: 'mini', profile: 'research' }
    sessionTilesAtom.set([{ ownerRoute: miniOwner, storedSessionId: 'stored-mini' }])
    nextSessionTileForWorkspace.mockReturnValue('stored-mini')
    const navigate = vi.fn()
    vi.unstubAllGlobals()
    window.document.documentElement.dataset.hermesDesktopHost = 'browser'
    window.history.replaceState(null, '', '/?profile=work#/stored-a')

    try {
      expect(closeWorkspaceTab((id, owner) => promoteSessionToMain(id, navigate, owner))).toBe(true)
      expect(closeSessionTile).toHaveBeenCalledWith('stored-mini')
      expect(navigate).toHaveBeenCalledWith('/stored-mini?connection=mini&profile=research')
      expect(window.location.search).toBe('')
    } finally {
      delete window.document.documentElement.dataset.hermesDesktopHost
      window.history.replaceState(null, '', '/#/')
    }
  })

  it('does not coerce a legacy profile-only tile into an explicit local route on promotion', () => {
    loadedMainOnly()
    sessionTilesAtom.set([{ ownerProfile: 'work', storedSessionId: 'stored-legacy' }])
    nextSessionTileForWorkspace.mockReturnValue('stored-legacy')
    const load = vi.fn()

    expect(closeWorkspaceTab(load)).toBe(true)
    expect(closeSessionTile).toHaveBeenCalledWith('stored-legacy')
    expect(load).toHaveBeenCalledWith('stored-legacy')
  })

  it('drops a lone loaded main to a fresh draft', () => {
    loadedMainOnly()

    expect(closeWorkspaceTab(vi.fn())).toBe(true)
    expect(requestFreshSession).toHaveBeenCalledTimes(1)
  })

  it('is a no-op on a blank draft — that IS the post-close state', () => {
    expect(closeWorkspaceTab(vi.fn())).toBe(false)
    expect(requestFreshSession).not.toHaveBeenCalled()
  })

  it('is a no-op over a full-page view, which owns no chat tab', () => {
    loadedMainOnly()
    $workspaceIsPage.set(true)

    expect(closeWorkspaceTab(vi.fn())).toBe(false)
    expect(requestFreshSession).not.toHaveBeenCalled()
  })

  it('⌘W reaches it once the terminal and zone tabs pass', () => {
    loadedMainOnly()

    expect(closeActiveTab(vi.fn())).toBe(true)
    expect(requestFreshSession).toHaveBeenCalledTimes(1)
  })

  it('a focused remote bot screen swallows ⌘W: no terminal tab, no session tab closes', async () => {
    loadedMainOnly()
    const combo = await import('@/lib/keybinds/combo')

    const spy = vi
      .spyOn(combo, 'isFocusWithin')
      .mockImplementation(selector => selector === '[data-remote-screen]' || selector === '[data-terminal]')

    try {
      expect(closeActiveTab(vi.fn())).toBe(true)
      expect(closeActiveTerminal).not.toHaveBeenCalled()
      expect(requestFreshSession).not.toHaveBeenCalled()
    } finally {
      spy.mockRestore()
    }
  })

  it('a focused right pane or tool panel claims ⌘W before main empties', () => {
    loadedMainOnly()
    closeFocusedTreeTab.mockReturnValue(true)

    expect(closeActiveTab(vi.fn())).toBe(true)
    // The focused zone tab closed — main keeps its loaded chat.
    expect(requestFreshSession).not.toHaveBeenCalled()
  })

  it('an open narrow overlay closes via $narrowOverlayPaneIds even when focus stays in chat or on body', async () => {
    loadedMainOnly()
    const { $narrowOverlayPaneIds } = await import('@/components/pane-shell/narrow-overlay-state')
    $narrowOverlayPaneIds.set(new Set(['portal-overview', 'files']))

    try {
      // Focus is still null / on body (e.g. clicking an overlay tab that calls
      // preventDefault(), clicking plain text, or focusing a keep-alive Browser
      // body mounted outside the overlay element).
      expect(closeActiveTab(vi.fn())).toBe(true)
      expect(togglePaneReveal).toHaveBeenCalledWith('portal-overview', 'close')
      expect(closeFocusedTreeTab).not.toHaveBeenCalled()
      expect(requestFreshSession).not.toHaveBeenCalled()
    } finally {
      $narrowOverlayPaneIds.set(new Set())
    }
  })

  // #163609: an edge hover reveals the sheet without moving keyboard focus, so
  // a ⌘W typed inside a DOCKED page must close that page's tab, not the sheet.
  describe('a focused <webview> guest while a narrow overlay is open', () => {
    function mountGuest(host: Record<string, string>) {
      const zone = document.createElement('div')
      Object.assign(zone.dataset, host)
      const guest = document.createElement('webview')
      guest.tabIndex = 0
      zone.append(guest)
      document.body.append(zone)
      guest.focus()
      expect(document.activeElement).toBe(guest)

      return zone
    }

    async function withOverlay(run: () => void) {
      // The suite stubs `document`; these cases need jsdom's real focus model.
      vi.unstubAllGlobals()
      const { $narrowOverlayPaneIds } = await import('@/components/pane-shell/narrow-overlay-state')
      $narrowOverlayPaneIds.set(new Set(['portal-overview']))

      try {
        run()
      } finally {
        $narrowOverlayPaneIds.set(new Set())
        document.body.replaceChildren()
      }
    }

    it('a docked guest closes its own tab, leaving the sheet open', async () => {
      loadedMainOnly()
      closeFocusedTreeTab.mockReturnValue(true)

      await withOverlay(() => {
        mountGuest({ treeGroup: 'grp-main' })

        expect(closeActiveTab(vi.fn())).toBe(true)
        expect(closeFocusedTreeTab).toHaveBeenCalledOnce()
        expect(togglePaneReveal).not.toHaveBeenCalled()
      })
    })

    it('a guest kept alive inside the sheet still closes the sheet', async () => {
      loadedMainOnly()

      await withOverlay(() => {
        mountGuest({ paneOverlay: 'true', treeGroup: 'grp-side' })

        expect(closeActiveTab(vi.fn())).toBe(true)
        expect(togglePaneReveal).toHaveBeenCalledWith('portal-overview', 'close')
        expect(closeFocusedTreeTab).not.toHaveBeenCalled()
      })
    })

    it('a guest under the sheet chrome itself still closes the sheet', async () => {
      loadedMainOnly()

      await withOverlay(() => {
        mountGuest({ narrowOverlay: 'portal-overview' })

        expect(closeActiveTab(vi.fn())).toBe(true)
        expect(togglePaneReveal).toHaveBeenCalledWith('portal-overview', 'close')
        expect(closeFocusedTreeTab).not.toHaveBeenCalled()
      })
    })
  })

  it('a focused terminal still owns ⌘W even when a narrow overlay is open', async () => {
    loadedMainOnly()
    const { $narrowOverlayPaneIds } = await import('@/components/pane-shell/narrow-overlay-state')
    $narrowOverlayPaneIds.set(new Set(['portal-overview']))
    vi.stubGlobal('document', {
      activeElement: {
        closest: (selector: string) => (selector === '[data-terminal]' ? {} : null)
      }
    })

    try {
      expect(closeActiveTab(vi.fn())).toBe(true)
      expect(closeActiveTerminal).toHaveBeenCalledOnce()
      expect(togglePaneReveal).not.toHaveBeenCalled()
    } finally {
      $narrowOverlayPaneIds.set(new Set())
    }
  })
})

/**
 * The close verb's registration. The strip shows a ✕ (and honors middle-click)
 * only for panes with a registered closer, so a blank draft must have none:
 * there is nothing to close, and the untitled placeholder must not offer a
 * dead ✕. Occupancy is live, not read once at mount.
 */
describe('bindWorkspaceCloser', () => {
  beforeEach(() => {
    registerPaneCloser('workspace')
  })

  afterEach(() => {
    registerPaneCloser('workspace')
  })

  it('offers no closer while main is a blank draft', () => {
    const unbind = bindWorkspaceCloser()

    expect(paneCloser('workspace')).toBeUndefined()
    expect($panesWithCloser.get().has('workspace')).toBe(false)
    unbind()
  })

  it('registers a closer once a session is selected and drops it when main empties', () => {
    const unbind = bindWorkspaceCloser()

    $selectedStoredSessionId.set('stored-a')
    expect(typeof paneCloser('workspace')).toBe('function')
    expect($panesWithCloser.get().has('workspace')).toBe(true)
    // The registered closer routes through the same close as ⌘W.
    paneCloser('workspace')!()
    expect(requestFreshSession).toHaveBeenCalledTimes(1)

    $selectedStoredSessionId.set(null)
    expect(paneCloser('workspace')).toBeUndefined()
    expect($panesWithCloser.get().has('workspace')).toBe(false)
    unbind()
  })

  it('also treats a runtime-only active session as occupied', () => {
    const unbind = bindWorkspaceCloser()

    $activeSessionId.set('runtime-a')
    expect(typeof paneCloser('workspace')).toBe('function')

    $activeSessionId.set(null)
    expect(paneCloser('workspace')).toBeUndefined()
    unbind()
  })

  it('unbinding stops syncing and clears the closer', () => {
    const unbind = bindWorkspaceCloser()
    $selectedStoredSessionId.set('stored-a')
    expect(typeof paneCloser('workspace')).toBe('function')

    unbind()
    expect(paneCloser('workspace')).toBeUndefined()

    $selectedStoredSessionId.set('stored-b')
    expect(paneCloser('workspace')).toBeUndefined()
  })
})
