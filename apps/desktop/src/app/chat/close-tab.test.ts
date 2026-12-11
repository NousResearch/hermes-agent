// @vitest-environment jsdom
import { atom } from 'nanostores'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const closeFocusedSessionTab = vi.fn(() => false)
const closeFocusedToolTab = vi.fn(() => false)
const nextSessionTileForWorkspace = vi.fn<() => null | string>(() => null)
const closeSessionTile = vi.fn()
const requestFreshSession = vi.fn()
const { runtimeSessionOwner, sessionTilesAtom, setStripTabHidden, layoutTreeAtom } = await vi.hoisted(async () => {
  const { atom: createAtom } = await import('nanostores')

  return {
    runtimeSessionOwner: vi.fn<(sessionId?: null | string) => unknown>(() => undefined),
    setStripTabHidden: vi.fn((_paneId: string, _hidden: boolean) => true),
    layoutTreeAtom: createAtom<unknown>(null),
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

vi.mock('@/components/pane-shell/tree/store', () => ({
  // preview.ts stamps explicit opens against the focused tree group.
  $activeTreeGroup: atom(null),
  $collapsedTreeSides: atom(new Set()),
  $hiddenTreePanes: atom(new Set()),
  $layoutTree: layoutTreeAtom,
  $narrowViewport: atom(false),
  closeFocusedSessionTab: () => closeFocusedSessionTab(),
  closeFocusedToolTab: () => closeFocusedToolTab(),
  setStripTabHidden: (paneId: string, hidden: boolean) => setStripTabHidden(paneId, hidden),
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

import { $previewTabs, closeRightRail, openPreview, type PreviewTarget } from '@/store/preview'
import { $activeSessionId, $selectedStoredSessionId } from '@/store/session'

import { promoteSessionToMain } from '../open-session'
import { $workspaceIsPage } from '../routes'

import { closeActiveTab, closeWorkspaceTab } from './close-tab'

function fileTarget(path: string): PreviewTarget {
  return {
    kind: 'file',
    label: path,
    path,
    previewKind: 'text',
    source: path,
    url: `file://${path}`
  }
}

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
  closeFocusedSessionTab.mockReturnValue(false)
  closeFocusedToolTab.mockReturnValue(false)
  nextSessionTileForWorkspace.mockReturnValue(null)
  sessionTilesAtom.set([])
  layoutTreeAtom.set(null)
  runtimeSessionOwner.mockReturnValue(undefined)
  vi.clearAllMocks()
})

afterEach(() => {
  vi.unstubAllGlobals()
  closeRightRail()
  window.localStorage.clear()
})

describe('closeActiveTab', () => {
  // Preview tabs are layout-tree panes now, so ⌘W reaches them through the
  // focused-zone rungs (closeFocusedSessionTab / closeFocusedToolTab → the
  // pane's registered closer) rather than a rail-shaped special case. Open
  // previews must therefore NOT claim the key on their own.
  it('leaves ⌘W to the zone rungs even with previews open', () => {
    openPreview(fileTarget('/work/notes.md'))
    closeFocusedToolTab.mockReturnValue(true)

    expect($previewTabs.get()).toHaveLength(1)
    expect(closeActiveTab()).toBe(true)
    // The zone closed its own tab; the rail store was never consulted.
    expect($previewTabs.get()).toHaveLength(1)
  })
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

  it('dismisses a blank main when another chat tab is open instead of promoting it', () => {
    sessionTilesAtom.set([{ storedSessionId: 'stored-b' }])
    // A promotion candidate exists; a blank close must not consume it.
    nextSessionTileForWorkspace.mockReturnValue('stored-b')
    const load = vi.fn()

    expect(closeWorkspaceTab(load)).toBe(true)
    expect(setStripTabHidden).toHaveBeenCalledWith('workspace', true)
    expect(closeSessionTile).not.toHaveBeenCalled()
    expect(load).not.toHaveBeenCalled()
    expect(requestFreshSession).not.toHaveBeenCalled()
  })

  it('dismisses a background workspace tab without consuming the active tile', () => {
    // The workspace tab sits in grp-main behind the tile the user is reading,
    // so the global active session is a real chat — this is the case where
    // keying blankness on the global selection kept the empty tab alive.
    layoutTreeAtom.set({
      children: [
        { active: 'session-tile:stored-b', panes: ['workspace', 'session-tile:stored-b'], type: 'group' }
      ],
      type: 'split'
    })
    loadedMainOnly()
    sessionTilesAtom.set([{ storedSessionId: 'stored-b' }])
    nextSessionTileForWorkspace.mockReturnValue('stored-b')
    const load = vi.fn()

    expect(closeWorkspaceTab(load)).toBe(true)
    expect(setStripTabHidden).toHaveBeenCalledWith('workspace', true)
    expect(closeSessionTile).not.toHaveBeenCalled()
    expect(load).not.toHaveBeenCalled()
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

  it('a focused tool panel (terminal / logs) claims ⌘W before main empties', () => {
    loadedMainOnly()
    closeFocusedToolTab.mockReturnValue(true)

    expect(closeActiveTab(vi.fn())).toBe(true)
    // The logs/terminal tab closed — main keeps its loaded chat.
    expect(requestFreshSession).not.toHaveBeenCalled()
  })
})
