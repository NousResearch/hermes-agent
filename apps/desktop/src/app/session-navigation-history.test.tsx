import { act, cleanup, render, waitFor } from '@testing-library/react'
import { HashRouter, type NavigateFunction, useLocation, useNavigate } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { group } from '@/components/pane-shell/tree/model'
import { $layoutTree, noteActiveTreeGroup } from '@/components/pane-shell/tree/store'
import { $selectedStoredSessionId } from '@/store/session'
import type * as SessionStates from '@/store/session-states'
import type * as WindowsModule from '@/store/windows'

import { openSession } from './open-session'
import { $workspaceIsPage, ARTIFACTS_ROUTE } from './routes'
import { SESSION_VISIT_STATE_KEY, useSessionHistoryReplay } from './shell/session-history'

const focusOpenSession = vi.hoisted(() => vi.fn<(id: string, scope?: unknown) => 'main' | 'tile' | null>())
const openSessionTile = vi.hoisted(() => vi.fn<(id: string) => void>())
const reuseBlankDraftTile = vi.hoisted(() => vi.fn<(id: string) => boolean>(() => false))
const frontMainIfSelected = vi.hoisted(() => vi.fn<() => boolean>(() => false))
const markSelectionRestoreSpy = vi.hoisted(() => vi.fn((_forSessionId?: string) => undefined))

vi.mock('@/store/session-owner-open', () => ({ canOpenSessionOwner: () => true }))
vi.mock('@/store/windows', async importOriginal => ({
  ...(await importOriginal<typeof WindowsModule>()),
  canOpenSessionWindow: () => false,
  openSessionInNewWindow: vi.fn()
}))
vi.mock('@/store/session-states', async importOriginal => {
  const actual = await importOriginal<typeof SessionStates>()

  return {
    ...actual,
    focusedSessionNeedsRoute: (focused: 'main' | 'tile' | null, workspaceIsPage: boolean) =>
      !focused || (focused === 'main' && workspaceIsPage),
    focusedSessionWorkspaceScope: () => ({ workspaceMode: 'sessions' }),
    focusOpenSession: (id: string, scope?: unknown) => focusOpenSession(id, scope),
    frontMainIfSelected: () => frontMainIfSelected(),
    markSelectionRestore: (forSessionId?: string) => {
      markSelectionRestoreSpy(forSessionId)
      actual.markSelectionRestore(forSessionId)
    },
    openSessionTile: (id: string) => openSessionTile(id),
    reuseBlankDraftTile: (id: string) => reuseBlankDraftTile(id),
    setSessionTileWorkspaceScope: vi.fn(() => true)
  }
})

let navigateRef: NavigateFunction | null = null
let pathname = ''

const tilePane = (id: string) => `session-tile:${id}`

const activePane = () => {
  const tree = $layoutTree.get()

  return tree?.type === 'group' ? tree.active : null
}

function Harness() {
  const navigate = useNavigate()
  const location = useLocation()
  navigateRef = navigate
  pathname = location.pathname
  useSessionHistoryReplay(navigate)

  return null
}

function open(
  id: string,
  intent: 'in-place' | 'tab' = 'in-place',
  navigate: NavigateFunction | (() => undefined) = navigateRef as NavigateFunction
) {
  act(() => openSession(id, navigate, intent, { workspaceMode: 'sessions' }))
}

beforeEach(() => {
  focusOpenSession.mockReset()
  openSessionTile.mockReset()
  reuseBlankDraftTile.mockReset()
  reuseBlankDraftTile.mockReturnValue(false)
  frontMainIfSelected.mockReset()
  frontMainIfSelected.mockReturnValue(false)
  markSelectionRestoreSpy.mockClear()
  $selectedStoredSessionId.set(null)
  $workspaceIsPage.set(false)
  $layoutTree.set(null)
  noteActiveTreeGroup(null)
  // A known base entry so this test's pushes are walked relative to it.
  window.history.pushState(null, '', '/')
})

afterEach(() => {
  cleanup()
  $layoutTree.set(null)
  $workspaceIsPage.set(false)
})

describe('session navigation history', () => {
  it('records A -> B -> C and steps C -> B -> A, then forward A -> B -> C', async () => {
    render(
      <HashRouter>
        <Harness />
      </HashRouter>
    )
    focusOpenSession.mockReturnValue(null)

    open('A')
    await waitFor(() => expect(pathname).toBe('/A'))
    open('B')
    await waitFor(() => expect(pathname).toBe('/B'))
    open('C')
    await waitFor(() => expect(pathname).toBe('/C'))

    act(() => window.history.back())
    await waitFor(() => expect(pathname).toBe('/B'))
    act(() => window.history.back())
    await waitFor(() => expect(pathname).toBe('/A'))

    act(() => window.history.forward())
    await waitFor(() => expect(pathname).toBe('/B'))
    act(() => window.history.forward())
    await waitFor(() => expect(pathname).toBe('/C'))
  })

  it('records a tab focus as its own entry, so Back returns to the chat it was opened from', async () => {
    render(
      <HashRouter>
        <Harness />
      </HashRouter>
    )
    focusOpenSession.mockReturnValue(null)

    open('A')
    await waitFor(() => expect(pathname).toBe('/A'))
    const routeLength = window.history.length

    focusOpenSession.mockReturnValue('tile')
    open('B', 'tab')
    open('C', 'tab')

    // Both tab visits are history entries even though main stays on A.
    expect(window.history.length).toBe(routeLength + 2)
    expect(pathname).toBe('/A')

    focusOpenSession.mockClear()
    act(() => window.history.back())
    await waitFor(() => expect(focusOpenSession).toHaveBeenCalledWith('B', { workspaceMode: 'sessions' }))

    focusOpenSession.mockClear()
    act(() => window.history.forward())
    await waitFor(() => expect(focusOpenSession).toHaveBeenCalledWith('C', { workspaceMode: 'sessions' }))
  })

  it('Back from a tab visit to the main chat fronts the workspace pane', async () => {
    $layoutTree.set(group(['workspace', tilePane('X')], { active: tilePane('X'), id: 'main' }))
    noteActiveTreeGroup('main')
    render(
      <HashRouter>
        <Harness />
      </HashRouter>
    )
    focusOpenSession.mockReturnValue(null)

    open('A')
    await waitFor(() => expect(pathname).toBe('/A'))
    open('B')
    await waitFor(() => expect(pathname).toBe('/B'))

    focusOpenSession.mockReturnValue('tile')
    open('C', 'tab')

    act(() => window.history.back())
    await waitFor(() => expect(pathname).toBe('/B'))
    // The route says B (main) and C's tab still has focus: front the chat the entry names.
    await waitFor(() => expect(activePane()).toBe('workspace'))

    act(() => window.history.back())
    await waitFor(() => expect(pathname).toBe('/A'))
  })

  it('replays the same tab visit again after Back -> Forward -> Back', async () => {
    render(
      <HashRouter>
        <Harness />
      </HashRouter>
    )
    focusOpenSession.mockReturnValue(null)

    open('A')
    await waitFor(() => expect(pathname).toBe('/A'))

    focusOpenSession.mockReturnValue('tile')
    open('B', 'tab')

    act(() => window.history.back())
    await waitFor(() => expect(window.history.state?.usr?.[SESSION_VISIT_STATE_KEY]).toBeUndefined())

    focusOpenSession.mockClear()
    act(() => window.history.forward())
    await waitFor(() => expect(focusOpenSession).toHaveBeenCalledWith('B', { workspaceMode: 'sessions' }))

    act(() => window.history.back())
    await waitFor(() => expect(window.history.state?.usr?.[SESSION_VISIT_STATE_KEY]).toBeUndefined())

    focusOpenSession.mockClear()
    act(() => window.history.forward())
    await waitFor(() => expect(focusOpenSession).toHaveBeenCalledWith('B', { workspaceMode: 'sessions' }))
  })

  it('replays a tab over the stale page flag the earlier entry left behind', async () => {
    render(
      <HashRouter>
        <Harness />
      </HashRouter>
    )
    focusOpenSession.mockReturnValue(null)

    open('A')
    await waitFor(() => expect(pathname).toBe('/A'))

    focusOpenSession.mockReturnValue('tile')
    open('B', 'tab')

    act(() => void navigateRef?.(ARTIFACTS_ROUTE))
    await waitFor(() => expect(pathname).toBe(ARTIFACTS_ROUTE))

    // The wiring publishes the page mirror AFTER the replay effect; mimic that lag.
    $workspaceIsPage.set(true)
    focusOpenSession.mockClear()

    act(() => window.history.back())
    await waitFor(() => expect(pathname).toBe('/A'))
    await waitFor(() => expect(focusOpenSession).toHaveBeenCalledWith('B', { workspaceMode: 'sessions' }))
  })

  it('keeps focus on the replayed tab when the route resume re-attaches main', async () => {
    render(
      <HashRouter>
        <Harness />
      </HashRouter>
    )
    focusOpenSession.mockReturnValue(null)

    open('A')
    await waitFor(() => expect(pathname).toBe('/A'))

    focusOpenSession.mockReturnValue('tile')
    open('B', 'tab')

    focusOpenSession.mockReturnValue(null)
    open('C')
    await waitFor(() => expect(pathname).toBe('/C'))
    $selectedStoredSessionId.set('C')

    // The replayed tab the resume must not displace.
    $layoutTree.set(group(['workspace', tilePane('B')], { active: tilePane('B'), id: 'main' }))
    noteActiveTreeGroup('main')

    focusOpenSession.mockReturnValue('tile')
    focusOpenSession.mockClear()
    act(() => window.history.back())
    await waitFor(() => expect(pathname).toBe('/A'))
    await waitFor(() => expect(focusOpenSession).toHaveBeenCalledWith('B', { workspaceMode: 'sessions' }))
    expect(markSelectionRestoreSpy).toHaveBeenCalledWith('A')

    // useRouteResume re-attaches A now; homing must not yank focus off the replayed tab.
    act(() => $selectedStoredSessionId.set('A'))
    expect(activePane()).toBe(tilePane('B'))
  })

  it('does not leave a stale restore flag on same-route tab Back, so the next main chat still fronts', async () => {
    render(
      <HashRouter>
        <Harness />
      </HashRouter>
    )
    focusOpenSession.mockReturnValue(null)

    open('A')
    await waitFor(() => expect(pathname).toBe('/A'))
    $selectedStoredSessionId.set('A')

    focusOpenSession.mockReturnValue('tile')
    open('B', 'tab')
    open('C', 'tab')

    $layoutTree.set(group(['workspace', tilePane('B'), tilePane('C')], { active: tilePane('C'), id: 'main' }))
    noteActiveTreeGroup('main')

    focusOpenSession.mockClear()
    markSelectionRestoreSpy.mockClear()
    act(() => window.history.back())
    await waitFor(() => expect(focusOpenSession).toHaveBeenCalledWith('B', { workspaceMode: 'sessions' }))
    expect(markSelectionRestoreSpy).not.toHaveBeenCalled()

    // Opening a new main chat D now must front workspace instead of staying hidden behind tab B.
    $layoutTree.set(group(['workspace', tilePane('B'), tilePane('C')], { active: tilePane('B'), id: 'main' }))
    noteActiveTreeGroup('main')
    act(() => $selectedStoredSessionId.set('D'))
    expect(activePane()).toBe('workspace')
  })

  it('records focusing the already-loaded main chat, so Back returns to the tab', async () => {
    render(
      <HashRouter>
        <Harness />
      </HashRouter>
    )
    focusOpenSession.mockReturnValue(null)

    open('A')
    await waitFor(() => expect(pathname).toBe('/A'))
    $selectedStoredSessionId.set('A')

    focusOpenSession.mockReturnValue('tile')
    open('B', 'tab')
    const withVisit = window.history.length

    $selectedStoredSessionId.set('B')
    focusOpenSession.mockReturnValue('main')
    open('A')
    expect(window.history.length).toBe(withVisit + 1)
    expect(pathname).toBe('/A')

    focusOpenSession.mockClear()
    act(() => window.history.back())
    await waitFor(() => expect(focusOpenSession).toHaveBeenCalledWith('B', { workspaceMode: 'sessions' }))
  })

  it('records tab visits even when the caller has no router (sidebar ⌘-click)', async () => {
    render(
      <HashRouter>
        <Harness />
      </HashRouter>
    )
    focusOpenSession.mockReturnValue(null)

    open('A')
    await waitFor(() => expect(pathname).toBe('/A'))
    const before = window.history.length

    focusOpenSession.mockReturnValue('tile')
    open('B', 'tab', () => undefined)
    open('C', 'tab', () => undefined)

    expect(window.history.length).toBe(before + 2)

    focusOpenSession.mockClear()
    act(() => window.history.back())
    await waitFor(() => expect(focusOpenSession).toHaveBeenCalledWith('B', { workspaceMode: 'sessions' }))
  })

  it('does not replay the visit an initial mount (⌘R) already carries', async () => {
    window.history.replaceState(
      {
        usr: { [SESSION_VISIT_STATE_KEY]: { sessionId: 'B', scope: { workspaceMode: 'sessions' } } }
      },
      '',
      '/#/A'
    )

    render(
      <HashRouter>
        <Harness />
      </HashRouter>
    )

    await waitFor(() => expect(pathname).toBe('/A'))
    expect(focusOpenSession).not.toHaveBeenCalled()
  })

  it('does not append a duplicate entry when the chat is opened again', async () => {
    render(
      <HashRouter>
        <Harness />
      </HashRouter>
    )
    focusOpenSession.mockReturnValue(null)

    open('A')
    await waitFor(() => expect(pathname).toBe('/A'))
    focusOpenSession.mockReturnValue('tile')

    open('B', 'tab')
    const length = window.history.length
    open('B', 'tab')

    expect(window.history.length).toBe(length)
  })
})
