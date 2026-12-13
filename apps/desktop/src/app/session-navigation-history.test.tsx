import { act, cleanup, render, waitFor } from '@testing-library/react'
import { HashRouter, type NavigateFunction, useLocation, useNavigate } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $selectedStoredSessionId } from '@/store/session'
import type * as SessionStates from '@/store/session-states'
import type * as WindowsModule from '@/store/windows'

import { openSession } from './open-session'
import { useSessionHistoryReplay } from './shell/session-history'

const focusOpenSession = vi.hoisted(() => vi.fn<(id: string, scope?: unknown) => 'main' | 'tile' | null>())
const openSessionTile = vi.hoisted(() => vi.fn())
const reuseBlankDraftTile = vi.hoisted(() => vi.fn(() => false))
const frontMainIfSelected = vi.hoisted(() => vi.fn(() => false))

vi.mock('@/store/session-owner-open', () => ({ canOpenSessionOwner: () => true }))
vi.mock('@/store/windows', async importOriginal => ({
  ...(await importOriginal<typeof WindowsModule>()),
  canOpenSessionWindow: () => false,
  openSessionInNewWindow: vi.fn()
}))
vi.mock('@/store/session-states', async importOriginal => ({
  ...(await importOriginal<typeof SessionStates>()),
  focusedSessionNeedsRoute: (focused: 'main' | 'tile' | null, workspaceIsPage: boolean) =>
    !focused || (focused === 'main' && workspaceIsPage),
  focusedSessionWorkspaceScope: () => ({ workspaceMode: 'sessions' }),
  focusOpenSession: (id: string, scope?: unknown) => focusOpenSession(id, scope),
  frontMainIfSelected: () => frontMainIfSelected(),
  openSessionTile: (...args: unknown[]) => openSessionTile(...args),
  reuseBlankDraftTile: (...args: unknown[]) => reuseBlankDraftTile(...args),
  setSessionTileWorkspaceScope: vi.fn()
}))

let navigateRef: NavigateFunction | null = null
let pathname = ''

function Harness() {
  const navigate = useNavigate()
  const location = useLocation()
  navigateRef = navigate
  pathname = location.pathname
  useSessionHistoryReplay(navigate)

  return null
}

function open(id: string, intent: 'in-place' | 'tab' = 'in-place') {
  act(() => openSession(id, navigateRef as NavigateFunction, intent, { workspaceMode: 'sessions' }))
}

beforeEach(() => {
  focusOpenSession.mockReset()
  openSessionTile.mockReset()
  reuseBlankDraftTile.mockReset()
  reuseBlankDraftTile.mockReturnValue(false)
  frontMainIfSelected.mockReset()
  frontMainIfSelected.mockReturnValue(false)
  $selectedStoredSessionId.set(null)
  // A known base entry so this test's pushes are walked relative to it.
  window.history.pushState(null, '', '/')
})

afterEach(cleanup)

describe('session navigation history', () => {
  it('records A -> B -> C and steps C -> B -> A, then forward A -> B -> C', async () => {
    render(<HashRouter><Harness /></HashRouter>)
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
    render(<HashRouter><Harness /></HashRouter>)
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

  it('does not append a duplicate entry when the chat is opened again', async () => {
    render(<HashRouter><Harness /></HashRouter>)
    focusOpenSession.mockReturnValue(null)

    open('A')
    await waitFor(() => expect(pathname).toBe('/A'))
    focusOpenSession.mockReturnValue('tile')

    open('B', 'tab')
    const length = window.history.length
    open('B', 'tab')

    expect(window.history.length).toBe(length)
  })

  it('does not touch history when the window opens', () => {
    const before = window.history.length

    render(<HashRouter><Harness /></HashRouter>)

    expect(window.history.length).toBe(before)
    expect(focusOpenSession).not.toHaveBeenCalled()
  })
})
