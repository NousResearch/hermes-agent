// @vitest-environment jsdom
import { act, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { syncArchivedOwnerRow } from '@/store/archived-owner-rows'
import { $projectTree } from '@/store/projects'
import {
  $messagingSessions,
  $selectedStoredSessionId,
  $sessions,
  _resetSessionOwnerHintsForTests,
  setSessionOwnerHint,
  setUnlistedSessionOwnerRows
} from '@/store/session'
import { $sessionTiles, type SessionTile, type SessionTileDelegate, setSessionTileDelegate } from '@/store/session-states'
import type { SessionInfo } from '@/types/hermes'

import { useSessionTabActions } from './session-tile'

const row = (over: Partial<SessionInfo>): SessionInfo => over as SessionInfo

const tab = (storedSessionId: string) => ({ storedSessionId, tabPaneId: `session-tile:${storedSessionId}` })

// The tab's context menu must carry the owner of its session, exactly like a
// sidebar row does. Without it the "Move to project" submenu resolves projects
// against the ambient (local) connection and lists none for a remote session.
describe('useSessionTabActions owner route', () => {
  beforeEach(() => {
    _resetSessionOwnerHintsForTests()
    $sessions.set([])
    $sessionTiles.set([])
  })

  afterEach(() => {
    $sessions.set([])
    $sessionTiles.set([])
  })

  it("carries the listed row's (connection, profile) for a remote session", () => {
    $sessions.set([row({ connection_id: 'remote-b', id: 's1', profile: 'research' })])

    const { result } = renderHook(() => useSessionTabActions(tab('s1')))

    expect(result.current.ownerRoute).toEqual({ connectionId: 'remote-b', profile: 'research' })
    expect(result.current.profile).toBe('research')
  })

  it('prefers the tile’s own explicit route over the row tag', () => {
    $sessions.set([row({ connection_id: 'other-box', id: 's1', profile: 'default' })])
    $sessionTiles.set([
      {
        ownerRoute: { connectionId: 'remote-b', profile: 'research', targetProfile: 'ceo' },
        storedSessionId: 's1'
      } as SessionTile
    ])

    const { result } = renderHook(() => useSessionTabActions(tab('s1')))

    expect(result.current.ownerRoute).toEqual({ connectionId: 'remote-b', profile: 'research', targetProfile: 'ceo' })
  })

  it('leaves an untagged local session unrouted so it stays on the ambient backend', () => {
    $sessions.set([row({ id: 's1', profile: 'default' })])

    const { result } = renderHook(() => useSessionTabActions(tab('s1')))

    expect(result.current.ownerRoute).toBeUndefined()
  })

  it('picks up the owner of a row that arrives after mount in a secondary list', () => {
    const { result } = renderHook(() => useSessionTabActions(tab('s1')))

    expect(result.current.ownerRoute).toBeUndefined()

    act(() => {
      $messagingSessions.set([row({ connection_id: 'remote-b', id: 's1', profile: 'research' })])
    })

    expect(result.current.ownerRoute).toEqual({ connectionId: 'remote-b', profile: 'research' })
    act(() => $messagingSessions.set([]))
  })

  it('resolves the owner of a row that only exists in the project tree', () => {
    $projectTree.set([
      {
        previewSessions: [row({ connection_id: 'remote-b', id: 'tree-only', profile: 'research' })],
        repos: []
      } as never
    ])

    const { result } = renderHook(() => useSessionTabActions(tab('tree-only')))

    expect(result.current.ownerRoute).toEqual({ connectionId: 'remote-b', profile: 'research' })
    $projectTree.set([])
  })
})

it("an archived chat's tab hands its row to the archive verb, which restores it (#172436)", () => {
  const archived = row({ archived: true, id: 's1', profile: 'default', title: 'Old invoices' })
  const archiveSession = vi.fn(async () => undefined)
  setSessionTileDelegate({ archiveSession } as unknown as SessionTileDelegate)
  $sessions.set([])
  setUnlistedSessionOwnerRows(() => [archived])

  const { result } = renderHook(() => useSessionTabActions(tab('s1')))

  expect(result.current).toMatchObject({ archived: true, title: 'Old invoices' })
  result.current.onArchive?.()
  expect(archiveSession).toHaveBeenCalledWith('s1', archived)
  act(() => setUnlistedSessionOwnerRows(() => []))
})

describe('tab actions after the chat changed elsewhere or on a copied profile', () => {
  const archiveSession = vi.fn(async () => undefined)
  const deleteSession = vi.fn(async () => undefined)
  const studio = { connectionId: 'studio', profile: 'default' }

  beforeEach(() => {
    archiveSession.mockClear()
    deleteSession.mockClear()
    setSessionTileDelegate({ archiveSession, deleteSession } as unknown as SessionTileDelegate)
    _resetSessionOwnerHintsForTests()
  })

  afterEach(() => {
    act(() => {
      $sessions.set([])
      $sessionTiles.set([])
      $selectedStoredSessionId.set(null)
      setUnlistedSessionOwnerRows(() => [])
    })
  })

  it('sends the verb it shows when another window archives, then restores, the open chat', () => {
    const live = row({ archived: false, connection_id: 'studio', id: 's1', profile: 'default' })
    $sessions.set([live])
    $sessionTiles.set([{ ownerRoute: studio, storedSessionId: 's1' } as SessionTile])
    const { result } = renderHook(() => useSessionTabActions(tab('s1')))

    act(() => {
      syncArchivedOwnerRow({ ...live, archived: true })
      $sessions.set([])
    })

    expect(result.current.archived).toBe(true)
    result.current.onArchive?.()
    expect(archiveSession).toHaveBeenLastCalledWith('s1', { ...live, archived: true })

    act(() => {
      syncArchivedOwnerRow(live)
      $sessions.set([live])
    })

    expect(result.current.archived).toBe(false)
    result.current.onArchive?.()
    expect(archiveSession).toHaveBeenLastCalledWith('s1', live)
  })

  it.each(['main', 'tile'])('acts only on its own machine when both hold the same chat id (%s tab)', surface => {
    const laptop = row({ archived: false, id: 's1', profile: 'default', title: 'Laptop copy' })
    const own = row({ archived: false, connection_id: 'studio', id: 's1', profile: 'default', title: 'Studio copy' })

    if (surface === 'main') {
      $selectedStoredSessionId.set('s1')
      setSessionOwnerHint('s1', studio)
    } else {
      $sessionTiles.set([{ ownerRoute: studio, storedSessionId: 's1' } as SessionTile])
    }

    $sessions.set([laptop, own])
    const target = surface === 'main' ? { storedSessionId: 's1', tabPaneId: 'workspace' } : tab('s1')
    const { result } = renderHook(() => useSessionTabActions(target))

    // Both copies listed: Move to project reads `ownerRoute`, the rest act on the row.
    expect(result.current).toMatchObject({ archived: false, ownerRoute: studio, title: 'Studio copy' })
    result.current.onArchive?.()
    expect(archiveSession).toHaveBeenLastCalledWith('s1', own)
    void result.current.onDelete?.()
    expect(deleteSession).toHaveBeenLastCalledWith('s1', own)

    // Its own copy archived, the other one still listed.
    act(() => {
      setUnlistedSessionOwnerRows(() => [{ ...own, archived: true }])
      $sessions.set([laptop])
    })

    expect(result.current).toMatchObject({ archived: true, ownerRoute: studio, title: 'Studio copy' })
    result.current.onArchive?.()
    expect(archiveSession).toHaveBeenLastCalledWith('s1', { ...own, archived: true })
  })

  it('offers no action when nothing says which of two copies the tab shows', () => {
    $selectedStoredSessionId.set('s1')
    $sessions.set([row({ id: 's1', profile: 'default' }), row({ connection_id: 'studio', id: 's1', profile: 'default' })])
    const { result } = renderHook(() => useSessionTabActions({ storedSessionId: 's1', tabPaneId: 'workspace' }))

    expect(result.current).toMatchObject({ onArchive: undefined, onDelete: undefined, ownerUnknown: true })
  })
})
