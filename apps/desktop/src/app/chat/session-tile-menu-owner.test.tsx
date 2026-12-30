// @vitest-environment jsdom
import { act, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $projectTree } from '@/store/projects'
import {
  $messagingSessions,
  $sessions,
  _resetSessionOwnerHintsForTests,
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
