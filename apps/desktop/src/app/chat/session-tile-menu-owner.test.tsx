// @vitest-environment jsdom
import { act, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { ClientSessionState } from '@/app/types'
import type * as HermesModule from '@/hermes'
import { getSession } from '@/hermes'
import { syncArchivedOwnerRow } from '@/store/archived-owner-rows'
import { openTabChat, tabShowsOtherCopy } from '@/store/open-tab-chat'
import { $profiles } from '@/store/profile'
import { $projectTree } from '@/store/projects'
import {
  $activeSessionId,
  $messagingSessions,
  $selectedStoredSessionId,
  $sessions,
  $unlistedSessionOwnerRows,
  _resetSessionOwnerHintsForTests,
  setSessionOwnerHint,
  setUnlistedSessionOwnerRows
} from '@/store/session'
import {
  $sessionStates,
  $sessionTiles,
  type SessionTile,
  type SessionTileDelegate,
  setSessionTileDelegate
} from '@/store/session-states'
import type { SessionInfo } from '@/types/hermes'

import { useSessionTabActions } from './session-tile'

vi.mock('@/hermes', async importActual => ({ ...(await importActual<typeof HermesModule>()), getSession: vi.fn() }))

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

it('a tab opened on another machine never takes the row this one lists under the same id', () => {
  $sessions.set([row({ id: 's1', profile: 'default' })])
  $sessionTiles.set([{ openedIn: 'conn:studio::default', storedSessionId: 's1' } as SessionTile])

  expect(openTabChat('s1', 'session-tile:s1')).toEqual({ certain: false })

  $sessionTiles.set([{ storedSessionId: 's1' } as SessionTile])
  expect(openTabChat('s1', 'session-tile:s1')).toMatchObject({ certain: true, row: { id: 's1' } })

  $sessions.set([])
  $sessionTiles.set([])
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
      $activeSessionId.set(null)
      $sessionStates.set({})
      $profiles.set([])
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
      $activeSessionId.set('rt-1')
      $sessionStates.set({ 'rt-1': { owner: studio, storedSessionId: 's1' } as ClientSessionState })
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
    $sessions.set([
      row({ id: 's1', profile: 'default' }),
      row({ connection_id: 'studio', id: 's1', profile: 'default' })
    ])
    const { result } = renderHook(() => useSessionTabActions({ storedSessionId: 's1', tabPaneId: 'workspace' }))

    expect(result.current).toMatchObject({ onArchive: undefined, onDelete: undefined, ownerUnknown: true })
  })

  const laptopRow = row({ archived: false, id: 's1', profile: 'default', title: 'Laptop copy' })
  const studioRow = row({
    archived: false,
    connection_id: 'studio',
    id: 's1',
    profile: 'default',
    title: 'Studio copy'
  })

  it.each([
    ['both copies', [laptopRow, studioRow]],
    ["only the other machine's copy", [laptopRow]]
  ])('an owner remembered from an earlier open does not decide with %s listed', (_, listed) => {
    setSessionOwnerHint('s1', studio)
    $sessionTiles.set([{ storedSessionId: 's1' }])
    $sessions.set(listed)
    const { result } = renderHook(() => useSessionTabActions(tab('s1')))

    expect(result.current).toMatchObject({
      onArchive: undefined,
      onBranch: undefined,
      onDelete: undefined,
      ownerUnknown: true
    })

    // The tab says whose chat it is: that beats the remembered owner, and the action names the machine.
    act(() => $sessionTiles.set([{ ownerProfile: 'default', storedSessionId: 's1' }]))
    result.current.onArchive?.()
    expect(archiveSession).toHaveBeenLastCalledWith('s1', { ...laptopRow, connection_id: 'local' })
  })

  it('a tab counts as the other copy only while it is open, and only its own copy is parked', () => {
    setSessionOwnerHint('s1', studio)
    $sessions.set([laptopRow])
    expect(tabShowsOtherCopy('s1', 'workspace', laptopRow)).toBe(false)
    expect(tabShowsOtherCopy('s1', 'session-tile:s1', laptopRow)).toBe(false)

    _resetSessionOwnerHintsForTests()
    $sessionTiles.set([{ storedSessionId: 's1' }])
    syncArchivedOwnerRow({ ...studioRow, archived: true })
    expect($unlistedSessionOwnerRows.get()).toEqual([])
    expect(tabShowsOtherCopy('s1', 'session-tile:s1', studioRow)).toBe(true)
  })

  describe('a restored tab no list has a row for', () => {
    const agents = (holders: Record<string, 'down' | SessionInfo>) => {
      $profiles.set(['default', 'work', 'research'].map(name => ({ name }) as never))
      vi.mocked(getSession).mockReset()
      vi.mocked(getSession).mockImplementation(async (_id, scope) => {
        const holder = holders[typeof scope === 'string' ? scope : (scope?.profile ?? '')]

        if (!holder || holder === 'down') {
          throw new Error(holder ? '503: unavailable' : '404: Session not found')
        }

        return { ...holder }
      })
    }

    const run = async (tile: Partial<SessionTile> = {}) => {
      $sessionTiles.set([{ storedSessionId: 's1', ...tile }])
      const { result } = renderHook(() => useSessionTabActions(tab('s1')))
      await act(async () => void (await result.current.onDelete?.()))
    }

    it('acts on the one agent that has the chat', async () => {
      agents({ work: row({ id: 's1' }) })
      await run()
      expect(deleteSession).toHaveBeenLastCalledWith('s1', { id: 's1', profile: 'work' })
    })

    it('asks only the agent its running chat is bound to', async () => {
      agents({ default: row({ id: 's1' }), work: row({ id: 's1' }) })
      $sessionStates.set({ 'rt-1': { owner: 'work', storedSessionId: 's1' } as ClientSessionState })
      await run({ runtimeId: 'rt-1' })
      expect(deleteSession).toHaveBeenLastCalledWith('s1', { id: 's1', profile: 'work' })
    })

    it.each([
      ['two agents have the id', { default: row({ id: 's1' }), work: row({ id: 's1' }) }, {}],
      ['an agent did not answer', { research: 'down' as const, work: row({ id: 's1' }) }, {}],
      ['the tab was opened on another machine', { work: row({ id: 's1' }) }, { openedIn: 'conn:studio::default' }]
    ])('refuses when %s', async (_, holders, tile) => {
      agents(holders)
      await run(tile)
      expect(deleteSession).not.toHaveBeenCalled()
    })
  })
})
