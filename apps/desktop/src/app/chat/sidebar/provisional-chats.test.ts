// @vitest-environment jsdom
import { act, renderHook } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { $workspaceIsPage } from '@/app/routes'
import { createClientSessionState } from '@/lib/chat-runtime'
import { $chatLock, DEFAULT_CHAT_LOCK_SETTINGS, resetChatLockForTests } from '@/store/chat-lock'
import { $draftTitles } from '@/store/composer'
import { $confirmRequest } from '@/store/confirm'
import { noteDraftTabFolder } from '@/store/fresh-draft-cwd'
import { $activeGatewayProfile, $newChatConnectionId, $newChatProfile, $newChatRoute } from '@/store/profile'
import {
  $sessions,
  $unlistedSessionOwnerRows,
  rotateFreshDraftKey,
  setActiveSessionId,
  setCronSessions,
  setFreshDraftReady,
  setMessagingSessions,
  setSelectedStoredSessionId,
  setSessions,
  setUnlistedSessionOwnerRows
} from '@/store/session'
import { $removedSessionIds } from '@/store/session-removal'
import { $sessionStates, $sessionTiles } from '@/store/session-states'
import { makeSessionInfo } from '@/test/session-info'

import {
  $dismissedMainDraftKey,
  collectCurrentProvisionalChats,
  deleteProvisionalChat,
  NEW_SESSION_DRAFT_ID,
  useProvisionalChats
} from './provisional-chats'

const LABEL = 'Untitled chat'

const reset = () => {
  setFreshDraftReady(false)
  $workspaceIsPage.set(false)
  $newChatRoute.set(null)
  $newChatProfile.set(null)
  $newChatConnectionId.set(null)
  $activeGatewayProfile.set('default')
  setSelectedStoredSessionId(null)
  setActiveSessionId(null)
  setSessions([])
  setCronSessions([])
  setMessagingSessions([])
  setUnlistedSessionOwnerRows([])
  $sessionTiles.set([])
  $sessionStates.set({})
  $draftTitles.set({})
  $removedSessionIds.set(new Set())
  $dismissedMainDraftKey.set(null)
}

beforeEach(reset)

describe('provisional new-chat rows (HADESK-587)', () => {
  it('shows the main fresh draft as a localized, muted row under its owning agent', () => {
    setFreshDraftReady(true)
    $newChatRoute.set({ connectionId: 'local', profile: 'research' })

    const rows = collectCurrentProvisionalChats(LABEL)

    expect(rows).toHaveLength(1)
    expect(rows[0]).toMatchObject({
      connection_id: 'local',
      id: NEW_SESSION_DRAFT_ID,
      preview: null,
      profile: 'research',
      provisional: true,
      title: LABEL
    })
    // The row is a view of the open draft, not a session that enters history.
    expect($sessions.get()).toEqual([])
  })

  it('shows an open, unsent tab under the agent that will own the chat', () => {
    const stub = makeSessionInfo({
      connection_id: 'local',
      id: 'draft-1',
      last_active: 10,
      profile: 'research',
      started_at: 10
    })

    setUnlistedSessionOwnerRows([stub])
    $sessionTiles.set([{ runtimeId: 'runtime-1', storedSessionId: 'draft-1' }])

    expect(collectCurrentProvisionalChats(LABEL)).toMatchObject([
      { id: 'draft-1', profile: 'research', provisional: true, title: LABEL }
    ])
    expect($sessions.get()).toEqual([])
  })

  it('never duplicates a row when a listed row and a stale stub share an id', () => {
    setUnlistedSessionOwnerRows([makeSessionInfo({ id: 'draft-1', profile: 'research' })])
    $sessionTiles.set([{ storedSessionId: 'draft-1' }])
    setSessions([makeSessionInfo({ id: 'draft-1', preview: 'Sent', profile: 'research' })])

    expect(collectCurrentProvisionalChats(LABEL)).toEqual([])
  })

  it('removes a closed unsent tab from the sidebar without leaving history behind', () => {
    setUnlistedSessionOwnerRows([makeSessionInfo({ id: 'draft-1', profile: 'research' })])
    $sessionTiles.set([{ storedSessionId: 'draft-1' }])

    expect(collectCurrentProvisionalChats(LABEL)).toHaveLength(1)

    // Closing the tab discards the tile, not the conversation: none exists.
    $sessionTiles.set([])

    expect(collectCurrentProvisionalChats(LABEL)).toEqual([])
    expect($sessions.get()).toEqual([])
  })

  it('drops the main draft row as soon as the first send selects its session', () => {
    setFreshDraftReady(true)
    expect(collectCurrentProvisionalChats(LABEL)).toHaveLength(1)

    setSelectedStoredSessionId('created-1')
    setFreshDraftReady(false)
    setSessions([makeSessionInfo({ id: 'created-1', preview: 'Hello', profile: 'default' })])

    expect(collectCurrentProvisionalChats(LABEL)).toEqual([])
    expect($sessions.get()).toHaveLength(1)
  })

  it('never paints a hidden, archived, internal, or already-named unlisted row as a draft', () => {
    const hidden = makeSessionInfo({ hidden: true, id: 'hidden-bot', profile: 'research' })
    const archived = makeSessionInfo({ archived: true, id: 'archived-chat', profile: 'research' })
    const internal = makeSessionInfo({ id: 'delegate-child', is_internal_child: true, profile: 'research' })
    const titled = makeSessionInfo({ id: 'titled-chat', profile: 'research', title: 'Real title' })
    const previewed = makeSessionInfo({ id: 'previewed-chat', preview: 'hello', profile: 'research' })
    const withMessages = makeSessionInfo({ id: 'messaged-chat', message_count: 2, profile: 'research' })
    const draft = makeSessionInfo({ id: 'draft-1', profile: 'research' })

    setUnlistedSessionOwnerRows([hidden, archived, internal, titled, previewed, withMessages, draft])
    $sessionTiles.set(
      [hidden, archived, internal, titled, previewed, withMessages, draft].map(row => ({
        storedSessionId: row.id
      }))
    )

    expect(collectCurrentProvisionalChats(LABEL).map(row => row.id)).toEqual(['draft-1'])
  })

  it('lands a route on its backend targetProfile, not the alias display name', () => {
    setFreshDraftReady(true)
    $newChatRoute.set({ connectionId: 'remote-x', profile: 'research', targetProfile: 'default' })

    expect(collectCurrentProvisionalChats(LABEL)).toMatchObject([
      { connection_id: 'remote-x', profile: 'default', provisional: true }
    ])
  })

  it('resolves a profile pick captured on another connection', () => {
    setFreshDraftReady(true)
    $newChatProfile.set('analyst')
    $newChatConnectionId.set('remote-y')

    expect(collectCurrentProvisionalChats(LABEL)).toMatchObject([
      { connection_id: 'remote-y', profile: 'analyst', provisional: true }
    ])
  })

  it('keeps its row subscribed to the captured connection and target profile', () => {
    setFreshDraftReady(true)
    $newChatRoute.set({ connectionId: 'remote-x', profile: 'research', targetProfile: 'default' })

    const { result } = renderHook(() => useProvisionalChats())

    expect(result.current).toMatchObject([{ connection_id: 'remote-x', profile: 'default' }])
  })
})

describe('deleting a provisional row', () => {
  const draftStub = () =>
    makeSessionInfo({ connection_id: 'local', id: 'draft-1', last_active: 10, profile: 'research', started_at: 10 })

  it('dismisses the sessionless main draft locally and never hands its synthetic id to a delete', () => {
    setFreshDraftReady(true)
    const key = rotateFreshDraftKey()
    const [row] = collectCurrentProvisionalChats(LABEL)
    const removeSession = vi.fn()

    deleteProvisionalChat(row, removeSession)

    expect(removeSession).not.toHaveBeenCalled()
    expect($dismissedMainDraftKey.get()).toBe(key)
    expect(collectCurrentProvisionalChats(LABEL)).toEqual([])
  })

  it('keeps open draft tabs listed when only the main draft is dismissed', () => {
    setFreshDraftReady(true)
    rotateFreshDraftKey()
    setUnlistedSessionOwnerRows([draftStub()])
    $sessionTiles.set([{ runtimeId: 'runtime-1', storedSessionId: 'draft-1' }])

    deleteProvisionalChat(
      collectCurrentProvisionalChats(LABEL).find(row => row.id === NEW_SESSION_DRAFT_ID)!,
      vi.fn()
    )

    expect(collectCurrentProvisionalChats(LABEL).map(row => row.id)).toEqual(['draft-1'])
  })

  it('hands a minted draft tab to the ordinary delete with its owner-stamped row', () => {
    setUnlistedSessionOwnerRows([draftStub()])
    // A freshly opened draft tab: its runtime is bound with an empty state.
    $sessionStates.set({ 'runtime-1': createClientSessionState('draft-1') })
    $sessionTiles.set([{ runtimeId: 'runtime-1', storedSessionId: 'draft-1' }])
    const [row] = collectCurrentProvisionalChats(LABEL)
    const removeSession = vi.fn()

    deleteProvisionalChat(row, removeSession)

    expect(removeSession).toHaveBeenCalledTimes(1)
    expect(removeSession).toHaveBeenCalledWith('draft-1', row)
    expect(row).toMatchObject({ connection_id: 'local', profile: 'research' })
    // Nothing dismissed locally: the main draft is untouched.
    expect($dismissedMainDraftKey.get()).toBeNull()
  })

  it('drops the main draft row from the subscribed sidebar hook when dismissed', () => {
    setFreshDraftReady(true)
    rotateFreshDraftKey()
    const { result } = renderHook(() => useProvisionalChats())

    expect(result.current.map(row => row.id)).toEqual([NEW_SESSION_DRAFT_ID])

    act(() => deleteProvisionalChat(result.current[0], vi.fn()))

    expect(result.current).toEqual([])

    act(() => {
      rotateFreshDraftKey()
    })

    expect(result.current.map(row => row.id)).toEqual([NEW_SESSION_DRAFT_ID])
  })
})

describe('the subscribed rows and the open tabs', () => {
  it("follow a draft's own tab through open, bind and close, and keep their array for any other tab", () => {
    setFreshDraftReady(false)
    setUnlistedSessionOwnerRows([makeSessionInfo({ cwd: '/fallback', id: 'draft-1', profile: 'default' })])
    noteDraftTabFolder('rt-1', '/work/atlas')
    const { result } = renderHook(() => useProvisionalChats())
    const cwds = () => result.current.map(row => row.cwd)
    expect(cwds()).toEqual([])

    act(() => $sessionTiles.set([{ storedSessionId: 'draft-1' }]))
    expect(cwds()).toEqual(['/fallback'])
    act(() => $sessionTiles.set([{ runtimeId: 'rt-1', storedSessionId: 'draft-1' }]))
    expect(cwds()).toEqual(['/work/atlas'])

    const rows = result.current
    act(() => $sessionTiles.set([{ storedSessionId: 'other' }, { runtimeId: 'rt-1', storedSessionId: 'draft-1' }]))
    expect(result.current).toBe(rows)
    act(() => $sessionTiles.set([{ storedSessionId: 'other' }]))
    expect(cwds()).toEqual([])
  })
})

describe('a draft tab row is filed by the folder the tab was asked to use (HADESK-705)', () => {
  it("does not take the gateway's fallback folder for a Home tab", () => {
    const opened = (id: string, cwd: string) => {
      setUnlistedSessionOwnerRows([
        ...$unlistedSessionOwnerRows.get(),
        makeSessionInfo({ cwd: '/work/atlas/launch-dir', id, profile: 'default' })
      ])
      $sessionTiles.set([...$sessionTiles.get(), { runtimeId: `rt-${id}`, storedSessionId: id }])
      noteDraftTabFolder(`rt-${id}`, cwd)
    }

    opened('home-tab', '')
    opened('project-tab', '/work/atlas')

    const cwdOf = (id: string) => collectCurrentProvisionalChats(LABEL).find(row => row.id === id)?.cwd

    expect(cwdOf('home-tab')).toBe('')
    expect(cwdOf('project-tab')).toBe('/work/atlas')
  })

  it('masks locked provisional session titles in the delete confirmation prompt', () => {
    const row = makeSessionInfo({
      id: 'draft-locked-history',
      message_count: 2,
      profile: 'default',
      title: 'Secret Provisional History'
    })
    $sessionStates.set({
      'rt-draft-locked': {
        ...createClientSessionState('draft-locked-history'),
        messages: [{ id: 'm1', parts: [{ text: 'hi', type: 'text' }], role: 'user', timestamp: 1 }]
      }
    })
    $sessionTiles.set([{ runtimeId: 'rt-draft-locked', storedSessionId: 'draft-locked-history' }])
    $chatLock.set({
      cooldownUntil: null,
      failedAttempts: 0,
      hasPasscode: true,
      hasRecoveryPassphrase: true,
      lockedSessionIds: ['draft-locked-history'],
      settings: { ...DEFAULT_CHAT_LOCK_SETTINGS },
      stateError: null,
      unlockedSessionIds: []
    })

    try {
      deleteProvisionalChat(row, vi.fn())
      const req = $confirmRequest.get()
      expect(req?.description).toContain('Locked chat')
      expect(req?.description).not.toContain('Secret Provisional History')
    } finally {
      $confirmRequest.set(null)
      resetChatLockForTests()
    }
  })
})
