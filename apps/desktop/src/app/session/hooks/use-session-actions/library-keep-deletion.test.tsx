// What the Library keeps about a chat (files, titles, message previews) goes when the user deletes
// that chat, and only then: archiving, a failed delete and simple ageing out keep it.
import { act, cleanup, fireEvent, render, renderHook, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { ArtifactRecord } from '@/app/artifacts/artifact-utils'
import { libraryRow } from '@/app/library/library-items.test-util'
import { SessionsSettings } from '@/app/settings/sessions-settings'
import type { ClientSessionState } from '@/app/types'
import { deleteSession, type SessionInfo, setSessionArchived } from '@/hermes'
import { $primaryGatewayRoute } from '@/store/gateway-primary-route'
import { $libraryItems, _resetLibraryItemsForTests, libraryItemsOf } from '@/store/library-items'
import {
  $libraryKeep,
  _resetLibraryKeepForTests,
  addCollection,
  addRecent,
  EMPTY_LIBRARY_KEEP,
  itemsInView,
  type LibraryView,
  loadLibraryKeep,
  removeCollection,
  restoreCollection,
  setInCollection,
  setListed,
  updateLibraryKeep
} from '@/store/library-keep'
import { setConnection, setSessions } from '@/store/session'
import { $removedSessionIds, $sessionMutationsInFlight } from '@/store/session-removal'
import { $shellChoice } from '@/store/shell-variant'

import { captureLibraryRecords } from './deletion-owner'

import { useSessionActions } from './index'

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  deleteSession: vi.fn(),
  getSession: vi.fn().mockRejectedValue(new Error('404 session not found')),
  setSessionArchived: vi.fn()
}))

const archived = vi.hoisted(() => vi.fn<() => Promise<SessionInfo[]>>())

vi.mock('@/store/confirm', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  confirm: vi.fn().mockResolvedValue(true)
}))
vi.mock('@/store/sidebar-archive', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  listEveryArchivedSession: archived
}))

const FILE = '/home/me/private-report.pdf'
const PREVIEW = 'Test private message preview'
const VIEWS: LibraryView[] = ['favorites', 'recent', 'hidden', 'collection:c']
const keepText = (owner: string) => window.localStorage.getItem(`hermes:library-keep:v1:${owner}`) ?? ''
const LISTED = 'hermes.desktop.libraryItems.v1'

const kept = (sessionId = 'visit', profile = 'default'): ArtifactRecord => ({
  href: FILE,
  id: `${sessionId}:${FILE}`,
  kind: 'document',
  label: FILE,
  profile,
  sessionId,
  sessionTitle: sessionId === 'visit' ? PREVIEW : 'Other chat',
  timestamp: 1000,
  value: FILE
})

const row = (extra: Partial<SessionInfo> = {}) =>
  ({
    connection_id: 'local',
    id: 'visit',
    last_active: 1,
    profile: 'default',
    source: 'desktop',
    started_at: 1,
    ...extra
  }) as SessionInfo

/** Keep the item in every kind of list of `owner`. */
function keepEverywhere(owner: string, item: ArtifactRecord, connectionId = owner) {
  updateLibraryKeep(owner, addCollection({ id: 'c', items: {}, name: 'Launch' }))
  updateLibraryKeep(owner, setInCollection('c', connectionId, item, true))
  updateLibraryKeep(owner, setListed('favorites', connectionId, item, true))
  updateLibraryKeep(owner, addRecent(connectionId, item))
  updateLibraryKeep(owner, setListed('hidden', connectionId, item, true))
}

/** What each view lists after the app restarted, with no chat left in the index. */
function listedAfterReload(owner: string) {
  _resetLibraryKeepForTests()
  loadLibraryKeep(owner)
  const keep = { ...$libraryKeep.get()[owner] }

  return VIEWS.map(
    view =>
      itemsInView(view === 'hidden' ? keep : { ...keep, hidden: {} }, view, { chats: {}, items: [], keys: new Map() })
        .items.length
  )
}

function actions() {
  const ref = <T,>(current: T) => ({ current })

  return renderHook(() =>
    useSessionActions({
      activeSessionId: null,
      activeSessionIdRef: ref<null | string>(null),
      busyRef: ref(false),
      creatingSessionRef: ref(false),
      ensureSessionState: () => ({}) as ClientSessionState,
      getRouteToken: () => 'token',
      getRoutedStoredSessionId: () => null,
      navigate: vi.fn() as never,
      requestGateway: vi.fn().mockResolvedValue(undefined),
      resetViewSync: vi.fn(),
      routedSessionId: null,
      runtimeIdByStoredSessionIdRef: ref(new Map<string, string>()),
      selectedStoredSessionId: null,
      selectedStoredSessionIdRef: ref<null | string>(null),
      sessionStateByRuntimeIdRef: ref(new Map<string, ClientSessionState>()),
      syncSessionStateToView: vi.fn(),
      updateSessionState: () => ({}) as ClientSessionState
    })
  ).result.current
}

beforeEach(() => {
  vi.mocked(deleteSession).mockReset().mockResolvedValue({ ok: true })
  vi.mocked(setSessionArchived)
    .mockReset()
    .mockResolvedValue({ ok: true } as never)
})

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
  setConnection(null)
  $primaryGatewayRoute.set({ connectionId: null, mode: null })
  setSessions([])
  $removedSessionIds.set(new Set())
  $sessionMutationsInFlight.set(new Set())
  window.localStorage.clear()
  _resetLibraryItemsForTests()
  _resetLibraryKeepForTests()
})

it.each([true, false])('a deleted chat leaves every Saved view and storage (redesign=%s)', async redesign => {
  $shellChoice.set(redesign)
  keepEverywhere('local', kept())
  // Lists of a connection this window has not opened since it started, and an earlier id of the chat.
  keepEverywhere('studio', kept('visit-before-compression'), 'local')
  _resetLibraryKeepForTests()

  const chat = actions()
  await act(() => chat.removeSession('visit', row({ _lineage_ids: ['visit-before-compression'] })))

  for (const owner of ['local', 'studio']) {
    expect(listedAfterReload(owner)).toEqual([0, 0, 0, 0])
    expect(keepText(owner)).not.toContain('private')
    expect($libraryKeep.get()[owner].collections).toMatchObject([{ name: 'Launch' }])
  }
})

it.each([
  [
    'a failed delete',
    (): unknown => vi.mocked(deleteSession).mockRejectedValue(new Error('machine offline')),
    'removeSession'
  ],
  ['an archive', (): unknown => undefined, 'archiveSession']
] as const)('%s keeps the lists as they were', async (_name, arrange, action) => {
  $shellChoice.set(true)
  arrange()
  setSessions([row()])
  keepEverywhere('local', kept())
  const before = keepText('local')

  const chat = actions()
  await act(() => chat[action]('visit', row()))

  expect(action === 'archiveSession' ? setSessionArchived : deleteSession).toHaveBeenCalled()
  expect(keepText('local')).toBe(before)
  expect(listedAfterReload('local')).toEqual([1, 1, 1, 1])
})

it('keeps the same chat id of another profile or machine', async () => {
  $shellChoice.set(true)
  keepEverywhere('local', kept('visit', 'research'))
  keepEverywhere('studio', kept())

  const chat = actions()
  await act(() => chat.removeSession('visit', row()))

  expect(listedAfterReload('local')).toEqual([1, 1, 1, 1])
  expect(listedAfterReload('studio')).toEqual([1, 1, 1, 1])
})

it('an item another chat also names stays listed, from that chat', async () => {
  $shellChoice.set(true)
  // The list kept from the Library's last visit names the file in both chats, and one file of the
  // chat about to go.
  window.localStorage.setItem(
    LISTED,
    JSON.stringify({
      checkedAt: 1000,
      owner: 'local',
      rows: [
        libraryRow(FILE, { session_id: 'other', session_title: 'Other chat' }),
        libraryRow(FILE, { session_id: 'visit', session_title: PREVIEW }),
        libraryRow('/home/me/visit-notes.md', { session_id: 'visit', session_title: PREVIEW })
      ]
    })
  )
  keepEverywhere('local', kept())
  // The Library has been open in this window: it holds that list.
  $libraryItems.set({ local: libraryItemsOf('local') })

  const chat = actions()
  await act(() => chat.removeSession('visit', row()))

  expect(listedAfterReload('local')).toEqual([1, 1, 1, 1])
  expect(keepText('local')).not.toContain(PREVIEW)
  expect(Object.values($libraryKeep.get().local.records)[0].item.sessionId).toBe('other')
  // The deleted chat's files leave the Library's list at once, here and in what is kept for the next visit.
  expect(libraryItemsOf('local').items.map(item => [item.sessionId, item.label])).toEqual([['other', 'private-report.pdf']])
  expect(window.localStorage.getItem(LISTED)).not.toContain('visit')
})

it('cleans a deleted chat from the gateway it deletes on, not the local primary', () => {
  // A remote gateway is in front while this window's primary is local. A row that names no
  // connection still deletes on the remote one, so its lists must be the ones cleaned.
  $primaryGatewayRoute.set({ connectionId: null, mode: 'local' })
  setConnection({ connectionId: 'studio' } as never)
  keepEverywhere('studio', kept())
  keepEverywhere('local', kept())

  const forget = captureLibraryRecords('default', row({ connection_id: undefined }))
  act(() => forget(['visit']))

  expect(listedAfterReload('studio')).toEqual([0, 0, 0, 0])
  expect(listedAfterReload('local')).toEqual([1, 1, 1, 1])
})

it('Undo of a deleted collection does not bring back a chat deleted meanwhile', async () => {
  $shellChoice.set(true)
  keepEverywhere('local', kept())
  const before = $libraryKeep.get().local ?? EMPTY_LIBRARY_KEEP
  updateLibraryKeep('local', removeCollection('c'))

  const chat = actions()
  await act(() => chat.removeSession('visit', row()))
  updateLibraryKeep('local', restoreCollection('c', before))

  expect($libraryKeep.get().local.collections).toMatchObject([{ items: {}, name: 'Launch' }])
  expect(keepText('local')).not.toContain('private')
})

it('deleting an archived chat in Settings takes its records too', async () => {
  $shellChoice.set(false)
  archived.mockResolvedValue([row({ archived: true, title: 'Visit' })])
  keepEverywhere('local', kept())
  render(
    <MemoryRouter>
      <SessionsSettings />
    </MemoryRouter>
  )

  fireEvent.click(await screen.findByRole('button', { name: /delete permanently/i }))

  await waitFor(() => expect(listedAfterReload('local')).toEqual([0, 0, 0, 0]))
  expect(keepText('local')).not.toContain('private')
})
