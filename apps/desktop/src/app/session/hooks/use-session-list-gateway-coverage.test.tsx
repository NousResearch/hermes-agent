import { act, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { setApiRequestConnection } from '@/api/client'
import type { HermesApiRequest, HermesConnection } from '@/global'
import { _resetCoveredSessionRowsForTests } from '@/store/covered-session-rows'
import { $pinnedSessionIds } from '@/store/pinned-sessions'
import { forgetRemovedChat } from '@/store/removed-chat-copies'
import {
  $cronSessions,
  $messagingSessions,
  $sessionProfilesFailed,
  $sessions,
  setConnection,
  setCronSessions,
  setMessagingSessions,
  setSessions
} from '@/store/session'
import { applySessionsChangeDelta } from '@/store/session-delta-patch'
import {
  $removedSessionIds,
  takeSessionRemovalOwners,
  tombstoneSessions,
  untombstoneSessions
} from '@/store/session-removal'
import {
  _resetSidebarSnapshotForTests,
  readSidebarSnapshot,
  saveSidebarSnapshot,
  sidebarSnapshotScopeKey
} from '@/store/sidebar-snapshot'
import { makeSessionInfo } from '@/test/session-info'

import { useArchiveActions } from './use-session-actions/archive-actions'
import { dropListedSession } from './use-session-actions/listed-rows'
import { useSessionListActions } from './use-session-list-actions'

// A device whose gateway did not answer (not connected, or its read failed) keeps its chats in the
// sidebar until an answer covers it. Answers are supplied at the request boundary, the way the
// native main process returns them; the hook, the request builders and the stores are real.

type Win = Window & { hermesDesktop?: Window['hermesDesktop'] }

const row = (id: string, connection_id: string | undefined, source = 'desktop') =>
  makeSessionInfo({ connection_id, id, last_active: 1000, message_count: 2, profile: 'default', source, title: id })

let answer: {
  cron?: ReturnType<typeof row>[]
  errors?: Array<{ connection_id?: string; error?: string; profile?: string }>
  rows: ReturnType<typeof row>[]
  uncovered?: string[]
  /** By machine, the agents a covering answer could not read. */
  unreadAgents?: Record<string, string[]>
}
const requests: string[] = []
// What `GET /api/sessions/{id}` answers for a change notice; without a row the chat is gone.
let details: (connectionId: string) => Promise<ReturnType<typeof row>> | ReturnType<typeof row> | undefined = () =>
  undefined

beforeEach(() => {
  requests.length = 0
  setSessions([])
  setCronSessions([])
  setMessagingSessions([])
  ;(window as Win).hermesDesktop = {
    api: vi.fn(async (request: HermesApiRequest) => {
      requests.push(request.path)
      const pick = (messaging: boolean) => answer.rows.filter(r => (r.source === 'telegram') === messaging)
      const uncovered = {
        ...(answer.uncovered ? { uncovered_connections: answer.uncovered } : {}),
        ...(answer.unreadAgents ? { unread_agents: answer.unreadAgents } : {})
      }

      const errors = answer.errors ? { errors: answer.errors } : {}

      if (request.path.startsWith('/api/profiles/sessions/sidebar')) {
        return {
          cron: { sessions: answer.cron ?? [], ...uncovered },
          messaging: { sessions: pick(true), ...uncovered },
          recents: { sessions: pick(false), ...errors, ...uncovered }
        }
      }

      if (!request.method && /^\/api\/sessions\/[^/?]+(\?|$)/.test(request.path)) {
        const detail = details(request.connectionId ?? 'local')

        if (!detail) {
          throw new Error('404: not found')
        }

        return detail
      }

      if (request.path.includes('/mutation-snapshot')) {
        return { exists: true, runtime_generation: 1, runtime_revision: 1 }
      }

      if (request.path.startsWith('/api/profiles/sessions')) {
        return { limit: 50, offset: 0, sessions: pick(true), total: pick(true).length, ...errors, ...uncovered }
      }

      return request.method ? { ok: true } : {}
    })
  } as unknown as Window['hermesDesktop']
})

afterEach(() => {
  Reflect.deleteProperty(window as Win, 'hermesDesktop')
  untombstoneSessions(['office-cron'])
  setApiRequestConnection(null)
  setConnection(null)
  _resetSidebarSnapshotForTests()
  _resetCoveredSessionRowsForTests()
  window.localStorage.clear()
})

const windowOn = (connectionId: string) =>
  setConnection({ baseUrl: `http://${connectionId}.test`, connectionId, mode: 'remote' } as unknown as HermesConnection)

const ids = (rows: { id: string }[]) => rows.map(r => r.id).sort()

it("keeps a device's chats while an answer from another device does not cover it, and drops them once one does", async () => {
  const { result } = renderHook(() => useSessionListActions({ profileScope: 'all' }))
  const office = row('office-chat', 'office')

  answer = { rows: [row('local-chat', undefined), row('studio-chat', 'studio'), office], uncovered: [] }
  await act(() => result.current.refreshSessions())
  expect(ids($sessions.get())).toEqual(['local-chat', 'office-chat', 'studio-chat'])

  // Office's gateway left (the window is on another device): its chats stay listed under it.
  answer = { rows: [row('local-chat', undefined), row('studio-chat', 'studio')], uncovered: ['office'] }
  await act(() => result.current.refreshSessions())
  await act(() => result.current.refreshSessions())
  expect(ids($sessions.get())).toEqual(['local-chat', 'office-chat', 'studio-chat'])

  // Office answered with no chats (or was removed, so it is no longer named): covered, its rows go.
  answer = { rows: [row('local-chat', undefined), row('studio-chat', 'studio')], uncovered: [] }
  await act(() => result.current.refreshSessions())
  expect(ids($sessions.get())).toEqual(['local-chat', 'studio-chat'])
})

it("keeps a device's chats through the issue's steps: window on it, on another device, then on a third", async () => {
  const { result } = renderHook(() => useSessionListActions({ profileScope: 'all' }))
  const all = [row('local-chat', undefined), row('studio-chat', 'studio'), row('office-chat', 'office')]

  // Step 1: the window on Office, then on This device, each answer covering every device.
  answer = { rows: all, uncovered: [] }
  windowOn('office')
  await act(() => result.current.refreshSessions())
  windowOn('local')
  await act(() => result.current.refreshSessions())

  // Step 2: Office's gateway leaves, the window moves to Studio and back, each move repainting
  // that device's cached list before its answer lands.
  answer = { rows: all.filter(r => r.connection_id !== 'office'), uncovered: ['office'] }
  windowOn('studio')
  await act(() => result.current.refreshSessions())
  windowOn('local')
  await act(() => result.current.refreshSessions())
  expect(ids($sessions.get())).toEqual(['local-chat', 'office-chat', 'studio-chat'])
})

it("carries a device's latest covered chats, not another device's older cached list of them", async () => {
  const { result } = renderHook(() => useSessionListActions({ profileScope: 'all' }))
  const local = row('owner', undefined)
  const studio = row('studio-chat', 'studio')

  // Studio's cached list holds Office's old chat; a later answer on This device covers Office: that
  // chat is gone and a new one exists. Office then goes offline and the window moves back to Studio.
  windowOn('studio')
  answer = { rows: [local, studio, row('archived', 'office')], uncovered: [] }
  await act(() => result.current.refreshSessions())
  windowOn('local')
  answer = { rows: [local, studio, row('new-chat', 'office')], uncovered: [] }
  await act(() => result.current.refreshSessions())
  windowOn('studio')
  answer = { rows: [local, studio], uncovered: ['office'] }
  await act(() => result.current.refreshSessions())
  expect(ids($sessions.get())).toEqual(['new-chat', 'owner', 'studio-chat'])

  // Office answers with no chats, then goes offline again: it stays empty after a switch.
  windowOn('local')
  answer = { rows: [local, studio], uncovered: [] }
  await act(() => result.current.refreshSessions())
  windowOn('studio')
  answer = { rows: [local, studio], uncovered: ['office'] }
  await act(() => result.current.refreshSessions())
  expect(ids($sessions.get())).toEqual(['owner', 'studio-chat'])
})

it("keeps a device's messaging threads through a messaging refresh and a load-more that do not cover it", async () => {
  const { result } = renderHook(() => useSessionListActions({ profileScope: 'all' }))

  answer = { rows: [row('local-tg', undefined, 'telegram'), row('office-tg', 'office', 'telegram')], uncovered: [] }
  await act(() => result.current.refreshSessions())
  expect(ids($messagingSessions.get())).toEqual(['local-tg', 'office-tg'])

  answer = { rows: [row('local-tg', undefined, 'telegram')], uncovered: ['office'] }
  await act(() => result.current.refreshMessagingSessions())
  expect(ids($messagingSessions.get())).toEqual(['local-tg', 'office-tg'])

  await act(() => result.current.loadMoreMessagingForPlatform('telegram'))
  expect(ids($messagingSessions.get())).toEqual(['local-tg', 'office-tg'])
  expect(requests.some(path => path.includes('source=telegram'))).toBe(true)
})

it('keeps the base behavior for an answer that names no coverage (single device, older main process)', async () => {
  const { result } = renderHook(() => useSessionListActions({ profileScope: 'all' }))

  answer = { rows: [row('local-chat', undefined), row('office-chat', 'office')] }
  await act(() => result.current.refreshSessions())
  answer = { rows: [row('local-chat', undefined)] }
  await act(() => result.current.refreshSessions())
  expect(ids($sessions.get())).toEqual(['local-chat'])
})

it('keeps an archived cron run off screen while its archive is in flight and its device is not answering', async () => {
  const { result } = renderHook(() => useSessionListActions({ profileScope: 'all' }))

  answer = { cron: [row('office-cron', 'office', 'cron')], rows: [], uncovered: [] }
  await act(() => result.current.refreshSessions())
  expect(ids($cronSessions.get())).toEqual(['office-cron'])

  // What archiving does before its request settles: drop the row, tombstone it.
  dropListedSession('office-cron')
  tombstoneSessions(['office-cron'])

  answer = { cron: [], rows: [], uncovered: ['office'] }
  await act(() => result.current.refreshSessions())
  expect(ids($cronSessions.get())).toEqual([])
})

it('limits primary profile-error carry-forward to primary-owned rows so a healthy secondary deletion stands', async () => {
  const { result } = renderHook(() => useSessionListActions({ profileScope: 'all' }))

  answer = {
    rows: [row('local-chat', undefined), row('office-deleted', 'office'), row('office-kept', 'office')],
    uncovered: []
  }
  await act(() => result.current.refreshSessions())
  expect(ids($sessions.get())).toEqual(['local-chat', 'office-deleted', 'office-kept'])

  // Primary's `default` profile scan fails, while healthy `office` reports `office-deleted` gone.
  answer = {
    errors: [{ error: 'database is locked', profile: 'default' }],
    rows: [row('office-kept', 'office')],
    uncovered: []
  }
  await act(() => result.current.refreshSessions())
  expect(ids($sessions.get())).toEqual(['local-chat', 'office-kept'])
})

it('keeps failed local primary rows and honors healthy remote deletions on a remote-pinned Electron window', async () => {
  const { result } = renderHook(() => useSessionListActions({ profileScope: 'all' }))
  const laptopRow = (id: string, connection_id: string) =>
    makeSessionInfo({
      connection_id,
      id,
      last_active: 1000,
      message_count: 2,
      profile: 'laptop',
      source: 'desktop',
      title: id
    })

  windowOn('office')
  setApiRequestConnection('office')
  answer = {
    rows: [
      laptopRow('local-laptop', 'local'),
      laptopRow('office-deleted', 'office'),
      laptopRow('office-kept', 'office')
    ],
    uncovered: []
  }
  await act(() => result.current.refreshSessions())
  expect(ids($sessions.get())).toEqual(['local-laptop', 'office-deleted', 'office-kept'])

  // Electron's mergeRemoteProfileSessions stamps `connection_id: 'local'` onto errors from the
  // local primary aggregate even while the window is pinned to `office`.
  answer = {
    errors: [{ connection_id: 'local', error: 'database is locked', profile: 'laptop' }],
    rows: [laptopRow('office-kept', 'office')],
    uncovered: []
  }
  await act(() => result.current.refreshSessions())
  expect(ids($sessions.get())).toEqual(['local-laptop', 'office-kept'])
})

it('preserves a failed local copy when a healthy remote copy shares the same profile and session id', async () => {
  const { result } = renderHook(() => useSessionListActions({ profileScope: 'all' }))

  answer = {
    rows: [row('shared-1', 'local'), row('shared-1', 'office')],
    uncovered: []
  }
  await act(() => result.current.refreshSessions())
  expect(
    $sessions
      .get()
      .map(s => `${s.connection_id}:${s.id}`)
      .sort()
  ).toEqual(['local:shared-1', 'office:shared-1'])

  // Local `default` fails while healthy `office` still returns its own `shared-1` copy.
  answer = {
    errors: [{ connection_id: 'local', error: 'database is locked', profile: 'default' }],
    rows: [row('shared-1', 'office')],
    uncovered: []
  }
  await act(() => result.current.refreshSessions())
  expect(
    $sessions
      .get()
      .map(s => `${s.connection_id}:${s.id}`)
      .sort()
  ).toEqual(['local:shared-1', 'office:shared-1'])
})

it('keeps secondary partial profile errors out of primary $sessionProfilesFailed while still carrying forward secondary rows', async () => {
  const { result } = renderHook(() => useSessionListActions({ profileScope: 'all' }))
  const officeWork = makeSessionInfo({
    connection_id: 'office',
    id: 'office-work-1',
    last_active: 1000,
    message_count: 2,
    profile: 'work',
    source: 'desktop',
    title: 'office-work-1'
  })

  answer = {
    rows: [row('local-chat', 'local'), officeWork],
    uncovered: []
  }
  await act(() => result.current.refreshSessions())
  expect(ids($sessions.get())).toEqual(['local-chat', 'office-work-1'])

  // Office's `work` scan fails while primary (`local`) is completely healthy.
  answer = {
    errors: [{ connection_id: 'office', error: 'database is locked', profile: 'work' }],
    rows: [row('local-chat', 'local')],
    uncovered: []
  }
  await act(() => result.current.refreshSessions())
  expect(ids($sessions.get())).toEqual(['local-chat', 'office-work-1'])
  expect($sessionProfilesFailed.get()).not.toContain('work')

  // If office goes offline on the NEXT refresh, latestCoveredRows must still carry
  // office-work-1 rather than the incomplete partial-failure page.
  answer = {
    rows: [row('local-chat', 'local')],
    uncovered: ['office']
  }
  await act(() => result.current.refreshSessions())
  expect(ids($sessions.get())).toEqual(['local-chat', 'office-work-1'])
})

it('preserves an offline remote copy sharing profile and session id with a healthy local copy', async () => {
  const { result } = renderHook(() => useSessionListActions({ profileScope: 'all' }))

  answer = {
    rows: [row('shared-1', 'local'), row('shared-1', 'office')],
    uncovered: []
  }
  await act(() => result.current.refreshSessions())
  expect(
    $sessions
      .get()
      .map(s => `${s.connection_id}:${s.id}`)
      .sort()
  ).toEqual(['local:shared-1', 'office:shared-1'])

  answer = {
    rows: [row('shared-1', 'local')],
    uncovered: ['office']
  }
  await act(() => result.current.refreshSessions())
  expect(
    $sessions
      .get()
      .map(s => `${s.connection_id}:${s.id}`)
      .sort()
  ).toEqual(['local:shared-1', 'office:shared-1'])
})

it('preserves secondary partial profile messaging threads during periodic refreshMessagingSessions', async () => {
  const { result } = renderHook(() => useSessionListActions({ profileScope: 'all' }))
  const officeWorkTg = makeSessionInfo({
    connection_id: 'office',
    id: 'office-work-tg',
    last_active: 1000,
    message_count: 2,
    profile: 'work',
    source: 'telegram',
    title: 'office-work-tg'
  })

  answer = {
    rows: [row('local-tg', 'local', 'telegram'), officeWorkTg],
    uncovered: []
  }
  await act(() => result.current.refreshSessions())
  expect(ids($messagingSessions.get())).toEqual(['local-tg', 'office-work-tg'])

  answer = {
    errors: [{ connection_id: 'office', error: 'locked', profile: 'work' }],
    rows: [row('local-tg', 'local', 'telegram')],
    uncovered: []
  }
  await act(() => result.current.refreshMessagingSessions())
  expect(ids($messagingSessions.get())).toEqual(['local-tg', 'office-work-tg'])
})

it("an archived chat does not come back from the copies kept of its device's list, and Undo brings it back (#173553)", async () => {
  const { result } = renderHook(() => useSessionListActions({ profileScope: 'all' }))
  const archive = renderHook(() =>
    useArchiveActions({
      runtimeIdByStoredSessionIdRef: { current: new Map() },
      selectedStoredSessionIdRef: { current: null },
      sessionStateByRuntimeIdRef: { current: new Map() },
      startFreshSessionDraft: () => undefined
    })
  ).result
  const listed = () =>
    $sessions
      .get()
      .map(s => `${s.connection_id}:${s.id}`)
      .sort()
  const twins = [row('notes', 'office'), row('notes', 'studio')]
  const officePage = sidebarSnapshotScopeKey('registry:office:http%3A%2F%2Foffice.test', 'all')
  const savedOwners = () => readSidebarSnapshot(officePage)?.map(s => s.connection_id ?? 'office')

  answer = { rows: twins, uncovered: [] }
  await act(() => result.current.refreshSessions())
  // The page the next switch to Office paints first; its own rows name no machine.
  saveSidebarSnapshot(officePage, [row('notes', undefined), row('notes', 'studio')])

  await act(() =>
    archive.current.archiveSession(
      'notes',
      $sessions.get().find(s => s.connection_id === 'office')
    )
  )
  // The project tree of the device on screen never lists Office's chat, so its refresh ends the optimistic hide.
  takeSessionRemovalOwners(['notes'])
  $removedSessionIds.set(new Set())

  answer = { rows: [twins[1]], uncovered: ['office'] }
  await act(() => result.current.refreshSessions())
  expect(listed()).toEqual(['studio:notes'])
  expect(savedOwners()).toEqual(['studio'])

  await act(() => archive.current.unarchiveSession('notes', twins[0]))
  await act(() => result.current.refreshSessions())
  expect(listed()).toEqual(['office:notes', 'studio:notes'])
})

type Lists = [recents: string[], cron: string[], messaging: string[]]

const lists = (): Lists => {
  const owners = (rows: { connection_id?: string; id: string }[]) => rows.map(r => `${r.connection_id}:${r.id}`).sort()

  return [owners($sessions.get()), owners($cronSessions.get()), owners($messagingSessions.get())]
}

/** One change notice of Office, as another client's archive, restore or delete sends it. */
const officeNotice = (detail: ReturnType<typeof row> | undefined, deleted = false) => {
  details = connectionId => (connectionId === 'office' ? detail : undefined)

  return act(() =>
    applySessionsChangeDelta(
      [
        {
          connectionId: 'office',
          deletedIds: new Set(deleted ? ['notes'] : []),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(deleted ? [] : ['notes']),
          treeChanged: false
        }
      ],
      'local'
    )
  )
}

const answerOf = (rows: ReturnType<typeof row>[], uncovered: string[]) => ({
  cron: rows.filter(r => r.source === 'cron'),
  rows: rows.filter(r => r.source !== 'cron'),
  uncovered
})

describe.each([
  ['Recents', 'desktop', 0],
  ['routine runs', 'cron', 1],
  ['Telegram', 'telegram', 2]
] as const)('a chat of a device that goes away, in %s', (_name, source, slice) => {
  const office = row('notes', 'office', source)
  const studio = row('notes', 'studio', source)
  const both = ['office:notes', 'studio:notes']

  const start = async () => {
    const { result } = renderHook(() => useSessionListActions({ profileScope: 'all' }))
    const refresh = () => act(() => result.current.refreshSessions())
    answer = answerOf([office, studio], [])
    await refresh()
    expect(lists()[slice]).toEqual(both)

    return {
      offline: async () => {
        answer = answerOf([studio], ['office'])
        await refresh()
        await refresh()

        return lists()[slice]
      },
      online: async (rows: ReturnType<typeof row>[]) => {
        answer = answerOf(rows, [])
        await refresh()

        return lists()[slice]
      }
    }
  }

  it('stays listed after another client archived and restored it', async () => {
    const device = await start()
    await officeNotice({ ...office, archived: true })
    expect(lists()[slice]).toEqual(['studio:notes'])
    await officeNotice(office)
    expect(lists()[slice]).toEqual(both)

    expect(await device.offline()).toEqual(both)
    expect(await device.online([office, studio])).toEqual(both)
  })

  it('stays gone after an archive, also when it was restored in between', async () => {
    const device = await start()
    await officeNotice({ ...office, archived: true })
    expect(await device.offline()).toEqual(['studio:notes'])

    await officeNotice(office)
    await officeNotice({ ...office, archived: true })
    expect(await device.offline()).toEqual(['studio:notes'])
    expect(await device.online([studio])).toEqual(['studio:notes'])
  })

  it('does not come back from a restore notice that is late for a delete made here', async () => {
    const device = await start()
    let answerRead = (_row: ReturnType<typeof row>) => undefined as void
    const read = new Promise<ReturnType<typeof row>>(resolve => (answerRead = resolve))
    const api = window.hermesDesktop!.api
    window.hermesDesktop!.api = ((request: HermesApiRequest) =>
      request.path.startsWith('/api/sessions/notes') ? read : api(request)) as typeof api
    const late = officeNotice(office)

    dropListedSession('notes', office)
    tombstoneSessions(['notes'], office)
    forgetRemovedChat(office, ['notes'])
    answerRead(office)
    await late
    window.hermesDesktop!.api = api
    takeSessionRemovalOwners(['notes'])
    $removedSessionIds.set(new Set())

    expect(await device.offline()).toEqual(['studio:notes'])
    untombstoneSessions(['notes'], office)
  })
})

it('a chat that moved to another list is remembered only there, and in no saved page of Recents', async () => {
  const { result } = renderHook(() => useSessionListActions({ profileScope: 'all' }))
  const twins = [row('notes', 'office'), row('notes', 'studio')]
  const studioPage = sidebarSnapshotScopeKey('registry:studio:http%3A%2F%2Fstudio.test', 'all')
  const saved = () =>
    readSidebarSnapshot(studioPage)
      ?.map(r => r.connection_id)
      .sort()
  answer = answerOf(twins, [])
  await act(() => result.current.refreshSessions())
  saveSidebarSnapshot(studioPage, twins)

  // Archived elsewhere: out of the page the switch to Studio paints first, until an answer there lists it again.
  await officeNotice({ ...twins[0], archived: true })
  expect(saved()).toEqual(['studio'])
  await officeNotice(twins[0])
  expect(saved()).toEqual(['studio'])
  windowOn('studio')
  await act(() => result.current.refreshSessions())
  expect(saved()).toEqual(['office', 'studio'])

  await officeNotice(row('notes', 'office', 'telegram'))
  answer = answerOf([twins[1]], ['office'])
  await act(() => result.current.refreshSessions())
  await act(() => result.current.refreshSessions())
  expect(lists()).toEqual([['studio:notes'], [], ['office:notes']])
  expect(saved()).toEqual(['studio'])
})

/** Everything Office's gateway says while it is away: Studio's chat only. */
const officeAway = async (refresh: () => Promise<void>, studio: ReturnType<typeof row>[] = []) => {
  answer = answerOf(studio, ['office'])
  await refresh()
  await refresh()
}

const listHook = () => {
  const { result } = renderHook(() => useSessionListActions({ profileScope: 'all' }))

  return () => act(() => result.current.refreshSessions())
}

const archiveHook = () =>
  renderHook(() =>
    useArchiveActions({
      runtimeIdByStoredSessionIdRef: { current: new Map() },
      selectedStoredSessionIdRef: { current: null },
      sessionStateByRuntimeIdRef: { current: new Map() },
      startFreshSessionDraft: () => undefined
    })
  ).result

/** The next project tree without the chat ends its optimistic hide. */
const endOptimisticHide = () => {
  takeSessionRemovalOwners(['notes'])
  $removedSessionIds.set(new Set())
}

describe.each([
  ['Recents', 'desktop', 0],
  ['routine runs', 'cron', 1],
  ['Telegram', 'telegram', 2]
] as const)('what a list gained since the last answer, in %s', (_name, source, slice) => {
  const office = row('notes', 'office', source)
  const other = row('other', 'office', source)

  it('keeps a chat that started there after the last answer', async () => {
    const refresh = listHook()
    answer = answerOf([other], [])
    await refresh()
    await officeNotice(office)
    await officeAway(refresh)
    expect(lists()[slice]).toEqual(['office:notes', 'office:other'])
  })

  it('keeps a chat that was archived, missing from an answer, and restored elsewhere', async () => {
    const refresh = listHook()
    answer = answerOf([office, other], [])
    await refresh()
    await officeNotice({ ...office, archived: true })
    answer = answerOf([other], [])
    await refresh()
    await officeNotice(office)
    await officeAway(refresh)
    expect(lists()[slice]).toEqual(['office:notes', 'office:other'])
  })

  it('keeps an old archived chat that was restored here', async () => {
    const refresh = listHook()
    const archive = archiveHook()
    answer = answerOf([other], [])
    await refresh()
    await act(() => archive.current.unarchiveSession('notes', { ...office, archived: true }))
    await officeAway(refresh)
    expect(lists()[slice]).toEqual(['office:notes', 'office:other'])
  })

  it.each([
    ['archived', () => ({ ...office, archived: true })],
    ['empty', () => ({ ...office, message_count: 0 })],
    ['404', () => Promise.reject(new Error('404: not found'))]
  ])('keeps a live chat when an older %s answer arrives after a newer list', async (_kind, late) => {
    const refresh = listHook()
    answer = answerOf([office, other], [])
    await refresh()
    let release = () => undefined as void
    const gate = new Promise<void>(resolve => (release = resolve))
    const read = gate.then(late) as Promise<ReturnType<typeof row>>
    const notice = officeNotice(read as unknown as ReturnType<typeof row>)
    await refresh()
    release()
    await notice
    expect(lists()[slice]).toEqual(['office:notes', 'office:other'])

    await officeAway(refresh)
    expect(lists()[slice]).toEqual(['office:notes', 'office:other'])
  })

  it('leaves out a removed chat that an older list answer still holds', async () => {
    const refresh = listHook()
    const api = window.hermesDesktop!.api
    answer = answerOf([office, other], [])
    await refresh()

    let release = () => undefined as void
    const gate = new Promise<void>(resolve => (release = resolve))
    window.hermesDesktop!.api = (async (request: HermesApiRequest) => {
      const reply = await api(request)

      if (request.path.startsWith('/api/profiles/sessions')) {
        await gate
      }

      return reply
    }) as typeof api
    const older = refresh()
    window.hermesDesktop!.api = api
    await officeNotice({ ...office, archived: true })
    release()
    await older
    expect(lists()[slice]).toEqual(['office:other'])

    await officeAway(refresh)
    expect(lists()[slice]).toEqual(['office:other'])
  })
})

it('a chat archived here stays gone offline when an older list answer lands after the archive', async () => {
  const refresh = listHook()
  const archive = archiveHook()
  const api = window.hermesDesktop!.api
  const office = row('notes', 'office')
  answer = answerOf([office], [])
  await refresh()

  let release = () => undefined as void
  const gate = new Promise<void>(resolve => (release = resolve))
  window.hermesDesktop!.api = (async (request: HermesApiRequest) => {
    const reply = await api(request)

    if (request.path.startsWith('/api/profiles/sessions')) {
      await gate
    }

    return reply
  }) as typeof api
  const older = refresh()
  window.hermesDesktop!.api = api
  await act(() => archive.current.archiveSession('notes', $sessions.get()[0]))
  release()
  await older
  endOptimisticHide()

  await officeAway(refresh)
  expect(lists()[0]).toEqual([])
})

it("Undo keeps one agent's chat listed offline next to another agent's chat with the same id", async () => {
  const refresh = listHook()
  const archive = archiveHook()
  const agents = () =>
    $sessions
      .get()
      .map(s => s.profile)
      .sort()
  const [own, twin] = ['work', 'home'].map(profile => ({ ...row('notes', 'office'), profile }))
  answer = answerOf([own, twin], [])
  await refresh()

  await act(() =>
    archive.current.archiveSession(
      'notes',
      $sessions.get().find(s => s.profile === 'work')
    )
  )
  endOptimisticHide()
  expect(agents()).toEqual(['home'])
  await act(() => archive.current.unarchiveSession('notes', own))
  await officeAway(refresh)
  expect(agents()).toEqual(['home', 'work'])
})

it('a removed chat that a late answer painted again goes when its device does', async () => {
  const refresh = listHook()
  const office = row('notes', 'office')
  answer = answerOf([office], [])
  await refresh()
  await officeNotice({ ...office, archived: true })
  // Opening the chat by its id lists what an older lookup found.
  $sessions.set([{ ...office }])
  await officeAway(refresh)
  expect(lists()[0]).toEqual([])
})

it('an agent that could not be read keeps its chats, but not a removed one that was painted again', async () => {
  const refresh = listHook()
  const [office, other] = [row('notes', 'office'), row('other', 'office')]
  answer = answerOf([office, other], [])
  await refresh()
  await officeNotice({ ...office, archived: true })
  $sessions.set([{ ...office }, other])
  answer = { ...answerOf([], []), unreadAgents: { office: ['default'] } }
  await refresh()
  expect(lists()[0]).toEqual(['office:other'])
})

it('a pinned chat that another client archived unnoticed is not carried once it is unpinned', async () => {
  const refresh = listHook()
  const other = row('other', 'office')
  answer = answerOf([row('notes', 'office'), other], [])
  await refresh()
  $pinnedSessionIds.set(['notes'])

  // The device answers without it; only the pin keeps it on screen.
  answer = answerOf([other], [])
  await refresh()
  expect(lists()[0]).toEqual(['office:notes', 'office:other'])
  $pinnedSessionIds.set([])
  await officeAway(refresh)
  expect(lists()[0]).toEqual(['office:other'])
})
