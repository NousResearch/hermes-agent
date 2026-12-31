import { beforeEach, expect, it } from 'vitest'

import { _resetCoveredSessionRowsForTests } from '@/store/covered-session-rows'
import type { PaginatedSessions, SessionInfo } from '@/types/hermes'

import {
  fetchOwnedPrimarySessions,
  fetchRegistrySessionRows,
  type PartialReads,
  type RegistrySessionSource,
  uncoveredRegistryConnections
} from '../../../../electron/profile-session-routing'
import { mergeRegistrySessionRows } from '../../../../electron/registry-session-merge'

import { reconcileCoveredSlicePage } from './session-list-refresh-coverage'

const chat = (connection_id: string | undefined, profile: string, id: string) =>
  ({ connection_id, id, last_active: 1, profile, started_at: 1 }) as unknown as SessionInfo

const names = (rows: readonly SessionInfo[]) =>
  rows.map(row => `${row.connection_id ?? '-'}/${row.profile}/${row.id}`).toSorted()

// The window is on the remote primary `studio`; `office` or This device is spliced into its answer.
const saved = [
  { id: 'local', kind: 'local' },
  { id: 'studio', kind: 'remote' },
  { id: 'office', kind: 'ssh' }
]

type Reply = (descriptor: unknown, path: string) => unknown

async function refresh(source: RegistrySessionSource, onScreen: SessionInfo[], reply: Reply): Promise<string[]> {
  const answered = new Set(['studio'])
  const partial: PartialReads = {}

  const rows = await fetchRegistrySessionRows(
    [source],
    new URLSearchParams({ limit: '20' }),
    async (descriptor, path) => reply(descriptor, path),
    undefined,
    answered,
    partial
  )

  const answer = JSON.parse(JSON.stringify({ partial, rows })) as {
    partial: PaginatedSessions['partial_connections']
    rows: SessionInfo[]
  }

  return names(
    reconcileCoveredSlicePage({
      defaultOwner: null,
      incoming: answer.rows,
      partialConnections: answer.partial,
      previous: onScreen,
      slice: 'recents',
      uncoveredConnections: uncoveredRegistryConnections(saved, answered, false)
    })
  )
}

const office = [chat('office', 'default', 'kept'), chat('office', 'default', 'gone'), chat('office', 'work', 'w1')]

const ownBackends = (connectionId: string, kind: string, ...profiles: string[]) => ({
  backends: profiles.map(profile => ({ descriptor: profile, profileLabel: profile })),
  connectionId,
  kind
})

beforeEach(_resetCoveredSessionRowsForTests)

it('keeps the chats of a profile that failed while its gateway answered for the others', async () => {
  const list = await refresh({ ...ownBackends('office', 'ssh'), backends: [{ descriptor: 'o', profileLabel: 'default' }] }, office, () => ({
    errors: [{ error: 'database is locked', profile: 'work' }],
    sessions: [{ id: 'kept', profile: 'default' }]
  }))

  expect(list).toEqual(['office/default/kept', 'office/work/w1'])
})

it('keeps the chats of profiles an older gateway serves from backends that did not answer or are not connected', async () => {
  const onScreen = [...office, chat('office', 'idle', 'i1')]

  const list = await refresh(ownBackends('office', 'ssh', 'default', 'work'), onScreen, (descriptor, path) => {
    if (descriptor !== 'default' || path.startsWith('/api/profiles/')) {
      throw new Error('404')
    }

    return { sessions: [{ id: 'kept' }] }
  })

  expect(list).toEqual(['office/default/kept', 'office/idle/i1', 'office/work/w1'])
})

it("keeps This device's other profiles when only one of them is running, until they are deleted", async () => {
  const onScreen = [chat('local', 'default', 'gone'), chat('local', 'work', 'w1'), chat('local', 'deleted', 'd1')]
  const source = { ...ownBackends('local', 'local', 'default'), profilesOnDisk: ['default', 'work'] }

  expect(await refresh(source, onScreen, () => ({ sessions: [{ id: 'new' }] }))).toEqual(['local/default/new', 'local/work/w1'])
})

it('drops what is gone from a gateway that answered for all its profiles', async () => {
  const source = { ...ownBackends('office', 'ssh'), backends: [{ descriptor: 'o', profileLabel: 'default' }] }

  expect(await refresh(source, office, () => ({ sessions: [{ id: 'kept', profile: 'default' }] }))).toEqual(['office/default/kept'])
})

it('does not take the rows of a remote primary it read for those of an unread This device', () => {
  const page = reconcileCoveredSlicePage({
    defaultOwner: null,
    incoming: [],
    previous: [chat(undefined, 'default', 'deleted-on-the-primary'), chat('local', 'default', 'mine')],
    uncoveredConnections: ['local']
  })

  expect(names(page)).toEqual(['local/default/mine'])
})

/** A window pinned to `office`: the primary is read first, then This device's pool, where only the default agent runs. */
async function pinnedRefresh(primary: object, onScreen: SessionInfo[], answer: object): Promise<string[]> {
  const params = new URLSearchParams({ limit: '20', profile: 'all' })

  const aggregate = {
    fetchJsonForGlobalRemote: async () => answer,
    globalRemote: false,
    primaryProfileRemoteOverride: false,
    servedBy: async () => primary
  }

  const { data, owner } = await fetchOwnedPrimarySessions(params, async () => answer, { aggregate }, 'office')
  const rows = [...(data.sessions as unknown[])]
  const answered = new Set(owner ? [owner] : [])
  const partial: PartialReads = {}

  await mergeRegistrySessionRows(
    [{ ...ownBackends('local', 'local', 'default'), profilesOnDisk: ['default', 'work'] }],
    params,
    async () => ({ sessions: [{ id: 'd1' }] }),
    rows,
    {},
    {},
    answered,
    undefined,
    undefined,
    partial,
    { data, owner }
  )

  return names(
    reconcileCoveredSlicePage({
      defaultOwner: 'office',
      incoming: rows as SessionInfo[],
      partialConnections: partial,
      previous: onScreen,
      slice: 'recents',
      uncoveredConnections: uncoveredRegistryConnections(saved.slice(0, 1), answered, owner === 'local')
    })
  )
}

const mine = [chat('local', 'default', 'd1'), chat('local', 'work', 'archived'), chat('local', 'work', 'before-compaction')]

it('drops an archived chat and lists a compacted one once when the primary read This device in full', async () => {
  const answer = { sessions: [{ id: 'd1', profile: 'default' }, { id: 'after-compaction', profile: 'work' }] }

  expect(await pinnedRefresh({ mode: 'local' }, mine, answer)).toEqual(['local/default/d1', 'local/work/after-compaction'])
})

it('keeps the chats of a profile that no read of This device covered', async () => {
  const answer = { errors: [{ error: 'database is locked', profile: 'work' }], sessions: [{ id: 'd1', profile: 'default' }] }
  const all = ['local/default/d1', 'local/work/archived', 'local/work/before-compaction']

  expect(await pinnedRefresh({ mode: 'local' }, mine, answer)).toEqual(all)
})

it('does not count a remote primary without a saved id as a read of This device', async () => {
  const answer = { sessions: [{ id: 'r1', profile: 'work' }] }
  const list = await pinnedRefresh({ mode: 'remote' }, mine, answer)

  expect(list).toEqual(['-/work/r1', 'local/default/d1', 'local/work/archived', 'local/work/before-compaction'])
})
