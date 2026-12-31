import { beforeEach, expect, it } from 'vitest'

import { _resetCoveredSessionRowsForTests } from '@/store/covered-session-rows'
import type { PaginatedSessions, SessionInfo } from '@/types/hermes'

import {
  fetchRegistrySessionRows,
  type PartialReads,
  type RegistrySessionSource,
  uncoveredRegistryConnections
} from '../../../../electron/profile-session-routing'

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
