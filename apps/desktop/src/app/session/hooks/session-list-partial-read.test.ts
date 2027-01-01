// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from 'vitest'

import type { SidebarSessionsResponse } from '@/api/sessions'
import { $agentChatDepths } from '@/store/agent-chat-pages'
import { agentReads } from '@/store/agent-reads'
import { agentSidebarKey } from '@/store/agent-sidebar-preferences'
import { _resetCoveredSessionRowsForTests } from '@/store/covered-session-rows'
import { isDeltaTargetCurrent, nextDeltaFenceTick, resetDeltaRefreshWatermarks } from '@/store/delta-refresh-watermarks'
import { loadArchivedSessions } from '@/store/sidebar-archive'
import type { PaginatedSessions, SessionInfo } from '@/types/hermes'

import {
  type RegistrySessionSource,
  uncoveredRegistryConnections,
  unreadAgents
} from '../../../../electron/profile-session-routing'
import { mergeRegistrySessionRows } from '../../../../electron/registry-session-merge'

import { withAgentPages } from './agent-recents'
import { reconcileCoveredSlicePage } from './session-list-refresh-coverage'

const listAllProfileSessions = vi.hoisted(() => vi.fn())

vi.mock('@/hermes', async original => ({ ...(await original<object>()), listAllProfileSessions }))
vi.mock('@/api/sessions', async original => ({ ...(await original<object>()), listAllProfileSessions }))

type Row = { id: string; profile: string }
type Agents = Record<string, string[]>

// What the sidebar shows of each agent, and what the machine holds by the time of the refresh.
const BEFORE = ['kept', 'deleted', 'archived', 'before-compaction']
const NOW = ['kept', 'after-compaction']
const CHATS = [...BEFORE, 'after-compaction']

const rowsOf = (agents: Agents): Row[] =>
  Object.entries(agents).flatMap(([profile, ids]) => ids.map(id => ({ id, last_active: 1, profile, started_at: 1 })))

const shown = (machine: string | undefined, agents: string[]) =>
  rowsOf(Object.fromEntries(agents.map(name => [name, BEFORE]))).map(row => ({
    ...row,
    connection_id: machine
  })) as SessionInfo[]

const failure = (profile: string) => ({ error: 'Could not read the session store.', profile })

interface Primary {
  /** The saved machine the primary is; null for a remote primary without a saved id. */
  owner: null | string
  data: { errors?: object[]; sessions: Row[] }
}

const studio: Primary = { data: { sessions: [] }, owner: 'studio' }

const saved = [
  { id: 'local', kind: 'local' },
  { id: 'studio', kind: 'remote' },
  { id: 'office', kind: 'ssh' }
]

/** The answer `mergeRemoteProfileSessions` (main.ts) gives for these reads. */
async function answerOf(
  { data, owner }: Primary,
  source: null | RegistrySessionSource,
  reply: (backend: unknown, path: string) => unknown
): Promise<PaginatedSessions> {
  const sessions = data.sessions.map(row => ({ ...row, ...(owner ? { connection_id: owner } : {}) })) as unknown[]
  const answered = new Set(owner && !data.errors ? [owner] : [])
  const missed = new Map<string, string[]>()

  await mergeRegistrySessionRows(
    source ? [source] : [],
    new URLSearchParams({ limit: '20' }),
    async (backend, path) => reply(backend, path),
    sessions,
    {},
    {},
    answered,
    undefined,
    undefined,
    missed
  )

  return JSON.parse(
    JSON.stringify({
      errors: data.errors,
      sessions,
      uncovered_connections: uncoveredRegistryConnections(saved, answered, false),
      ...unreadAgents(missed, answered, owner, data)
    })
  )
}

/** One refresh of the sidebar: the agents the user paged are read again on their own first. */
async function refresh(recents: PaginatedSessions, previous: SessionInfo[], defaultOwner: null | string) {
  const empty = { sessions: [] }

  const { answer } = await withAgentPages(
    { cron: empty, messaging: empty, recents } as unknown as SidebarSessionsResponse,
    { owner: defaultOwner, scope: 'all' }
  )

  return reconcileCoveredSlicePage({
    agentWasRead: agentReads(answer.recents as PaginatedSessions),
    defaultOwner,
    errors: answer.recents.errors,
    incoming: answer.recents.sessions as SessionInfo[],
    previous,
    slice: 'recents',
    uncoveredConnections: answer.recents.uncovered_connections
  })
}

const chatsOf = (rows: SessionInfo[], agent: string) =>
  rows
    .filter(row => row.profile === agent && row.connection_id !== 'studio')
    .map(row => row.id)
    .toSorted()

const shared = (kind: string): RegistrySessionSource => ({
  backends: [{ descriptor: 'office', profileLabel: null }],
  connectionId: 'office',
  kind
})

const own = (connectionId: string, kind: string, ...agents: string[]): RegistrySessionSource => ({
  backends: agents.map(name => ({ descriptor: name, profileLabel: name })),
  connectionId,
  kind
})

type State = 'deleted' | 'overridden' | 'read' | 'unread'

/** A refresh in which the machine's agent `work` is in this state; its other agent answers. */
type Machine = (state: State) => Promise<PaginatedSessions>

const aggregate = (state: State) => ({
  ...(state === 'unread' ? { errors: [failure('work')] } : {}),
  sessions: rowsOf(state === 'read' ? { default: NOW, work: NOW } : { default: NOW })
})

const flat = (state: State) => (backend: unknown, path: string) => {
  if (path.startsWith('/api/profiles/') || (backend === 'work' && state === 'unread')) {
    throw new Error('404: not here')
  }

  return { sessions: NOW.map(id => ({ id })) }
}

const MACHINES: Record<string, { id?: string; keepsUnread: boolean; owner?: string; read: Machine }> = {
  'a gateway that lists all its agents': {
    id: 'office',
    keepsUnread: true,
    read: state => answerOf(studio, shared('remote'), () => aggregate(state))
  },
  'an older SSH gateway with one backend per agent': {
    id: 'office',
    keepsUnread: true,
    read: state =>
      answerOf(studio, own('office', 'ssh', ...(state === 'deleted' ? ['default'] : ['default', 'work'])), flat(state))
  },
  'a gateway that is also the primary': {
    id: 'office',
    keepsUnread: true,
    owner: 'office',
    read: state => answerOf({ data: aggregate(state), owner: 'office' }, shared('ssh'), () => aggregate(state))
  },
  'a remote primary without a saved id': {
    keepsUnread: true,
    read: state => answerOf({ data: aggregate(state), owner: null }, null, () => null)
  },
  // As before this change: an agent of this device that is not running, or has its own remote, leaves the list.
  'this device': {
    id: 'local',
    keepsUnread: false,
    read: state =>
      answerOf(studio, own('local', 'local', ...(state === 'read' ? ['default', 'work'] : ['default'])), flat('read'))
  }
}

beforeEach(() => {
  _resetCoveredSessionRowsForTests()
  resetDeltaRefreshWatermarks()
  $agentChatDepths.set({})
  listAllProfileSessions.mockReset()
})

describe.each(Object.entries(MACHINES))('%s', (_name, { id, keepsUnread, owner = null, read }) => {
  const before = shown(id, ['default', 'work'])

  // Only an agent of this device can be pointed at a remote of its own.
  const states = ['read', 'unread', 'read next time', 'reread', 'deleted', ...(id === 'local' ? ['overridden'] : [])]

  describe.each(states as (State | 'read next time' | 'reread')[])('agent %s', state => {
    const list = async () => {
      if (state === 'read next time') {
        return refresh(await read('read'), await refresh(await read('unread'), before, owner), owner)
      }

      if (state !== 'reread') {
        return refresh(await read(state), before, owner)
      }

      // The user paged this agent: it is asked again on its own, and answers.
      $agentChatDepths.set({ [agentSidebarKey({ connectionId: id ?? null, profile: 'work' })]: 50 })
      listAllProfileSessions.mockResolvedValue({
        sessions: NOW.map(chat => ({ connection_id: id, id: chat, last_active: 1, profile: 'work', started_at: 1 })),
        total: NOW.length
      })

      return refresh(await read('unread'), before, owner)
    }

    const known = state === 'read' || state === 'read next time' || (state === 'reread' && id !== undefined && !owner)
    // An agent the primary itself failed on is not asked again: its error keeps its chats, as before.
    const kept = keepsUnread && !known && (state === 'unread' || state === 'reread')

    it.each(CHATS)('chat %s', async chat => {
      const rows = await list()

      expect(chatsOf(rows, 'work').includes(chat)).toBe(known ? NOW.includes(chat) : kept && BEFORE.includes(chat))
      expect(chatsOf(rows, 'default').includes(chat)).toBe(NOW.includes(chat))
    })
  })
})

it('counts an agent as read when only one of two reads of its machine missed it', async () => {
  const data = { sessions: rowsOf({ default: NOW, work: NOW }) }
  const answer = await answerOf({ data, owner: 'office' }, shared('ssh'), () => aggregate('unread'))

  expect(answer.unread_agents).toBeUndefined()
  expect(chatsOf(await refresh(answer, shown('office', ['work']), 'office'), 'work')).toEqual(NOW.toSorted())
})

it('names nothing for a machine that did not answer: it is uncovered as a whole', async () => {
  const answer = await answerOf(studio, own('office', 'ssh', 'default', 'work'), () => {
    throw new Error('offline')
  })

  expect(answer.unread_agents).toBeUndefined()
  expect(answer.uncovered_connections).toContain('office')
})

it('replaces the chats of a remote that runs as a named agent', async () => {
  const answer = await answerOf(studio, shared('remote'), (_backend, path) => {
    if (path.startsWith('/api/profiles/')) {
      throw new Error('404: not here')
    }

    return { sessions: rowsOf({ work: NOW }) }
  })

  expect(chatsOf(await refresh(answer, shown('office', ['work']), null), 'work')).toEqual(NOW.toSorted())
})

it('an archive refresh still outranks older replies for the machines it covers', async () => {
  const answer = await answerOf(studio, shared('remote'), () => aggregate('unread'))
  const older = nextDeltaFenceTick()
  listAllProfileSessions.mockResolvedValue({ ...answer, total: 0, uncovered_connections: [] })
  await loadArchivedSessions()

  expect(isDeltaTargetCurrent('archived', { connectionId: 'office', profile: 'default' }, older)).toBe(false)
  expect(isDeltaTargetCurrent('archived', { connectionId: null, profile: 'default' }, older)).toBe(false)
})
