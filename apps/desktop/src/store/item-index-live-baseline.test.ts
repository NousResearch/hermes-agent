// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { ARTIFACT_MESSAGE_PAGE_SIZE } from '@/app/artifacts/artifact-utils'
import { chatKey, encodeSnapshot } from '@/app/artifacts/item-index-snapshot'
import type { SessionInfo } from '@/types/hermes'

import {
  _resetItemIndexForTests,
  ensureChatIndexed,
  ownerIndex,
  recordChatMessages,
  refreshItemIndex
} from './item-index'

const listAllProfileSessions = vi.fn()
const getSessionMessages = vi.fn()

vi.mock('@/hermes', async () => ({
  ...(await vi.importActual('@/hermes')),
  listAllProfileSessions: (...args: unknown[]) => listAllProfileSessions(...args),
  getSessionMessages: (...args: unknown[]) => getSessionMessages(...args)
}))

const row = (id: string, lastActive = 100, overrides: Partial<SessionInfo> = {}): SessionInfo =>
  ({
    id,
    title: `Chat ${id}`,
    profile: 'default',
    last_active: lastActive,
    message_count: 2,
    started_at: 1,
    ...overrides
  }) as SessionInfo

const values = () =>
  Object.values(ownerIndex('local').snapshot.chats).flatMap(chat => chat.items.map(item => item.value))

/** The list route's page: newest first, `limit` rows, sources the caller excluded left out. */
function serveList(rows: SessionInfo[]) {
  listAllProfileSessions.mockImplementation(
    async (
      limit: number,
      _minMessages: number,
      _archived: string,
      _order: string,
      _profile: string,
      filter: { excludeSources?: string[] } = {}
    ) => ({
      sessions: rows.filter(entry => !filter.excludeSources?.includes(entry.source ?? '')).slice(0, limit),
      limit,
      offset: 0,
      total: rows.length
    })
  )
}

beforeEach(() => {
  window.localStorage.clear()
  _resetItemIndexForTests()
})

afterEach(() => {
  vi.clearAllMocks()
})

describe('item index live baselines', () => {
  it('counts tail reads interrupted by live items toward periodic reconciliation', async () => {
    const page = ARTIFACT_MESSAGE_PAGE_SIZE
    const transcript = Array.from({ length: page + 1 }, (_, idx) => ({
      id: idx + 1,
      role: 'assistant',
      timestamp: 100 + idx,
      content: idx ? 'ok' : 'MEDIA:/work/old.md'
    }))
    let streaming = false
    getSessionMessages.mockImplementation(
      async (id: string, _scope: unknown, opts: { limit: number; offset: number }) => {
        const messages = transcript.slice(opts.offset, opts.offset + opts.limit)
        if (streaming && opts.offset > 0) {
          recordChatMessages({ connectionId: 'local', profile: 'default', sessionId: id }, [
            { role: 'assistant', timestamp: 900, content: 'MEDIA:/work/live.md' }
          ])
        }
        return {
          messages,
          session_id: id,
          pagination: { total: transcript.length, limit: opts.limit, offset: opts.offset }
        }
      }
    )
    const refresh = async () => {
      serveList([row('busy', transcript.length, { message_count: transcript.length })])
      await refreshItemIndex()
    }

    await refresh()
    expect(values()).toEqual(['/work/old.md'])

    // Row 0 is edited out; five tail reads are interrupted by a live item, so the sixth refresh must
    // still owe (and pay for) a full read that drops old.md.
    transcript[0]!.content = 'edited out'
    for (let i = 1; i <= 6; i += 1) {
      transcript.push({ id: transcript.length + 1, role: 'assistant', timestamp: 800 + i, content: 'ok' })
      streaming = i <= 5
      await refresh()
      if (i === 1) {
        expect(values()).toContain('/work/live.md')
      }
    }

    expect(values()).not.toContain('/work/old.md')
  })

  it('drops a saved live baseline when another window replaces the chat with a newer full read', async () => {
    const page = ARTIFACT_MESSAGE_PAGE_SIZE
    const total = page + 20
    const transcript = Array.from({ length: total }, (_, idx) => ({
      id: idx + 1,
      role: 'assistant',
      timestamp: 100 + idx,
      content: idx === 0 ? 'MEDIA:/work/old.md' : 'ok'
    }))
    getSessionMessages.mockImplementation(
      async (id: string, _scope: unknown, opts: { limit: number; offset: number }) => {
        const messages = transcript.slice(opts.offset, opts.offset + opts.limit)
        return {
          messages,
          session_id: id,
          pagination: { total: transcript.length, limit: opts.limit, offset: opts.offset }
        }
      }
    )
    const live = { connectionId: 'local', profile: 'default', sessionId: 'shared' }

    await ensureChatIndexed(row('shared', 100, { message_count: total }), 'local')
    expect(values()).toEqual(['/work/old.md'])

    recordChatMessages(live, [{ role: 'assistant', timestamp: 900, content: 'MEDIA:/work/ours.md' }])
    expect(values()).toContain('/work/ours.md')

    // Another window finished a newer full read after row 0 was edited to drop old.md.
    const storageKeyName = 'hermes:item-index:v1:local'
    const key = chatKey('local', 'default', 'shared')
    const snapshot = ownerIndex('local').snapshot
    const replaced = {
      ...snapshot,
      chats: {
        ...snapshot.chats,
        [key]: {
          ...snapshot.chats[key]!,
          indexedCount: total,
          items: [],
          lastRowId: total,
          marker: `100:${total}`,
          needsFullRead: undefined,
          updatedAt: Date.now() + 10_000
        }
      }
    }
    const encoded = encodeSnapshot(replaced)

    window.localStorage.setItem(storageKeyName, encoded)
    window.dispatchEvent(new StorageEvent('storage', { key: storageKeyName, newValue: encoded }))
    expect(values()).toEqual([])

    // The next live turn must reconcile from the adopted read, not the replaced baseline.
    recordChatMessages(live, [{ role: 'assistant', timestamp: 901, content: 'MEDIA:/work/next.md' }])
    expect(values()).toEqual(['/work/next.md'])
    transcript.push({ id: total + 1, role: 'assistant', timestamp: 902, content: 'ok' })
    getSessionMessages.mockClear()
    await ensureChatIndexed(row('shared', 200, { message_count: total + 1 }), 'local')

    expect(values()).toEqual([])
  })

  it('applies the renamed chat title to items merged from a saved live baseline', async () => {
    const page = ARTIFACT_MESSAGE_PAGE_SIZE
    const total = page + 10
    const transcript = Array.from({ length: total }, (_, idx) => ({
      id: idx + 1,
      role: 'assistant',
      timestamp: 100 + idx,
      content: idx === 0 ? 'MEDIA:/work/history.md' : 'ok'
    }))
    getSessionMessages.mockImplementation(
      async (id: string, _scope: unknown, opts: { limit: number; offset: number }) => {
        const messages = transcript.slice(opts.offset, opts.offset + opts.limit)
        return {
          messages,
          session_id: id,
          pagination: { total: transcript.length, limit: opts.limit, offset: opts.offset }
        }
      }
    )

    serveList([row('renamed', 100, { message_count: total })])
    await refreshItemIndex()
    expect(values()).toEqual(['/work/history.md'])

    recordChatMessages({ connectionId: 'local', profile: 'default', sessionId: 'renamed' }, [
      { role: 'assistant', timestamp: 900, content: 'MEDIA:/work/live.md' }
    ])
    transcript.push({ id: total + 1, role: 'assistant', timestamp: 901, content: 'ok' })
    serveList([row('renamed', 200, { message_count: total + 1, title: 'Renamed' })])
    getSessionMessages.mockClear()
    await refreshItemIndex()

    const chat = Object.values(ownerIndex('local').snapshot.chats).find(entry => entry.sessionId === 'renamed')!
    expect(chat.title).toBe('Renamed')
    expect(chat.items.map(item => item.value)).toEqual(['/work/history.md'])
    expect(chat.items.every(item => item.sessionTitle === 'Renamed')).toBe(true)
  })
})
