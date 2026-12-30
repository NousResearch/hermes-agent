// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { ARTIFACT_MESSAGE_PAGE_SIZE } from '@/app/artifacts/artifact-utils'
import {
  chatKey,
  decodeSnapshot,
  encodeSnapshot,
  ITEM_INDEX_VERSION,
  MAX_ITEMS_PER_CHAT
} from '@/app/artifacts/item-index-snapshot'
import type { HermesConnection } from '@/global'
import type { SessionInfo } from '@/types/hermes'

import {
  $itemIndex,
  _resetItemIndexForTests,
  activeItemIndexOwner,
  ensureChatIndexed,
  ownerIndex,
  ownerItems,
  persistOwner,
  recordChatMessages,
  refreshItemIndex
} from './item-index'
import { $connection } from './session'
import { $removedSessionIds } from './session-removal'

const listAllProfileSessions = vi.fn()
const getSessionMessages = vi.fn()

vi.mock('@/hermes', async () => ({
  ...(await vi.importActual('@/hermes')),
  listAllProfileSessions: (...args: unknown[]) => listAllProfileSessions(...args),
  getSessionMessages: (...args: unknown[]) => getSessionMessages(...args)
}))

const machine = (connectionId: string) =>
  ({ baseUrl: 'http://127.0.0.1:1', connectionId, isFullscreen: false, mode: 'remote' }) as HermesConnection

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

/** Every chat's transcript names one file after its id. */
function serveTranscripts() {
  getSessionMessages.mockImplementation(async (id: string) => ({
    session_id: id,
    messages: [{ role: 'assistant', timestamp: 500, content: `MEDIA:/work/${id}.md` }]
  }))
}

/** The list route's page: newest first, `limit` rows, sources the caller
 *  excluded left out — the backend contract the window relies on. */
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

const values = () => ownerItems(ownerIndex(activeItemIndexOwner()).snapshot).map(item => item.value)

/** A fresh window: memory gone, storage kept. */
function reopen() {
  Object.keys($itemIndex.get()).forEach(persistOwner)
  _resetItemIndexForTests()
}

beforeEach(() => {
  window.localStorage.clear()
  _resetItemIndexForTests()
  $connection.set(null)
  serveTranscripts()
})

afterEach(() => {
  vi.clearAllMocks()
  $removedSessionIds.set(new Set())
})

describe('item index', () => {
  it('paints the stored list on a cold open before any request', async () => {
    serveList([row('a'), row('b')])
    await refreshItemIndex()
    reopen()
    listAllProfileSessions.mockClear()
    getSessionMessages.mockClear()

    expect(values().sort()).toEqual(['/work/a.md', '/work/b.md'])
    expect(listAllProfileSessions).not.toHaveBeenCalled()
    expect(getSessionMessages).not.toHaveBeenCalled()
  })

  it('reads only the chats whose activity changed since the last check', async () => {
    const rows = Array.from({ length: 10 }, (_, index) => row(`c${index}`))

    serveList(rows)
    await refreshItemIndex()
    expect(getSessionMessages).toHaveBeenCalledTimes(10)

    getSessionMessages.mockClear()
    serveList(rows.map(entry => (entry.id === 'c4' ? { ...entry, last_active: 200, message_count: 4 } : entry)))
    await refreshItemIndex()

    expect(getSessionMessages.mock.calls.map(call => call[0])).toEqual(['c4'])
  })

  it('records a streamed item without reading the transcript again', async () => {
    serveList([row('live')])
    await refreshItemIndex()
    getSessionMessages.mockClear()

    recordChatMessages({ connectionId: 'local', profile: 'default', sessionId: 'live' }, [
      { role: 'assistant', content: 'Saved MEDIA:/work/report.pdf', timestamp: 900 }
    ])

    expect(values()).toContain('/work/report.pdf')
    expect(getSessionMessages).not.toHaveBeenCalled()
  })

  it('lists a file the agent made once, however many chats and spellings name it (#164214)', async () => {
    getSessionMessages.mockImplementation(async (id: string) => ({
      session_id: id,
      messages: [
        {
          role: 'tool',
          tool_name: 'write_file',
          timestamp: id === 'made' ? 500 : 600,
          content: JSON.stringify({ files_modified: [id === 'made' ? '/work/poem.md' : '/work/drafts/../poem.md'] })
        },
        { role: 'assistant', timestamp: 700, content: 'Saved it to /work//poem.md' }
      ]
    }))
    serveList([row('made'), row('again')])
    await refreshItemIndex()

    expect(values()).toEqual([expect.stringMatching(/^\/work\/.*poem\.md$/)])

    // A reopened window decodes the stored spelling to the same record a live mention makes.
    reopen()
    recordChatMessages({ connectionId: 'local', profile: 'default', sessionId: 'again' }, [
      {
        role: 'tool',
        tool_name: 'write_file',
        timestamp: 800,
        content: JSON.stringify({ files_modified: ['/work/poem.md'] })
      }
    ])

    const again = Object.values(ownerIndex(activeItemIndexOwner()).snapshot.chats).find(
      chat => chat.sessionId === 'again'
    )

    expect(again?.items).toHaveLength(1)
  })

  it('drops a deleted chat, and another window cannot write it back', async () => {
    serveList([row('keep'), row('gone')])
    await refreshItemIndex()
    persistOwner('local')

    const staleOtherWindow = window.localStorage.getItem('hermes:item-index:v1:local')

    $removedSessionIds.set(new Set(['gone']))
    expect(values()).toEqual(['/work/keep.md'])

    persistOwner('local')
    window.localStorage.setItem('hermes:item-index:v1:local', staleOtherWindow!)
    persistOwner('local')
    _resetItemIndexForTests()

    expect(values()).toEqual(['/work/keep.md'])
  })

  it('keeps two machines apart', async () => {
    $connection.set(machine('homelab'))
    serveList([row('remote-chat')])
    await refreshItemIndex()

    $connection.set(machine('laptop'))
    serveList([row('laptop-chat')])
    await refreshItemIndex()
    reopen()

    expect(values()).toEqual(['/work/laptop-chat.md'])
    $connection.set(machine('homelab'))
    expect(values()).toEqual(['/work/remote-chat.md'])
  })

  it('stops reading when the machine changes mid-refresh, writing nothing into the new one', async () => {
    serveList([row('first'), row('second')])
    getSessionMessages.mockImplementationOnce(async (id: string) => {
      $connection.set(machine('elsewhere'))

      return { session_id: id, messages: [{ role: 'assistant', content: 'MEDIA:/work/first.md', timestamp: 1 }] }
    })

    await refreshItemIndex()

    expect(getSessionMessages).toHaveBeenCalledTimes(1)
    expect(values()).toEqual([])
  })

  it('ignores a stored snapshot of another version, a corrupt one, and a malformed chat', () => {
    const key = 'hermes:item-index:v1:local'

    window.localStorage.setItem(key, '{not json')
    expect(values()).toEqual([])

    _resetItemIndexForTests()
    window.localStorage.setItem(key, JSON.stringify({ v: 99, chats: [], checkedAt: 1, removed: {} }))
    expect(values()).toEqual([])

    _resetItemIndexForTests()
    window.localStorage.setItem(
      key,
      JSON.stringify({
        v: ITEM_INDEX_VERSION,
        checkedAt: 1,
        removed: {},
        chats: [
          {
            s: 'ok',
            p: 'default',
            c: 'local',
            ti: 'Ok',
            a: 1,
            u: 1,
            m: '1:1',
            i: [{ k: 'file', v: '/a.md', h: 'file:///a.md', l: 'a.md', t: 1 }]
          },
          { s: 'bad', p: 'default', c: 'local', ti: 'Bad', a: 'yesterday', u: 1, m: null, i: [] },
          { s: 'mixed', p: 'default', c: 'local', ti: 'Mixed', a: 1, u: 1, m: null, i: [{ k: 'video', v: '/x' }, null] }
        ]
      })
    )

    expect(values()).toEqual(['/a.md'])
    expect(Object.keys($itemIndex.get().local!.snapshot.chats)).toHaveLength(2)
  })

  it('discards a v1 snapshot, which may list read paths, and rebuilds from the transcripts', async () => {
    window.localStorage.setItem(
      'hermes:item-index:v1:local',
      JSON.stringify({
        v: 1,
        checkedAt: 1,
        removed: {},
        chats: [
          {
            s: 'a',
            p: 'default',
            c: 'local',
            ti: 'Chat a',
            a: 100,
            u: 1,
            m: '100:2',
            i: [{ k: 'file', v: '/etc/read-only.md', h: 'file:///etc/read-only.md', l: 'read-only.md', t: 1 }]
          }
        ]
      })
    )

    expect(values()).toEqual([])

    serveList([row('a')])
    await refreshItemIndex()

    expect(getSessionMessages.mock.calls.map(call => call[0])).toEqual(['a'])
    expect(values()).toEqual(['/work/a.md'])
  })

  it('keeps a chat in the window when newer cron runs fill it (#176078)', async () => {
    const cron = Array.from({ length: 30 }, (_, index) => row(`cron-${index}`, 1_000 + index, { source: 'cron' }))

    serveList([...cron, row('chat', 100)])
    await refreshItemIndex()

    expect(getSessionMessages.mock.calls.map(call => call[0])).toEqual(['chat'])
    expect(values()).toEqual(['/work/chat.md'])
  })

  it('keeps a chat that left the list window out of the index across writes', async () => {
    serveList([row('a'), row('b')])
    await refreshItemIndex()
    persistOwner('local')

    serveList([row('a')])
    await refreshItemIndex()
    persistOwner('local')

    expect(values()).toEqual(['/work/a.md'])
    reopen()
    expect(values()).toEqual(['/work/a.md'])
  })

  it('does not rewrite a chat on every refresh when its row carries no activity', async () => {
    serveList([row('quiet', 100, { last_active: undefined })])
    await refreshItemIndex()

    const before = ownerIndex('local').snapshot.chats

    await refreshItemIndex()

    expect(ownerIndex('local').snapshot.chats).toEqual(before)
    expect(Object.values(ownerIndex('local').snapshot.chats)[0]!.lastActive).toBe(0)
  })

  it('keeps a chat whose profile could not be listed this time', async () => {
    serveList([row('a', 100, { profile: 'work' })])
    await refreshItemIndex()

    listAllProfileSessions.mockResolvedValue({ sessions: [], errors: [{ profile: 'work', error: 'locked' }] })
    await refreshItemIndex()

    expect(values()).toEqual(['/work/a.md'])
  })

  it('coalesces concurrent ensureChatIndexed and refreshItemIndex calls into one single-flight walk (#173596)', async () => {
    let release!: () => void
    const gate = new Promise<void>(resolve => {
      release = resolve
    })
    const page = ARTIFACT_MESSAGE_PAGE_SIZE
    const total = page * 2 + 50
    getSessionMessages.mockImplementation(async (id: string, _scope: string | object, opts: { offset?: number; limit?: number }) => {
      if (opts?.offset === page) {
        await gate
      }

      const start = opts?.offset ?? 0
      const count = start === 0 ? page : start === page ? page : 50
      const messages = Array.from({ length: count }, (_, idx) => ({
        id: start + idx + 1,
        role: 'assistant',
        timestamp: 500 + start + idx,
        content: start + idx === 0 ? `MEDIA:/work/${id}-first.md` : 'ok'
      }))

      return { messages, pagination: { limit: page, offset: start, order: 'oldest', returned: count }, session_id: id }
    })

    const target = row('big', 100, { message_count: total })
    serveList([target])

    const calls = [
      ...Array.from({ length: 10 }, () => ensureChatIndexed(target, 'local')),
      refreshItemIndex()
    ]
    release()
    await Promise.all(calls)

    // Exactly 3 pages [0, page, 2*page] — never overlapping duplicate reads.
    expect(getSessionMessages.mock.calls.map(call => call[2]?.offset)).toEqual([0, page, page * 2])
    expect(values()).toEqual(['/work/big-first.md'])
  })

  it('reads only new tail rows incrementally on append/activity change and falls back to full scan if continuity breaks (#173596)', async () => {
    const page = ARTIFACT_MESSAGE_PAGE_SIZE
    const total = page * 2 + 50
    let transcript = Array.from({ length: total }, (_, idx) => ({
      id: idx + 1,
      role: 'assistant',
      timestamp: 500 + idx,
      content: idx === 10 ? 'MEDIA:/work/initial.md' : 'text'
    }))

    getSessionMessages.mockImplementation(async (id: string, _scope: string | object, opts: { offset?: number; limit?: number }) => {
      const start = opts?.offset ?? 0
      const limit = opts?.limit ?? page
      const slice = transcript.slice(start, start + limit)

      return { messages: slice, pagination: { limit, offset: start, order: 'oldest', returned: slice.length }, session_id: id }
    })

    // Initial full index: 3 pages [0, page, 2*page].
    await ensureChatIndexed(row('inc', 100, { message_count: total }), 'local')
    expect(getSessionMessages.mock.calls.map(call => call[2]?.offset)).toEqual([0, page, page * 2])
    expect(values()).toEqual(['/work/initial.md'])

    // 1) Activity-only change (last_active bumped, 0 new messages): 1 overlap probe at total - 1, not 3 pages.
    getSessionMessages.mockClear()
    await ensureChatIndexed(row('inc', 200, { message_count: total }), 'local')
    expect(getSessionMessages.mock.calls.map(call => call[2]?.offset)).toEqual([total - 1])
    expect(values()).toEqual(['/work/initial.md'])

    // 2) Single message appended: 1 incremental read at total - 1 picks up new artifact without rescanning 0..total-2.
    getSessionMessages.mockClear()
    transcript.push({ id: total + 1, role: 'assistant', timestamp: 999, content: 'MEDIA:/work/appended.md' })
    await ensureChatIndexed(row('inc', 300, { message_count: total + 1 }), 'local')
    expect(getSessionMessages.mock.calls.map(call => call[2]?.offset)).toEqual([total - 1])
    expect(values().sort()).toEqual(['/work/appended.md', '/work/initial.md'])

    // 3) Continuity broken (history truncated/rewritten, row at total no longer matches lastRowId): falls back to offset 0.
    getSessionMessages.mockClear()
    transcript = [{ id: 900, role: 'assistant', timestamp: 1200, content: 'MEDIA:/work/rebuilt.md' }]
    await ensureChatIndexed(row('inc', 400, { message_count: 1 }), 'local')
    expect(getSessionMessages.mock.calls.map(call => call[2]?.offset)).toEqual([total, 0])
    expect(values()).toEqual(['/work/rebuilt.md'])
  })

  it('does not resurrect a session deleted while its index read is in flight (#173596)', async () => {
    let release!: () => void
    const gate = new Promise<void>(resolve => {
      release = resolve
    })
    getSessionMessages.mockImplementationOnce(async (id: string) => {
      await gate

      return { messages: [{ id: 1, role: 'assistant', timestamp: 500, content: `MEDIA:/work/${id}.md` }], session_id: id }
    })

    const pending = ensureChatIndexed(row('doomed', 100), 'local')
    $removedSessionIds.set(new Set(['doomed']))
    release()
    await pending

    expect(values()).toEqual([])
  })

  it('falls back to aligned offset-0 pages when an incremental overlap page exceeds maxPageJsonChars (#173596)', async () => {
    const page = ARTIFACT_MESSAGE_PAGE_SIZE
    const big = 'x'.repeat(16_000_000)
    const transcript = Array.from({ length: page + 1 }, (_, idx) => ({
      id: idx + 1,
      role: 'assistant',
      timestamp: 100 + idx,
      content: idx === page - 1 || idx === page ? big : `msg-${idx}`
    }))
    transcript[0]!.content = 'MEDIA:/work/start.md'
    transcript.push({ id: page + 2, role: 'assistant', timestamp: 250, content: 'MEDIA:/work/after-big.md' })

    getSessionMessages.mockImplementation(
      async (id: string, _scope: string | { connectionId: string; profile: string }, opts?: { limit?: number; offset?: number }) => {
        const offset = opts?.offset ?? 0
        const limit = opts?.limit ?? page
        const slice = transcript.slice(offset, offset + limit)
        return {
          messages: slice,
          pagination: { total: transcript.length, limit, offset, has_more: offset + slice.length < transcript.length },
          session_id: id
        }
      }
    )

    const full = [...transcript]
    transcript.splice(page)
    await ensureChatIndexed(row('big-overlap', 100, { message_count: page }), 'local')
    expect(values()).toEqual(['/work/start.md'])

    // Append rows page (16 MiB) and page+1 (after-big.md). Overlap page offset=page-1 contains rows
    // page-1 and page (> 32M), so incremental read must fall back cleanly to aligned offset=0 pages.
    transcript.push(...full.slice(page))
    getSessionMessages.mockClear()
    await ensureChatIndexed(row('big-overlap', 250, { message_count: page + 2 }), 'local')
    expect(getSessionMessages.mock.calls.map(call => call[2]?.offset)).toEqual([page - 1, 0, page])
    expect(values()).toEqual(['/work/after-big.md', '/work/start.md'])
  })

  it('does not retry discarded waiters against a newly active connection when an unpinned read switches owner (#173596)', async () => {
    let release!: () => void
    const gate = new Promise<void>(resolve => {
      release = resolve
    })
    getSessionMessages.mockImplementation(async (id: string) => {
      await gate
      return {
        messages: [{ id: 1, role: 'assistant', timestamp: 100, content: 'MEDIA:/work/local-only.md' }],
        pagination: { total: 1, limit: 100, offset: 0, has_more: false },
        session_id: id
      }
    })

    const unpinned = row('switch-chat', 100)
    const waiters = Array.from({ length: 5 }, () => ensureChatIndexed(unpinned, 'local'))

    $connection.set(machine('remote-b'))
    release()
    await Promise.all(waiters)

    expect(getSessionMessages).toHaveBeenCalledTimes(1)
    expect(values()).toEqual([])
  })

  it('reconciles provisional live items with stored timestamps on next read (#173596)', async () => {
    getSessionMessages.mockResolvedValueOnce({
      messages: [{ id: 1, role: 'assistant', timestamp: 100, content: 'MEDIA:/work/first.md' }],
      pagination: { total: 1, limit: 100, offset: 0, has_more: false },
      session_id: 'live-reconcile'
    })
    await ensureChatIndexed(row('live-reconcile', 100, { message_count: 1 }), 'local')

    recordChatMessages(
      { connectionId: 'local', profile: 'default', sessionId: 'live-reconcile' },
      [{ role: 'assistant', timestamp: 999_999, content: 'MEDIA:/work/second.md' }]
    )
    getSessionMessages.mockClear()
    getSessionMessages.mockResolvedValueOnce({
      messages: [
        { id: 1, role: 'assistant', timestamp: 100, content: 'MEDIA:/work/first.md' },
        { id: 2, role: 'assistant', timestamp: 200, content: 'MEDIA:/work/second.md' }
      ],
      pagination: { total: 2, limit: 100, offset: 0, has_more: false },
      session_id: 'live-reconcile'
    })
    await ensureChatIndexed(row('live-reconcile', 200, { message_count: 2 }), 'local')
    expect(getSessionMessages.mock.calls.map(call => call[2]?.offset)).toEqual([0])
    expect(values()).toEqual(['/work/second.md', '/work/first.md'])
  })

  it('removes files edited out of earlier rows before the anchor on short chats and periodic long-chat reconciliations (#173596)', async () => {
    // 1) Short chat (< 1 page): editing row 1 while keeping row 2 id and appending row 3 drops old.md immediately.
    let shortTranscript = [
      { id: 1, role: 'assistant', timestamp: 100, content: 'MEDIA:/work/old.md' },
      { id: 2, role: 'assistant', timestamp: 101, content: 'ok' }
    ]
    getSessionMessages.mockImplementation(
      async (id: string, _scope: string | { connectionId: string; profile: string }, opts?: { limit?: number; offset?: number }) => {
        const offset = opts?.offset ?? 0
        const limit = opts?.limit ?? 100
        const slice = shortTranscript.slice(offset, offset + limit)
        return {
          messages: slice,
          pagination: { total: shortTranscript.length, limit, offset, has_more: offset + slice.length < shortTranscript.length },
          session_id: id
        }
      }
    )

    await ensureChatIndexed(row('edited-short', 100, { message_count: 2 }), 'local')
    expect(values()).toEqual(['/work/old.md'])

    shortTranscript = [
      { id: 1, role: 'assistant', timestamp: 100, content: 'cleaned up' },
      { id: 2, role: 'assistant', timestamp: 101, content: 'ok' },
      { id: 3, role: 'assistant', timestamp: 200, content: 'MEDIA:/work/new.md' }
    ]
    getSessionMessages.mockClear()
    await ensureChatIndexed(row('edited-short', 200, { message_count: 3 }), 'local')
    expect(getSessionMessages.mock.calls.map(call => call[2]?.offset)).toEqual([0])
    expect(values()).toEqual(['/work/new.md'])
  })

  it('reconciles provisional live items from offset 0 even across a cold reopen while clean snapshots stay incremental (#173596)', async () => {
    const page = ARTIFACT_MESSAGE_PAGE_SIZE
    const total = page + 20
    const transcript = Array.from({ length: total }, (_, idx) => ({
      id: idx + 1,
      role: 'assistant',
      timestamp: 100 + idx,
      content: idx === 0 ? 'MEDIA:/work/history.md' : `msg-${idx}`
    }))
    getSessionMessages.mockImplementation(
      async (id: string, _scope: string | { connectionId: string; profile: string }, opts?: { limit?: number; offset?: number }) => {
        const offset = opts?.offset ?? 0
        const limit = opts?.limit ?? page
        const slice = transcript.slice(offset, offset + limit)
        return {
          messages: slice,
          pagination: { total: transcript.length, limit, offset, has_more: offset + slice.length < transcript.length },
          session_id: id
        }
      }
    )

    // 1) Clean index + persist + simulate cold reopen: clean snapshot must still resume incrementally at total - 1.
    await ensureChatIndexed(row('reopen-chat', 100, { message_count: total }), 'local')
    persistOwner('local')
    _resetItemIndexForTests()

    transcript.push({ id: total + 1, role: 'assistant', timestamp: 300, content: 'MEDIA:/work/appended.md' })
    getSessionMessages.mockClear()
    await ensureChatIndexed(row('reopen-chat', 300, { message_count: total + 1 }), 'local')
    expect(getSessionMessages.mock.calls.map(call => call[2]?.offset)).toEqual([total - 1])
    expect(values()).toEqual(['/work/appended.md', '/work/history.md'])

    // 2) Record a provisional live item that never lands in the transcript, persist, cold-reopen, then append:
    // cursor was invalidated on storage so reopen reconciles from offset 0 and drops rewound.md.
    recordChatMessages(
      { connectionId: 'local', profile: 'default', sessionId: 'reopen-chat' },
      [{ role: 'assistant', timestamp: 400, content: 'MEDIA:/work/rewound.md' }]
    )
    persistOwner('local')
    _resetItemIndexForTests()

    transcript.push({ id: total + 2, role: 'assistant', timestamp: 500, content: 'MEDIA:/work/confirmed.md' })
    getSessionMessages.mockClear()
    await ensureChatIndexed(row('reopen-chat', 500, { message_count: total + 2 }), 'local')
    expect(getSessionMessages.mock.calls.map(call => call[2]?.offset)).toEqual([0, page])
    expect(values()).toEqual(['/work/confirmed.md', '/work/appended.md', '/work/history.md'])
  })

  it('reconciles in-session live turns incrementally from lastRowId while still dropping unconfirmed provisional items', async () => {
    const page = ARTIFACT_MESSAGE_PAGE_SIZE
    const total = page + 20
    const transcript = Array.from({ length: total }, (_, idx) => ({
      id: idx + 1,
      role: 'assistant',
      timestamp: 100 + idx,
      content: idx === 0 ? 'MEDIA:/work/history.md' : `msg-${idx}`
    }))
    getSessionMessages.mockImplementation(
      async (id: string, _scope: unknown, opts?: { limit?: number; offset?: number }) => {
        const offset = opts?.offset ?? 0
        const limit = opts?.limit ?? page
        const slice = transcript.slice(offset, offset + limit)
        return {
          messages: slice,
          pagination: { total: transcript.length, limit, offset, has_more: offset + slice.length < transcript.length },
          session_id: id
        }
      }
    )

    await ensureChatIndexed(row('live-inc', 100, { message_count: total }), 'local')
    recordChatMessages(
      { connectionId: 'local', profile: 'default', sessionId: 'live-inc' },
      [{ role: 'assistant', timestamp: 250, content: 'MEDIA:/work/unconfirmed-live.md' }]
    )
    expect(values()).toContain('/work/unconfirmed-live.md')

    transcript.push({ id: total + 1, role: 'assistant', timestamp: 300, content: 'MEDIA:/work/committed.md' })
    getSessionMessages.mockClear()
    await ensureChatIndexed(row('live-inc', 300, { message_count: total + 1 }), 'local')
    expect(getSessionMessages.mock.calls.map(call => call[2]?.offset)).toEqual([total - 1])
    expect(values()).toEqual(['/work/committed.md', '/work/history.md'])
  })

  it('reads appends incrementally under the item cap and matches a full read once a chat is at it', async () => {
    const page = ARTIFACT_MESSAGE_PAGE_SIZE
    const total = page + 10
    const transcripts: Record<string, Array<{ content: string; id: number; role: string; timestamp: number }>> = {
      'under-cap': Array.from({ length: total }, (_, idx) => ({
        id: idx + 1,
        role: 'assistant',
        timestamp: 100 + idx,
        content: idx < 390 ? `MEDIA:/work/small-${idx}.md` : 'ok'
      })),
      'at-cap': Array.from({ length: total }, (_, idx) => ({
        id: idx + 1,
        role: 'assistant',
        timestamp: 100 + idx,
        content: idx < 410 ? `MEDIA:/work/file-${idx}.md` : 'ok'
      }))
    }
    getSessionMessages.mockImplementation(
      async (id: string, _scope: unknown, opts?: { limit?: number; offset?: number }) => {
        const transcript = transcripts[id]!
        const offset = opts?.offset ?? 0
        const limit = opts?.limit ?? page
        const slice = transcript.slice(offset, offset + limit)
        return {
          messages: slice,
          pagination: { total: transcript.length, limit, offset, has_more: offset + slice.length < transcript.length },
          session_id: id
        }
      }
    )
    // Under the cap an appended artifact is picked up from one overlapping tail page.
    await ensureChatIndexed(row('under-cap', 100, { message_count: total }), 'local')
    expect(Object.values(ownerIndex('local').snapshot.chats).find(chat => chat.sessionId === 'under-cap')!.items).toHaveLength(390)
    transcripts['under-cap']!.push({ content: 'MEDIA:/work/small-new.md', id: total + 1, role: 'assistant', timestamp: 900 })
    getSessionMessages.mockClear()
    await ensureChatIndexed(row('under-cap', 200, { message_count: total + 1 }), 'local')
    expect(getSessionMessages.mock.calls.map(call => call[2]?.offset)).toEqual([total - 1])
    expect(Object.values(ownerIndex('local').snapshot.chats).find(chat => chat.sessionId === 'under-cap')!.items.map(item => item.value)).toContain('/work/small-new.md')

    // At the cap a tail merge would take a repeated, already discarded path as new and evict one
    // the full scan keeps, so the chat is read from offset 0 and matches the full scan exactly.
    await ensureChatIndexed(row('at-cap', 100, { message_count: total }), 'local')
    const capped = Object.values(ownerIndex('local').snapshot.chats).find(chat => chat.sessionId === 'at-cap')!
    expect(capped.items).toHaveLength(MAX_ITEMS_PER_CHAT)
    const before = capped.items.map(item => item.value).sort()

    transcripts['at-cap']!.push({ content: 'MEDIA:/work/file-0.md', id: total + 1, role: 'assistant', timestamp: 900 })
    getSessionMessages.mockClear()
    await ensureChatIndexed(row('at-cap', 200, { message_count: total + 1 }), 'local')
    expect(getSessionMessages.mock.calls.map(call => call[2]?.offset)).toEqual([0, page])
    expect(Object.values(ownerIndex('local').snapshot.chats).find(chat => chat.sessionId === 'at-cap')!.items.map(item => item.value).sort()).toEqual(before)
  })

  it('reconciles a quiet long chat from offset 0 on Library refresh after an earlier edit and single append across reopen (#173596)', async () => {
    const page = ARTIFACT_MESSAGE_PAGE_SIZE
    const total = page + 20
    const transcript = Array.from({ length: total }, (_, idx) => ({
      id: idx + 1,
      role: 'assistant',
      timestamp: 100 + idx,
      content: idx === 0 ? 'MEDIA:/work/old.md' : `msg-${idx}`
    }))
    getSessionMessages.mockImplementation(
      async (id: string, _scope: string | { connectionId: string; profile: string }, opts?: { limit?: number; offset?: number }) => {
        const offset = opts?.offset ?? 0
        const limit = opts?.limit ?? page
        const slice = transcript.slice(offset, offset + limit)
        return {
          messages: slice,
          pagination: { total: transcript.length, limit, offset, has_more: offset + slice.length < transcript.length },
          session_id: id
        }
      }
    )

    // 1) Initial full index.
    const quietRow = row('quiet-long', 100, { message_count: total })
    listAllProfileSessions.mockResolvedValue({ sessions: [quietRow], limit: 30, offset: 0, total: 1 })
    await refreshItemIndex()
    expect(values()).toEqual(['/work/old.md'])

    // 2) Edit row 0 to remove old.md and append a row: append read stays incremental at total - 1.
    transcript[0]!.content = 'edited without file'
    transcript.push({ id: total + 1, role: 'assistant', timestamp: 200, content: 'MEDIA:/work/new.md' })
    const afterAppend = row('quiet-long', 200, { message_count: total + 1 })
    getSessionMessages.mockClear()
    await ensureChatIndexed(afterAppend, 'local')
    expect(getSessionMessages.mock.calls.map(call => call[2]?.offset)).toEqual([total - 1])
    expect(values()).toEqual(['/work/new.md', '/work/old.md'])

    // 3) Chat goes quiet across a cold reopen: Library refresh sees outstanding incrementalReads > 0
    // even though the marker matches, reconciles once from offset 0, drops old.md, and resets counter.
    persistOwner('local')
    _resetItemIndexForTests()
    listAllProfileSessions.mockResolvedValue({ sessions: [afterAppend], limit: 30, offset: 0, total: 1 })
    getSessionMessages.mockClear()
    await refreshItemIndex()
    expect(getSessionMessages.mock.calls.map(call => call[2]?.offset)).toEqual([0, page])
    expect(values()).toEqual(['/work/new.md'])

    // 4) Subsequent Library refresh with unchanged marker makes 0 reads now that counter is reset.
    getSessionMessages.mockClear()
    await refreshItemIndex()
    expect(getSessionMessages).not.toHaveBeenCalled()
  })

  it('reconciles a chat from row 0 on Library refresh when live items clear the cursor of an in-flight tail read (#174721)', async () => {
    const page = ARTIFACT_MESSAGE_PAGE_SIZE
    const total = page + 20
    const transcript = Array.from({ length: total }, (_, idx) => ({
      id: idx + 1,
      role: 'assistant',
      timestamp: 100 + idx,
      content: idx === 0 ? 'MEDIA:/work/history.md' : `msg-${idx}`
    }))
    const invalidateDuringRead = { current: false }

    getSessionMessages.mockImplementation(
      async (id: string, _scope: unknown, opts?: { limit?: number; offset?: number }) => {
        const offset = opts?.offset ?? 0
        const limit = opts?.limit ?? page
        const slice = transcript.slice(offset, offset + limit)

        if (invalidateDuringRead.current) {
          invalidateDuringRead.current = false
          // A streamed turn lands while the tail read is in flight: its provisional item is not in
          // the pages that read returns, and the entry loses the row position it read from.
          recordChatMessages(
            { connectionId: 'local', profile: 'default', sessionId: 'live-during-read' },
            [{ content: 'MEDIA:/work/provisional.md', role: 'assistant', timestamp: 900 }]
          )
        }

        return {
          messages: slice,
          pagination: { total: transcript.length, limit, offset, has_more: offset + slice.length < transcript.length },
          session_id: id
        }
      }
    )

    listAllProfileSessions.mockResolvedValue({
      sessions: [row('live-during-read', 100, { message_count: total })],
      limit: 30,
      offset: 0,
      total: 1
    })
    await refreshItemIndex()
    expect(values()).toEqual(['/work/history.md'])

    // Append one row and record live items during the tail read that lands the new marker.
    transcript.push({ id: total + 1, role: 'assistant', timestamp: 200, content: 'MEDIA:/work/appended.md' })
    const appended = row('live-during-read', 200, { message_count: total + 1 })
    invalidateDuringRead.current = true
    getSessionMessages.mockClear()
    await ensureChatIndexed(appended, 'local')
    expect(getSessionMessages.mock.calls.map(call => call[2]?.offset)).toEqual([total - 1])
    expect(values()).toContain('/work/provisional.md')

    // The marker now matches the row, yet the cursor that read used is gone: the next refresh still
    // owes a full read, which drops the provisional item the transcript never had.
    listAllProfileSessions.mockResolvedValue({ sessions: [appended], limit: 30, offset: 0, total: 1 })
    getSessionMessages.mockClear()
    await refreshItemIndex()
    expect(getSessionMessages.mock.calls.map(call => call[2]?.offset)).toEqual([0, page])
    expect(values()).toEqual(['/work/appended.md', '/work/history.md'])

    // That clean full read clears the debt: a repeated refresh with the same marker reads nothing.
    getSessionMessages.mockClear()
    await refreshItemIndex()
    expect(getSessionMessages).not.toHaveBeenCalled()
  })

  it('counts tail reads interrupted by live items toward periodic reconciliation', async () => {
    const page = ARTIFACT_MESSAGE_PAGE_SIZE
    const transcript = Array.from({ length: page + 1 }, (_, idx) => ({
      id: idx + 1,
      role: 'assistant',
      timestamp: 100 + idx,
      content: idx ? 'ok' : 'MEDIA:/work/old.md'
    }))
    let streaming = false
    getSessionMessages.mockImplementation(async (id: string, _scope: unknown, opts: { limit: number; offset: number }) => {
      const messages = transcript.slice(opts.offset, opts.offset + opts.limit)
      if (streaming && opts.offset > 0) {
        recordChatMessages(
          { connectionId: 'local', profile: 'default', sessionId: id },
          [{ role: 'assistant', timestamp: 900, content: 'MEDIA:/work/live.md' }]
        )
      }
      return { messages, pagination: { total: transcript.length, limit: opts.limit, offset: opts.offset }, session_id: id }
    })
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
    getSessionMessages.mockImplementation(async (id: string, _scope: unknown, opts: { limit: number; offset: number }) => {
      const messages = transcript.slice(opts.offset, opts.offset + opts.limit)
      return { messages, pagination: { total: transcript.length, limit: opts.limit, offset: opts.offset }, session_id: id }
    })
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
    getSessionMessages.mockImplementation(async (id: string, _scope: unknown, opts: { limit: number; offset: number }) => {
      const messages = transcript.slice(opts.offset, opts.offset + opts.limit)
      return { messages, pagination: { total: transcript.length, limit: opts.limit, offset: opts.offset }, session_id: id }
    })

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

  it('reads stale chats with bounded concurrency using 500-message pages', async () => {
    listAllProfileSessions.mockResolvedValue({
      sessions: Array.from({ length: 12 }, (_, i) => row(`s-${i}`, 1000 - i))
    })
    let inFlightCount = 0
    let peak = 0
    const limits = new Set<number>()
    getSessionMessages.mockImplementation(async (_id: string, _scope: unknown, opts: { limit: number }) => {
      limits.add(opts.limit)
      inFlightCount += 1
      peak = Math.max(peak, inFlightCount)
      await new Promise(resolve => setTimeout(resolve, 10))
      inFlightCount -= 1

      return { messages: [], pagination: { limit: opts.limit, offset: 0 } }
    })

    await refreshItemIndex()
    expect(peak).toBeGreaterThan(1)
    expect(peak).toBeLessThanOrEqual(6)
    expect([...limits]).toEqual([ARTIFACT_MESSAGE_PAGE_SIZE])
  })
})

describe('item index writes while a chat streams', () => {
  const KEY = 'hermes:item-index:v1:local'
  const live = { connectionId: 'local', profile: 'default', sessionId: 'live' }

  const streamFile = (name: string) =>
    recordChatMessages(live, [
      { role: 'tool', tool_name: 'write_file', content: `MEDIA:/work/${name}`, timestamp: Date.now() }
    ])

  const stored = () => decodeSnapshot(window.localStorage.getItem(KEY))
  const storedValues = () => ownerItems(stored()).map(item => item.value)

  beforeEach(() => {
    vi.useFakeTimers({ now: 1_800_000_000_000, toFake: ['setTimeout', 'clearTimeout', 'Date'] })
  })

  afterEach(() => {
    vi.useRealTimers()
  })

  it('writes a burst of streamed items a few times, not once per item', () => {
    const setItem = vi.spyOn(window.localStorage, 'setItem')

    // 30 s of a tool result every 50 ms.
    for (let tick = 0; tick < 600; tick += 1) {
      streamFile(`file-${tick}.md`)
      vi.advanceTimersByTime(50)
    }

    vi.advanceTimersByTime(10_000)

    expect(setItem.mock.calls.filter(([key]) => key === KEY).length).toBeLessThanOrEqual(7)
    expect(storedValues()).toContain('/work/file-599.md')
  })

  it('merges what another window wrote between two writes, and writes at once when the window hides', () => {
    streamFile('mine-1.md')
    vi.advanceTimersByTime(10_000)

    // Another window adds a chat; no storage event has reached this one yet.
    const theirs = stored()
    const chat = { ...Object.values(theirs.chats)[0]!, key: chatKey('local', 'default', 'other'), sessionId: 'other' }

    chat.items = chat.items.map(item => ({ ...item, value: '/work/theirs.md', id: 'other:/work/theirs.md' }))
    window.localStorage.setItem(KEY, encodeSnapshot({ ...theirs, chats: { ...theirs.chats, [chat.key]: chat } }))

    streamFile('mine-2.md')
    window.dispatchEvent(new Event('pagehide'))

    expect(storedValues()).toEqual(expect.arrayContaining(['/work/mine-1.md', '/work/mine-2.md', '/work/theirs.md']))
  })
})
