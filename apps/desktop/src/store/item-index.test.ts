// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { chatKey, decodeSnapshot, encodeSnapshot, ITEM_INDEX_VERSION } from '@/app/artifacts/item-index-snapshot'
import type { HermesConnection } from '@/global'
import { BrowserApiError } from '@/lib/browser-transport'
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
type Stat = (
  owner: { connectionId: null | string; profile: null | string },
  request: { path: string }
) => Promise<unknown>
const stat = vi.fn<Stat>()

vi.mock('@/api/client', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  hermesApiAs: (...args: Parameters<Stat>) => stat(...args)
}))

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

function serveList(rows: SessionInfo[]) {
  listAllProfileSessions.mockResolvedValue({ sessions: rows, limit: 30, offset: 0, total: rows.length })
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
  stat.mockResolvedValue({})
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

  it('drops a local file the gateway reports gone on a later refresh, without reading its chat again', async () => {
    getSessionMessages.mockImplementation(async (id: string) => ({
      session_id: id,
      messages: [
        { role: 'assistant', timestamp: 500, content: 'Saved /work/gone.md and /work/kept.md; docs: https://example.com' }
      ]
    }))
    serveList([row('a')])
    await refreshItemIndex()
    expect(values().sort()).toEqual(['/work/gone.md', '/work/kept.md', 'https://example.com'])

    // The file leaves the disk; the chat itself did not change.
    stat.mockImplementation(async (_owner, request) => {
      if (request.path.includes(encodeURIComponent('/work/gone.md'))) {
        throw new BrowserApiError(404, '{"detail":"File not found"}')
      }

      return {}
    })
    getSessionMessages.mockClear()
    await refreshItemIndex()

    expect(getSessionMessages).not.toHaveBeenCalled()
    expect(values().sort()).toEqual(['/work/kept.md', 'https://example.com'])

    // A reopened window keeps the pruned list.
    reopen()
    expect(values().sort()).toEqual(['/work/kept.md', 'https://example.com'])
  })

  it('asks about a file once per refresh and gateway, however many chats name it', async () => {
    getSessionMessages.mockImplementation(async (id: string) => ({
      session_id: id,
      messages: [{ role: 'assistant', timestamp: 500, content: 'Saved /work/shared.md' }]
    }))
    serveList([row('one'), row('two'), row('other', 100, { connection_id: 'homelab', profile: 'work' })])
    await refreshItemIndex()
    stat.mockClear()

    await refreshItemIndex()

    const asked = stat.mock.calls.map(([owner, request]) => [
      owner.connectionId,
      owner.profile,
      decodeURIComponent(request.path)
    ])

    expect(asked).toEqual([
      [null, 'default', '/api/fs/stat?path=/work/shared.md'],
      ['homelab', 'work', '/api/fs/stat?path=/work/shared.md']
    ])
  })

  it('drops a dead record an incremental tail read kept, in the same refresh', async () => {
    // Long enough for a tail read: a shorter chat is re-read from 0.
    let transcript = Array.from({ length: 120 }, (_, index) => ({
      id: index + 1,
      role: 'assistant',
      timestamp: 500 + index,
      content: index === 0 ? 'Saved /work/gone.md' : 'text'
    }))

    getSessionMessages.mockImplementation(
      async (id: string, _scope: unknown, opts: { limit: number; offset: number }) => {
        const slice = transcript.slice(opts.offset, opts.offset + opts.limit)

        return {
          session_id: id,
          messages: slice,
          pagination: { limit: opts.limit, offset: opts.offset, order: 'oldest', returned: slice.length }
        }
      }
    )
    serveList([row('inc', 100, { message_count: 120 })])
    await refreshItemIndex()
    expect(values()).toEqual(['/work/gone.md'])

    // The file leaves and the chat gains a message: only the tail is read, and the record the
    // tail read kept from the first read is asked about again.
    stat.mockImplementation(async (_owner, request) => {
      if (request.path.includes(encodeURIComponent('/work/gone.md'))) {
        throw new BrowserApiError(404, '{"detail":"File not found"}')
      }

      return {}
    })
    transcript = [...transcript, { id: 121, role: 'assistant', timestamp: 900, content: 'MEDIA:/work/new.md' }]
    getSessionMessages.mockClear()
    serveList([row('inc', 200, { message_count: 121 })])
    await refreshItemIndex()

    expect(getSessionMessages.mock.calls.map(call => call[2]?.offset)).toEqual([119])
    expect(values()).toEqual(['/work/new.md'])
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
    getSessionMessages.mockImplementation(async (id: string, _scope: string | object, opts: { offset?: number; limit?: number }) => {
      if (opts?.offset === 100) {
        await gate
      }

      const start = opts?.offset ?? 0
      const count = start === 0 ? 100 : start === 100 ? 100 : 50
      const messages = Array.from({ length: count }, (_, idx) => ({
        id: start + idx + 1,
        role: 'assistant',
        timestamp: 500 + start + idx,
        content: start + idx === 0 ? `MEDIA:/work/${id}-first.md` : 'ok'
      }))

      return { messages, pagination: { limit: 100, offset: start, order: 'oldest', returned: count }, session_id: id }
    })

    const target = row('big', 100, { message_count: 250 })
    serveList([target])

    const calls = [
      ...Array.from({ length: 10 }, () => ensureChatIndexed(target, 'local')),
      refreshItemIndex()
    ]
    release()
    await Promise.all(calls)

    // Exactly 3 pages [0, 100, 200] — never overlapping duplicate [0, 100, 200, 0, 100].
    expect(getSessionMessages.mock.calls.map(call => call[2]?.offset)).toEqual([0, 100, 200])
    expect(values()).toEqual(['/work/big-first.md'])
  })

  it('reads only new tail rows incrementally on append/activity change and falls back to full scan if continuity breaks (#173596)', async () => {
    let transcript = Array.from({ length: 250 }, (_, idx) => ({
      id: idx + 1,
      role: 'assistant',
      timestamp: 500 + idx,
      content: idx === 10 ? 'MEDIA:/work/initial.md' : 'text'
    }))

    getSessionMessages.mockImplementation(async (id: string, _scope: string | object, opts: { offset?: number; limit?: number }) => {
      const start = opts?.offset ?? 0
      const limit = opts?.limit ?? 100
      const slice = transcript.slice(start, start + limit)

      return { messages: slice, pagination: { limit, offset: start, order: 'oldest', returned: slice.length }, session_id: id }
    })

    // Initial full index: 3 pages [0, 100, 200].
    await ensureChatIndexed(row('inc', 100, { message_count: 250 }), 'local')
    expect(getSessionMessages.mock.calls.map(call => call[2]?.offset)).toEqual([0, 100, 200])
    expect(values()).toEqual(['/work/initial.md'])

    // 1) Activity-only change (last_active bumped, 0 new messages): 1 overlap probe at offset 249, not 3 pages.
    getSessionMessages.mockClear()
    await ensureChatIndexed(row('inc', 200, { message_count: 250 }), 'local')
    expect(getSessionMessages.mock.calls.map(call => call[2]?.offset)).toEqual([249])
    expect(values()).toEqual(['/work/initial.md'])

    // 2) Single message appended (251 total): 1 incremental read at offset 249 picks up new artifact without rescanning 0..248.
    getSessionMessages.mockClear()
    transcript.push({ id: 251, role: 'assistant', timestamp: 999, content: 'MEDIA:/work/appended.md' })
    await ensureChatIndexed(row('inc', 300, { message_count: 251 }), 'local')
    expect(getSessionMessages.mock.calls.map(call => call[2]?.offset)).toEqual([249])
    expect(values().sort()).toEqual(['/work/appended.md', '/work/initial.md'])

    // 3) Continuity broken (history truncated/rewritten, row at 250 no longer matches lastRowId 251): falls back to offset 0.
    getSessionMessages.mockClear()
    transcript = [{ id: 900, role: 'assistant', timestamp: 1200, content: 'MEDIA:/work/rebuilt.md' }]
    await ensureChatIndexed(row('inc', 400, { message_count: 1 }), 'local')
    expect(getSessionMessages.mock.calls.map(call => call[2]?.offset)).toEqual([250, 0])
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
    const big = 'x'.repeat(16_000_000)
    const transcript = Array.from({ length: 101 }, (_, idx) => ({
      id: idx + 1,
      role: 'assistant',
      timestamp: 100 + idx,
      content: idx === 99 || idx === 100 ? big : `msg-${idx}`
    }))
    transcript[0]!.content = 'MEDIA:/work/start.md'
    transcript.push({ id: 102, role: 'assistant', timestamp: 250, content: 'MEDIA:/work/after-big.md' })

    getSessionMessages.mockImplementation(
      async (id: string, _scope: string | { connectionId: string; profile: string }, opts?: { limit?: number; offset?: number }) => {
        const offset = opts?.offset ?? 0
        const limit = opts?.limit ?? 100
        const slice = transcript.slice(offset, offset + limit)
        return {
          messages: slice,
          pagination: { total: transcript.length, limit, offset, has_more: offset + slice.length < transcript.length },
          session_id: id
        }
      }
    )

    const full = [...transcript]
    transcript.splice(100)
    await ensureChatIndexed(row('big-overlap', 100, { message_count: 100 }), 'local')
    expect(values()).toEqual(['/work/start.md'])

    // Append rows 100 (16 MiB) and 101 (after-big.md). Overlap page offset=99 contains rows 99+100 (~32 MiB > 20 MiB),
    // so incremental read must fall back cleanly to aligned offset=0 pages (16 MiB each) and index after-big.md.
    transcript.push(...full.slice(100))
    getSessionMessages.mockClear()
    await ensureChatIndexed(row('big-overlap', 250, { message_count: 102 }), 'local')
    expect(getSessionMessages.mock.calls.map(call => call[2]?.offset)).toEqual([99, 0, 100])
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
    const transcript = Array.from({ length: 120 }, (_, idx) => ({
      id: idx + 1,
      role: 'assistant',
      timestamp: 100 + idx,
      content: idx === 0 ? 'MEDIA:/work/history.md' : `msg-${idx}`
    }))
    getSessionMessages.mockImplementation(
      async (id: string, _scope: string | { connectionId: string; profile: string }, opts?: { limit?: number; offset?: number }) => {
        const offset = opts?.offset ?? 0
        const limit = opts?.limit ?? 100
        const slice = transcript.slice(offset, offset + limit)
        return {
          messages: slice,
          pagination: { total: transcript.length, limit, offset, has_more: offset + slice.length < transcript.length },
          session_id: id
        }
      }
    )

    // 1) Clean index + persist + simulate cold reopen: clean snapshot must still resume incrementally at offset 119.
    await ensureChatIndexed(row('reopen-chat', 100, { message_count: 120 }), 'local')
    persistOwner('local')
    _resetItemIndexForTests()

    transcript.push({ id: 121, role: 'assistant', timestamp: 300, content: 'MEDIA:/work/appended.md' })
    getSessionMessages.mockClear()
    await ensureChatIndexed(row('reopen-chat', 300, { message_count: 121 }), 'local')
    expect(getSessionMessages.mock.calls.map(call => call[2]?.offset)).toEqual([119])
    expect(values()).toEqual(['/work/appended.md', '/work/history.md'])

    // 2) Record a provisional live item that never lands in the transcript, persist, cold-reopen, then append:
    // cursor was invalidated on storage so reopen reconciles from offset 0 and drops rewound.md.
    recordChatMessages(
      { connectionId: 'local', profile: 'default', sessionId: 'reopen-chat' },
      [{ role: 'assistant', timestamp: 400, content: 'MEDIA:/work/rewound.md' }]
    )
    persistOwner('local')
    _resetItemIndexForTests()

    transcript.push({ id: 122, role: 'assistant', timestamp: 500, content: 'MEDIA:/work/confirmed.md' })
    getSessionMessages.mockClear()
    await ensureChatIndexed(row('reopen-chat', 500, { message_count: 122 }), 'local')
    expect(getSessionMessages.mock.calls.map(call => call[2]?.offset)).toEqual([0, 100])
    expect(values()).toEqual(['/work/confirmed.md', '/work/appended.md', '/work/history.md'])
  })

  it('reconciles a quiet long chat from offset 0 on Library refresh after an earlier edit and single append across reopen (#173596)', async () => {
    const transcript = Array.from({ length: 120 }, (_, idx) => ({
      id: idx + 1,
      role: 'assistant',
      timestamp: 100 + idx,
      content: idx === 0 ? 'MEDIA:/work/old.md' : `msg-${idx}`
    }))
    getSessionMessages.mockImplementation(
      async (id: string, _scope: string | { connectionId: string; profile: string }, opts?: { limit?: number; offset?: number }) => {
        const offset = opts?.offset ?? 0
        const limit = opts?.limit ?? 100
        const slice = transcript.slice(offset, offset + limit)
        return {
          messages: slice,
          pagination: { total: transcript.length, limit, offset, has_more: offset + slice.length < transcript.length },
          session_id: id
        }
      }
    )

    // 1) Initial full index.
    const quietRow = row('quiet-long', 100, { message_count: 120 })
    listAllProfileSessions.mockResolvedValue({ sessions: [quietRow], limit: 30, offset: 0, total: 1 })
    await refreshItemIndex()
    expect(values()).toEqual(['/work/old.md'])

    // 2) Edit row 0 to remove old.md and append row 121: append read stays incremental at offset 119.
    transcript[0]!.content = 'edited without file'
    transcript.push({ id: 121, role: 'assistant', timestamp: 200, content: 'MEDIA:/work/new.md' })
    const afterAppend = row('quiet-long', 200, { message_count: 121 })
    getSessionMessages.mockClear()
    await ensureChatIndexed(afterAppend, 'local')
    expect(getSessionMessages.mock.calls.map(call => call[2]?.offset)).toEqual([119])
    expect(values()).toEqual(['/work/new.md', '/work/old.md'])

    // 3) Chat goes quiet across a cold reopen: Library refresh sees outstanding incrementalReads > 0
    // even though the marker matches, reconciles once from offset 0, drops old.md, and resets counter.
    persistOwner('local')
    _resetItemIndexForTests()
    listAllProfileSessions.mockResolvedValue({ sessions: [afterAppend], limit: 30, offset: 0, total: 1 })
    getSessionMessages.mockClear()
    await refreshItemIndex()
    expect(getSessionMessages.mock.calls.map(call => call[2]?.offset)).toEqual([0, 100])
    expect(values()).toEqual(['/work/new.md'])

    // 4) Subsequent Library refresh with unchanged marker makes 0 reads now that counter is reset.
    getSessionMessages.mockClear()
    await refreshItemIndex()
    expect(getSessionMessages).not.toHaveBeenCalled()
  })

  it('reconciles a chat from row 0 on Library refresh when live items clear the cursor of an in-flight tail read (#174721)', async () => {
    const transcript = Array.from({ length: 120 }, (_, idx) => ({
      id: idx + 1,
      role: 'assistant',
      timestamp: 100 + idx,
      content: idx === 0 ? 'MEDIA:/work/history.md' : `msg-${idx}`
    }))
    const invalidateDuringRead = { current: false }

    getSessionMessages.mockImplementation(
      async (id: string, _scope: unknown, opts?: { limit?: number; offset?: number }) => {
        const offset = opts?.offset ?? 0
        const limit = opts?.limit ?? 100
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
      sessions: [row('live-during-read', 100, { message_count: 120 })],
      limit: 30,
      offset: 0,
      total: 1
    })
    await refreshItemIndex()
    expect(values()).toEqual(['/work/history.md'])

    // Append one row and record live items during the tail read that lands the new marker.
    transcript.push({ id: 121, role: 'assistant', timestamp: 200, content: 'MEDIA:/work/appended.md' })
    const appended = row('live-during-read', 200, { message_count: 121 })
    invalidateDuringRead.current = true
    getSessionMessages.mockClear()
    await ensureChatIndexed(appended, 'local')
    expect(getSessionMessages.mock.calls.map(call => call[2]?.offset)).toEqual([119])
    expect(values()).toContain('/work/provisional.md')

    // The marker now matches the row, yet the cursor that read used is gone: the next refresh still
    // owes a full read, which drops the provisional item the transcript never had.
    listAllProfileSessions.mockResolvedValue({ sessions: [appended], limit: 30, offset: 0, total: 1 })
    getSessionMessages.mockClear()
    await refreshItemIndex()
    expect(getSessionMessages.mock.calls.map(call => call[2]?.offset)).toEqual([0, 100])
    expect(values()).toEqual(['/work/appended.md', '/work/history.md'])

    // That clean full read clears the debt: a repeated refresh with the same marker reads nothing.
    getSessionMessages.mockClear()
    await refreshItemIndex()
    expect(getSessionMessages).not.toHaveBeenCalled()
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
