// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { codeRunResult, declarationStdout } from '@/app/artifacts/code-run-test-utils'
import { chatKey, decodeSnapshot, encodeSnapshot, ITEM_INDEX_VERSION } from '@/app/artifacts/item-index-snapshot'
import type { HermesConnection } from '@/global'
import type { SessionInfo } from '@/types/hermes'

import {
  $indexUploads,
  $itemIndex,
  _resetItemIndexForTests,
  activeItemIndexOwner,
  ownerIndex,
  ownerItems,
  persistOwner,
  recordChatMessages,
  refreshItemIndex,
  setIndexUploads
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
})

afterEach(() => {
  setIndexUploads(false)
  vi.clearAllMocks()
  $removedSessionIds.set(new Set())
})

describe('item index', () => {
  it('honors a peer revocation before the storage event, including a queued flush', async () => {
    serveList([row('a')])
    getSessionMessages.mockResolvedValue({
      session_id: 'a',
      messages: [{ role: 'user', content: '@file:/work/private.xlsx' }]
    })
    setIndexUploads(true)
    await refreshItemIndex()
    expect(values()).toContain('/work/private.xlsx')
    const key = 'hermes.desktop.library.indexUploads'
    localStorage.setItem(key, 'false')
    persistOwner('local')
    expect(localStorage.getItem('hermes:item-index:v1:local')).not.toContain('private.xlsx')
    window.dispatchEvent(new StorageEvent('storage', { key, newValue: 'true' }))
    expect($indexUploads.get()).toBe(false)
    expect(values()).not.toContain('/work/private.xlsx')
  })

  it('expires a recently checked machine when uploads are enabled elsewhere', async () => {
    serveList([row('a')])
    await refreshItemIndex()
    expect(ownerIndex('local').snapshot.checkedAt).not.toBeNull()
    $connection.set(machine('other'))
    try {
      setIndexUploads(true)
      $connection.set(null)
      expect(ownerIndex('local').snapshot.checkedAt).toBeNull()
    } finally {
      setIndexUploads(false)
    }
  })

  it('revisits cold chats skipped before consent changed during an ongoing refresh', async () => {
    serveList([row('a')])
    await refreshItemIndex()
    reopen()
    serveList([row('a'), row('b')])
    getSessionMessages.mockImplementation(async (id: string) => {
      if (id === 'b') {
        setIndexUploads(true)
      }
      return { session_id: id, messages: [{ role: 'user', content: `@file:/work/${id}.xlsx` }] }
    })
    await refreshItemIndex()
    expect(values().sort()).toEqual(['/work/a.xlsx', '/work/b.xlsx'])
    reopen()
    $connection.set(machine('other'))
    setIndexUploads(false)
    setIndexUploads(true)
    await refreshItemIndex()
    $connection.set(null)
    expect(ownerIndex('local').snapshot.checkedAt).toBeNull()
    await refreshItemIndex()
    expect(values().sort()).toEqual(['/work/a.xlsx', '/work/b.xlsx'])
  })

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

  it('keeps the agent output at a path the user also uploaded, one row per origin picked', async () => {
    $indexUploads.set(true)
    getSessionMessages.mockImplementation(async (id: string) => ({
      session_id: id,
      messages:
        id === 'made'
          ? [{ role: 'assistant', timestamp: 500, content: 'MEDIA:/work/chart.png' }]
          : [{ role: 'user', timestamp: 900, content: '@file:/work/chart.png\n\nlook' }]
    }))
    serveList([row('made'), row('up')])
    await refreshItemIndex()

    const snapshot = ownerIndex(activeItemIndexOwner()).snapshot
    const rows = (origin: 'any' | 'generated' | 'uploaded') =>
      ownerItems(snapshot, origin).map(item => `${item.origin}:${item.sessionId}`)

    try {
      expect(rows('generated')).toEqual(['generated:made'])
      expect(rows('uploaded')).toEqual(['uploaded:up'])
      expect(rows('any')).toEqual(['uploaded:up'])
    } finally {
      $indexUploads.set(false)
    }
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

  it("lists a file at its newest declaration with that chat's machine and profile, across mentions and a reload", async () => {
    const day = (n: number) => 1_781_000_000 + n * 86_400
    const code = (n: number, content: string) => ({
      role: 'tool',
      tool_name: 'execute_code',
      content,
      timestamp: day(n)
    })
    const mention = (n: number) => ({ role: 'assistant', timestamp: day(n), content: 'Re-read MEDIA:/r/brief-2.md' })
    const brief = (series: string, extra = {}) => declarationStdout('/r/brief-2.md', { series, ...extra })

    // A studio machine's chats in two profiles (the newest only names the file), and a chat of this
    // machine writing the same path.
    const transcripts: Record<string, unknown[]> = {
      mon: [code(1, codeRunResult(declarationStdout('/r/brief-1.md', { series: 'Morning brief' })))],
      tue: [code(2, codeRunResult(brief('Morning brief', { supersedes: '/r/brief-1.md' }))), mention(6)],
      wed: [code(3, codeRunResult(brief('Morning brief', { supersedes: '/r/brief-1.md' }), 'error'))],
      thu: [mention(7)],
      lab: [code(4, codeRunResult(brief('Home brief')))]
    }

    $connection.set(machine('laptop'))
    serveList([
      row('mon', 1, { profile: 'work', connection_id: 'studio' }),
      row('tue', 6, { profile: 'work', connection_id: 'studio' }),
      row('wed', 3, { profile: 'work', connection_id: 'studio' }),
      row('thu', 7, { profile: 'home', connection_id: 'studio' }),
      row('lab', 4, { profile: 'home' })
    ])
    getSessionMessages.mockImplementation(async (id: string) => ({ session_id: id, messages: transcripts[id] ?? [] }))
    await refreshItemIndex()

    const listed = () =>
      ownerItems(ownerIndex('laptop').snapshot).map(
        ({ connectionId, profile, report, sessionId, timestamp, value }) => ({
          connectionId,
          profile,
          report,
          sessionId,
          timestamp,
          value
        })
      )

    const expected = [
      {
        connectionId: 'studio',
        profile: 'work',
        report: { series: 'Morning brief', supersedes: '/r/brief-1.md', failed: true, declaredAt: day(3) * 1000 },
        sessionId: 'wed',
        timestamp: day(7) * 1000,
        value: '/r/brief-2.md'
      },
      {
        connectionId: 'laptop',
        profile: 'home',
        report: { series: 'Home brief', declaredAt: day(4) * 1000 },
        sessionId: 'lab',
        timestamp: day(4) * 1000,
        value: '/r/brief-2.md'
      },
      {
        connectionId: 'studio',
        profile: 'work',
        report: { series: 'Morning brief', declaredAt: day(1) * 1000 },
        sessionId: 'mon',
        timestamp: day(1) * 1000,
        value: '/r/brief-1.md'
      }
    ]

    expect(listed()).toEqual(expected)

    // A restart that can read no transcript paints the same rows from the stored snapshot.
    reopen()
    getSessionMessages.mockRejectedValue(new Error('offline'))
    expect(listed()).toEqual(expected)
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
