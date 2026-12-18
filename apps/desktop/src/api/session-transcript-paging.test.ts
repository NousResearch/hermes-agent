// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import {
  backfillOlderTranscriptPage,
  mergeOlderTranscriptPage,
  transcriptBackfillAvailable
} from '@/app/chat/transcript-backfill'
import { toChatMessages } from '@/lib/chat-messages'
import { $transcriptTailBySessionId, createTranscriptTailRefresh, transcriptTailState } from '@/store/transcript-tail'
import type { SessionMessagesResponse } from '@/types/hermes'

import { setApiRequestConnection, setApiRequestLocalMode, setApiRequestProfile } from './client'
import { getLatestSessionMessages, LATEST_SESSION_MESSAGES_LIMIT, TOOL_OUTPUT_PREVIEW_CHARS } from './sessions'

// Zero timestamps use the conversion-time clock for IDs; keep fixtures stable.
const row = (id: number) => ({ id, role: 'user' as const, content: `message ${id}`, timestamp: 1_000 + id })

const page = (messages: ReturnType<typeof row>[], offset = 0): SessionMessagesResponse => ({
  session_id: 'stored-session',
  profile: 'default',
  messages,
  pagination: { limit: LATEST_SESSION_MESSAGES_LIMIT, offset, order: 'latest', returned: messages.length }
})

describe('session transcript pagination ownership', () => {
  const api = vi.fn()

  beforeEach(() => {
    api.mockReset()
    $transcriptTailBySessionId.set({})
    Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { api } })
    setApiRequestProfile('default')
    setApiRequestLocalMode(true)
  })

  afterEach(() => {
    setApiRequestLocalMode(false)
    setApiRequestConnection(null)
    setApiRequestProfile(null)
    Reflect.deleteProperty(window, 'hermesDesktop')
  })

  it.each(['local', null])(
    'keeps older history reachable across scope spellings on connection %s',
    async connectionId => {
      setApiRequestConnection(connectionId)
      const owner = { connectionId: 'local', profile: 'default' }
      const older = Array.from({ length: 79 }, (_, index) => row(index + 1))
      const tail = Array.from({ length: LATEST_SESSION_MESSAGES_LIMIT }, (_, index) => row(older.length + index + 1))
      api.mockResolvedValue(page(tail))

      // Resume, post-turn hydration, and background refresh use different scope
      // spellings, but all three requests go to the same owning backend.
      for (const scope of [owner, 'default', undefined]) {
        await getLatestSessionMessages('stored-session', scope)
      }

      expect(Object.keys($transcriptTailBySessionId.get())).toHaveLength(1)
      expect(transcriptBackfillAvailable('stored-session', owner)).toBe(true)
      expect(transcriptBackfillAvailable('stored-session')).toBe(true)

      let messages = toChatMessages(tail)
      api.mockResolvedValueOnce(page(older, tail.length))
      expect(
        await backfillOlderTranscriptPage({
          storedSessionId: 'stored-session',
          profile: owner,
          isCurrent: () => true,
          applyOlderPage: earlier => {
            messages = mergeOlderTranscriptPage(messages, earlier)
          }
        })
      ).toBe(true)

      // Resolve the owner for lookup, but replay the exact ambient read route.
      expect(api).toHaveBeenLastCalledWith({
        ...(connectionId ? { connectionId } : {}),
        path: `/api/sessions/stored-session/messages?limit=${LATEST_SESSION_MESSAGES_LIMIT}&offset=${tail.length}&order=latest&include_compacted=true&tool_preview_chars=${TOOL_OUTPUT_PREVIEW_CHARS}`
      })
      expect(messages.map(message => message.rowId)).toEqual([...older, ...tail].map(message => message.id))
      expect(transcriptBackfillAvailable('stored-session', owner)).toBe(false)
    }
  )

  it('confirms a physical transcript tip from the original owner after the ambient profile changes', async () => {
    const owner = { connectionId: 'local', profile: 'work' }
    const tail = { ...page([row(4)]), session_id: 'physical-tip', profile: 'work' }
    const pending = Promise.withResolvers<SessionMessagesResponse>()

    api.mockReturnValueOnce(pending.promise).mockResolvedValueOnce({ session_id: 'physical-tip', profile: 'work' })
    const read = getLatestSessionMessages('logical-root', owner, { verifyResolvedSession: true })

    setApiRequestProfile('other')
    setApiRequestConnection('other-connection')
    pending.resolve(tail)

    await expect(read).resolves.toEqual(tail)
    expect(api).toHaveBeenLastCalledWith({
      connectionId: 'local',
      profile: 'work',
      path: '/api/sessions/logical-root/timeline?limit=1&profile=work'
    })
    expect(transcriptTailState('logical-root', owner)).toBeDefined()
    expect(transcriptTailState('physical-tip', owner)).toBeDefined()
  })

  it.each([
    { pageProfile: 'other', proofId: 'physical-tip', proofProfile: 'work', calls: 1 },
    { pageProfile: 'work', proofId: 'other-id', proofProfile: 'work', calls: 2 },
    { pageProfile: 'work', proofId: 'physical-tip', proofProfile: 'other', calls: 2 }
  ])('rejects unverified pages before recording pagination ($pageProfile, $proofId, $proofProfile)',
    async ({ pageProfile, proofId, proofProfile, calls }) => {
      const owner = { connectionId: 'local', profile: 'work' }

      api.mockResolvedValueOnce({ ...page([row(4)]), session_id: 'physical-tip', profile: pageProfile })
        .mockResolvedValueOnce({ session_id: proofId, profile: proofProfile })

      await expect(getLatestSessionMessages('logical-root', owner, { verifyResolvedSession: true })).rejects.toThrow(
        /Transcript page/
      )
      expect(api).toHaveBeenCalledTimes(calls)
      expect($transcriptTailBySessionId.get()).toEqual({})
    })

  it('keeps an exact-id page on the single-request path', async () => {
    const data = page([row(4)])

    api.mockResolvedValueOnce(data)

    await expect(getLatestSessionMessages(data.session_id, 'default', { verifyResolvedSession: true })).resolves.toEqual(data)
    expect(api).toHaveBeenCalledOnce()
  })

  it('reads the whole transcript instead of adopting the oldest page from a backend that ignores order', async () => {
    setApiRequestConnection(null)
    const owner = { connectionId: 'local', profile: 'default' }
    const oldest = Array.from({ length: LATEST_SESSION_MESSAGES_LIMIT }, (_, index) => row(index + 1))
    // A backend built before the `order` param: FastAPI drops the unknown query
    // param, the handler pages from the OLDEST row, and the response still
    // carries `{limit, offset, returned}` — with no honoured-order echo.
    api.mockResolvedValueOnce({
      session_id: 'stored-session',
      messages: oldest,
      pagination: { limit: LATEST_SESSION_MESSAGES_LIMIT, offset: 0, returned: oldest.length }
    })
    const all = Array.from({ length: 400 }, (_, index) => row(index + 1))
    // The full history that backend does serve (oldest-first paging).
    api.mockResolvedValueOnce({
      session_id: 'stored-session',
      messages: all,
      pagination: { limit: 500, offset: 0, returned: all.length }
    })

    const authoritative = await getLatestSessionMessages('stored-session')

    // The oldest page is NOT the tail: the desktop reads the complete
    // transcript instead, and drops `pagination` so nothing arms a backfill
    // that would prepend rows counted from the oldest end.
    expect(authoritative.messages.map(message => message.id)).toEqual(all.map(message => message.id))
    expect(authoritative.pagination).toBeUndefined()
    expect(transcriptBackfillAvailable('stored-session', owner)).toBe(false)
    expect(api).toHaveBeenLastCalledWith({
      path: '/api/sessions/stored-session/messages?limit=500&offset=0&order=oldest&include_compacted=true'
    })
  })

  it('keeps a passive read passive when it falls back to the complete transcript', async () => {
    setApiRequestConnection(null)
    const oldest = Array.from({ length: LATEST_SESSION_MESSAGES_LIMIT }, (_, index) => row(index + 1))
    api.mockResolvedValueOnce({
      session_id: 'stored-session',
      messages: oldest,
      pagination: { limit: LATEST_SESSION_MESSAGES_LIMIT, offset: 0, returned: oldest.length }
    })
    api.mockResolvedValueOnce({ session_id: 'stored-session', messages: oldest })

    await getLatestSessionMessages('stored-session', undefined, { passive: true })

    // A hidden tile's refresh must never cold-start or hold a backend
    // (#103375); the compatibility read inherits that.
    expect(api).toHaveBeenCalledTimes(2)
    expect(api).toHaveBeenLastCalledWith({
      path: '/api/sessions/stored-session/messages?limit=500&offset=0&order=oldest&include_compacted=true',
      passive: true
    })
  })

  it.each([
    ['a short orderless page', { limit: LATEST_SESSION_MESSAGES_LIMIT, offset: 0, returned: 3 }],
    ['a page without pagination metadata', undefined]
  ])('adopts %s as the complete transcript without a second read', async (_label, pagination) => {
    setApiRequestConnection(null)
    const owner = { connectionId: 'local', profile: 'default' }
    const all = [row(1), row(2), row(3)]
    // Served from the oldest row at offset 0 and fewer rows than the limit:
    // this already is every row, so nothing is gained by paging again.
    api.mockResolvedValueOnce({ session_id: 'stored-session', messages: all, ...(pagination ? { pagination } : {}) })

    const authoritative = await getLatestSessionMessages('stored-session')

    expect(api).toHaveBeenCalledTimes(1)
    expect(authoritative.messages.map(message => message.id)).toEqual([1, 2, 3])
    expect(authoritative.pagination).toBeUndefined()
    expect(transcriptBackfillAvailable('stored-session', owner)).toBe(false)
  })

  it('coalesces spellings against a backend that predates the profile field', async () => {
    setApiRequestConnection(null)
    const owner = { connectionId: 'local', profile: 'default' }
    const tail = Array.from({ length: LATEST_SESSION_MESSAGES_LIMIT }, (_, index) => row(index + 1))
    const { profile: _omitted, ...legacyPage } = page(tail)
    api.mockResolvedValue(legacyPage)

    for (const scope of [owner, 'default', undefined]) {
      await getLatestSessionMessages('stored-session', scope)
    }

    // The legacy response cannot name its profile; the ambient profile stands in.
    expect(Object.keys($transcriptTailBySessionId.get())).toHaveLength(1)
    expect(transcriptBackfillAvailable('stored-session', owner)).toBe(true)
    expect(transcriptBackfillAvailable('stored-session')).toBe(true)
  })

  it('preserves legacy named-profile routing while the foreground is local', async () => {
    setApiRequestConnection(null)
    const profile = 'remote-alias'
    const owner = { connectionId: 'local', profile }
    const tail = Array.from({ length: LATEST_SESSION_MESSAGES_LIMIT }, (_, index) => row(index + 2))
    api.mockResolvedValueOnce({ ...page(tail), profile: 'work' })

    await getLatestSessionMessages('stored-session', profile)

    // An explicit local pin would bypass Electron's per-profile remote override.
    expect.soft(api).toHaveBeenLastCalledWith({
      profile,
      path: `/api/sessions/stored-session/messages?profile=${profile}&limit=${LATEST_SESSION_MESSAGES_LIMIT}&order=latest&include_compacted=true&tool_preview_chars=${TOOL_OUTPUT_PREVIEW_CHARS}`
    })
    expect(transcriptBackfillAvailable('stored-session', owner)).toBe(true)

    const applyOlderPage = vi.fn()
    api.mockResolvedValueOnce({ ...page([row(1)], tail.length), profile: 'work' })
    expect(
      await backfillOlderTranscriptPage({
        storedSessionId: 'stored-session',
        profile: owner,
        isCurrent: () => true,
        applyOlderPage
      })
    ).toBe(true)

    expect(api).toHaveBeenLastCalledWith({
      profile,
      path: `/api/sessions/stored-session/messages?profile=${profile}&limit=${LATEST_SESSION_MESSAGES_LIMIT}&offset=${tail.length}&order=latest&include_compacted=true&tool_preview_chars=${TOOL_OUTPUT_PREVIEW_CHARS}`
    })
    expect(applyOlderPage).toHaveBeenCalledWith(toChatMessages([row(1)]))
    expect(transcriptTailState('stored-session', owner)).toMatchObject({
      nextOffset: tail.length + 1,
      possiblyTruncated: false,
      profile: { profile }
    })
  })

  it('isolates an ambient named profile across explicit reads and gateway switches', async () => {
    const servingProfile = 'work'
    setApiRequestConnection('source-a')
    const tail = page(Array.from({ length: LATEST_SESSION_MESSAGES_LIMIT }, (_, index) => row(index + 1)))
    let resolve!: (value: SessionMessagesResponse) => void
    api.mockReturnValueOnce(
      new Promise<SessionMessagesResponse>(done => {
        resolve = done
      })
    )
    const pending = getLatestSessionMessages('stored-session')
    api.mockResolvedValueOnce(page([row(1)]))
    await getLatestSessionMessages('stored-session', { connectionId: 'source-a', profile: 'default' })

    setApiRequestConnection('source-b')
    api.mockResolvedValueOnce(page([row(1)]))
    await getLatestSessionMessages('stored-session', { connectionId: 'source-b', profile: 'default' })
    resolve({ ...tail, profile: servingProfile })
    await pending

    const ownerA = { connectionId: 'source-a', profile: servingProfile }
    const ownerB = { connectionId: 'source-b', profile: 'default' }
    expect(transcriptTailState('stored-session', ownerA)).toMatchObject({
      possiblyTruncated: true,
      profile: { connectionId: 'source-a' }
    })
    expect(transcriptTailState('stored-session', { connectionId: 'source-a', profile: 'default' })).toMatchObject({
      possiblyTruncated: false
    })
    expect(transcriptTailState('stored-session', ownerB)).toMatchObject({ possiblyTruncated: false, profile: ownerB })
    expect(transcriptTailState('stored-session')).toBeUndefined()

    const defaultA = transcriptTailState('stored-session', { connectionId: 'source-a', profile: 'default' })
    const defaultB = transcriptTailState('stored-session', ownerB)
    const applyOlderPage = vi.fn()
    api.mockResolvedValueOnce({ ...page([row(0)], tail.messages.length), profile: servingProfile })
    expect(
      await backfillOlderTranscriptPage({
        storedSessionId: 'stored-session',
        profile: ownerA,
        isCurrent: () => true,
        applyOlderPage
      })
    ).toBe(true)

    // Serving-profile metadata selects the cache entry, not the request route.
    expect(api).toHaveBeenLastCalledWith({
      connectionId: 'source-a',
      path: `/api/sessions/stored-session/messages?limit=${LATEST_SESSION_MESSAGES_LIMIT}&offset=${tail.messages.length}&order=latest&include_compacted=true&tool_preview_chars=${TOOL_OUTPUT_PREVIEW_CHARS}`
    })
    expect(applyOlderPage).toHaveBeenCalledWith(toChatMessages([row(0)]))
    expect(transcriptTailState('stored-session', ownerA)).toEqual({
      nextOffset: tail.messages.length + 1,
      possiblyTruncated: false,
      profile: { connectionId: 'source-a', profile: null }
    })
    expect(transcriptTailState('stored-session', { connectionId: 'source-a', profile: 'default' })).toBe(defaultA)
    expect(transcriptTailState('stored-session', ownerB)).toBe(defaultB)
  })

  it('pages older messages by before_cursor when the gateway advertises next_cursor and keeps C1 previews', async () => {
    setApiRequestConnection('local')
    const owner = { connectionId: 'local', profile: 'default' }
    const oldest = Array.from({ length: 40 }, (_, index) => row(index + 1))
    const middle = Array.from({ length: LATEST_SESSION_MESSAGES_LIMIT }, (_, index) => row(41 + index))
    const tail = Array.from({ length: LATEST_SESSION_MESSAGES_LIMIT }, (_, index) => row(161 + index))

    api.mockResolvedValueOnce({
      session_id: 'stored-session',
      profile: 'default',
      messages: tail,
      pagination: {
        limit: LATEST_SESSION_MESSAGES_LIMIT,
        offset: 0,
        order: 'latest',
        returned: tail.length,
        has_more: true,
        next_cursor: 'cursor-before-161'
      }
    })

    await getLatestSessionMessages('stored-session', owner)
    expect(transcriptBackfillAvailable('stored-session', owner)).toBe(true)

    let messages = toChatMessages(tail)

    api.mockResolvedValueOnce({
      session_id: 'stored-session',
      profile: 'default',
      messages: middle,
      pagination: {
        limit: LATEST_SESSION_MESSAGES_LIMIT,
        offset: 0,
        order: 'latest',
        returned: middle.length,
        has_more: true,
        next_cursor: 'cursor-before-41'
      }
    })

    expect(
      await backfillOlderTranscriptPage({
        storedSessionId: 'stored-session',
        profile: owner,
        isCurrent: () => true,
        applyOlderPage: earlier => {
          messages = mergeOlderTranscriptPage(messages, earlier)
        }
      })
    ).toBe(true)

    expect(api).toHaveBeenLastCalledWith({
      connectionId: 'local',
      profile: 'default',
      path: `/api/sessions/stored-session/messages?profile=default&limit=${LATEST_SESSION_MESSAGES_LIMIT}&order=latest&include_compacted=true&tool_preview_chars=${TOOL_OUTPUT_PREVIEW_CHARS}&before_cursor=cursor-before-161`
    })

    api.mockResolvedValueOnce({
      session_id: 'stored-session',
      profile: 'default',
      messages: oldest,
      pagination: {
        limit: LATEST_SESSION_MESSAGES_LIMIT,
        offset: 0,
        order: 'latest',
        returned: oldest.length,
        has_more: false,
        next_cursor: null
      }
    })

    expect(
      await backfillOlderTranscriptPage({
        storedSessionId: 'stored-session',
        profile: owner,
        isCurrent: () => true,
        applyOlderPage: earlier => {
          messages = mergeOlderTranscriptPage(messages, earlier)
        }
      })
    ).toBe(true)

    expect(api).toHaveBeenLastCalledWith({
      connectionId: 'local',
      profile: 'default',
      path: `/api/sessions/stored-session/messages?profile=default&limit=${LATEST_SESSION_MESSAGES_LIMIT}&order=latest&include_compacted=true&tool_preview_chars=${TOOL_OUTPUT_PREVIEW_CHARS}&before_cursor=cursor-before-41`
    })
    expect(messages.map(message => message.rowId)).toEqual([...oldest, ...middle, ...tail].map(message => message.id))
    expect(transcriptBackfillAvailable('stored-session', owner)).toBe(false)
  })

  it('retires Show earlier immediately when has_more is false even on a full page', async () => {
    setApiRequestConnection('local')
    const owner = { connectionId: 'local', profile: 'default' }
    const exact = Array.from({ length: LATEST_SESSION_MESSAGES_LIMIT }, (_, index) => row(index + 1))

    api.mockResolvedValueOnce({
      session_id: 'stored-session',
      profile: 'default',
      messages: exact,
      pagination: {
        limit: LATEST_SESSION_MESSAGES_LIMIT,
        offset: 0,
        order: 'latest',
        returned: exact.length,
        has_more: false,
        next_cursor: null
      }
    })

    await getLatestSessionMessages('stored-session', owner)
    expect(transcriptBackfillAvailable('stored-session', owner)).toBe(false)
  })

  it('falls back cleanly to offset paging against a legacy gateway that omits cursor fields', async () => {
    setApiRequestConnection('local')
    const owner = { connectionId: 'local', profile: 'default' }
    const older = Array.from({ length: 15 }, (_, index) => row(index + 1))
    const tail = Array.from({ length: LATEST_SESSION_MESSAGES_LIMIT }, (_, index) => row(16 + index))

    api.mockResolvedValueOnce(page(tail, 0))
    await getLatestSessionMessages('stored-session', owner)
    expect(transcriptBackfillAvailable('stored-session', owner)).toBe(true)

    api.mockResolvedValueOnce(page(older, tail.length))
    const applied = vi.fn()
    expect(
      await backfillOlderTranscriptPage({
        storedSessionId: 'stored-session',
        profile: owner,
        isCurrent: () => true,
        applyOlderPage: applied
      })
    ).toBe(true)

    expect(api).toHaveBeenLastCalledWith({
      connectionId: 'local',
      profile: 'default',
      path: `/api/sessions/stored-session/messages?profile=default&limit=${LATEST_SESSION_MESSAGES_LIMIT}&offset=${tail.length}&order=latest&include_compacted=true&tool_preview_chars=${TOOL_OUTPUT_PREVIEW_CHARS}`
    })
    expect(applied).toHaveBeenCalledWith(toChatMessages(older))
    expect(transcriptBackfillAvailable('stored-session', owner)).toBe(false)
  })

  it('does not let an in-flight background refresh intercept a concurrent foreground resume', async () => {
    setApiRequestConnection('local')
    const owner = { connectionId: 'local', profile: 'default' }
    const rows = (start: number, count: number) => Array.from({ length: count }, (_, i) => row(start + i))
    const cursorPage = (start: number, count: number, nextCursor: null | string, profile = 'default') => ({
      session_id: 'stored-session',
      profile,
      messages: rows(start, count),
      pagination: {
        limit: LATEST_SESSION_MESSAGES_LIMIT,
        offset: 0,
        order: 'latest' as const,
        returned: count,
        has_more: nextCursor !== null,
        next_cursor: nextCursor
      }
    })

    // Hydrate page 1 (181..300) and backfill page 2 (61..180) so live tail is at cursor-61.
    api.mockResolvedValueOnce(cursorPage(181, 120, 'cursor-181'))
    await getLatestSessionMessages('stored-session', owner)
    api.mockResolvedValueOnce(cursorPage(61, 120, 'cursor-61'))
    await backfillOlderTranscriptPage({
      storedSessionId: 'stored-session',
      profile: owner,
      isCurrent: () => true,
      applyOlderPage: vi.fn()
    })
    expect(transcriptTailState('stored-session', owner)?.nextCursor).toBe('cursor-61')

    // Start a deferred background refresh that stays in flight while a foreground resume runs.
    let resolveBg!: (value: SessionMessagesResponse) => void
    const bgPromise = new Promise<SessionMessagesResponse>(resolve => {
      resolveBg = resolve
    })
    api.mockReturnValueOnce(bgPromise)
    const bgRefresh = createTranscriptTailRefresh()
    const bgRead = getLatestSessionMessages('stored-session', owner, {
      passive: true,
      tailCapture: bgRefresh.sink
    })

    // Concurrent foreground resume replaces the transcript with rows 181..300 and records cursor-181 immediately.
    api.mockResolvedValueOnce(cursorPage(181, 120, 'cursor-181'))
    await getLatestSessionMessages('stored-session', owner)
    expect(transcriptTailState('stored-session', owner)?.nextCursor).toBe('cursor-181')

    // Background refresh finishes stale and cancels: foreground resume's cursor-181 stays intact.
    resolveBg(cursorPage(196, 120, 'cursor-196'))
    await bgRead
    bgRefresh.cancel()
    expect(transcriptTailState('stored-session', owner)?.nextCursor).toBe('cursor-181')
  })

  it('isolates background refresh tail capture strictly by effective profile owner across same-id sessions', async () => {
    setApiRequestConnection('local')
    const alphaOwner = { connectionId: 'local', profile: 'alpha' }
    const betaOwner = { connectionId: 'local', profile: 'beta' }
    const rows = (start: number, count: number) => Array.from({ length: count }, (_, i) => row(start + i))
    const cursorPage = (start: number, count: number, nextCursor: null | string, profile: string) => ({
      session_id: 'shared-id',
      profile,
      messages: rows(start, count),
      pagination: {
        limit: LATEST_SESSION_MESSAGES_LIMIT,
        offset: 0,
        order: 'latest' as const,
        returned: count,
        has_more: nextCursor !== null,
        next_cursor: nextCursor
      }
    })

    // Alpha already holds a cursor-backed tail for shared-id; beta has none yet.
    api.mockResolvedValueOnce(cursorPage(61, 120, 'cursor-alpha-61', 'alpha'))
    await getLatestSessionMessages('shared-id', alphaOwner)
    expect(transcriptTailState('shared-id', alphaOwner)?.nextCursor).toBe('cursor-alpha-61')

    // Beta starts its first background refresh while alpha runs a foreground hydration.
    let resolveBeta!: (value: SessionMessagesResponse) => void
    api.mockReturnValueOnce(
      new Promise<SessionMessagesResponse>(resolve => {
        resolveBeta = resolve
      })
    )
    const betaRefresh = createTranscriptTailRefresh()
    const betaRead = getLatestSessionMessages('shared-id', betaOwner, {
      tailCapture: betaRefresh.sink
    })

    api.mockResolvedValueOnce(cursorPage(181, 120, 'cursor-alpha-181', 'alpha'))
    await getLatestSessionMessages('shared-id', alphaOwner)
    expect(transcriptTailState('shared-id', alphaOwner)?.nextCursor).toBe('cursor-alpha-181')

    resolveBeta(cursorPage(10, 120, 'cursor-beta-10', 'beta'))
    await betaRead
    betaRefresh.commit(
      [],
      rows(10, 120).map(r => ({ rowId: r.id, serverRowSpan: 1 }))
    )

    // Alpha keeps alpha's cursor; beta records beta's cursor under betaOwner only.
    expect(transcriptTailState('shared-id', alphaOwner)?.nextCursor).toBe('cursor-alpha-181')
    expect(transcriptTailState('shared-id', betaOwner)?.nextCursor).toBe('cursor-beta-10')
  })
})
