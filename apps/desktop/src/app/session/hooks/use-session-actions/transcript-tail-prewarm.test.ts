// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { SessionInfo, SessionMessagesResponse } from '@/hermes'
import type { ChatMessage } from '@/lib/chat-messages'
import { $connection, $selectedStoredSessionId, sessionOwnerRouteFromRow, setSessions } from '@/store/session'
import { $sessionTiles } from '@/store/session-states'
import {
  clearTranscriptTails,
  loadTranscriptTail,
  saveTranscriptTail,
  type TranscriptTailScope
} from '@/store/transcript-tail-cache'
import { deferred } from '@/test/deferred'
import { makeSessionInfo } from '@/test/session-info'

const getLatestSessionMessages = vi.hoisted(() => vi.fn())

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  getLatestSessionMessages
}))

import { transcriptRestScope } from './provisional-transcript'
import { prewarmTranscriptTails, resetTranscriptTailPrewarmForTests } from './transcript-tail-prewarm'

const NOW_MS = 2_000_000_000_000

const row = (id: string, overrides: Partial<SessionInfo> = {}): SessionInfo =>
  makeSessionInfo({ id, last_active: NOW_MS / 1000 - 60, profile: 'work', ...overrides })

function page(id: string, text = `reply of ${id}`): SessionMessagesResponse {
  return { messages: [{ content: text, role: 'assistant' }], session_id: id } as SessionMessagesResponse
}

const message = (text: string): ChatMessage => ({ id: 'm', parts: [{ text, type: 'text' }], role: 'assistant' })

function cachedText(id: string, scope: TranscriptTailScope = 'work'): string | undefined {
  const part = loadTranscriptTail(id, scope)?.at(-1)?.parts[0]

  return part && 'text' in part ? part.text : undefined
}

const flush = async () => {
  for (let index = 0; index < 10; index += 1) {
    await Promise.resolve()
  }
}

/** The next read hangs until the returned release is called, which first lets the read start. */
function deferredRead() {
  const read = deferred<SessionMessagesResponse>()
  getLatestSessionMessages.mockReturnValueOnce(read.promise)

  return async (value: SessionMessagesResponse) => {
    await flush()
    read.resolve(value)
  }
}

const readIds = () => getLatestSessionMessages.mock.calls.map(([id]) => id)

beforeEach(() => {
  vi.useFakeTimers({ now: NOW_MS, toFake: ['Date'] })
  localStorage.clear()
  clearTranscriptTails()
  resetTranscriptTailPrewarmForTests()
  getLatestSessionMessages.mockReset()
  getLatestSessionMessages.mockImplementation(async (id: string) => page(id))
  $selectedStoredSessionId.set(null)
  $sessionTiles.set([])
  $connection.set(null)
})

afterEach(() => {
  vi.useRealTimers()
  setSessions([])
  $connection.set(null)
})

describe('prewarmTranscriptTails', () => {
  it('caches a changed, never-opened row under its owner scope, via a passive read', async () => {
    setSessions([row('remote-chat', { connection_id: 'conn-a', profile: 'agent' }), row('local-chat')])

    await prewarmTranscriptTails(['remote-chat', 'local-chat'])

    expect(cachedText('remote-chat', { connectionId: 'conn-a', profile: 'agent' })).toBe('reply of remote-chat')
    expect(cachedText('local-chat', 'work')).toBe('reply of local-chat')
    expect(getLatestSessionMessages).toHaveBeenCalledWith(
      'remote-chat',
      { connectionId: 'conn-a', profile: 'agent' },
      { passive: true }
    )
  })

  it('caches an untagged row on a remote connection where the resume path looks for it', async () => {
    $connection.set({ connectionId: 'remote-box', mode: 'remote' } as never)
    setSessions([row('untagged', { profile: undefined })])

    await prewarmTranscriptTails(['untagged'])

    expect(cachedText('untagged', { connectionId: 'remote-box', profile: 'default' })).toBe('reply of untagged')
  })

  it('caches a tagged row under the scope a sidebar click paints with', async () => {
    $connection.set({ connectionId: 'remote-box', mode: 'remote' } as never)
    const tagged = row('tagged', { connection_id: 'other-box', profile: 'ops' })
    setSessions([tagged])

    await prewarmTranscriptTails(['tagged'])

    const clickScope = transcriptRestScope(sessionOwnerRouteFromRow(tagged), tagged, 'remote-box')
    expect(cachedText('tagged', clickScope)).toBe('reply of tagged')
  })

  it('reads only the rows the notice named', async () => {
    setSessions([row('a'), row('b'), row('c')])

    await prewarmTranscriptTails(['b', 'not-in-sidebar'])

    expect(readIds()).toEqual(['b'])
  })

  it('never reads an open chat or a row whose cached tail is newer than its last activity', async () => {
    setSessions([row('open'), row('tiled'), row('fresh'), row('stale')])
    $selectedStoredSessionId.set('open')
    $sessionTiles.set([{ storedSessionId: 'tiled' }])
    saveTranscriptTail('stale', [message('old')], 'work', NOW_MS - 120_000)
    saveTranscriptTail('fresh', [message('kept')], 'work', NOW_MS)

    await prewarmTranscriptTails(['open', 'tiled', 'fresh', 'stale'])

    expect(readIds()).toEqual(['stale'])
    expect(cachedText('fresh')).toBe('kept')
    expect(cachedText('stale')).toBe('reply of stale')
  })

  it('skips a row with no owner scope rather than caching it unscoped (#94828)', async () => {
    setSessions([row('orphan', { profile: undefined })])

    await prewarmTranscriptTails(['orphan'])

    expect(readIds()).toEqual([])
  })

  it('warms the most recently active rows, capped, when the notice names no ids', async () => {
    setSessions(Array.from({ length: 12 }, (_, index) => row(`s${index}`, { last_active: 1000 + index })))

    await prewarmTranscriptTails(null)

    expect(readIds()).toEqual(['s11', 's10', 's9', 's8', 's7', 's6', 's5', 's4', 's3', 's2'])
  })

  it('picks the recent rows without parsing every cached tail in the sidebar', async () => {
    const rows = Array.from({ length: 30 }, (_, index) => row(`s${index}`, { last_active: NOW_MS / 1000 - 60 + index }))
    setSessions(rows)
    rows.forEach(entry => saveTranscriptTail(entry.id, [message('old')], 'work', NOW_MS - 120_000))
    const getItem = vi.spyOn(window.localStorage, 'getItem')

    // Reads start a microtask later, so the synchronous call is the candidate pick alone.
    const warming = prewarmTranscriptTails(null)
    const tailReads = getItem.mock.calls.filter(([key]) => key.startsWith('hermes.transcript-tail.v2:')).length
    getItem.mockRestore()
    await warming

    expect(tailReads).toBeLessThanOrEqual(10)
    expect(readIds()).toEqual(
      rows
        .slice(-10)
        .map(entry => entry.id)
        .reverse()
    )
  })

  it('keeps going after a failed read', async () => {
    setSessions([row('broken'), row('after')])
    getLatestSessionMessages.mockImplementation(async (id: string) => {
      if (id === 'broken') {
        throw new Error('offline')
      }

      return page(id)
    })

    await prewarmTranscriptTails(['broken', 'after'])

    expect(cachedText('after')).toBe('reply of after')
  })

  it('discards a page that answers for a different session id', async () => {
    setSessions([row('asked')])
    getLatestSessionMessages.mockResolvedValue(page('someone-else'))

    await prewarmTranscriptTails(['asked'])

    expect(cachedText('asked')).toBeUndefined()
  })

  it('a later call that reads nothing does not discard a running read', async () => {
    setSessions([row('cron'), row('open')])
    $selectedStoredSessionId.set('open')
    const release = deferredRead()

    const running = prewarmTranscriptTails(['cron'])
    const later = prewarmTranscriptTails(['open'])
    await release(page('cron'))
    await Promise.all([running, later])

    expect(cachedText('cron')).toBe('reply of cron')
  })

  it('a delete-only notice does not cancel a running warm', async () => {
    setSessions([row('a', { last_active: 2000 }), row('b', { last_active: 1000 })])
    const release = deferredRead()

    const running = prewarmTranscriptTails(null)
    const deleteOnly = prewarmTranscriptTails([])
    await release(page('a'))
    await Promise.all([running, deleteOnly])

    expect(cachedText('a')).toBe('reply of a')
    expect(cachedText('b')).toBe('reply of b')
  })

  it('reads one session at a time across calls, then serves the later ones', async () => {
    setSessions([row('first'), row('second')])
    const release = deferredRead()

    const running = prewarmTranscriptTails(['first'])
    const later = prewarmTranscriptTails(['second'])
    await flush()

    expect(readIds()).toEqual(['first'])

    await release(page('first'))
    await Promise.all([running, later])

    expect(readIds()).toEqual(['first', 'second'])
    expect(cachedText('second')).toBe('reply of second')
  })

  it('does not save a page for a chat the user opened while it was being read', async () => {
    setSessions([row('clicked')])
    const release = deferredRead()

    const running = prewarmTranscriptTails(['clicked'])
    await flush()
    $selectedStoredSessionId.set('clicked')
    await release(page('clicked'))
    await running

    expect(cachedText('clicked')).toBeUndefined()
  })

  it('does not overwrite a tail saved by someone else while the read was in flight', async () => {
    setSessions([row('raced')])
    const release = deferredRead()

    const running = prewarmTranscriptTails(['raced'])
    await flush()
    vi.setSystemTime(NOW_MS + 1_000)
    saveTranscriptTail('raced', [message('richer resume tail')], 'work')
    await release(page('raced', 'older page'))
    await running

    expect(cachedText('raced')).toBe('richer resume tail')
  })

  it('re-reads a row that changed after its last read started, even if the read finished later', async () => {
    const changing = row('changing', { last_active: NOW_MS / 1000 - 60 })
    setSessions([changing])
    const release = deferredRead()

    const running = prewarmTranscriptTails(['changing'])
    await flush()
    vi.setSystemTime(NOW_MS + 5_000)
    await release(page('changing', 'before the new turn'))
    await running
    setSessions([{ ...changing, last_active: NOW_MS / 1000 + 2 }])

    await prewarmTranscriptTails(['changing'])

    expect(readIds()).toEqual(['changing', 'changing'])
    expect(cachedText('changing')).toBe('reply of changing')
  })
})
