// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { SessionInfo, SessionMessagesResponse } from '@/hermes'
import { $selectedStoredSessionId, setSessions } from '@/store/session'
import { $sessionTiles } from '@/store/session-states'
import { clearTranscriptTails, loadTranscriptTail, saveTranscriptTail } from '@/store/transcript-tail-cache'

const getLatestSessionMessages = vi.hoisted(() => vi.fn())

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  getLatestSessionMessages
}))

import { transcriptRestScope } from './provisional-transcript'
import { prewarmTranscriptTails } from './transcript-tail-prewarm'

const NOW_MS = 2_000_000_000_000

function row(id: string, overrides: Partial<SessionInfo> = {}): SessionInfo {
  return {
    ended_at: null,
    id,
    input_tokens: 0,
    is_active: false,
    last_active: NOW_MS / 1000 - 60,
    message_count: 2,
    model: 'm',
    output_tokens: 0,
    preview: '',
    profile: 'work',
    source: 'desktop',
    started_at: 1,
    title: id,
    tool_call_count: 0,
    ...overrides
  }
}

function page(id: string, text = `reply of ${id}`): SessionMessagesResponse {
  return { messages: [{ content: text, role: 'assistant' }], session_id: id } as SessionMessagesResponse
}

function cachedText(stored: SessionInfo): string | undefined {
  const messages = loadTranscriptTail(stored.id, transcriptRestScope(undefined, stored, ''))
  const part = messages?.at(-1)?.parts[0]

  return part && 'text' in part ? part.text : undefined
}

const readIds = () => getLatestSessionMessages.mock.calls.map(([id]) => id)

beforeEach(() => {
  vi.useFakeTimers({ now: NOW_MS, toFake: ['Date'] })
  localStorage.clear()
  clearTranscriptTails()
  getLatestSessionMessages.mockReset()
  getLatestSessionMessages.mockImplementation(async (id: string) => page(id))
  $selectedStoredSessionId.set(null)
  $sessionTiles.set([])
})

afterEach(() => {
  vi.useRealTimers()
  setSessions([])
})

describe('prewarmTranscriptTails', () => {
  it('caches a changed, never-opened row under the scope the resume path paints with, via a passive read', async () => {
    const remote = row('remote-chat', { connection_id: 'conn-a', profile: 'agent' })
    const local = row('local-chat')
    setSessions([remote, local])

    await prewarmTranscriptTails(['remote-chat', 'local-chat'])

    expect(cachedText(remote)).toBe('reply of remote-chat')
    expect(cachedText(local)).toBe('reply of local-chat')
    expect(getLatestSessionMessages).toHaveBeenCalledWith(
      'remote-chat',
      { connectionId: 'conn-a', profile: 'agent' },
      { passive: true }
    )
  })

  it('reads only the rows the notice named', async () => {
    setSessions([row('a'), row('b'), row('c')])

    await prewarmTranscriptTails(['b', 'not-in-sidebar'])

    expect(readIds()).toEqual(['b'])
  })

  it('never reads an open chat or a row whose cached tail is newer than its last activity', async () => {
    const fresh = row('fresh', { last_active: NOW_MS / 1000 - 60 })
    const stale = row('stale', { last_active: NOW_MS / 1000 - 60 })
    setSessions([row('open'), row('tiled'), fresh, stale])
    $selectedStoredSessionId.set('open')
    $sessionTiles.set([{ storedSessionId: 'tiled' }])
    vi.setSystemTime(NOW_MS - 120_000)
    saveTranscriptTail('stale', [{ id: 'm', parts: [{ text: 'old', type: 'text' }], role: 'assistant' }], 'work')
    vi.setSystemTime(NOW_MS)
    saveTranscriptTail('fresh', [{ id: 'm', parts: [{ text: 'kept', type: 'text' }], role: 'assistant' }], 'work')

    await prewarmTranscriptTails(['open', 'tiled', 'fresh', 'stale'])

    expect(readIds()).toEqual(['stale'])
    expect(cachedText(fresh)).toBe('kept')
    expect(cachedText(stale)).toBe('reply of stale')
  })

  it('skips a row with no owner scope rather than caching it unscoped (#94828)', async () => {
    setSessions([row('orphan', { profile: undefined })])

    await prewarmTranscriptTails(['orphan'])

    expect(readIds()).toEqual([])
  })

  it('warms the most recently active rows, capped, when the notice names no ids', async () => {
    const rows = Array.from({ length: 12 }, (_, index) => row(`s${index}`, { last_active: 1000 + index }))
    setSessions(rows)

    await prewarmTranscriptTails(null)

    expect(readIds()).toEqual(['s11', 's10', 's9', 's8', 's7', 's6', 's5', 's4', 's3', 's2'])
  })

  it('keeps going after a failed read', async () => {
    const after = row('after')
    setSessions([row('broken'), after])
    getLatestSessionMessages.mockImplementation(async (id: string) => {
      if (id === 'broken') {
        throw new Error('offline')
      }

      return page(id)
    })

    await prewarmTranscriptTails(['broken', 'after'])

    expect(cachedText(after)).toBe('reply of after')
  })

  it('discards a page that answers for a different session id', async () => {
    const asked = row('asked')
    setSessions([asked])
    getLatestSessionMessages.mockResolvedValue(page('someone-else'))

    await prewarmTranscriptTails(['asked'])

    expect(cachedText(asked)).toBeUndefined()
  })

  it('a superseded pass writes nothing and stops reading', async () => {
    const first = row('first')
    setSessions([first, row('second'), row('newer')])
    let release!: (value: SessionMessagesResponse) => void
    getLatestSessionMessages.mockImplementationOnce(
      () => new Promise<SessionMessagesResponse>(resolve => (release = resolve))
    )

    const older = prewarmTranscriptTails(['first', 'second'])
    const newer = prewarmTranscriptTails(['newer'])
    release(page('first'))
    await Promise.all([older, newer])

    expect(cachedText(first)).toBeUndefined()
    expect(readIds()).toEqual(['first', 'newer'])
  })
})
