import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { createClientSessionState } from '@/lib/chat-runtime'
import type { SessionInfo } from '@/types/hermes'

import {
  $cronSessions,
  $messagingSessions,
  $sessions,
  $unreadFinishedSessionIds,
  markAllSessionsRead,
  setCronSessions,
  setMessagingSessions,
  setSessions
} from './session'
import {
  $delegatingSessionIds,
  $sessionDotStateById,
  $unreadSessionCount,
  hasLiveTurn,
  nextAttentionSessionId,
  showsRunningArc,
  summarizeLiveDotStates,
  unreadSessionCount
} from './session-dot-state'
import { clearAllSessionStates, publishSessionState } from './session-states'
import { $unreadWriteGuard } from './session-unread-remote'
import { $subagentsBySession, type SubagentProgress } from './subagents'

describe('showsRunningArc', () => {
  it('keeps the arc when an authoritative turn goes quiet', () => {
    expect(showsRunningArc('working')).toBe(true)
    expect(showsRunningArc('stalled')).toBe(true)
  })

  it('yields to the needs-input treatment rather than running both', () => {
    expect(showsRunningArc('needs-input')).toBe(false)
  })

  it('keeps the arc while subagents or background processes outlive the turn', () => {
    expect(showsRunningArc('background')).toBe(true)
    expect(showsRunningArc('delegating')).toBe(true)
  })
  it('leaves a session that is not running unmarked', () => {
    expect(showsRunningArc('idle')).toBe(false)
    expect(showsRunningArc('unread')).toBe(false)
  })
})

describe('hasLiveTurn', () => {
  it('counts a turn waiting on an answer as still live', () => {
    expect(hasLiveTurn('needs-input')).toBe(true)
  })

  it('excludes a finished session', () => {
    expect(hasLiveTurn('unread')).toBe(false)
  })
})

describe('$delegatingSessionIds', () => {
  const subagent = (status: SubagentProgress['status']): SubagentProgress => ({
    id: 'sub-1',
    parentId: null,
    goal: 'do a thing',
    status,
    taskCount: 1,
    taskIndex: 0,
    startedAt: 0,
    updatedAt: 0,
    filesRead: [],
    filesWritten: [],
    stream: []
  })

  afterEach(() => {
    clearAllSessionStates()
    $subagentsBySession.set({})
    $sessions.set([])
  })

  it('claims the stored id as distinct delegating state while a subagent is running after the parent turn ended (HADESK-249)', () => {
    publishSessionState('runtime-1', { ...createClientSessionState('stored-1'), busy: false })
    $subagentsBySession.set({ 'runtime-1': [subagent('running')] })

    expect($delegatingSessionIds.get()).toContain('stored-1')
    expect($sessionDotStateById.get()['stored-1']).toBe('delegating')
    expect(hasLiveTurn('delegating')).toBe(true)
  })

  it('yields delegating to working when the parent turn resumes', () => {
    publishSessionState('runtime-1', { ...createClientSessionState('stored-1'), busy: true })
    $subagentsBySession.set({ 'runtime-1': [subagent('running')] })

    expect($sessionDotStateById.get()['stored-1']).toBe('working')
  })

  it('drops the session once every subagent reaches a terminal status', () => {
    publishSessionState('runtime-1', { ...createClientSessionState('stored-1'), busy: false })
    $subagentsBySession.set({ 'runtime-1': [subagent('running')] })
    $subagentsBySession.set({ 'runtime-1': [subagent('completed')] })

    expect($delegatingSessionIds.get()).not.toContain('stored-1')
    expect($sessionDotStateById.get()['stored-1']).not.toBe('delegating')
  })
  it('falls back to the runtime id for a not-yet-persisted conversation', () => {
    $subagentsBySession.set({ 'runtime-fresh': [subagent('queued')] })

    expect($delegatingSessionIds.get()).toContain('runtime-fresh')
  })
})

const storedRow = (id: string, extra: Partial<SessionInfo> = {}): SessionInfo =>
  ({ id, message_count: 1, source: 'cli', started_at: 0, title: id, ...extra }) as SessionInfo

describe('persisted unread (backend watermark)', () => {
  beforeEach(() => {
    clearAllSessionStates()
    $sessions.set([])
    $unreadFinishedSessionIds.set([])
    $unreadWriteGuard.set(new Map())
  })

  afterEach(() => {
    clearAllSessionStates()
    $sessions.set([])
    $unreadFinishedSessionIds.set([])
    $unreadWriteGuard.set(new Map())
  })

  it('claims unread for a session whose row carries unread: true', () => {
    setSessions([storedRow('s1', { unread: true })])

    expect($sessionDotStateById.get()['s1']).toBe('unread')
  })

  it('keeps draft weaker than persisted unread', () => {
    // A blank tile (no busy, no messages, message_count 0) is a draft; the
    // persisted unread claim must speak over it.
    setSessions([storedRow('s1', { message_count: 0, unread: true })])
    publishSessionState('rt1', createClientSessionState('s1'))

    expect($sessionDotStateById.get()['s1']).toBe('unread')
  })

  it('lets working outrank persisted unread', () => {
    setSessions([storedRow('s1', { unread: true })])
    publishSessionState('rt1', { ...createClientSessionState('s1'), busy: true })

    expect($sessionDotStateById.get()['s1']).toBe('working')
  })

  it('fences a stale page with the write guard', () => {
    const guard = new Map<string, { at: number; value: boolean }>()
    guard.set('s1', { at: Date.now(), value: true })
    $unreadWriteGuard.set(guard)

    // A page issued before our PATCH still says read — keep OUR value.
    setSessions([storedRow('s1', { unread: false })])
    expect($sessionDotStateById.get()['s1']).toBe('unread')

    // The guard expires: the page wins and the dot drops.
    const expired = new Map<string, { at: number; value: boolean }>()
    expired.set('s1', { at: Date.now() - 60_000, value: true })
    $unreadWriteGuard.set(expired)
    expect($sessionDotStateById.get()['s1']).not.toBe('unread')
  })

  it('leaves a row alone when the backend omits the flag (older runtime)', () => {
    setSessions([storedRow('s1')])

    expect($sessionDotStateById.get()['s1'] ?? 'idle').not.toBe('unread')
  })
})

describe('unreadSessionCount', () => {
  it('counts listed unread rows and skips archived', () => {
    expect(
      unreadSessionCount({ a: 'unread', b: 'working', c: 'unread' }, [
        { id: 'a' },
        { id: 'b' },
        { archived: true, id: 'c' },
        { id: 'missing' }
      ])
    ).toBe(1)
  })

  it('does not count alias keys that are not listed rows', () => {
    expect(unreadSessionCount({ tip: 'unread', root: 'unread' }, [{ id: 'tip' }])).toBe(1)
  })
})

describe('nextAttentionSessionId', () => {
  const states = { blocked: 'needs-input', done: 'unread', busy: 'working', old: 'unread' } as const
  const rows = [{ id: 'done' }, { id: 'busy' }, { id: 'blocked' }, { archived: true, id: 'old' }]

  it('opens a blocked prompt before an unread finish, then walks the rest and wraps', () => {
    expect(nextAttentionSessionId(states, null, rows)).toBe('blocked')
    expect(nextAttentionSessionId(states, 'blocked', rows)).toBe('done')
    expect(nextAttentionSessionId(states, 'done', rows)).toBe('blocked')
  })

  it('goes on to the next finished chat after opening one marked it read', () => {
    const list = [{ id: 'blocked' }, { id: 'first' }, { id: 'second' }]
    const before = { blocked: 'needs-input', first: 'unread', second: 'unread' } as const

    expect(nextAttentionSessionId(before, 'blocked', list)).toBe('first')
    expect(nextAttentionSessionId({ ...before, first: 'idle' }, 'first', list)).toBe('second')
    expect(nextAttentionSessionId({ second: 'idle' }, 'second', list)).toBeNull()
  })

  it('moves on from a tab that still holds the id from before a compression', () => {
    const list = [{ _lineage_root_id: 'root', id: 'tip' }, { id: 'other' }]

    expect(nextAttentionSessionId({ other: 'needs-input', tip: 'needs-input' }, 'root', list)).toBe('other')
  })

  it('finds nothing when no listed, unarchived session is waiting', () => {
    expect(nextAttentionSessionId(states, null, [{ id: 'busy' }, { archived: true, id: 'old' }])).toBeNull()
  })
})

describe('$unreadSessionCount (titlebar badge)', () => {
  beforeEach(() => {
    clearAllSessionStates()
    $sessions.set([])
    $cronSessions.set([])
    $messagingSessions.set([])
    $unreadFinishedSessionIds.set([])
    $unreadWriteGuard.set(new Map())
  })

  afterEach(() => {
    clearAllSessionStates()
    $sessions.set([])
    $cronSessions.set([])
    $messagingSessions.set([])
    $unreadFinishedSessionIds.set([])
    $unreadWriteGuard.set(new Map())
  })

  it('counts regular + messaging but never cron', () => {
    setSessions([storedRow('reg-1', { unread: true })])
    setMessagingSessions([storedRow('msg-1')])
    setCronSessions([storedRow('cron-1', { source: 'cron' })])
    $unreadFinishedSessionIds.set(['msg-1', 'cron-1'])

    expect($unreadSessionCount.get()).toBe(2)
  })

  it('mark-all-read clears regular and cron unread alike', () => {
    setSessions([storedRow('reg-1')])
    setCronSessions([storedRow('cron-1', { source: 'cron' })])
    $unreadFinishedSessionIds.set(['reg-1', 'cron-1'])

    expect($unreadSessionCount.get()).toBe(1)
    expect($sessionDotStateById.get()['cron-1']).toBe('unread')

    markAllSessionsRead()

    expect($unreadSessionCount.get()).toBe(0)
    expect($sessionDotStateById.get()['cron-1']).not.toBe('unread')
  })
})

describe('summarizeLiveDotStates dominant state', () => {
  it('picks the highest-priority live state and ignores settled or unread rows', () => {
    const sessions = [{ id: 'a' }, { id: 'b' }, { id: 'c' }]

    expect(summarizeLiveDotStates(sessions, { a: 'idle', b: 'unread', c: 'draft' }).dominant).toBeNull()
    expect(summarizeLiveDotStates(sessions, { a: 'unread', b: 'background', c: 'idle' }).dominant).toBe('background')
    expect(summarizeLiveDotStates(sessions, { a: 'background', b: 'stalled', c: 'idle' }).dominant).toBe('stalled')
    expect(summarizeLiveDotStates(sessions, { a: 'stalled', b: 'working', c: 'background' }).dominant).toBe('working')
    expect(summarizeLiveDotStates(sessions, { a: 'working', b: 'needs-input', c: 'stalled' }).dominant).toBe('needs-input')
  })

  it('surfaces subagent work above a background process and below a live turn (HADESK-249)', () => {
    const sessions = [{ id: 'a' }, { id: 'b' }, { id: 'c' }]

    expect(summarizeLiveDotStates(sessions, { a: 'idle', b: 'delegating', c: 'unread' }).dominant).toBe('delegating')
    expect(summarizeLiveDotStates(sessions, { a: 'background', b: 'delegating', c: 'idle' }).dominant).toBe('delegating')
    expect(summarizeLiveDotStates(sessions, { a: 'idle', b: 'unread', c: 'draft' }).dominant).toBeNull()
  })
})

describe('summarizeLiveDotStates', () => {
  it('tallies needs-input, working, and running chats and resolves the dominant glyph state', () => {
    const sessions = [{ id: 'a' }, { id: 'b' }, { id: 'c' }, { id: 'd' }, { id: 'e' }, { id: 'f' }]

    expect(
      summarizeLiveDotStates(sessions, {
        a: 'needs-input',
        b: 'working',
        c: 'stalled',
        d: 'delegating',
        e: 'background',
        f: 'unread'
      })
    ).toEqual({
      dominant: 'needs-input',
      needsInput: 1,
      running: 2,
      working: 2
    })

    expect(summarizeLiveDotStates(sessions, { a: 'idle', b: 'unread' })).toEqual({
      dominant: null,
      needsInput: 0,
      running: 0,
      working: 0
    })
  })
})
