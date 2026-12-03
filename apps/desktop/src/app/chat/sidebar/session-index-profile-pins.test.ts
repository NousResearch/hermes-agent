import { describe, expect, it } from 'vitest'

import { pinBelongsToProfile, pinSession, unpinSession } from '@/store/layout'
import type { SessionInfo } from '@/types/hermes'

import { resolvePinnedSessions } from './session-index'
import { simplifiedPins } from './simplified-session-model'

const row = (id: string, extra: Partial<SessionInfo> = {}): SessionInfo =>
  ({ id, message_count: 1, source: 'cli', started_at: 0, title: id, ...extra }) as SessionInfo

const byAnyId = (rows: SessionInfo[]) => {
  const map = new Map<string, SessionInfo>()

  for (const session of rows) {
    map.set(session.id, session)
  }

  return map
}

describe('per-profile pinned lists in the sidebar model', () => {
  it('does not list a pin of profile A among profile B\'s rows', () => {
    const pinnedInA = row('chat-a', { profile: 'work' })
    const sameIdInB = row('chat-a', { profile: 'other' })

    pinSession('chat-a', undefined, 'work')

    // Profile B's page: the same id, a different conversation.
    const listed = resolvePinnedSessions(['chat-a'], byAnyId([sameIdInB]), [sameIdInB], new Set())

    expect(listed).toEqual([])

    unpinSession('chat-a', 'work')
  })

  it('lists a pin in the profile that owns it', () => {
    const owned = row('chat-b', { profile: 'work' })

    pinSession('chat-b', undefined, 'work')

    const listed = resolvePinnedSessions(['chat-b'], byAnyId([owned]), [owned], new Set())

    expect(listed.map(session => session.id)).toEqual(['chat-b'])

    unpinSession('chat-b', 'work')
  })

  it('hides an unpinned chat until the server confirms the unpin', () => {
    const owned = row('chat-c', { profile: 'work', pinned: true })

    unpinSession('chat-c', 'work')

    // The row still says pinned — the durable write has not landed. The
    // tombstone keeps it out of the Pinned section.
    const listed = resolvePinnedSessions([], byAnyId([owned]), [owned], new Set())

    expect(listed).toEqual([])
  })

  it('does not mark another profile\'s row as pinned from a local pin id', () => {
    const inB = row('chat-d', { profile: 'other' })

    pinSession('chat-d', undefined, 'work')

    expect(simplifiedPins([inB], ['chat-d'], new Set())).toEqual([])

    unpinSession('chat-d', 'work')
  })

  it('marks a row pinned when the local pin belongs to its own profile', () => {
    const owned = row('chat-e', { profile: 'work' })

    pinSession('chat-e', undefined, 'work')

    expect(simplifiedPins([owned], ['chat-e'], new Set()).map(row => row.id)).toEqual(['chat-e'])

    unpinSession('chat-e', 'work')
  })

  it('scopes a pin to exactly one profile', () => {
    pinSession('chat-f', undefined, 'work')

    expect(pinBelongsToProfile('chat-f', 'work')).toBe(true)
    expect(pinBelongsToProfile('chat-f', 'other')).toBe(false)
    expect(pinBelongsToProfile('chat-f', 'default')).toBe(false)

    unpinSession('chat-f', 'work')
  })
})
