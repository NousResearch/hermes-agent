import { beforeEach, describe, expect, it } from 'vitest'

import type { SessionInfo } from '@/types/hermes'

import { makeSessionInfo } from '../test/session-info'

import { $activeGatewayProfile } from './profile'
import {
  $cronSessions,
  $messagingSessions,
  $selectedStoredSessionId,
  $sessions,
  $unlistedSessionOwnerRows,
  $unreadFinishedSessionIds,
  _resetSessionOwnerHintsForTests,
  setSelectedStoredSessionId,
  setSessionOwnerHint,
  setSessions
} from './session'
import { $sessionTiles, clearAllSessionStates, openSessionTile } from './session-states'
import {
  $sessionSeenCounts,
  $unreadFinishedMarkers,
  ackAllSessionsRead,
  ackStoredSessionId,
  forgetSessionUnread,
  markSessionUnreadFinished
} from './session-unread'

const session = (over: Partial<SessionInfo>): SessionInfo => makeSessionInfo({ id: 'live', ...over })

function resetAll() {
  clearAllSessionStates()
  // Lists first: their listeners recompute the unread atom, so wiping the
  // atom afterwards leaves a genuinely clean slate.
  $sessions.set([])
  $cronSessions.set([])
  $messagingSessions.set([])
  $unlistedSessionOwnerRows.set([])
  _resetSessionOwnerHintsForTests({ storage: true })
  $sessionTiles.set([])
  $selectedStoredSessionId.set(null)
  $activeGatewayProfile.set('default')
  $sessionSeenCounts.set({})
  $unreadFinishedMarkers.set({})
  $unreadFinishedSessionIds.set([])
}

describe('persisted unread (session-unread)', () => {
  beforeEach(resetAll)

  it('keeps profiles named like Object.prototype keys as their own marker buckets', () => {
    markSessionUnreadFinished('seed', 'alpha')
    markSessionUnreadFinished('first', '__proto__')
    markSessionUnreadFinished('second', 'constructor')
    markSessionUnreadFinished('third', '__proto__')

    const markers = $unreadFinishedMarkers.get()

    expect(Object.entries(markers)).toEqual([
      ['alpha', ['seed']],
      ['__proto__', ['first', 'third']],
      ['constructor', ['second']]
    ])
    expect(Object.getPrototypeOf(markers)).toBeNull()
    expect(JSON.parse(JSON.stringify(markers))).toHaveProperty(['__proto__'], ['first', 'third'])

    ackAllSessionsRead({ includeUnloadedProfiles: true })
    markSessionUnreadFinished('after-clear', 'constructor')
    expect($unreadFinishedMarkers.get()).toEqual({ constructor: ['after-clear'] })
  })

  it('reconstructs the green dot from a seen watermark after a cold start', () => {
    // "Restart": persisted watermark says 3 messages were seen; the freshly
    // loaded list says the session now has 5 — it finished while we were away.
    $sessionSeenCounts.set({ default: { s1: 3 } })

    setSessions([session({ id: 's1', message_count: 5 })])

    expect($unreadFinishedSessionIds.get()).toEqual(['s1'])
  })

  it('seeds the watermark on first sight instead of painting every row green', () => {
    setSessions([session({ id: 's1', message_count: 5 })])

    expect($unreadFinishedSessionIds.get()).toEqual([])
    expect($sessionSeenCounts.get()).toEqual({ default: { s1: 5 } })
  })

  it('seeds a mixed-profile page once per lineage without mutating prior watermarks', () => {
    const seen = { alpha: { known: 2 }, idle: { kept: 5 } }

    $sessionSeenCounts.set(seen)
    setSessions([
      session({ id: 'first', _lineage_root_id: 'root', profile: 'alpha', message_count: 4 }),
      session({ id: 'other', _lineage_root_id: 'root', profile: 'beta', message_count: 7 }),
      session({ id: 'later', _lineage_root_id: 'root', profile: 'alpha', message_count: 8 }),
      session({ id: 'new', profile: 'alpha', message_count: 1 })
    ])

    expect(seen.alpha).toEqual({ known: 2 })
    expect($sessionSeenCounts.get()).toEqual({
      alpha: { known: 2, root: 4, new: 1 },
      beta: { root: 7 },
      idle: { kept: 5 }
    })
    expect($sessionSeenCounts.get().idle).toBe(seen.idle)
    expect($unreadFinishedSessionIds.get()).toEqual(['later'])
  })

  it('keeps a live-edge marker across a transient wipe (gateway/profile switch)', () => {
    setSessions([session({ id: 's1', message_count: 4 })])
    markSessionUnreadFinished('s1')
    expect($unreadFinishedSessionIds.get()).toEqual(['s1'])

    // Gateway switch: transient paint layer wiped, lists drained…
    setSessions([])
    $unreadFinishedSessionIds.set([])

    // …then the profile's lists load again: the persisted marker repaints.
    setSessions([session({ id: 's1', message_count: 4 })])

    expect($unreadFinishedSessionIds.get()).toEqual(['s1'])
  })

  it('acks watermark + marker when the user opens the session', () => {
    $sessionSeenCounts.set({ default: { s1: 3 } })
    setSessions([session({ id: 's1', message_count: 5 })])
    markSessionUnreadFinished('s1')

    setSelectedStoredSessionId('s1')

    expect($unreadFinishedSessionIds.get()).toEqual([])
    expect($unreadFinishedMarkers.get()).toEqual({})
    expect($sessionSeenCounts.get()).toEqual({ default: { s1: 5 } })

    // A later refresh with the same count stays read.
    setSessions([session({ id: 's1', message_count: 5 })])
    expect($unreadFinishedSessionIds.get()).toEqual([])
  })

  it('defers to a backend read made on another surface after the last activity (#159329)', () => {
    const row = (over: Partial<SessionInfo>) =>
      session({ id: 's1', last_active: 100, message_count: 5, unread: false, ...over })

    $sessionSeenCounts.set({ default: { s1: 3 } })
    setSessions([row({ last_read_at: 90, message_count: 3 })])
    markSessionUnreadFinished('s1')
    // The same read again (a page from before the turn ended), a reply after it, or never tracked: the dot stays.
    setSessions([row({ last_read_at: 90, message_count: 3, pinned: true })])
    setSessions([row({ last_read_at: 90, unread: true })])
    setSessions([row({ last_read_at: null })])
    expect($unreadFinishedSessionIds.get()).toEqual(['s1'])

    // Read on the phone after the turn finished: watermark and marker follow the backend.
    setSessions([row({ last_read_at: 120 })])
    expect($unreadFinishedSessionIds.get()).toEqual([])
    expect($unreadFinishedMarkers.get()).toEqual({})
    expect($sessionSeenCounts.get()).toEqual({ default: { s1: 5 } })

    // New activity after that read is unread again.
    setSessions([row({ last_active: 130, last_read_at: 120, message_count: 7, unread: true })])
    expect($unreadFinishedSessionIds.get()).toEqual(['s1'])
  })

  it('tracks the selected session’s count so on-screen activity never reads as unread', () => {
    $selectedStoredSessionId.set('s1')
    setSessions([session({ id: 's1', message_count: 2 })])

    // The turn completes while the user is looking at it.
    setSessions([session({ id: 's1', message_count: 7 })])

    expect($unreadFinishedSessionIds.get()).toEqual([])
    expect($sessionSeenCounts.get()).toEqual({ default: { s1: 7 } })

    // Navigating away must not retroactively flag it.
    setSelectedStoredSessionId(null)
    setSessions([session({ id: 's1', message_count: 7 })])
    expect($unreadFinishedSessionIds.get()).toEqual([])
  })

  it('follows auto-compression id rotation via the durable lineage id', () => {
    $sessionSeenCounts.set({ default: { root: 3 } })

    setSessions([session({ _lineage_root_id: 'root', id: 'tip-2', message_count: 6 })])

    expect($unreadFinishedSessionIds.get()).toEqual(['tip-2'])

    // Opening the rotated tip acks the lineage watermark.
    setSelectedStoredSessionId('tip-2')
    expect($sessionSeenCounts.get()).toEqual({ default: { root: 6 } })
  })

  it('reconstructs unread for cron rows too', () => {
    $sessionSeenCounts.set({ default: { cron1: 1 } })

    $cronSessions.set([session({ id: 'cron1', message_count: 3 })])

    expect($unreadFinishedSessionIds.get()).toEqual(['cron1'])
  })

  it('never paints messaging rows from count growth, but honors live-edge markers', () => {
    // First sight seeds…
    $messagingSessions.set([session({ id: 'tg1', message_count: 10 })])
    // …then inbound messages bump the count: NOT "finished — unread".
    $messagingSessions.set([session({ id: 'tg1', message_count: 14 })])

    expect($unreadFinishedSessionIds.get()).toEqual([])

    // A real background turn edge still marks it, durably.
    markSessionUnreadFinished('tg1')
    $unreadFinishedSessionIds.set([])
    $messagingSessions.set([session({ id: 'tg1', message_count: 14 })])

    expect($unreadFinishedSessionIds.get()).toEqual(['tg1'])
  })

  it('preserves a live-edge id whose row is not in any loaded list yet', () => {
    // A brand-new session's first turn isn't flushed to the sidebar list until
    // persisted — the flag must survive list refreshes in the meantime.
    markSessionUnreadFinished('fresh')

    setSessions([session({ id: 'other', message_count: 2 })])

    expect($unreadFinishedSessionIds.get()).toContain('fresh')
  })

  it('retains only unlisted live completions in order, including when loaded aliases overlap', () => {
    $messagingSessions.set([session({ id: 'inbox' })])
    $cronSessions.set([session({ id: 'job', _lineage_root_id: 'job-root' })])
    $unreadFinishedSessionIds.set(['z', 'root', 'inbox', 'job-root', 'middle', 'a', 'z', 'tip'])
    setSessions([session({ id: 'tip', _lineage_root_id: 'root', _lineage_ids: ['root', 'middle', 'tip'] })])

    expect($unreadFinishedSessionIds.get()).toEqual(['z', 'a'])
  })

  it('keeps same-id sessions in different profiles independent', () => {
    // Session ids are caller-supplied and every profile backend is its own
    // namespace, so "s1" in alpha and "s1" in beta are different sessions —
    // and cron/messaging lists always mix profiles into one array.
    $sessionSeenCounts.set({ alpha: { s1: 3 }, beta: { s1: 5 } })
    $unreadFinishedMarkers.set({ alpha: ['s1'] })

    setSessions([
      session({ id: 's1', message_count: 5, profile: 'beta' }),
      session({ id: 's1', message_count: 5, profile: 'alpha' })
    ])

    // Only alpha's row is past its watermark; beta's sits exactly on it.
    expect($unreadFinishedSessionIds.get()).toEqual(['s1'])
    expect($sessionSeenCounts.get()).toEqual({ alpha: { s1: 3 }, beta: { s1: 5 } })

    // Opening beta's row (the gateway is on beta) acks beta only.
    $activeGatewayProfile.set('beta')
    setSelectedStoredSessionId('s1')

    expect($sessionSeenCounts.get()).toEqual({ alpha: { s1: 3 }, beta: { s1: 5 } })
    // alpha's marker survives an ack of beta's identically-named session.
    expect($unreadFinishedMarkers.get()).toEqual({ alpha: ['s1'] })

    // A later refresh must not launder alpha's gap through beta's selection.
    setSessions([
      session({ id: 's1', message_count: 6, profile: 'beta' }),
      session({ id: 's1', message_count: 5, profile: 'alpha' })
    ])

    expect($sessionSeenCounts.get()).toEqual({ alpha: { s1: 3 }, beta: { s1: 6 } })
    expect($unreadFinishedMarkers.get()).toEqual({ alpha: ['s1'] })
  })

  it('files a live-edge marker with no loaded row under the active gateway profile', () => {
    $activeGatewayProfile.set('work')

    markSessionUnreadFinished('fresh')

    expect($unreadFinishedMarkers.get()).toEqual({ work: ['fresh'] })
    expect($unreadFinishedSessionIds.get()).toEqual(['fresh'])
  })

  it('forgets a deleted session’s persisted unread, per profile', () => {
    $sessionSeenCounts.set({ alpha: { root: 3, other: 1 }, beta: { root: 9 } })
    $unreadFinishedMarkers.set({ alpha: ['root', 'keep'], beta: ['root'] })
    $unreadFinishedSessionIds.set(['tip-2'])

    forgetSessionUnread(['tip-2', 'root', null, undefined], 'alpha')

    expect($sessionSeenCounts.get()).toEqual({ alpha: { other: 1 }, beta: { root: 9 } })
    expect($unreadFinishedMarkers.get()).toEqual({ alpha: ['keep'], beta: ['root'] })
    expect($unreadFinishedSessionIds.get()).toEqual([])
  })

  it('acks an unlisted hidden session from both its profile marker bucket and transient unread ids', () => {
    $activeGatewayProfile.set('default')
    markSessionUnreadFinished('hidden-bot-chat', 'home')
    markSessionUnreadFinished('shared-id', 'alpha')
    markSessionUnreadFinished('shared-id', 'beta')

    expect($unreadFinishedMarkers.get()).toEqual({
      home: ['hidden-bot-chat'],
      alpha: ['shared-id'],
      beta: ['shared-id']
    })
    expect($unreadFinishedSessionIds.get()).toEqual(['hidden-bot-chat', 'shared-id'])

    // Acking home's hidden chat clears both its persisted marker and transient id.
    ackStoredSessionId('hidden-bot-chat', 'home')
    expect($unreadFinishedMarkers.get()).toEqual({ alpha: ['shared-id'], beta: ['shared-id'] })
    expect($unreadFinishedSessionIds.get()).toEqual(['shared-id'])

    // Acking alpha leaves beta's same-id marker AND the transient dot intact until beta is also acked.
    ackStoredSessionId('shared-id', 'alpha')
    expect($unreadFinishedMarkers.get()).toEqual({ beta: ['shared-id'] })
    expect($unreadFinishedSessionIds.get()).toEqual(['shared-id'])

    ackStoredSessionId('shared-id', 'beta')
    expect($unreadFinishedMarkers.get()).toEqual({})
    expect($unreadFinishedSessionIds.get()).toEqual([])
  })

  it('falls back to unambiguous $unlistedSessionOwnerRows ownership when ackStoredSessionId has no hint', () => {
    $activeGatewayProfile.set('default')
    $unlistedSessionOwnerRows.set([session({ id: 'hidden-bot-chat', profile: 'home' })])
    markSessionUnreadFinished('hidden-bot-chat', 'home')

    // Simulates core's selection/focus listener firing without a profileHint (e.g. reload into an open Bot Chat tab).
    ackStoredSessionId('hidden-bot-chat')

    expect($unreadFinishedMarkers.get()).toEqual({})
    expect($unreadFinishedSessionIds.get()).toEqual([])
  })

  it('honors explicit profileHint in markSessionUnreadFinished and ackStoredSessionId even when another profile has a loaded row with the same id', () => {
    $activeGatewayProfile.set('alpha')
    setSessions([session({ id: 's1', message_count: 5, profile: 'alpha' })])
    markSessionUnreadFinished('s1', 'alpha')

    markSessionUnreadFinished('s1', 'beta')
    expect($unreadFinishedMarkers.get()).toEqual({ alpha: ['s1'], beta: ['s1'] })

    ackStoredSessionId('s1', 'beta')
    expect($unreadFinishedMarkers.get()).toEqual({ alpha: ['s1'] })
    expect($unreadFinishedSessionIds.get()).toEqual(['s1'])
  })

  it('opening beta hidden s1 in a tile or selection leaves alpha loaded s1 marker intact', () => {
    $activeGatewayProfile.set('alpha')
    setSessions([session({ id: 's1', message_count: 5, profile: 'alpha' })])
    markSessionUnreadFinished('s1', 'alpha')
    markSessionUnreadFinished('s1', 'beta')

    // Tile open carrying beta's ownerProfile clears beta's bucket without touching alpha's.
    openSessionTile('s1', 'right', undefined, undefined, {
      ownerProfile: 'beta',
      workspaceMode: 'bots',
      workspaceOwnerKey: 'local::beta',
      workspaceTabTitle: 'Bot Chat'
    })
    expect($unreadFinishedMarkers.get()).toEqual({ alpha: ['s1'] })

    // Re-docking beta's tile without an explicitScope retains beta's owner instead of falling back to alpha.
    markSessionUnreadFinished('s1', 'beta')
    openSessionTile('s1', 'left')
    expect($unreadFinishedMarkers.get()).toEqual({ alpha: ['s1'] })

    // Re-mark beta and open via main selection with beta's owner hint set (sdk/index.ts path).
    markSessionUnreadFinished('s1', 'beta')
    setSessionOwnerHint('s1', { connectionId: 'local', mode: 'local', profile: 'beta', targetProfile: 'beta' })
    setSelectedStoredSessionId('s1')
    expect($unreadFinishedMarkers.get()).toEqual({ alpha: ['s1'] })

    // A subsequent list refresh for alpha's colliding row while beta remains selected must not
    // advance alpha's watermark or erase alpha's marker.
    setSessions([session({ id: 's1', message_count: 9, profile: 'alpha' })])
    expect($sessionSeenCounts.get().alpha?.s1).toBe(5)
    expect($unreadFinishedMarkers.get()).toEqual({ alpha: ['s1'] })

    // When no tile owns s1 and both alpha and beta hold owner hints, an unscoped selection and
    // list refresh skip guessing alpha.
    $sessionTiles.set([])
    setSelectedStoredSessionId(null)
    markSessionUnreadFinished('s1', 'beta')
    setSessionOwnerHint('s1', { connectionId: 'local', mode: 'local', profile: 'alpha', targetProfile: 'alpha' })
    setSelectedStoredSessionId('s1')
    setSessions([session({ id: 's1', message_count: 12, profile: 'alpha' })])
    expect($sessionSeenCounts.get().alpha?.s1).toBe(5)
    expect($unreadFinishedMarkers.get()).toEqual({ alpha: ['s1'], beta: ['s1'] })
    ackStoredSessionId('s1', 'beta')
    expect($unreadFinishedMarkers.get()).toEqual({ alpha: ['s1'] })
  })

  it('publishes complete profile watermarks and marker buckets when marking all read', () => {
    setSessions([
      session({ id: 'tip', _lineage_root_id: 'root', profile: 'a', message_count: 4 }),
      session({ id: 'tip', _lineage_root_id: 'root', profile: 'b', message_count: 6 })
    ])
    $cronSessions.set([session({ id: 'cron', profile: 'a', message_count: 3 })])
    $messagingSessions.set([session({ id: 'room', profile: 'b', message_count: 2 })])
    const original = { a: { root: 1 }, b: { root: 1 } }

    $sessionSeenCounts.set(original)
    $unreadFinishedMarkers.set({ a: ['tip'], b: ['root'], other: ['unloaded'] })
    const counts: unknown[] = []
    const markers: unknown[] = []
    const stopCounts = $sessionSeenCounts.listen(value => counts.push(value))
    const stopMarkers = $unreadFinishedMarkers.listen(value => markers.push(value))

    try {
      ackAllSessionsRead()
      ackAllSessionsRead()
    } finally {
      stopCounts()
      stopMarkers()
    }

    expect(original).toEqual({ a: { root: 1 }, b: { root: 1 } })
    expect(counts).toEqual([{ a: { root: 4, cron: 3 }, b: { root: 6, room: 2 } }])
    expect(markers).toEqual([{ other: ['unloaded'] }])
    expect(Object.getPrototypeOf($unreadFinishedMarkers.get())).toBeNull()
    markSessionUnreadFinished('late', 'constructor')
    expect($unreadFinishedMarkers.get()).toEqual({ other: ['unloaded'], constructor: ['late'] })
  })

  it('retires hidden-session markers in loaded profiles on ackAllSessionsRead while keeping collapsed profiles unread', () => {
    $activeGatewayProfile.set('default')
    setSessions([session({ id: 'visible-home', message_count: 5, profile: 'home' })])
    $unreadFinishedMarkers.set({
      default: ['default-bot-chat'],
      home: ['home-bot-chat'],
      collapsed: ['unloaded-chat']
    })

    ackAllSessionsRead()

    expect($unreadFinishedMarkers.get()).toEqual({ collapsed: ['unloaded-chat'] })

    // Portal spans all profiles, so its Mark all as read also clears hidden-only profiles with no loaded rows.
    ackAllSessionsRead({ includeUnloadedProfiles: true })

    expect($unreadFinishedMarkers.get()).toEqual({})
  })

  it('caps markers per profile, evicting the oldest', () => {
    for (let i = 0; i < 201; i += 1) {
      markSessionUnreadFinished(`s${i}`)
    }

    const markers = $unreadFinishedMarkers.get().default

    expect(markers).toHaveLength(200)
    expect(markers[0]).toBe('s1')
    expect(markers.at(-1)).toBe('s200')
  })
})
