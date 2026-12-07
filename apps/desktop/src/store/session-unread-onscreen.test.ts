import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import * as model from '@/components/pane-shell/tree/model'
import * as tree from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'

import { makeSessionInfo } from '../test/session-info'

const patch = vi.fn<(id: string, unread: boolean, profile?: null | string) => Promise<{ ok: boolean }>>(() =>
  Promise.resolve({ ok: true })
)

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  setSessionUnreadRemote: (id: string, unread: boolean, profile?: null | string) => patch(id, unread, profile)
}))

import { $activeGatewayProfile } from './profile'
import {
  $cronSessions,
  $messagingSessions,
  $selectedStoredSessionId,
  $sessions,
  $unreadFinishedSessionIds,
  setSessions
} from './session'
import { clearAllSessionStates } from './session-states'
import { $sessionSeenCounts, $unreadFinishedMarkers, ackAllSessionsRead, ackStoredSessionId } from './session-unread'
import { $unreadWriteGuard } from './session-unread-remote'

// The backend read watermark (`last_read_at`) is unread whenever activity
// postdates it. Opening a session stamps it ONCE, so every turn that lands in
// the session you are looking at (your own reply, a card notice) used to
// postdate the stamp and bring the green dot back on the next list refresh.
// The on-screen session must keep the watermark current, like the local
// seen-count layer already does.

const row = (id: string, over: Parameters<typeof makeSessionInfo>[0] = {}) =>
  makeSessionInfo({ id, message_count: 2, ...over })

const patched = () => patch.mock.calls.map(([id, unread]) => `${id}:${unread}`)

function reset() {
  clearAllSessionStates()
  $sessions.set([])
  $cronSessions.set([])
  $messagingSessions.set([])
  $selectedStoredSessionId.set(null)
  $activeGatewayProfile.set('default')
  $sessionSeenCounts.set({})
  $unreadFinishedMarkers.set({})
  $unreadFinishedSessionIds.set([])
  $unreadWriteGuard.set(new Map())
  patch.mockClear()
}

describe('the on-screen session keeps its backend read watermark current', () => {
  beforeEach(reset)

  it('stamps read when a reply lands in the selected session and the row comes back unread', () => {
    $selectedStoredSessionId.set('open')
    setSessions([row('open', { unread: false })])

    // A turn finished here: the backend now says activity postdates the stamp.
    setSessions([row('open', { message_count: 4, unread: true })])

    expect(patched()).toEqual(['open:false'])
    expect($sessions.get().find(s => s.id === 'open')?.unread).toBe(false)
  })

  it('does not re-PATCH while a stale list page keeps reporting unread', () => {
    $selectedStoredSessionId.set('open')
    setSessions([row('open', { unread: true })])
    expect(patched()).toEqual(['open:false'])

    // A page that was in flight before our write lands carrying the old value.
    setSessions([row('open', { unread: true })])
    setSessions([row('open', { message_count: 3, unread: true })])

    expect(patched()).toEqual(['open:false'])
  })

  it('leaves an unselected session unread: that signal is real', () => {
    $selectedStoredSessionId.set('open')
    setSessions([row('open', { unread: false }), row('other', { unread: true })])

    expect(patch).not.toHaveBeenCalled()
    expect($sessions.get().find(s => s.id === 'other')?.unread).toBe(true)
  })

  it('stamps read for an unread row when focus acks it (opening, fronting a tab)', () => {
    $sessions.set([row('a', { unread: true }), row('b', { unread: true })])

    ackStoredSessionId('a')

    expect(patched()).toEqual(['a:false'])
  })

  it('"Mark all as read" also advances the backend watermark of unread rows', () => {
    $sessions.set([row('a', { unread: true }), row('b', { unread: false }), row('c', { unread: true })])

    ackAllSessionsRead()

    expect(patched().sort()).toEqual(['a:false', 'c:false'])
  })
})

describe('the focused tile, not the primary selection, is what is on screen', () => {
  const disposers: (() => void)[] = []

  beforeEach(() => {
    reset()
    tree.$layoutTree.set(null)
    tree.$activeTreeGroup.set(null)

    for (const id of ['workspace', 'session-tile:tiled']) {
      disposers.push(
        registry.register({
          area: 'panes',
          data: id === 'workspace' ? { placement: 'main', uncloseable: true } : { placement: 'main' },
          id,
          render: () => null,
          title: id
        })
      )
    }

    tree.declareDefaultTree(
      model.split('row', [
        model.group(['workspace'], { active: 'workspace', id: 'grp-main' }),
        model.group(['session-tile:tiled'], { active: 'session-tile:tiled', id: 'grp-tile' })
      ])
    )
    $selectedStoredSessionId.set('primary')
  })

  afterEach(() => {
    while (disposers.length > 0) {
      disposers.pop()?.()
    }
  })

  it('stamps read for the focused tile when its row comes back unread', () => {
    tree.noteActiveTreeGroup('grp-tile')
    setSessions([row('primary'), row('tiled', { unread: false })])

    setSessions([row('primary'), row('tiled', { message_count: 4, unread: true })])

    expect(patched()).toEqual(['tiled:false'])
  })

  it('does not treat the primary as seen while a tile is in front of it', () => {
    tree.noteActiveTreeGroup('grp-tile')
    setSessions([row('primary'), row('tiled')])

    setSessions([row('primary', { message_count: 4, unread: true }), row('tiled')])

    // Behind the tile: the finished reply stays unread, locally and remotely.
    expect($unreadFinishedSessionIds.get()).toEqual(['primary'])
    expect(patch).not.toHaveBeenCalled()
  })
})
