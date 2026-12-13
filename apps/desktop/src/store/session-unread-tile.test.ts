import { afterEach, describe, expect, it } from 'vitest'

import * as model from '@/components/pane-shell/tree/model'
// Cold transforms belong to collection, not the first unread assertion's budget.
import * as tree from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
import { createClientSessionState } from '@/lib/chat-runtime'

import { makeSessionInfo } from '../test/session-info'

import * as session from './session'
import * as states from './session-states'
import * as unread from './session-unread'

// The completed-unread dot is keyed on the FOCUSED session, not the selected
// one. A tile is never $selectedStoredSessionId, so keying either half on the
// selection left a tiled session's dot green with no way to clear it.

describe('completed-unread dot follows the focused session', () => {
  const disposers: (() => void)[] = []

  afterEach(() => {
    // Undo the registrations and store writes this file makes, so the next
    // test starts clean without paying to rebuild the module graph.
    while (disposers.length > 0) {
      disposers.pop()?.()
    }
  })

  async function setup() {
    // `declareDefaultTree` only seeds `$layoutTree` when it is empty, so the
    // layout has to be cleared here or the second test would adopt the first
    // test's tree instead of the one it declares.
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

    // The workspace holds the primary chat, a second zone holds the tile.
    tree.declareDefaultTree(
      model.split('row', [
        model.group(['workspace'], { active: 'workspace', id: 'grp-main' }),
        model.group(['session-tile:tiled'], { active: 'session-tile:tiled', id: 'grp-tile' })
      ])
    )

    session.$unreadFinishedSessionIds.set([])
    session.$selectedStoredSessionId.set('primary')

    const finishTurn = (storedSessionId: string) => {
      const working = { ...createClientSessionState(null), busy: true, storedSessionId }
      states.publishSessionState(`rt-${storedSessionId}`, working)
      states.publishSessionState(`rt-${storedSessionId}`, { ...working, busy: false })
    }

    return { finishTurn, session, tree }
  }

  it('clears the dot when an already-open tile is fronted', async () => {
    const { finishTurn, session, tree } = await setup()

    tree.noteActiveTreeGroup('grp-main')
    finishTurn('tiled')
    expect(session.$unreadFinishedSessionIds.get()).toEqual(['tiled'])

    // Fronting the tile is what a tab click does. Before the fix nothing on
    // this path cleared the marker, so the dot stayed green.
    tree.noteActiveTreeGroup('grp-tile')
    expect(session.$unreadFinishedSessionIds.get()).toEqual([])
  })

  it('never marks a tile that finishes while it is the focused one', async () => {
    const { finishTurn, session, tree } = await setup()

    tree.noteActiveTreeGroup('grp-tile')
    finishTurn('tiled')

    expect(session.$unreadFinishedSessionIds.get()).toEqual([])
  })

  it('keeps the focused tile read as its message count grows, and dots it once focus leaves', async () => {
    const { session, tree } = await setup()
    const row = (message_count: number) => makeSessionInfo({ id: 'tiled', message_count })
    disposers.push(() => session.setSessions([]))

    tree.noteActiveTreeGroup('grp-tile')
    session.setSessions([row(2)])
    // A background-process notice runs a turn in the tab the user is reading.
    session.setSessions([row(5)])
    expect(session.$unreadFinishedSessionIds.get()).toEqual([])

    tree.noteActiveTreeGroup('grp-main')
    session.setSessions([row(8)])
    expect(session.$unreadFinishedSessionIds.get()).toEqual(['tiled'])
  })

  it("leaves another profile's same-id chat unread while the focused tab belongs to its own owner", async () => {
    const { session, tree } = await setup()
    disposers.push(() => {
      session.setSessions([])
      states.$sessionTiles.set([])
      unread.$sessionSeenCounts.set({})
    })

    states.$sessionTiles.set([{ id: 'tile-1', ownerProfile: 'beta', storedSessionId: 'tiled' } as never])
    unread.$sessionSeenCounts.set({ alpha: { tiled: 3 } })
    tree.noteActiveTreeGroup('grp-tile')
    session.setSessions([makeSessionInfo({ id: 'tiled', message_count: 5, profile: 'alpha' })])

    expect(unread.$sessionSeenCounts.get().alpha?.tiled).toBe(3)
  })

  it('marks the primary session when a tile has focus', async () => {
    const { finishTurn, session, tree } = await setup()

    tree.noteActiveTreeGroup('grp-tile')
    finishTurn('primary')

    expect(session.$unreadFinishedSessionIds.get()).toEqual(['primary'])
  })
})
