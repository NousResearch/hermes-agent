// @vitest-environment jsdom
import { beforeEach, describe, expect, it } from 'vitest'

import { adoptPinnedSession, dropPinnedSession, pinSession, setPinnedSessionOrder, unpinSession } from './layout'
import {
  $pinnedOrder,
  inPinnedOrder,
  inPinnedOrderIds,
  placePinnedChat,
  rememberPinnedOrder,
  rememberPinnedRows
} from './pinned-order'
import { $pinnedSessionIds } from './pinned-sessions'

const KEY = 'hermes.desktop.pinnedOrder.v1'

beforeEach(() => {
  $pinnedSessionIds.set([])
  localStorage.removeItem(KEY)
  $pinnedOrder.set([])
})

describe('the order of pinned chats', () => {
  it('keeps the slot of a pin the drag did not show', () => {
    $pinnedSessionIds.set(['loaded1', 'unloaded', 'loaded2'])
    setPinnedSessionOrder(['loaded2', 'loaded1'])

    expect($pinnedOrder.get()).toEqual(['loaded2', 'unloaded', 'loaded1'])
  })

  it('takes a drag of another machine’s chat, which this gateway’s pin list never holds', () => {
    $pinnedSessionIds.set(['here1', 'here2'])
    rememberPinnedOrder(['here1', 'here2', 'elsewhere'])
    setPinnedSessionOrder(['elsewhere', 'here1', 'here2'])

    expect(inPinnedOrder([{ id: 'here1' }, { id: 'here2' }, { id: 'elsewhere' }], $pinnedOrder.get())).toEqual([
      { id: 'elsewhere' },
      { id: 'here1' },
      { id: 'here2' }
    ])
  })

  it('survives the server list dropping a pin and answering for it again', () => {
    ;['a', 'b', 'c'].forEach(id => pinSession(id))
    setPinnedSessionOrder(['c', 'a', 'b'])
    dropPinnedSession('c')
    adoptPinnedSession('c')

    expect(inPinnedOrderIds($pinnedSessionIds.get())).toEqual(['c', 'a', 'b'])
  })

  it('puts a chat the user pins again last', () => {
    ;['a', 'b'].forEach(id => pinSession(id))
    unpinSession('a')
    pinSession('a')

    expect(inPinnedOrderIds($pinnedSessionIds.get())).toEqual(['b', 'a'])
  })

  it('takes over the order saved for every gateway, not only the one on screen', () => {
    localStorage.setItem('hermes.desktop.pinnedSessions.connection.vps', JSON.stringify(['vps-b', 'vps-a']))
    $pinnedSessionIds.set(['here2', 'here1'])
    // First sight after the update: this gateway's list, then the rows on screen by recent activity.
    rememberPinnedOrder(['here2', 'here1', 'vps-a', 'vps-b'])
    localStorage.removeItem('hermes.desktop.pinnedSessions.connection.vps')

    expect(JSON.parse(localStorage.getItem(KEY)!)).toEqual(['here2', 'here1', 'vps-b', 'vps-a'])
  })

  it('puts a compressed chat last when it is pinned again, whatever id its old slot is under', () => {
    rememberPinnedOrder(['older-id', 'b', 'root'])
    placePinnedChat('root', undefined, ['tip', 'older-id'])
    const chat = { _lineage_ids: ['older-id', 'tip'], _lineage_root_id: 'root', id: 'tip' }

    expect(inPinnedOrder([chat, { id: 'b' }], $pinnedOrder.get()).map(row => row.id)).toEqual(['b', 'tip'])
  })

  it('moves a compressed chat that was saved under an older id', () => {
    const chat = { _lineage_ids: ['older-id', 'tip'], _lineage_root_id: 'root', id: 'tip' }
    $pinnedSessionIds.set(['older-id', 'b', 'unloaded'])
    rememberPinnedRows($pinnedSessionIds.get(), [chat, { id: 'b' }])
    expect($pinnedOrder.get()).toEqual(['root', 'b', 'unloaded'])

    setPinnedSessionOrder(['b', 'root'])
    rememberPinnedRows($pinnedSessionIds.get(), [{ id: 'b' }, chat])

    expect($pinnedOrder.get()).toEqual(['b', 'root', 'unloaded'])
  })

  it('adds to the order another window saved instead of writing its own older copy back', () => {
    rememberPinnedOrder(['a', 'b'])
    localStorage.setItem(KEY, JSON.stringify(['b', 'a']))
    rememberPinnedOrder(['a', 'b', 'c'])

    expect(JSON.parse(localStorage.getItem(KEY)!)).toEqual(['b', 'a', 'c'])
  })
})
