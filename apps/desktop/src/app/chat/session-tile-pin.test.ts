// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $pinnedSessionIds, pinSession } from '@/store/layout'
import { $sessions } from '@/store/session'
import * as sessionPins from '@/store/session-pin-sync'
import { sessionRowForOwner } from '@/store/session-row-owner'
import { $sessionTiles } from '@/store/session-states'
import type { SessionInfo } from '@/types/hermes'

import { tileStoredRow, toggleTilePin } from './session-tile'

const STORED = 'tile-session-1'

function row(overrides: Partial<SessionInfo> = {}): SessionInfo {
  return {
    cwd: null,
    ended_at: null,
    id: STORED,
    input_tokens: 0,
    is_active: true,
    last_active: 1,
    message_count: 1,
    model: null,
    output_tokens: 0,
    parent_session_id: null,
    preview: null,
    source: 'desktop',
    started_at: 1,
    title: null,
    tool_call_count: 0,
    ...overrides
  }
}

describe('toggleTilePin', () => {
  beforeEach(() => {
    $sessions.set([])
    $pinnedSessionIds.set([])
    $sessionTiles.set([])
  })

  afterEach(() => {
    $sessions.set([])
    $pinnedSessionIds.set([])
    $sessionTiles.set([])
  })

  it('pins a session that is not yet pinned', () => {
    $sessions.set([row()])

    toggleTilePin(STORED)

    expect($pinnedSessionIds.get()).toContain(STORED)
  })

  it('unpins a session that is already pinned', () => {
    $sessions.set([row()])
    pinSession(STORED)

    toggleTilePin(STORED)

    expect($pinnedSessionIds.get()).not.toContain(STORED)
  })

  it('keys on the durable lineage-root id when available', () => {
    // After auto-compression, the live id rotates but the lineage root stays.
    // The original stored id is the lineage root; the compressed row has a
    // new live id but the same lineage root.
    const rotated = row({ id: 'tile-session-1-compressed', _lineage_root_id: STORED })
    $sessions.set([rotated])

    toggleTilePin(STORED)

    // Pin is keyed on the lineage root, not the rotated live id.
    expect($pinnedSessionIds.get()).toContain(STORED)
    expect($pinnedSessionIds.get()).not.toContain('tile-session-1-compressed')
  })

  it("resolves the row of the tile's own owner, not the first same-id copy", () => {
    const mine = row({ connection_id: 'remote-b', pinned: true, profile: 'default' })
    const other = row({ pinned: false, profile: 'default' })
    $sessions.set([other, mine])
    $sessionTiles.set([{ ownerRoute: { connectionId: 'remote-b', profile: 'default' }, storedSessionId: STORED }])

    expect(tileStoredRow(STORED)).toBe(mine)
  })

  it('does not hand a tile owned by C the loaded same-id copy from B', () => {
    const b = row({ connection_id: 'gateway-b', pinned: true, profile: 'default' })
    $sessions.set([b])
    $sessionTiles.set([{ ownerRoute: { connectionId: 'gateway-c', profile: 'default' }, storedSessionId: STORED }])
    const unpin = vi.spyOn(sessionPins, 'unpinSessionDurable')

    expect(tileStoredRow(STORED)).toBeUndefined()

    // The tile's Unpin toggles C's id, never B's row: no durable unpin was aimed at it.
    toggleTilePin(STORED)
    expect(unpin).not.toHaveBeenCalled()
    expect(b.pinned).toBe(true)
    expect($pinnedSessionIds.get()).toContain(STORED)
  })

  it('matches a remote alias route to the backend profile its rows carry', () => {
    // A Desktop profile alias (`work`) is served as `ceo` on that connection, and the backend's
    // list rows carry `ceo`. Comparing the alias hid the loaded row from its tab and its pin menu.
    const backendCopy = row({ connection_id: 'remote-b', pinned: true, profile: 'ceo' })
    $sessions.set([backendCopy])
    $sessionTiles.set([
      { ownerRoute: { connectionId: 'remote-b', profile: 'work', targetProfile: 'ceo' }, storedSessionId: STORED }
    ])

    expect(tileStoredRow(STORED)).toBe(backendCopy)
    expect(sessionRowForOwner(STORED, { connectionId: 'remote-b', profile: 'work', targetProfile: 'ceo' })).toBe(
      backendCopy
    )
  })

  it('falls back to storedSessionId when the row is not loaded', () => {
    // A tab-strip "+" tab that hasn't persisted a turn yet has no $sessions row.
    $sessions.set([])

    toggleTilePin(STORED)

    expect($pinnedSessionIds.get()).toContain(STORED)
  })
})
