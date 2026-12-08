import { describe, expect, it } from 'vitest'

import type { SessionInfo } from '@/types/hermes'

import { messagingWindowEdge, reconcileMessagingRefresh } from './session-messaging-pages'

const DEFAULT = { connectionId: null, profile: 'default' }

const row = (id: string, source: string, over: Partial<SessionInfo> = {}): SessionInfo =>
  ({
    archived: false,
    cwd: null,
    ended_at: null,
    id,
    input_tokens: 0,
    is_active: false,
    last_active: 0,
    message_count: 2,
    model: null,
    output_tokens: 0,
    preview: null,
    profile: 'default',
    source,
    started_at: 0,
    title: id,
    tool_call_count: 0,
    ...over
  }) as SessionInfo

describe('reconcileMessagingRefresh', () => {
  it('a capped seed keeps rows paged in past it, and drops only rows it proves are gone', () => {
    // 13 Feishu rows loaded through "Load more" (f-0 newest); the next seed
    // is capped by Telegram traffic and carries only the 4 newest Feishu rows.
    const paged = Array.from({ length: 13 }, (_, i) => row(`f-${i}`, 'feishu', { last_active: 100 - i }))
    const gone = row('f-gone', 'feishu', { last_active: 99 }) // newer than the seed's oldest, yet missing
    const otherProfile = row('w-1', 'feishu', { last_active: 1, profile: 'work' })

    const seed = [
      { ...paged[0], title: 'updated' },
      ...paged.slice(1, 4),
      ...Array.from({ length: 96 }, (_, i) => row(`t-${i}`, 'telegram', { last_active: 97 }))
    ]

    const result = reconcileMessagingRefresh(
      [gone, ...paged, otherProfile],
      seed,
      messagingWindowEdge(seed, 100),
      DEFAULT
    )
    const feishu = result.filter(s => s.source === 'feishu').map(s => s.id)

    expect(feishu).toEqual(paged.map(s => s.id))
    expect(result.find(s => s.id === 'f-0')?.title).toBe('updated')
    expect(result.filter(s => s.source === 'telegram')).toHaveLength(96)

    // A seed under the cap is the whole list.
    expect(messagingWindowEdge(seed.slice(0, 2), 100)).toBeNull()
    expect(reconcileMessagingRefresh(paged, seed.slice(0, 2), null, DEFAULT).map(s => s.id)).toEqual(['f-0', 'f-1'])
  })
  it('reads the window edge from the raw page, so appended older rows do not hide paged chats', () => {
    const paged = Array.from({ length: 13 }, (_, i) => row(`f-${i}`, 'feishu', { last_active: 100 - i }))
    const gone = row('f-gone', 'feishu', { last_active: 99 })
    const window = [
      ...paged.slice(0, 4),
      ...Array.from({ length: 96 }, (_, i) => row(`t-${i}`, 'telegram', { last_active: 97 }))
    ]
    // The backend appends a pinned chat the window missed; a failed profile's cached row is carried in too.
    const pinned = row('t-pinned', 'telegram', { last_active: 1, pinned: true })
    const carried = row('t-carried', 'telegram', { last_active: 2 })
    const raw = [...window, pinned]

    const edge = messagingWindowEdge(raw, 100)
    expect(edge).toBe(97)

    const result = reconcileMessagingRefresh([gone, ...paged], [...raw, carried], edge, DEFAULT)

    expect(result.filter(s => s.source === 'feishu').map(s => s.id)).toEqual(paged.map(s => s.id))
  })

  it('matches rows by profile-qualified id, so a shared id in another profile is not a duplicate', () => {
    const seed = Array.from({ length: 100 }, (_, i) => row(`t-${i}`, 'telegram', { last_active: 500 - i }))
    const sameIdHere = row('shared', 'telegram', { last_active: 450, _lineage_root_id: 'root' })
    const pagedThere = row('shared', 'telegram', { last_active: 5, profile: 'work', _lineage_root_id: 'root' })
    const incoming = [...seed.slice(0, 99), sameIdHere]

    const result = reconcileMessagingRefresh([...incoming, pagedThere], incoming, messagingWindowEdge(incoming, 100), {
      connectionId: null,
      profile: 'all'
    })

    expect(result.filter(s => s.id === 'shared').map(s => s.profile)).toEqual(['default', 'work'])
  })
  it("never carries the previous gateway's paged rows into another gateway's profile view", () => {
    const seed = Array.from({ length: 100 }, (_, i) => row(`t-${i}`, 'telegram', { last_active: 500 - i }))
    const leftBehind = row('s-old', 'signal', { connection_id: 'homelab', last_active: 5 })
    const here = row('s-here', 'signal', { last_active: 4 })
    const edge = messagingWindowEdge(seed, 100)

    // The window moved from homelab to the primary pool; only primary rows may stay.
    expect(reconcileMessagingRefresh([leftBehind, here], seed, edge, DEFAULT).map(s => s.id)).toEqual([
      ...seed.map(s => s.id),
      's-here'
    ])
    // And back: homelab's own rows stay on homelab.
    expect(
      reconcileMessagingRefresh([leftBehind, here], seed, edge, { connectionId: 'homelab', profile: 'default' }).map(
        s => s.id
      )
    ).toContain('s-old')
  })
})
