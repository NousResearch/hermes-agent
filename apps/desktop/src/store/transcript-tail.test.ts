import { beforeEach, describe, expect, it } from 'vitest'

import {
  $transcriptTailBySessionId,
  clearTranscriptTailPaging,
  createTranscriptTailRefresh,
  recordTranscriptBackfillPage,
  recordTranscriptTail,
  rewindTranscriptTail,
  transcriptTailState
} from './transcript-tail'

const page = (count: number, limit = 10) =>
  ({
    messages: Array.from({ length: count }, (_, i) => ({ id: `m${i}` })),
    pagination: { limit, offset: 0, order: 'latest' as const }
  }) as never

/** A page from a backend that predates the `order` param: it dropped the
 *  unknown query param, answered from the OLDEST row, and still returned a
 *  `pagination` object — without the honoured-order echo. */
const orderlessPage = (count: number, limit = 10) =>
  ({
    messages: Array.from({ length: count }, (_, i) => ({ id: `m${i}` })),
    pagination: { limit, offset: 0, returned: count }
  }) as never

describe('recordTranscriptTail no-op suppression', () => {
  beforeEach(() => {
    $transcriptTailBySessionId.set({})
  })

  it('does not notify on an identical re-record (#113842)', () => {
    recordTranscriptTail('s1', page(5))

    let notifications = 0

    const unsub = $transcriptTailBySessionId.subscribe(() => {
      notifications += 1
    })

    notifications = 0

    recordTranscriptTail('s1', page(5))
    unsub()

    expect(notifications).toBe(0)
  })

  it('notifies when the tail actually advances', () => {
    recordTranscriptTail('s1', page(5))

    let notifications = 0

    const unsub = $transcriptTailBySessionId.subscribe(() => {
      notifications += 1
    })

    notifications = 0

    recordTranscriptTail('s1', page(7))
    unsub()

    expect(notifications).toBe(1)
  })

  it('keeps a no-op re-recorded entry at the MRU end so it survives the next eviction', () => {
    clearTranscriptTailPaging()
    recordTranscriptTail('active', page(5))

    for (let i = 0; i < 255; i += 1) {
      recordTranscriptTail(`other-${i}`, page(5))
    }

    // Identical re-record: no publish, but it must still count as recent use.
    recordTranscriptTail('active', page(5))
    recordTranscriptTail('newcomer', page(5))

    expect($transcriptTailBySessionId.get().active).toBeDefined()
    expect($transcriptTailBySessionId.get()['other-0']).toBeUndefined()
  })
})

describe('rewindTranscriptTail', () => {
  beforeEach(() => {
    $transcriptTailBySessionId.set({})
  })

  it('decrements the recorded offset by the rows the store released', () => {
    // page(10) records nextOffset 10; releasing 4 of those rows leaves the next
    // older page starting 4 rows earlier, in the backend's own units.
    recordTranscriptTail('s1', page(10))

    expect(rewindTranscriptTail('s1', 4)).toBe(true)
    expect($transcriptTailBySessionId.get().s1).toMatchObject({ nextOffset: 6, possiblyTruncated: true })
  })

  it('keeps a rewind on the same route the tail was hydrated with', () => {
    recordTranscriptTail(
      's1',
      page(10),
      { connectionId: 'c1', profile: 'work' },
      { connectionId: 'c1', profile: 'work' }
    )

    expect(rewindTranscriptTail('s1', 4, { connectionId: 'c1', profile: 'work' })).toBe(true)

    const entry = $transcriptTailBySessionId.get()[JSON.stringify(['c1', 'work', 's1'])]

    expect(entry).toMatchObject({ nextOffset: 6, possiblyTruncated: true })
    expect(entry.profile).toEqual({ connectionId: 'c1', profile: 'work' })
  })

  it('never rewinds past the start of the transcript', () => {
    recordTranscriptTail('s1', page(3))

    expect(rewindTranscriptTail('s1', 9)).toBe(true)
    expect($transcriptTailBySessionId.get().s1).toMatchObject({ nextOffset: 0, possiblyTruncated: true })
  })

  it('refuses a rewind that would release nothing', () => {
    recordTranscriptTail('s1', page(10))

    expect(rewindTranscriptTail('s1', 0)).toBe(false)
    expect($transcriptTailBySessionId.get().s1).toMatchObject({ nextOffset: 10 })
  })

  it('refuses to rewind a session with no recorded page route', () => {
    // No entry means no route to fetch a page from: the caller must keep its
    // rows rather than release history nothing can bring back.
    expect(rewindTranscriptTail('unknown', 4)).toBe(false)
    expect($transcriptTailBySessionId.get()).toEqual({})
  })

  it('refuses an ambiguous rewind when the session has several owner scopes', () => {
    recordTranscriptTail(
      's1',
      page(10),
      { connectionId: 'c1', profile: 'work' },
      { connectionId: 'c1', profile: 'work' }
    )
    recordTranscriptTail(
      's1',
      page(10),
      { connectionId: 'c2', profile: 'work' },
      { connectionId: 'c2', profile: 'work' }
    )

    expect(rewindTranscriptTail('s1', 4)).toBe(false)
  })
})

describe('recordTranscriptTail with an empty page', () => {
  beforeEach(() => {
    clearTranscriptTailPaging()
  })

  // The REST helper records the tail before the active refresh decides whether
  // the page is authoritative. A transient zero-row read must not turn a
  // known-truncated tail into "nothing earlier to show".
  it('keeps an existing truncated entry so "Show earlier" stays armed', () => {
    recordTranscriptTail('s1', page(10))

    recordTranscriptTail('s1', page(0))

    expect(transcriptTailState('s1')).toMatchObject({ nextOffset: 10, possiblyTruncated: true })
  })
})

describe('order-echo guard (#92508)', () => {
  beforeEach(() => {
    clearTranscriptTailPaging()
  })

  it('never adopts an orderless page as a truncated tail', () => {
    recordTranscriptTail('s1', orderlessPage(10))

    // The rows are the transcript's OLDEST page, so nothing may be counted
    // back from them and no backfill may arm.
    expect(transcriptTailState('s1')).toMatchObject({ nextOffset: 10, possiblyTruncated: false })
  })

  it("never adopts a page stamped with the order it really served ('oldest')", () => {
    recordTranscriptTail('s1', {
      messages: Array.from({ length: 10 }, (_, i) => ({ id: `m${i}` })),
      pagination: { limit: 10, offset: 0, order: 'oldest', returned: 10 }
    } as never)

    expect(transcriptTailState('s1')).toMatchObject({ nextOffset: 10, possiblyTruncated: false })
  })

  it('still arms a real tail when the page echoes order=latest', () => {
    recordTranscriptTail('s1', page(10))

    expect(transcriptTailState('s1')).toMatchObject({ nextOffset: 10, possiblyTruncated: true })
  })
})

describe('cursor-based tail bookkeeping', () => {
  beforeEach(() => {
    clearTranscriptTailPaging()
  })

  it('notifies subscribers when next_cursor advances even with identical row count and offset', () => {
    const first = {
      messages: Array.from({ length: 10 }, (_, i) => ({ id: i + 10 })),
      pagination: { limit: 10, offset: 0, order: 'latest' as const, returned: 10, has_more: true, next_cursor: 'c-10' }
    } as never

    const shifted = {
      messages: Array.from({ length: 10 }, (_, i) => ({ id: i + 11 })),
      pagination: { limit: 10, offset: 0, order: 'latest' as const, returned: 10, has_more: true, next_cursor: 'c-11' }
    } as never

    recordTranscriptTail('s1', first)
    let notifications = 0
    const unsub = $transcriptTailBySessionId.subscribe(() => {
      notifications += 1
    })
    notifications = 0

    recordTranscriptTail('s1', shifted)
    unsub()

    expect(notifications).toBe(1)
    expect(transcriptTailState('s1')).toMatchObject({ nextCursor: 'c-11', possiblyTruncated: true })
  })

  it('clears a deeper nextCursor on rewindTranscriptTail so released rows are not skipped', () => {
    recordTranscriptTail('s1', {
      messages: Array.from({ length: 10 }, (_, i) => ({ id: i + 10 })),
      pagination: { limit: 10, offset: 0, order: 'latest' as const, returned: 10, has_more: true, next_cursor: 'c-10' }
    } as never)

    expect(rewindTranscriptTail('s1', 4)).toBe(true)
    expect(transcriptTailState('s1')).toMatchObject({ nextOffset: 6, possiblyTruncated: true })
    expect(transcriptTailState('s1')?.nextCursor).toBeUndefined()
  })

  it('preserves a deeper cursor boundary across a grafted background refresh without skipping on reset', () => {
    const row = (id: number) => ({ content: `m${id}`, id, role: 'user' as const })
    const range = (from: number, to: number) =>
      Array.from({ length: to - from + 1 }, (_, index) => ({ rowId: from + index, serverRowSpan: 1 }))

    // Initial hydration (rows 181..300, 120 rows) + backfill (rows 61..180, 120 rows) -> nextOffset 240
    recordTranscriptTail('s1', {
      messages: Array.from({ length: 120 }, (_, i) => row(181 + i)),
      pagination: { has_more: true, limit: 120, next_cursor: 'cursor-181', offset: 0, order: 'latest', returned: 120 }
    })
    recordTranscriptBackfillPage(
      's1',
      {
        messages: Array.from({ length: 120 }, (_, i) => row(61 + i)),
        pagination: { has_more: true, limit: 120, next_cursor: 'cursor-61', offset: 0, order: 'latest', returned: 120 }
      },
      undefined,
      { usedCursor: true }
    )

    // Background refresh adds 15 newer rows (196..315) and grafts onto [61..300] -> [61..315].
    const refresh = createTranscriptTailRefresh()
    refresh.sink.capture('s1', {
      messages: Array.from({ length: 120 }, (_, i) => row(196 + i)),
      pagination: { has_more: true, limit: 120, next_cursor: 'cursor-196', offset: 0, order: 'latest', returned: 120 }
    })
    refresh.commit(range(61, 300), range(61, 315))
    expect(transcriptTailState('s1')).toMatchObject({ nextCursor: 'cursor-61', nextOffset: 240 })

    // If another client removes rows 251..300, the grafted transcript shrinks from 240 to 190 rows (61..250):
    // nextCursor stays at cursor-61 AND nextOffset shrinks to 190 so rewindTranscriptTail(120) lands at 70 (no skipped rows).
    const shrinkRefresh = createTranscriptTailRefresh()
    shrinkRefresh.sink.capture('s1', {
      messages: Array.from({ length: 120 }, (_, i) => row(131 + i)),
      pagination: { has_more: true, limit: 120, next_cursor: 'cursor-131', offset: 0, order: 'latest', returned: 120 }
    })
    shrinkRefresh.commit(range(61, 300), range(61, 250))
    expect(transcriptTailState('s1')).toMatchObject({ nextCursor: 'cursor-61', nextOffset: 190 })
    expect(rewindTranscriptTail('s1', 120)).toBe(true)
    expect(transcriptTailState('s1')).toMatchObject({ nextOffset: 70, possiblyTruncated: true })
    expect(transcriptTailState('s1')?.nextCursor).toBeUndefined()
  })

  it('keeps a deeper concurrent backfill cursor when an overlapping background refresh cancels, and replaces on reset', () => {
    const row = (id: number) => ({ content: `m${id}`, id, role: 'user' as const })
    const range = (from: number, to: number) =>
      Array.from({ length: to - from + 1 }, (_, index) => ({ rowId: from + index, serverRowSpan: 1 }))

    // Start at Page 1 (rows 181..300, cursor-181).
    recordTranscriptTail('s1', {
      messages: Array.from({ length: 120 }, (_, i) => row(181 + i)),
      pagination: { has_more: true, limit: 120, next_cursor: 'cursor-181', offset: 0, order: 'latest', returned: 120 }
    })

    // Background refresh starts; before it settles, a concurrent backfill completes (rows 61..180, cursor-61).
    const refresh = createTranscriptTailRefresh()
    recordTranscriptBackfillPage(
      's1',
      {
        messages: Array.from({ length: 120 }, (_, i) => row(61 + i)),
        pagination: { has_more: true, limit: 120, next_cursor: 'cursor-61', offset: 0, order: 'latest', returned: 120 }
      },
      undefined,
      { usedCursor: true }
    )
    refresh.sink.capture('s1', {
      messages: Array.from({ length: 120 }, (_, i) => row(196 + i)),
      pagination: { has_more: true, limit: 120, next_cursor: 'cursor-196', offset: 0, order: 'latest', returned: 120 }
    })
    // Refresh sees stale() and cancels: cursor-61 must remain untouched (neither clobbered nor rolled back to cursor-181).
    refresh.cancel()
    expect(transcriptTailState('s1')).toMatchObject({ nextCursor: 'cursor-61', nextOffset: 240 })

    // If a subsequent refresh instead replaces the transcript (non-overlapping 500..620), commit adopts cursor-500.
    const resetRefresh = createTranscriptTailRefresh()
    resetRefresh.sink.capture('s1', {
      messages: Array.from({ length: 120 }, (_, i) => row(500 + i)),
      pagination: { has_more: true, limit: 120, next_cursor: 'cursor-500', offset: 0, order: 'latest', returned: 120 }
    })
    resetRefresh.commit(range(61, 300), range(500, 619))
    expect(transcriptTailState('s1')).toMatchObject({ nextCursor: 'cursor-500', nextOffset: 120 })
  })
})

describe('transcript tail depth after a compaction', () => {
  beforeEach(() => {
    $transcriptTailBySessionId.set({})
  })

  it('measures how far back a page reaches by place, not by id', () => {
    const latest = { has_more: true, limit: 2, offset: 0, order: 'latest' as const }

    // The deeper page holds the carried opening prompt: row 500 at the first place.
    recordTranscriptTail('s1', {
      messages: [
        { content: 'U1', display_position: 1, id: 500, role: 'user' as const },
        { content: 'A1', id: 501, role: 'assistant' as const }
      ],
      pagination: { ...latest, next_cursor: 'cursor-1', returned: 2 }
    })

    // A refresh reads rows 400..401: older ids, but later in the transcript. The
    // graft keeps the window's prefix, so the deeper cursor stays.
    const refresh = createTranscriptTailRefresh()
    refresh.sink.capture('s1', {
      messages: [
        { content: 'U5', id: 400, role: 'user' as const },
        { content: 'A5', id: 401, role: 'assistant' as const }
      ],
      pagination: { ...latest, next_cursor: 'cursor-400', returned: 2 }
    })
    const window = [{ rowId: 500, rowPosition: 1 }, { rowId: 501 }]
    refresh.commit(window, [...window, { rowId: 400 }, { rowId: 401 }])

    expect(transcriptTailState('s1')).toMatchObject({ nextCursor: 'cursor-1', oldestPosition: 1 })
  })
})
