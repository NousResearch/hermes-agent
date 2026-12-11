import { describe, expect, it, vi } from 'vitest'

import {
  type ChatMessage,
  rebindRow,
  spliceOlderPreservedRows,
  toChatMessages,
  transcriptOrder
} from '@/lib/chat-messages'

import { extendRefreshPageToOverlap, graftRefreshedTailOntoBackfill } from './transcript-backfill'

vi.mock('@/hermes', () => ({
  getOlderSessionMessages: vi.fn(),
  getSessionMessages: vi.fn()
}))

// A compaction re-saves earlier messages as new stored rows: an in-place
// compaction's carried opening prompt keeps the original's place, a carried
// tail copy keeps its uid, a rotated session's copies keep their ancestors'
// places. The page sends each row's place as `display_position`
// (ChatMessage.rowPosition); ids are not the transcript order.
const stored = (text: string, rowId: number, place?: number, uid?: string): ChatMessage => ({
  id: `${text}-${rowId}`,
  role: text.startsWith('U') ? 'user' : 'assistant',
  parts: [{ type: 'text', text }],
  rowId,
  ...(place !== undefined ? { rowPosition: place } : {}),
  ...(uid !== undefined ? { rowUid: uid } : {})
})

const texts = (messages: ChatMessage[]) => messages.map(message => (message.parts[0] as { text: string }).text)

describe('graftRefreshedTailOntoBackfill after a compaction', () => {
  it('draws a re-saved opening prompt at its place, once', () => {
    const previous = [
      stored('U1', 1),
      stored('A1', 2),
      stored('U2', 3),
      stored('A2', 4),
      stored('U3', 5),
      stored('A3', 6)
    ]

    // The compaction re-saved U1 as row 7; the page shows it first and no longer shows row 1.
    const page = [stored('U1', 7, 1), stored('A1', 2, 2), stored('U2', 3, 3), stored('A2', 4, 4), stored('U4', 8, 8)]

    const merged = graftRefreshedTailOntoBackfill(page, previous)

    expect(texts(merged)).toEqual(['U1', 'A1', 'U2', 'A2', 'U3', 'A3', 'U4'])
    expect(merged.map(message => message.rowId)).toEqual([7, 2, 3, 4, 5, 6, 8])
  })

  it('replaces a carried tail original by its uid, though the copy has a later place', () => {
    const previous = [stored('U1', 1), stored('A1', 2), stored('U2', 3, 3, 'u2'), stored('A2', 4, 4, 'a2')]

    // An in-place compaction carried U2/A2 past its summary as rows 6 and 7,
    // at new places, and rewound the originals.
    const page = [
      stored('U1', 5, 1),
      stored('A1', 2, 2),
      stored('U2', 6, 6, 'u2'),
      stored('A2', 7, 7, 'a2'),
      stored('U3', 8, 8)
    ]

    const merged = graftRefreshedTailOntoBackfill(page, previous)

    expect(texts(merged)).toEqual(['U1', 'A1', 'U2', 'A2', 'U3'])
    expect(merged.map(message => message.rowId)).toEqual([5, 2, 6, 7, 8])
  })

  it('keeps window rows the page does not reach, in place, around a rotation copy', () => {
    // The window holds the parent session; the rotated child re-saved A2 as row 12 at its place.
    const previous = [stored('U1', 1), stored('A1', 2), stored('U2', 3), stored('A2', 4), stored('U3', 5)]
    const page = [stored('U2', 11, 3), stored('A2', 12, 4), stored('U3', 5, 5), stored('A3', 13, 13)]

    const merged = graftRefreshedTailOntoBackfill(page, previous)

    expect(texts(merged)).toEqual(['U1', 'A1', 'U2', 'A2', 'U3', 'A3'])
    expect(merged.map(message => message.rowId)).toEqual([1, 2, 11, 12, 5, 13])
  })

  it('treats a re-saved row in front of the anchor as earlier, not as glued on late', () => {
    // Row 9 is the carried opening prompt: a newer id at the first place.
    const previous = [stored('U1', 9, 1), stored('A1', 2, 2), stored('U2', 3, 3)]
    const page = [stored('A1', 2, 2), stored('U2', 3, 3), stored('A2', 10, 10)]

    expect(texts(graftRefreshedTailOntoBackfill(page, previous))).toEqual(['U1', 'A1', 'U2', 'A2'])
  })

  it('still moves a row glued on late back to its place', () => {
    const previous = [stored('U5', 700, 700), stored('A5', 701, 701), stored('U1', 9, 1)]
    const page = [stored('U1', 9, 1), stored('U5', 700, 700), stored('A5', 701, 701), stored('U6', 702, 702)]

    expect(texts(graftRefreshedTailOntoBackfill(page, previous))).toEqual(['U1', 'U5', 'A5', 'U6'])
  })

  it('orders by stored id when a backend sends no places', () => {
    const previous = [stored('U1', 1), stored('A1', 2), stored('U2', 3), stored('late', 0)]
    const page = [stored('late', 0), stored('U1', 1), stored('A1', 2), stored('U2', 3), stored('A2', 4)]

    expect(graftRefreshedTailOntoBackfill(page, previous).map(message => message.rowId)).toEqual([0, 1, 2, 3, 4])
  })

  it('gives a tool row no uid, so a pruned stub never replaces the call it stands for', () => {
    const [user, assistant] = toChatMessages([
      { id: 1, role: 'user', content: 'U1', timestamp: 1, display_position: 1, message_uid: 'u1' },
      { id: 2, role: 'tool', content: 'stub', timestamp: 2, display_position: 2, message_uid: 't1' },
      { id: 3, role: 'assistant', content: 'A1', timestamp: 3, message_uid: 'a1' }
    ] as never)

    expect(user).toMatchObject({ rowId: 1, rowPosition: 1, rowUid: 'u1' })
    expect(assistant?.rowUid).toBe('a1')
    expect(assistant?.rowPosition).toBeUndefined()
    expect(transcriptOrder(assistant!)).toBe(3)
    expect(
      toChatMessages([{ id: 4, role: 'tool', content: 'x', timestamp: 4, message_uid: 't' }] as never).some(
        m => m.rowUid
      )
    ).toBe(false)
  })
})

describe('extendRefreshPageToOverlap after a compaction', () => {
  it('reads past an older page whose ids are below a re-saved window row but whose places are later', async () => {
    // Every window row is newer than the older page's rows, but the carried
    // opening prompt (row 20) sits at the first place: the page is still later.
    const previous = [stored('U1', 20, 1), stored('A4', 21, 21)]
    const readOlderPage = vi
      .fn()
      .mockResolvedValueOnce([stored('A2', 10, 10), stored('U3', 11, 11)])
      .mockResolvedValueOnce([stored('U1', 20, 1), stored('A1', 9, 9)])

    const extended = await extendRefreshPageToOverlap([stored('U5', 22, 22)], previous, readOlderPage)

    expect(readOlderPage).toHaveBeenCalledTimes(2)
    expect(texts(extended)).toEqual(['U1', 'A1', 'A2', 'U3', 'U5'])
  })

  it('stops once an older page reaches before the earliest place on screen', async () => {
    const previous = [stored('U3', 30, 5), stored('A3', 31, 31)]
    const readOlderPage = vi.fn().mockResolvedValueOnce([stored('U1', 40, 1), stored('A1', 41, 41)])
    const page = [stored('U9', 50, 50)]

    expect(await extendRefreshPageToOverlap(page, previous, readOlderPage)).toBe(page)
    expect(readOlderPage).toHaveBeenCalledTimes(1)
  })
})

describe('spliceOlderPreservedRows after a compaction', () => {
  it('splices a kept run in front by place when the hydrated page opens with a newer-id copy', () => {
    const kept = [stored('U2', 3, 3), stored('A2', 4, 4)]
    const hydrated = [stored('U3', 9, 5), stored('A3', 10, 10)]

    expect(texts(spliceOlderPreservedRows(hydrated, kept))).toEqual(['U2', 'A2', 'U3', 'A3'])
  })

  it('keeps a kept run that interleaves the page by place at the end', () => {
    const kept = [stored('U9', 3, 12)]
    const hydrated = [stored('U3', 9, 5), stored('A3', 10, 10)]

    expect(texts(spliceOlderPreservedRows(hydrated, kept))).toEqual(['U3', 'A3', 'U9'])
  })
})

describe('a message rebound to another stored row', () => {
  it('drops the old row place and uid with its id', () => {
    const copy = stored('U1', 7, 1, 'u1')

    expect(transcriptOrder(rebindRow(copy, undefined))).toBeUndefined()
    expect(rebindRow(copy, 9)).toMatchObject({ rowId: 9 })
    expect(rebindRow(copy, 9)).not.toHaveProperty('rowPosition')
    expect(rebindRow(copy, 9)).not.toHaveProperty('rowUid')
    expect(transcriptOrder({ rowPosition: 1 })).toBeUndefined()
  })

  it('keeps a kept prompt whose row a rewind cleared at the end', () => {
    const kept = [rebindRow(stored('U2', 3, 3, 'u2'), undefined)]
    const hydrated = [stored('U3', 9, 5), stored('A3', 10, 10)]

    expect(texts(spliceOlderPreservedRows(hydrated, kept))).toEqual(['U3', 'A3', 'U2'])
  })
})
