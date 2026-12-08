import { describe, expect, it } from 'vitest'

import { TranscriptGroupKeys, TranscriptRowKeys } from './row-keys'

const page = (...rows: [id: string, rows: number[]][]) => rows.map(([id, ids]) => `${id}\t${ids.join(',')}`).join('\n')

describe('TranscriptRowKeys', () => {
  it('carries a settling turn through its live, bound and stored ids', () => {
    const keys = new TranscriptRowKeys()

    const live = keys.resolve(page(['user-7d3f', []], ['assistant-stream-1', []]))
    const bound = keys.resolve(page(['user-7d3f', [13]], ['assistant-stream-1', [14]]))
    const stored = keys.resolve(page(['1796.4-0-user', [13]], ['1796.5-1-assistant', [14]]))

    expect(bound).toEqual(live)
    expect(stored).toEqual(live)
  })

  it('follows the row, not a renderer id another row now holds after the page slides', () => {
    // Rows saved in one batch share a timestamp, so their renderer ids differ only
    // by page position: after the page slides, an id can name a different row.
    const keys = new TranscriptRowKeys()

    const [first, second] = keys.resolve(page(['1796.4-0-user', [10]], ['1796.4-1-assistant', [11]]))
    const slid = keys.resolve(page(['1796.4-0-user', [11]], ['1796.4-1-assistant', [12]]))

    expect(slid[0]).toBe(second)
    expect(slid[1]).not.toBe(first)
    expect(new Set(slid).size).toBe(2)
  })
})

describe('TranscriptGroupKeys', () => {
  it('keeps a long turn its row when the settle re-reads it under a later first message', () => {
    // A turn longer than one page: the stored page brings the earlier steps as one row of
    // their own and starts the turn at the iteration-limit notice, over the same step bubbles.
    const keys = new TranscriptGroupKeys()
    const steps = ['assistant-stream-1', 'assistant-stream-2', 'assistant-stream-3']

    const [live] = keys.resolve([['user-51bb', ...steps]])
    const settled = keys.resolve([['row:64'], ['row:182', ...steps]])

    expect(settled).toEqual(['row:64', live])
  })

  it('gives a turn its own key back before another turn can carry it', () => {
    const keys = new TranscriptGroupKeys()

    keys.resolve([['u1', 'a1', 'a2']])
    // a2 moved into a new turn; u1 still heads its own.
    const split = keys.resolve([
      ['u0', 'a2'],
      ['u1', 'a1']
    ])

    expect(split).toEqual(['u0', 'u1'])
  })
})
