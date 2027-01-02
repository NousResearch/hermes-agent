import { describe, expect, it } from 'vitest'

import { TranscriptRowKeys } from './row-keys'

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

  it('never hands two messages of one list the same key', () => {
    // A stored row takes the key of the live bubble that held its row while that
    // bubble is still listed; then two stored rows share a durable row. React keeps
    // one of two same-key siblings and leaves the other's DOM painted for good.
    const live = new TranscriptRowKeys()
    live.resolve(page(['assistant-stream-1', []]))
    live.resolve(page(['assistant-stream-1', [100]]))
    const overlap = live.resolve(page(['history-row-100', [100]], ['assistant-stream-1', []]))

    const shared = new TranscriptRowKeys()
    shared.resolve(page(['history-row-201', []]))
    shared.resolve(page(['history-row-201', [201]]))
    const split = shared.resolve(page(['history-row-200', [200, 201]], ['history-row-201', [201]]))

    expect(new Set(overlap).size).toBe(2)
    expect(new Set(split).size).toBe(2)
    expect(live.resolve(page(['history-row-100', [100]], ['assistant-stream-1', []]))).toEqual(overlap)

    // Any sequence of pages over a few ids and rows.
    let seed = 7
    const next = (n: number) => ((seed = (seed * 48271) % 2147483647), seed % n)
    const ledger = new TranscriptRowKeys()

    for (let step = 0; step < 400; step += 1) {
      const ids = new Set<string>()
      const lines: [string, number[]][] = []

      for (let count = 1 + next(5); lines.length < count;) {
        const id = `m${next(6)}`

        if (!ids.has(id)) {
          ids.add(id)
          lines.push([id, Array.from({ length: next(3) }, () => next(5))])
        }
      }

      const keys = ledger.resolve(page(...lines))
      expect(new Set(keys).size).toBe(keys.length)
    }
  })

  it('scopes fallback row keys by the ledger scope', () => {
    const a = new TranscriptRowKeys('session-a')
    const b = new TranscriptRowKeys('session-b')

    const [aKey] = a.resolve(page(['id-a', [13]]))
    const [bKey] = b.resolve(page(['id-b', [13]]))

    expect(aKey).not.toBe(bKey)
  })
})
