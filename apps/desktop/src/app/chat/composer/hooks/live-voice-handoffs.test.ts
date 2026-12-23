import { describe, expect, it } from 'vitest'

import { LiveHandOffs } from './live-voice-handoffs'

describe('LiveHandOffs', () => {
  // Greptile on #173912: a retried sentence and a freshly written one handed over in one reading
  // made that whole reading a retry, so if it timed out too the fresh sentence was given up without
  // ever getting its own retry. Retries and fresh sentences are now separate hand-offs.
  it('a fresh sentence never rides a retry: it keeps its own retry when both time out', () => {
    const handOffs = new LiveHandOffs()
    handOffs.handed(1, 'First.', ['First.'])
    expect(handOffs.unheard([1]).map(record => record.sentences)).toEqual([['First.']])

    const batches = handOffs.batches(['First.', 'Second.'])
    expect(batches).toEqual([['First.'], ['Second.']])
    batches.forEach((batch, index) => handOffs.handed(2 + index, batch.join(' '), batch))

    // Both readings time out: the retry of "First." is given up, "Second." gets its one retry.
    expect(handOffs.unheard([2, 3]).map(record => record.sentences)).toEqual([['Second.']])
    expect(handOffs.batches(['Third.', 'Fourth.'])).toEqual([['Third.', 'Fourth.']])
  })
})
