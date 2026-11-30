import { beforeEach, describe, expect, it } from 'vitest'

import { $pinnedSessionIds, dropSessionPins, restoreSessionPins } from './layout'

beforeEach(() => {
  $pinnedSessionIds.set([])
})

describe('restoreSessionPins', () => {
  it('does not resurrect a sibling row un-pinned while its RPC was in flight', () => {
    // The whole point of the read-modify-write pair: two bulk rows overlap, the
    // first fails and rolls back, and the second's un-pin must survive it. A
    // caller that wrote back a whole pre-await snapshot would undo both.
    $pinnedSessionIds.set(['keep', 'fails', 'succeeds'])

    const failing = dropSessionPins(['fails'])

    dropSessionPins(['succeeds'])
    restoreSessionPins(failing)

    expect($pinnedSessionIds.get()).toEqual(['keep', 'fails'])
  })

  describe('deterministic matrix over drop/failure subsets and restore order', () => {
    const ORIGINAL = ['a', 'b', 'c', 'd']

    // Every subset of `set`, smallest first — bounded to sets of size <= 3 by
    // the callers below, so this never blows up.
    function powerset(set: string[]): string[][] {
      return set.reduce<string[][]>((acc, id) => acc.concat(acc.map(s => [...s, id])), [[]])
    }

    // At most 2 orderings of `ids`: as-is and reversed. A full permutation
    // set would be exhaustive rather than small once `ids` grows past 2.
    function ordersOf(ids: string[]): string[][] {
      return ids.length <= 1 ? [ids] : [ids, [...ids].reverse()]
    }

    function check(dropped: string[], failed: string[], restoreOrder: string[]) {
      $pinnedSessionIds.set(ORIGINAL)

      const tokens = new Map(dropped.map(id => [id, dropSessionPins([id])]))

      for (const id of restoreOrder) {
        restoreSessionPins(tokens.get(id) ?? [])
      }

      const succeeded = new Set(dropped.filter(id => !failed.includes(id)))

      expect($pinnedSessionIds.get()).toEqual(ORIGINAL.filter(id => !succeeded.has(id)))
    }

    // Representative drop sets (single, adjacent pair, gapped pair, run of
    // three) get every failure subset and both restore orders; the full
    // 4-id drop only needs the all-fail / all-succeed extremes, since the
    // mixed-order case above already covers a gapped 4-id scenario.
    for (const dropped of [['a'], ['a', 'b'], ['b', 'd'], ['a', 'b', 'c']]) {
      for (const failed of powerset(dropped)) {
        for (const restoreOrder of ordersOf(failed)) {
          it(`drop ${JSON.stringify(dropped)}, fail ${JSON.stringify(failed)}, restore ${JSON.stringify(restoreOrder)}`, () => {
            check(dropped, failed, restoreOrder)
          })
        }
      }
    }

    for (const failed of [[], ORIGINAL]) {
      for (const restoreOrder of ordersOf(failed)) {
        it(`drop all 4, fail ${JSON.stringify(failed)}, restore ${JSON.stringify(restoreOrder)}`, () => {
          check(ORIGINAL, failed, restoreOrder)
        })
      }
    }
  })
})
