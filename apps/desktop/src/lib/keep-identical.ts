import { useState } from 'react'

import { sameList, sameShallow } from './same-props'

/** Two maps holding the same values under the same keys, in the same order. */
export function sameMap(a: ReadonlyMap<unknown, unknown>, b: ReadonlyMap<unknown, unknown>): boolean {
  return (
    a === b ||
    (a.size === b.size && sameList([...a.keys()], [...b.keys()]) && sameList([...a.values()], [...b.values()]))
  )
}

/**
 * A map rebuilt from scratch, handed back with every unchanged entry the object it was last time
 * (and the whole map the one it was, when nothing changed).
 *
 * A list that groups rows per agent makes new arrays for ALL agents whenever ONE chat changes, so
 * `memo` on an agent's card never bails out. Pass each rebuilt map through one keeper and only the
 * agents whose content moved get new data. What it returns always equals its input, so calling it
 * while rendering is safe.
 */
export function createKeeper<K, V>(same: (a: V, b: V) => boolean) {
  let kept: ReadonlyMap<K, V> = new Map()

  return (next: ReadonlyMap<K, V>): ReadonlyMap<K, V> => {
    const merged = new Map<K, V>()

    for (const [key, value] of next) {
      const prior = kept.get(key)
      merged.set(key, prior !== undefined && same(prior, value) ? prior : value)
    }

    kept = sameMap(kept, merged) ? kept : merged

    return kept
  }
}

/** One keeper per mounted list, for a map of lists, of maps or of plain objects. */
export function useListKeeper<V>() {
  return useState(() => createKeeper<string, V[]>(sameList))[0]
}

export function useMapKeeper<K, V>() {
  return useState(() => createKeeper<string, ReadonlyMap<K, V>>(sameMap))[0]
}

export function useObjectKeeper<V extends object>() {
  return useState(() => createKeeper<string, V>(sameShallow))[0]
}
