// A store that reads its value once (a plain atom such as the favorite models)
// keeps what it read when a newer machine value lands later (a first snapshot
// past the boot bound, another window's change, or a concurrent write inside
// the watcher/poll interval), and its next edit carries that stale view whole.
// Written as is, it would drop every entry the user never touched (#145536
// re-review). Rebasing keeps the user's edit and the store's other entries:
// for a list, the entries the user removed go and the ones they added join;
// for a record, the properties they changed win.
type Json = unknown[] | Record<string, unknown>

function parse(raw: null | string): Json | null | undefined {
  if (raw === null) {
    return null
  }

  try {
    const value = JSON.parse(raw) as unknown

    return value && typeof value === 'object' ? (value as Json) : undefined
  } catch {
    return undefined
  }
}

/** True when a serialized preference value is a JSON list or record that can be 3-way rebased. */
export function isMergeableJson(raw: null | string): boolean {
  return parse(raw) != null
}

/** A serialized list's items, or null when the value is absent or not a list. */
export function parseList(raw: null | string): null | unknown[] {
  const value = parse(raw)

  return Array.isArray(value) ? value : null
}

/** A serialized record's properties, or null when the value is absent or not a record. */
export function parseRecord(raw: null | string): null | Record<string, unknown> {
  const value = parse(raw)

  return value && !Array.isArray(value) ? value : null
}

const keyOf = (value: unknown) => JSON.stringify(value)

const same = (left: unknown, right: unknown) => keyOf(left) === keyOf(right)

// A three-way merge: each side's removals and additions both apply, so an
// entry another client removed stays removed. The order is this window's,
// with the store's additions appended, unless only the store reordered.
// Pre-serializes each list once into canonical keys so membership stays O(1)
// and rebasing large catalog lists (`known-models`) stays O(N).
function rebaseList(base: unknown[], theirs: unknown[], mine: unknown[]): unknown[] {
  const baseKeys = base.map(keyOf)
  const theirsKeys = theirs.map(keyOf)
  const mineKeys = mine.map(keyOf)
  const baseSet = new Set(baseKeys)
  const theirsSet = new Set(theirsKeys)
  const mineSet = new Set(mineKeys)

  const reordered = (keys: string[], keySet: Set<string>) => {
    const keptInSide = keys.filter(key => baseSet.has(key))
    const keptInBase = baseKeys.filter(key => keySet.has(key))

    return keptInSide.length !== keptInBase.length || keptInSide.some((key, index) => key !== keptInBase[index])
  }

  const [first, firstKeys, second, secondKeys] =
    reordered(theirsKeys, theirsSet) && !reordered(mineKeys, mineSet)
      ? [theirs, theirsKeys, mine, mineKeys]
      : [mine, mineKeys, theirs, theirsKeys]

  const removed = new Set(baseKeys.filter(key => !theirsSet.has(key) || !mineSet.has(key)))
  const merged: unknown[] = []
  const mergedSet = new Set<string>()

  for (let i = 0; i < first.length; i += 1) {
    const key = firstKeys[i]

    if (!removed.has(key)) {
      merged.push(first[i])
      mergedSet.add(key)
    }
  }

  for (let i = 0; i < second.length; i += 1) {
    const key = secondKeys[i]

    if (!mergedSet.has(key) && !baseSet.has(key)) {
      merged.push(second[i])
    }
  }

  return merged
}

function rebaseRecord(
  base: Record<string, unknown>,
  theirs: Record<string, unknown>,
  mine: Record<string, unknown>,
  fillFields?: ReadonlySet<string>
): Record<string, unknown> {
  const result = { ...theirs }

  for (const name of new Set([...Object.keys(base), ...Object.keys(mine)])) {
    if (same(base[name], mine[name])) {
      continue
    }

    if (!Object.hasOwn(mine, name)) {
      delete result[name]

      continue
    }

    // Fill-only: this property is a migration, so an answer the store already holds keeps it and
    // the entry fills only where the store has none (#167887 review).
    if (fillFields?.has(name) && Object.hasOwn(theirs, name)) {
      continue
    }

    result[name] = mine[name]
  }

  return result
}

/**
 * `mine` (this window's write) rebased from `base` (the value this window's
 * store last saw) onto `theirs` (the store's current value). A scalar, or any
 * value that is not a list or record on all sides, is the user's choice: mine
 * wins. An absent key reads as an empty list or record. *fillFields* names
 * record entries that are a migration, not an edit: each fills only where
 * `theirs` has none, so an answer saved meanwhile keeps it.
 */
export function rebaseWrite(
  base: null | string,
  theirs: null | string,
  mine: null | string,
  fillFields?: ReadonlySet<string>
): null | string {
  // A fill-only entry still yields to the store's value, even when the store has not moved since
  // this window's read: the entry is a migration, not an edit.
  if (theirs === base && !(fillFields && fillFields.size > 0)) {
    return mine
  }

  const sides = [parse(base), parse(theirs), parse(mine)]
  const shape = sides.find(side => side !== null)

  if (
    !shape ||
    sides.some(side => side === undefined || (side !== null && Array.isArray(side) !== Array.isArray(shape)))
  ) {
    return mine
  }

  const [b, t, m] = sides.map(side => side ?? (Array.isArray(shape) ? [] : {})) as Json[]

  const rebased = Array.isArray(shape)
    ? rebaseList(b as unknown[], t as unknown[], m as unknown[])
    : rebaseRecord(
        b as Record<string, unknown>,
        t as Record<string, unknown>,
        m as Record<string, unknown>,
        fillFields
      )

  const empty = Array.isArray(rebased) ? rebased.length === 0 : Object.keys(rebased).length === 0

  return mine === null && empty ? null : JSON.stringify(rebased)
}
