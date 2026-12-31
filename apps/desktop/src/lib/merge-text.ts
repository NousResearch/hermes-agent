/** Lines `from`..`to` of the first text (end exclusive) become `lines`. */
export interface LineChange {
  from: number
  lines: string[]
  to: number
}

// Added plus removed lines. The search below costs this squared in memory, and two texts further apart
// than this have little left to merge.
const MAX_EDITS = 1000

/** Each line with its own break, so CRLF and a missing final newline survive a round trip. */
const splitLines = (text: string): string[] => text.match(/[^\r\n]*(?:\r\n?|\n)|[^\r\n]+$/g) ?? []

type Span = { fromA: number; fromB: number; toA: number; toB: number }

// reached[d][k + d]: how many lines of `a` d edits get past on diagonal k (lines of a minus lines of b).
type Reached = Int32Array[]

const reachedAt = (reached: Reached, d: number, k: number) => (Math.abs(k) <= d ? reached[d][k + d] : -1)

/** Whether the best way to diagonal k with d edits ends in an added line, not a removed one. */
const endsInInsert = (reached: Reached, d: number, k: number) =>
  k === -d || (k !== d && reachedAt(reached, d - 1, k - 1) < reachedAt(reached, d - 1, k + 1))

/** Myers' shortest edit script, forward pass. Null past MAX_EDITS. */
function searchEdits(a: string[], b: string[]): null | Reached {
  const reached: Reached = []

  for (let d = 0; d <= MAX_EDITS; d++) {
    const row = new Int32Array(2 * d + 1)
    reached.push(row)

    for (let k = -d; k <= d; k += 2) {
      const insert = endsInInsert(reached, d, k)
      let x = d === 0 ? 0 : insert ? reachedAt(reached, d - 1, k + 1) : reachedAt(reached, d - 1, k - 1) + 1

      while (x < a.length && x - k < b.length && a[x] === b[x - k]) {
        x++
      }

      row[k + d] = x

      if (x >= a.length && x - k >= b.length) {
        return reached
      }
    }
  }

  return null
}

/** Walk the search back from the end, joining neighbouring edits into one span. */
function editSpans(reached: Reached, lengthA: number, lengthB: number): Span[] {
  const spans: Span[] = []
  let x = lengthA
  let y = lengthB

  for (let d = reached.length - 1; d > 0; d--) {
    const insert = endsInInsert(reached, d, x - y)
    const k = x - y + (insert ? 1 : -1)
    x = reachedAt(reached, d - 1, k)
    y = x - k
    const toA = insert ? x : x + 1
    const toB = insert ? y + 1 : y
    const next = spans.at(-1)

    if (next?.fromA === toA && next.fromB === toB) {
      next.fromA = x
      next.fromB = y
    } else {
      spans.push({ fromA: x, fromB: y, toA, toB })
    }
  }

  return spans.reverse()
}

function changedSpans(a: string[], b: string[]): null | Span[] {
  const shorter = Math.min(a.length, b.length)
  let start = 0
  let end = 0

  while (start < shorter && a[start] === b[start]) {
    start++
  }

  while (end < shorter - start && a[a.length - 1 - end] === b[b.length - 1 - end]) {
    end++
  }

  const restA = a.slice(start, a.length - end)
  const restB = b.slice(start, b.length - end)
  const reached = searchEdits(restA, restB)

  return (
    reached &&
    editSpans(reached, restA.length, restB.length).map(({ fromA, fromB, toA, toB }) => ({
      fromA: fromA + start,
      fromB: fromB + start,
      toA: toA + start,
      toB: toB + start
    }))
  )
}

/** The line changes that turn `from` into `to`, or null when the two are too far apart to say. */
export function lineChanges(from: string, to: string): LineChange[] | null {
  const a = splitLines(from)
  const b = splitLines(to)
  const spans = changedSpans(a, b)

  // Among equal neighbours (blank lines, closing braces) a change fits several places. Always take the
  // last one, so the same edit reads the same way every time.
  spans?.reduceRight((limit, span) => {
    const fitsOneLower = () =>
      span.fromA === span.toA ? a[span.toA] === b[span.fromB] : span.fromB === span.toB && a[span.fromA] === a[span.toA]

    while (span.toA < limit && fitsOneLower()) {
      span.fromA++
      span.toA++
      span.fromB++
      span.toB++
    }

    return span.fromA
  }, a.length)

  return spans?.map(span => ({ from: span.fromA, lines: b.slice(span.fromB, span.toB), to: span.toA })) ?? null
}

/** How many of `lines` from `at` on, stepping by `step`, go on repeating the near end of `block`: its last
 *  lines when stepping forward, its first when stepping back. Any number of them counts, because a change can
 *  hold a repeated part beside an unrelated edit. */
function repeats(lines: string[], at: number, step: 1 | -1, block: string[]): number {
  let longest = 0

  // Two rounds of the longest part already show how every shorter one goes on.
  for (let size = 1; size <= block.length && longest < 2 * block.length; size++) {
    let count = 0

    while (lines[at + count * step] === block.at(step === 1 ? (count % size) - size : size - 1 - (count % size))) {
      count++
    }

    longest = Math.max(longest, count)
  }

  return longest
}

/** Every line a change may be said to touch. In a run of equal lines (closing braces, blank lines) nobody
 *  can tell which one was added or removed, so the change touches the whole run. */
function reach(lines: string[], { from, lines: added, to }: LineChange): { from: number; to: number } {
  const blocks = [lines.slice(from, to), added]

  return {
    from: from - Math.max(...blocks.map(block => repeats(lines, from - 1, -1, block))),
    to: to + Math.max(...blocks.map(block => repeats(lines, to, 1, block)))
  }
}

/**
 * `base` with the changes of both `mine` and `theirs`, or null when they touch the same or neighbouring
 * lines. That includes a change both sides made: one of them may have moved the text rather than removed it,
 * and only the user knows what the two were meant to add up to.
 */
export function mergeText(base: string, mine: string, theirs: string): null | string {
  if (mine === theirs) {
    return mine
  }

  const ours = lineChanges(base, mine)
  const others = lineChanges(base, theirs)

  if (!ours || !others) {
    return null
  }

  const lines = splitLines(base)
  const taken = others.map(change => reach(lines, change))

  const apart = ours
    .map(change => reach(lines, change))
    .every(our => taken.every(other => our.to < other.from || other.to < our.from))

  if (!apart) {
    return null
  }

  const merged: string[] = []
  let done = 0

  for (const change of [...ours, ...others].sort((one, other) => one.from - other.from)) {
    merged.push(lines.slice(done, change.from).join(''), change.lines.join(''))
    done = change.to
  }

  return merged.join('') + lines.slice(done).join('')
}
