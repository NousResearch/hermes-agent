// Expand omitted unchanged context in a unified diff, in place. Revealed lines
// (new-file numbering, fetched from the blob the diff displays) are spliced into
// the gaps between hunks and the hunks are re-emitted, so the existing diff
// renderer shows them without a second view. Display only: the raw patch is
// never used for writes.

export interface DiffGap {
  /** Hidden new-file lines `from..to` (inclusive); `to` is null for an unknown tail. */
  from: number
  to: null | number
}

// One diff row at its position on both sides: `oldAt`/`newAt` are the old/new
// line numbers the row occupies, or for the side it lacks, the line that follows.
interface Row {
  marker: ' ' | '+' | '-'
  /** `\ No newline at end of file` and similar notes git prints after this row. */
  notes: string[]
  newAt: number
  oldAt: number
  /** The original hunk's `@@ … @@ section` heading, on that hunk's first row. */
  section?: string
  text: string
}

interface Hunk {
  newCount: number
  newAt: number
  oldCount: number
  oldAt: number
  rows: Row[]
  section: string
}

const HUNK_RE = /^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$/

/** The abbreviated NEW-side blob id from the diff's `index a..b` header. */
export function diffNewBlob(diff: string): null | string {
  const match = /^index [0-9a-f]+\.\.([0-9a-f]+)/m.exec(diff)

  return match && !/^0+$/.test(match[1]) ? match[1] : null
}

const hasOld = (row: Row) => row.marker !== '+'
const hasNew = (row: Row) => row.marker !== '-'

// A zero-length side's header start names the line BEFORE the hunk (`+4,0`
// sits after new line 4), so its first position is one past it.
const sideAt = (start: number, count: number) => (count === 0 ? start + 1 : start)
const sideStart = (at: number, count: number) => (count === 0 ? at - 1 : at)

function parse(diff: string): { header: string[]; hunks: Hunk[] } {
  const header: string[] = []
  const hunks: Hunk[] = []
  let hunk: Hunk | null = null
  let oldLeft = 0
  let newLeft = 0
  let oldNo = 0
  let newNo = 0

  for (const line of diff.split('\n')) {
    const match = HUNK_RE.exec(line)

    if (match) {
      const oldCount = match[2] === undefined ? 1 : Number(match[2])
      const newCount = match[4] === undefined ? 1 : Number(match[4])
      oldNo = sideAt(Number(match[1]), oldCount)
      newNo = sideAt(Number(match[3]), newCount)
      oldLeft = oldCount
      newLeft = newCount
      hunk = { newAt: newNo, newCount, oldAt: oldNo, oldCount, rows: [], section: match[5] }
      hunks.push(hunk)

      continue
    }

    if (!hunk) {
      header.push(line)

      continue
    }

    if (line.startsWith('\\')) {
      hunk.rows.at(-1)?.notes.push(line)

      continue
    }

    // Header counts bound the body: a trailing blank line is not a row, while a
    // context line whose leading space an editor stripped still is.
    const marker = line[0] === '+' || line[0] === '-' ? line[0] : ' '

    if ((marker !== '+' && oldLeft === 0) || (marker !== '-' && newLeft === 0)) {
      continue
    }

    const row: Row = { marker, newAt: newNo, notes: [], oldAt: oldNo, text: line.slice(1) }

    if (hunk.rows.length === 0) {
      row.section = hunk.section
    }

    hunk.rows.push(row)

    if (hasOld(row)) {
      oldNo += 1
      oldLeft -= 1
    }

    if (hasNew(row)) {
      newNo += 1
      newLeft -= 1
    }
  }

  return { header, hunks }
}

/**
 * Splice `revealed` (new line number → text) into `diff` and report the gaps
 * still hidden: gap `i` sits before hunk `i`, the last one after the final hunk
 * (its end is `total`, or null when the file length is not known yet).
 */
export function expandDiffContext(
  diff: string,
  revealed: ReadonlyMap<number, string>,
  total: null | number
): { diff: string; gaps: DiffGap[] } {
  const { header, hunks } = parse(diff)

  if (hunks.length === 0) {
    return { diff, gaps: [] }
  }

  // Flatten in file order, filling each gap (new lines strictly between the
  // previous hunk's end and this hunk's start) with whatever revealed lines it
  // has. The old/new offset is constant across a gap, so the gap's old numbers
  // come from the hunk that follows it.
  const rows: Row[] = []
  let nextNew = 1

  const fill = (from: number, to: number, offset: number) => {
    for (let n = from; n <= to; n += 1) {
      const text = revealed.get(n)

      if (text !== undefined) {
        rows.push({ marker: ' ', newAt: n, notes: [], oldAt: n + offset, text })
      }
    }
  }

  let offset = 0

  for (const hunk of hunks) {
    offset = hunk.oldAt - hunk.newAt
    fill(nextNew, hunk.newAt - 1, offset)
    for (const row of hunk.rows) {
      rows.push(row)
    }
    nextNew = Math.max(nextNew, hunk.newAt + hunk.newCount)
    offset = hunk.oldAt + hunk.oldCount - (hunk.newAt + hunk.newCount)
  }

  if (total !== null) {
    fill(nextNew, total, offset)
  }

  // Re-split wherever either side's numbering jumps.
  const out: string[] = [...header]
  const gaps: DiffGap[] = []
  let block: Row[] = []
  let expectNew = 1
  let blockOld = 0
  let blockNew = 0

  const flush = () => {
    const first = block[0]

    if (!first) {
      return
    }

    const oldCount = block.filter(hasOld).length
    const newCount = block.filter(hasNew).length
    gaps.push({ from: expectNew, to: first.newAt - 1 })
    out.push(
      `@@ -${sideStart(first.oldAt, oldCount)},${oldCount} +${sideStart(first.newAt, newCount)},${newCount} @@${first.section ?? ''}`
    )

    for (const row of block) {
      out.push(`${row.marker}${row.text}`)
      for (const note of row.notes) {
        out.push(note)
      }
    }

    expectNew = Math.max(expectNew, first.newAt + newCount)
    block = []
  }

  for (const row of rows) {
    if (block.length > 0 && (row.oldAt !== blockOld || row.newAt !== blockNew)) {
      flush()
    }

    if (block.length === 0) {
      blockOld = row.oldAt
      blockNew = row.newAt
    }

    block.push(row)
    blockOld += hasOld(row) ? 1 : 0
    blockNew += hasNew(row) ? 1 : 0
  }

  flush()
  gaps.push({ from: expectNew, to: total })

  return { diff: out.join('\n'), gaps }
}

/** Hidden line count of a gap, or null when its end is not known. */
export function gapSize(gap: DiffGap): null | number {
  return gap.to === null ? null : Math.max(0, gap.to - gap.from + 1)
}
