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

interface Row {
  marker: ' ' | '+' | '-'
  newNo?: number
  oldNo?: number
  text: string
}

const HUNK_RE = /^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@/

/** The abbreviated NEW-side blob id from the diff's `index a..b` header. */
export function diffNewBlob(diff: string): null | string {
  const match = /^index [0-9a-f]+\.\.([0-9a-f]+)/m.exec(diff)

  return match && !/^0+$/.test(match[1]) ? match[1] : null
}

function parse(diff: string): { header: string[]; hunks: Row[][] } {
  const header: string[] = []
  const hunks: Row[][] = []
  let rows: null | Row[] = null
  let oldNo = 0
  let newNo = 0

  for (const line of diff.split('\n')) {
    const match = HUNK_RE.exec(line)

    if (match) {
      oldNo = Number(match[1])
      newNo = Number(match[2])
      rows = []
      hunks.push(rows)

      continue
    }

    if (!rows) {
      header.push(line)

      continue
    }

    if (line.startsWith('+')) {
      rows.push({ marker: '+', newNo: newNo++, text: line.slice(1) })
    } else if (line.startsWith('-')) {
      rows.push({ marker: '-', oldNo: oldNo++, text: line.slice(1) })
    } else if (line.startsWith(' ')) {
      rows.push({ marker: ' ', newNo: newNo++, oldNo: oldNo++, text: line.slice(1) })
    }
  }

  return { header, hunks }
}

function hunkStart(rows: Row[], side: 'newNo' | 'oldNo', fallback: number): number {
  return rows.find(row => row[side] !== undefined)?.[side] ?? fallback
}

function lastNo(rows: Row[], side: 'newNo' | 'oldNo'): number {
  for (let i = rows.length - 1; i >= 0; i -= 1) {
    const value = rows[i][side]

    if (value !== undefined) {
      return value
    }
  }

  return 0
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

  // Flatten, filling each gap with whatever revealed lines it has.
  const rows: Row[] = []
  let prevNew = 0
  let prevOld = 0

  const fill = (from: number, to: number) => {
    for (let n = from; n <= to; n += 1) {
      const text = revealed.get(n)

      if (text !== undefined) {
        rows.push({ marker: ' ', newNo: n, oldNo: n + (prevOld - prevNew), text })
      }
    }
  }

  for (const hunk of hunks) {
    const startNew = hunkStart(hunk, 'newNo', prevNew + 1)
    const startOld = hunkStart(hunk, 'oldNo', prevOld + 1)
    // Keep the old/new offset of the gap consistent with the next hunk's start.
    prevOld = startOld - (startNew - prevNew)
    fill(prevNew + 1, startNew - 1)
    rows.push(...hunk)
    prevNew = Math.max(prevNew, lastNo(hunk, 'newNo'))
    prevOld = Math.max(prevOld, lastNo(hunk, 'oldNo'))
  }

  if (total !== null) {
    fill(prevNew + 1, total)
  }

  // Re-split wherever the new-side numbering jumps.
  const out: string[] = [...header]
  const gaps: DiffGap[] = []
  let block: Row[] = []
  let expectNew = 1

  const flush = () => {
    if (block.length === 0) {
      return
    }

    const newStart = hunkStart(block, 'newNo', expectNew)
    const oldStart = hunkStart(block, 'oldNo', 1)
    const newCount = block.filter(row => row.marker !== '-').length
    const oldCount = block.filter(row => row.marker !== '+').length
    gaps.push({ from: expectNew, to: newStart - 1 })
    out.push(`@@ -${oldStart},${oldCount} +${newStart},${newCount} @@`)
    out.push(...block.map(row => `${row.marker}${row.text}`))
    expectNew = Math.max(expectNew, lastNo(block, 'newNo') + 1)
    block = []
  }

  for (const row of rows) {
    const contiguous = block.length === 0 || row.newNo === undefined || lastNo(block, 'newNo') + 1 === row.newNo

    if (!contiguous) {
      flush()
    }

    block.push(row)
  }

  flush()
  gaps.push({ from: expectNew, to: total })

  return { diff: out.join('\n'), gaps }
}

/** Hidden line count of a gap, or null when its end is not known. */
export function gapSize(gap: DiffGap): null | number {
  return gap.to === null ? null : Math.max(0, gap.to - gap.from + 1)
}
