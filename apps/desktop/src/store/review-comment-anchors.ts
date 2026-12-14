import { type DiffLine, parseDiff } from '@/components/chat/diff-lines'

// Revision identity for review-pane state (line comments, viewed marks).
//
// A file's diff is identified by its git blob pair (`index <old>..<new>`),
// which git prints for worktree, staged, untracked (`--no-index`) and
// branch diffs alike. A comment remembers that pair plus a hash of the rows
// around its line; when the diff is re-read under a different pair the note
// is re-anchored only to code that still reads exactly the same, and is
// otherwise flagged stale instead of being pinned to whatever now sits on
// its old line number.

const CONTEXT_RADIUS = 2
const MAX_SCAN_ROWS = 20_000

export type ReviewSide = 'new' | 'old'

export interface ReviewAnchor {
  contextHash: string
  /** Last line of a multi-line selection (same side); equals `line` for one row. */
  endLine: number
  line: number
  revision: string
  side: ReviewSide
}

function fnv1a(text: string): string {
  let hash = 0x811c9dc5

  for (let i = 0; i < text.length; i += 1) {
    hash ^= text.charCodeAt(i)
    hash = Math.imul(hash, 0x01000193)
  }

  return (hash >>> 0).toString(16).padStart(8, '0')
}

/** The displayed revision of one file's diff: its blob pair when git printed
 *  one, else a hash of the diff text (mode-only or synthesized diffs). Empty
 *  for an empty diff: the file has no change to anchor to. */
export function diffRevision(diff: string): string {
  if (!diff.trim()) {
    return ''
  }

  const index = /^index ([0-9a-f]+)\.\.([0-9a-f]+)/m.exec(diff)

  return index ? `${index[1]}..${index[2]}` : `h:${fnv1a(diff)}`
}

/** The new-side blob of a revision (null for a text-hash revision). */
export function revisionNewBlob(revision: string): null | string {
  const match = /^[0-9a-f]+\.\.([0-9a-f]+)$/.exec(revision)

  return match && !/^0+$/.test(match[1]) ? match[1] : null
}

function rowNumber(row: DiffLine, side: ReviewSide): number | undefined {
  return side === 'new' ? (row.kind === 'remove' ? undefined : row.newNo) : row.kind === 'add' ? undefined : row.oldNo
}

// A hunk separator row carries no line number on either side.
function isSeparator(row: DiffLine): boolean {
  return row.newNo == null && row.oldNo == null
}

// Row index of every line number on one side of the diff.
function sideIndex(rows: DiffLine[], side: ReviewSide): Map<number, number> {
  const index = new Map<number, number>()

  rows.forEach((row, i) => {
    const no = rowNumber(row, side)

    if (no != null) {
      index.set(no, i)
    }
  })

  return index
}

function selectionRows(index: Map<number, number>, line: number, endLine: number): null | [number, number] {
  const first = index.get(line)
  const last = index.get(endLine)

  return first == null || last == null || last < first ? null : [first, last]
}

function contextAt(rows: DiffLine[], first: number, last: number): string {
  let start = first
  let end = last

  for (let n = 0; n < CONTEXT_RADIUS && start > 0 && !isSeparator(rows[start - 1]); n += 1) {
    start -= 1
  }

  for (let n = 0; n < CONTEXT_RADIUS && end < rows.length - 1 && !isSeparator(rows[end + 1]); n += 1) {
    end += 1
  }

  // The selection's offset inside the window is part of the hash: near a
  // hunk edge two neighbouring rows share the same clipped window, and
  // without it a note on one would match the other.
  return fnv1a(
    [
      `${first - start}:${last - start}`,
      ...rows.slice(start, end + 1).map(row => `${row.kind}\t${row.text}`)
    ].join('\n')
  )
}

/** Anchor for a selection on the given diff, or null when the selected lines
 *  are not in it. */
export function anchorFor(diff: string, side: ReviewSide, line: number, endLine: number = line): null | ReviewAnchor {
  const rows = parseDiff(diff)
  const span = selectionRows(sideIndex(rows, side), line, endLine)

  return span
    ? { contextHash: contextAt(rows, span[0], span[1]), endLine, line, revision: diffRevision(diff), side }
    : null
}

/** The marked diff rows (`+`/`-`/space) a multi-line selection spans, as
 *  quoted to the agent. */
export function selectionDiffRows(diff: string, side: ReviewSide, line: number, endLine: number): string[] {
  const rows = parseDiff(diff)
  const span = selectionRows(sideIndex(rows, side), line, endLine)
  const marker = { add: '+', context: ' ', remove: '-' } as const

  return span ? rows.slice(span[0], span[1] + 1).map(row => `${marker[row.kind]}${row.text}`) : []
}

/** Re-read an anchor against the file's current diff. Same revision → as is.
 *  Otherwise the anchor survives only where its rows AND their surroundings
 *  read exactly as when it was written, at exactly one place (its own line,
 *  or another when lines were inserted/removed above it). Anything else,
 *  ambiguous matches included, is stale. */
export function reanchor(anchor: ReviewAnchor, diff: string): null | ReviewAnchor {
  const revision = diffRevision(diff)

  if (revision && revision === anchor.revision) {
    return anchor
  }

  if (!revision) {
    return null
  }

  const rows = parseDiff(diff)
  const index = sideIndex(rows, anchor.side)
  const height = anchor.endLine - anchor.line
  let found: null | number = null
  let scanned = 0

  // Every place whose rows and surroundings read the same counts, the old
  // line included: two identical candidates are ambiguous, so the note is
  // stale rather than guessed onto one of them.
  for (const no of index.keys()) {
    scanned += 1

    if (scanned > MAX_SCAN_ROWS) {
      return null
    }

    const span = selectionRows(index, no, no + height)

    if (span && contextAt(rows, span[0], span[1]) === anchor.contextHash) {
      if (found != null) {
        return null
      }

      found = no
    }
  }

  return found == null ? null : { ...anchor, endLine: found + height, line: found, revision }
}
