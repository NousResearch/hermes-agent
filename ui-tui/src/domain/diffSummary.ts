// Splits the inline diff the gateway ships in `tool.complete.inline_diff` into
// per-file sections so a collapsed transcript row can name the files before the
// user opens the patch. The payload is NOT a raw unified diff: the classic CLI
// renders it first (`agent/display.py::_render_inline_unified_diff`), replacing
// the `--- a/path` / `+++ b/path` pair with one `a/path → b/path` arrow line,
// and caps it at a preview (`_MAX_INLINE_DIFF_FILES`, `_MAX_INLINE_DIFF_LINES`).
// Raw unified diffs are still accepted as defensive tolerance for tool output
// that arrives unrendered; the desktop parses that other shape, so this stays a
// TUI-side splitter rather than a shared one.

export interface DiffFileSummary {
  added: number
  /** Unified-diff lines for this file, without the markdown fence or headers. */
  body: string
  path: string
  removed: number
}

export interface DiffSummary {
  files: DiffFileSummary[]
  /** Producer chrome that belongs to no file (the "N lines omitted" preview notice). */
  notices: string[]
  /** False unless every section names a file — folding must not hide a patch behind an anonymous row. */
  parseable: boolean
}

interface DiffSection {
  added: number
  body: string[]
  from: string
  removed: number
  to: string
}

const FENCE_LINE_RE = /^\s*```/
const HUNK_RE = /^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@/
// `a/src/x.ts → b/src/x.ts`; the arrow is U+2192 and paths may contain spaces.
const ARROW_HEADER_RE = /^(.+?)\s+→\s+(.+)$/
const HUNK_CONTENT_PREFIX_RE = /^[ +\-\\@]/
const PREAMBLE_RE =
  /^(?:diff --git |index |new file mode |deleted file mode |old mode |new mode |similarity index |rename (?:from|to) |Binary files )/
// C0/C1 and bidi/format controls never belong in a rendered path (U+202E can reorder
// the row on hosts that apply the bidi algorithm).
// eslint-disable-next-line no-control-regex
const UNSAFE_PATH_CHARS_RE = /[\u0000-\u001f\u007f-\u009f\u200e\u200f\u202a-\u202e\u2066-\u2069]/g

const isFenceLine = (line: string): boolean => FENCE_LINE_RE.test(line)

/** Drop the ```diff fence the diff segment carries as markdown chrome. */
const stripFence = (text: string): string => {
  const lines = text.replace(/\r\n?/g, '\n').split('\n')
  const first = lines.findIndex(line => line.trim() !== '')
  let opened = false

  if (first >= 0 && isFenceLine(lines[first]!)) {
    lines.splice(0, first + 1)
    opened = true
  }

  while (lines.length && lines.at(-1)!.trim() === '') {
    lines.pop()
  }

  if (opened && lines.length && isFenceLine(lines.at(-1)!)) {
    lines.pop()
  }

  return lines.join('\n')
}

// `a/path\t2024-01-01 ...` → `path`; git quotes paths with special characters.
const cleanPath = (raw: string): string => {
  const quoted = raw.trim().replace(/^"(.*)"$/, '$1')
  const stampFree = quoted.split('\t')[0]!.trim()

  if (stampFree === '/dev/null' || stampFree === 'dev/null' || stampFree === 'a/?' || stampFree === 'b/?') {
    return ''
  }

  return stampFree.replace(/^[ab][\\/]/, '').replace(UNSAFE_PATH_CHARS_RE, '')
}

const arrowPaths = (line: string): null | [string, string] => {
  const match = ARROW_HEADER_RE.exec(line)

  if (!match) {
    return null
  }

  const from = cleanPath(match[1]!)
  const to = cleanPath(match[2]!)

  return from || to ? [from, to] : null
}

const summarizeSection = (section: DiffSection): DiffFileSummary => ({
  added: section.added,
  body: section.body.join('\n'),
  path: section.to || section.from,
  removed: section.removed
})

const hunkCounts = (line: string): null | [number, number] => {
  const match = HUNK_RE.exec(line)

  return match ? [Number(match[2] ?? 1), Number(match[4] ?? 1)] : null
}

export const summarizeDiff = (text: string): DiffSummary => {
  const lines = stripFence(text).split('\n')
  const sections: DiffSection[] = []
  const notices: string[] = []
  let current: DiffSection | null = null
  let oldLeft = 0
  let newLeft = 0

  const startSection = (from: string, to: string): DiffSection => {
    const section: DiffSection = { added: 0, body: [], from, removed: 0, to }
    sections.push(section)
    oldLeft = 0
    newLeft = 0
    return section
  }

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i]!

    // A hunk header carries the exact remaining line counts, so a removed line whose
    // content is `-- comment` (rendering as `--- comment`) is never mistaken for a
    // file header. A top-level arrow header still resyncs when an older producer left
    // counts outstanding, instead of swallowing the next file into the current one.
    if (oldLeft > 0 || newLeft > 0) {
      const arrow = HUNK_CONTENT_PREFIX_RE.test(line) ? null : arrowPaths(line)

      if (arrow) {
        current = startSection(arrow[0], arrow[1])

        continue
      }

      current!.body.push(line)

      if (!line.startsWith('\\')) {
        if (line.startsWith('+')) {
          current!.added += 1
          newLeft -= 1
        } else if (line.startsWith('-')) {
          current!.removed += 1
          oldLeft -= 1
        } else {
          oldLeft -= 1
          newLeft -= 1
        }
      }

      continue
    }

    if (!line.trim() || line.startsWith('┊') || PREAMBLE_RE.test(line)) {
      continue
    }

    const counts = hunkCounts(line)

    if (counts) {
      if (!current) {
        continue // a hunk without a file header is not something we can fold
      }

      current.body.push(line)
      oldLeft = counts[0]
      newLeft = counts[1]

      continue
    }

    const arrow = arrowPaths(line)

    if (arrow) {
      current = startSection(arrow[0], arrow[1])

      continue
    }

    const next = lines[i + 1]

    if (line.startsWith('--- ') && next?.startsWith('+++ ')) {
      current = startSection(cleanPath(line.slice(4)), cleanPath(next.slice(4)))
      i += 1

      continue
    }

    // Producer chrome that belongs to no file (the preview's "N lines omitted"
    // notice). Kept apart so the folded view can surface it instead of hiding it
    // inside the last file's body.
    if (current) {
      notices.push(line.trim())
    }
  }

  // A header-only section (a rename or a cap that cut before the first hunk) has
  // nothing to open; fold rows always carry a body.
  const files = sections.map(summarizeSection).filter(file => file.body.length > 0)

  return {
    files,
    notices,
    parseable: files.length > 0 && files.every(file => file.path !== '')
  }
}
