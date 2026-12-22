const HUNK_RANGES = /^@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@/

/**
 * Indexes of the real `--- a/x` / `+++ b/x` rows in a unified diff.
 *
 * Inside a hunk the same prefixes are content: a removed `-- note` (SQL, Lua,
 * Haskell) reads `--- note`. Rows still owed to the `@@` line counts are skipped.
 * A file without a final newline can arrive with its last rows fused, leaving a
 * count unpaid: a header pair right before `@@` that would not settle the counts
 * is the next file.
 * Mirrors `agent/display.py::diff_file_header_rows`.
 */
export function diffFileHeaderRows(lines: string[]): Set<number> {
  const rows = new Set<number>()
  let oldLeft = 0
  let newLeft = 0

  for (const [index, line] of lines.entries()) {
    const settles = oldLeft === 1 && newLeft === 1

    if (
      !settles &&
      line.startsWith('--- ') &&
      lines[index + 1]?.startsWith('+++ ') &&
      lines[index + 2]?.startsWith('@@ -')
    ) {
      oldLeft = 0
      newLeft = 0
    }

    if (oldLeft > 0 || newLeft > 0) {
      // "\ No newline at end of file" counts for neither side.
      if (!line.startsWith('\\')) {
        oldLeft -= line.startsWith('+') ? 0 : 1
        newLeft -= line.startsWith('-') ? 0 : 1
      }

      continue
    }

    const hunk = HUNK_RANGES.exec(line)

    if (hunk) {
      oldLeft = Number(hunk[1] ?? 1)
      newLeft = Number(hunk[2] ?? 1)
    } else if (line.startsWith('--- ') || line.startsWith('+++ ')) {
      rows.add(index)
    }
  }

  return rows
}
