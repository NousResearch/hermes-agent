import { describe, expect, it } from 'vitest'

import { diffLineKey, parseDiff } from './diff-parse'
import { anchorFor, selectionDiffRows } from './review-comment-anchors'

// Real `git diff` output, trailing newline included.
const SQL = `diff --git a/q.sql b/q.sql
index 3f2b1a0..9c1d2e4 100644
--- a/q.sql
+++ b/q.sql
@@ -1,4 +1,4 @@
--- old comment
+++i;
 select 1
-from a
+from b
 where x
`

const keys = (diff: string) => parseDiff(diff).map(row => [diffLineKey(row), row.kind, row.text])

describe('parseDiff line numbers', () => {
  it('keeps numbering past rows whose own text starts with -- or ++, and ends at the last line', () => {
    expect(keys(SQL)).toEqual([
      ['old:1', 'remove', '-- old comment'],
      ['new:1', 'add', '++i;'],
      ['new:2', 'context', 'select 1'],
      ['old:3', 'remove', 'from a'],
      ['new:3', 'add', 'from b'],
      ['new:4', 'context', 'where x']
    ])
    expect(anchorFor(SQL, 'new', 5)).toBeNull()
  })

  it('gives no line numbers to the second file header when a file became a symlink', () => {
    const typeChange = `diff --git a/a.txt b/a.txt
deleted file mode 100644
index 7898192..0000000
--- a/a.txt
+++ /dev/null
@@ -1 +0,0 @@
-a
diff --git a/a.txt b/a.txt
new file mode 120000
index 0000000..63d8dbd
--- /dev/null
+++ b/a.txt
@@ -0,0 +1 @@
+b
\\ No newline at end of file
`

    expect(keys(typeChange)).toEqual([
      ['old:1', 'remove', 'a'],
      [null, 'context', ''],
      ['new:1', 'add', 'b']
    ])
  })

  it('quotes a selection across two hunks with the gap marked, not as a blank line', () => {
    const twoHunks = ['@@ -1 +1 @@', '-a', '+b', '@@ -9 +9 @@', '-c', '+d'].join('\n')

    expect(selectionDiffRows(twoHunks, 'new', 1, 9)).toEqual(['+b', '...', '-c', '+d'])
  })
})
