import { describe, expect, it } from 'vitest'

import { combineChangedFileDiffs, deriveChangedFiles } from './changed-files'

describe('deriveChangedFiles', () => {
  it('sums line stats and preserves ordered diff chunks across multiple edits to the same file', () => {
    const firstDiff = '--- a/src/a.ts\n+++ b/src/a.ts\n@@ -1,2 +1,2 @@\n-old1\n+new1'
    const secondDiff = '--- a/src/a.ts\n+++ b/src/a.ts\n@@ -10,2 +10,3 @@\n-old2\n+new2\n+new3'

    const files = deriveChangedFiles([
      {
        args: { path: '/worktree/src/a.ts' },
        result: { diff: firstDiff },
        toolName: 'patch',
        type: 'tool-call'
      },
      {
        args: { path: '/worktree/src/a.ts' },
        result: { inline_diff: secondDiff },
        toolName: 'patch',
        type: 'tool-call'
      }
    ])

    expect(files).toEqual([
      {
        added: 3,
        diffs: [firstDiff, secondDiff],
        diskPath: '/worktree/src/a.ts',
        name: 'a.ts',
        path: '/worktree/src/a.ts',
        removed: 2
      }
    ])
  })
})

describe('combineChangedFileDiffs', () => {
  it('strips file-header preambles from subsequent chunks so hunks stay cleanly separated', () => {
    const chunk1 = '--- a/foo.ts\n+++ b/foo.ts\n@@ -1,2 +1,2 @@\n-old1\n+new1'
    const chunk2 = 'diff --git a/foo.ts b/foo.ts\n--- a/foo.ts\n+++ b/foo.ts\n@@ -8,2 +8,2 @@\n-old2\n+new2'

    const combined = combineChangedFileDiffs([chunk1, chunk2])

    expect(combined).toBe('--- a/foo.ts\n+++ b/foo.ts\n@@ -1,2 +1,2 @@\n-old1\n+new1\n@@ -8,2 +8,2 @@\n-old2\n+new2')
  })

  it('returns the single chunk unchanged and empty string for empty input', () => {
    expect(combineChangedFileDiffs([])).toBe('')
    expect(combineChangedFileDiffs(['@@ -1 +1 @@\n-a\n+b'])).toBe('@@ -1 +1 @@\n-a\n+b')
  })
})
