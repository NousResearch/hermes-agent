// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { HermesReviewFile } from '@/global'
import { anchorFor, reanchor } from '@/lib/review-comment-anchors'

import {
  $reviewDiff,
  $reviewFiles,
  $reviewOpen,
  $reviewScope,
  $reviewScopeCwd,
  $reviewSelectedPath,
  refreshReview,
  selectReviewFile
} from './review'
import { reviewCommentReader } from './review-comment-owner'
import {
  $reviewCommentDraft,
  $reviewComments,
  addReviewComment,
  formatReviewCommentsPrompt,
  startReviewComment,
  verifyReviewComments
} from './review-comments'
import { $currentCwd } from './session'

vi.mock('@/lib/oneshot', () => ({ requestOneShot: vi.fn() }))
vi.mock('./coding-status', async () => ({
  $repoStatusByCwd: (await import('nanostores')).atom({}),
  refreshRepoStatus: vi.fn(),
  repoStatusForCwd: () => ({ get: () => null })
}))

// Real `git diff` output shapes (index line carries the blob pair).
const MATH_V1 = [
  'diff --git a/math.ts b/math.ts',
  'index de98044..7be73ce 100644',
  '--- a/math.ts',
  '+++ b/math.ts',
  '@@ -1,4 +1,4 @@',
  '-export function add(a, b) {',
  '+export function add(a: number, b: number) {',
  '   return a + b',
  ' }',
  ' export const LIMIT = 20'
].join('\n')

// The agent rewrites line 2 (the commented line) after the note was written.
const MATH_REWRITTEN = MATH_V1.replace('7be73ce', '1111111').replace(
  '   return a + b',
  '-  return a + b\n+  return Number(a) + Number(b)'
)

// Three lines inserted at the top; the commented code is unchanged but moves.
const MATH_SHIFTED = [
  'diff --git a/math.ts b/math.ts',
  'index de98044..2222222 100644',
  '--- a/math.ts',
  '+++ b/math.ts',
  '@@ -1,4 +1,7 @@',
  '+// header',
  '+// more',
  '+',
  '-export function add(a, b) {',
  '+export function add(a: number, b: number) {',
  '   return a + b',
  ' }',
  ' export const LIMIT = 20'
].join('\n')

const NOTES_V1 = [
  'diff --git a/notes.md b/notes.md',
  'index aaaaaaa..bbbbbbb 100644',
  '--- a/notes.md',
  '+++ b/notes.md',
  '@@ -1,2 +1,1 @@',
  '-drop me',
  ' keep me'
].join('\n')

function file(path: string): HermesReviewFile {
  return { path, status: 'M', staged: false, added: 1, removed: 1 }
}

function stubDiffs(diffs: Record<string, string>) {
  const review = {
    list: vi.fn(async () => ({ base: null, files: Object.keys(diffs).map(file) })),
    diff: vi.fn(async (_cwd: string, path: string) => diffs[path] ?? '')
  }

  ;(window as unknown as { hermesDesktop?: unknown }).hermesDesktop = { git: { review } }

  return { diffs, review }
}

beforeEach(() => {
  $reviewOpen.set(true)
  $reviewScope.set('uncommitted')
  $reviewScopeCwd.set(null)
  $currentCwd.set('/repo')
  $reviewFiles.set([file('math.ts'), file('notes.md')])
  $reviewSelectedPath.set(null)
  $reviewDiff.set(null)
  $reviewComments.set([])
  $reviewCommentDraft.set(null)
})

afterEach(() => {
  delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
})

async function commentOn(path: string, side: 'new' | 'old', line: number, snippet: string, body: string) {
  await selectReviewFile(file(path))
  startReviewComment({ kind: side === 'old' ? 'remove' : 'context', line, path, side, snippet }, $reviewDiff.get())
  addReviewComment({ ...$reviewCommentDraft.get()!, body })
}

describe('review comments are bound to the diff revision they were written on', () => {
  it('flags a comment stale when the agent rewrites its line, instead of moving it onto the new code', async () => {
    const { diffs } = stubDiffs({ 'math.ts': MATH_V1, 'notes.md': NOTES_V1 })

    await commentOn('math.ts', 'new', 2, '  return a + b', 'guard against NaN')
    await commentOn('notes.md', 'old', 1, 'drop me', 'why drop this?')
    await selectReviewFile(file('math.ts'))

    diffs['math.ts'] = MATH_REWRITTEN
    await refreshReview()

    // The open diff follows the rewrite, and the note on the rewritten line is
    // flagged rather than silently re-pointed at the new line 2.
    expect($reviewDiff.get()).toBe(MATH_REWRITTEN)

    const [mathNote, notesNote] = $reviewComments.get()

    expect(mathNote.stale).toBe(true)
    expect(notesNote.stale).toBeFalsy()
    expect(formatReviewCommentsPrompt($reviewComments.get())).toContain('math.ts:2 (new line, outdated')
  })

  it('keeps a comment current, at its new line, when only unrelated lines moved it', async () => {
    const { diffs } = stubDiffs({ 'math.ts': MATH_V1, 'notes.md': NOTES_V1 })

    await commentOn('math.ts', 'new', 2, '  return a + b', 'guard against NaN')

    diffs['math.ts'] = MATH_SHIFTED
    await refreshReview()

    const [note] = $reviewComments.get()

    expect(note.stale).toBeFalsy()
    expect(note.line).toBe(5)
  })

  it('re-checks notes on files that are not open before they are sent, and a revert makes them current again', async () => {
    const { diffs } = stubDiffs({ 'math.ts': MATH_V1, 'notes.md': NOTES_V1 })

    await commentOn('notes.md', 'old', 1, 'drop me', 'why drop this?')
    await selectReviewFile(file('math.ts'))

    // notes.md is rewritten while math.ts is the open file.
    diffs['notes.md'] = NOTES_V1.replace('bbbbbbb', 'ccccccc').replace(' keep me', '-keep me\n+kept')
    await verifyReviewComments(reviewCommentReader())
    expect($reviewComments.get()[0].stale).toBe(true)

    diffs['notes.md'] = NOTES_V1
    await verifyReviewComments(reviewCommentReader())
    expect($reviewComments.get()[0].stale).toBe(false)
  })

  it('follows the commented row, not its neighbour, when a hunk edge clips both to the same rows', () => {
    // Two added rows at the end of a hunk share one clipped context window.
    const before = ['diff --git a/x b/x', 'index 1111111..2222222 100644', '@@ -1,1 +1,3 @@', ' x', '+A', '+B'].join(
      '\n'
    )

    // One line inserted above: A and B move from 2-3 to 3-4.
    const after = ['diff --git a/x b/x', 'index 1111111..3333333 100644', '@@ -1,1 +2,3 @@', ' x', '+A', '+B'].join(
      '\n'
    )

    const onB = anchorFor(before, 'new', 3)!

    expect(reanchor(onB, after)).toMatchObject({ line: 4 })

    // The same rows twice: the note cannot tell which one it was on.
    const twice = [
      'diff --git a/x b/x',
      'index 1111111..4444444 100644',
      '@@ -1,1 +1,3 @@',
      ' x',
      '+A',
      '+B',
      '@@ -9,1 +11,3 @@',
      ' x',
      '+A',
      '+B'
    ].join('\n')

    expect(reanchor(onB, twice)).toBeNull()
  })

  it('anchors a shift-extended selection as one range and quotes every row', async () => {
    stubDiffs({ 'math.ts': MATH_V1, 'notes.md': NOTES_V1 })
    await selectReviewFile(file('math.ts'))

    startReviewComment(
      { endLine: 3, kind: 'context', line: 2, path: 'math.ts', side: 'new', snippet: '  return a + b' },
      $reviewDiff.get()
    )
    addReviewComment({ ...$reviewCommentDraft.get()!, body: 'inline this' })

    const prompt = formatReviewCommentsPrompt($reviewComments.get())

    expect(prompt).toContain('math.ts:2-3 (new lines)')
    expect(prompt).toContain('     return a + b\n     }')
  })

  it('formats the agent prompt with file/line anchors and diff snippets', () => {
    addReviewComment({ body: 'rename this', kind: 'add', line: 3, path: 'a.ts', side: 'new', snippet: 'const x = 1' })
    addReviewComment({
      body: 'why removed?',
      kind: 'remove',
      line: 2,
      path: 'a.ts',
      side: 'old',
      snippet: 'const y = 2'
    })

    const prompt = formatReviewCommentsPrompt($reviewComments.get())

    expect(prompt).toContain('- a.ts:3 (new line)')
    expect(prompt).toContain('diff: +const x = 1')
    expect(prompt).toContain('comment: rename this')
    expect(prompt).toContain('- a.ts:2 (old line)')
    expect(prompt).toContain('diff: -const y = 2')
  })
})
