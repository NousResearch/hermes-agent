// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { requestComposerInsertAcked, requestComposerSubmit } from '@/app/chat/composer/focus'
import type { HermesReviewFile } from '@/global'
import { I18nProvider } from '@/i18n'
import { $reviewFiles, $reviewScopeCwd, $reviewScopeTarget, openReview } from '@/store/review'
import {
  $reviewCommentDraft,
  $reviewComments,
  resetReviewCommentOwners,
  type ReviewComment
} from '@/store/review-comments'
import { $currentCwd, $selectedStoredSessionId } from '@/store/session'

import { ReviewComments } from './review-comments'

vi.mock('@/app/chat/composer/focus', () => ({
  requestComposerFocus: vi.fn(),
  requestComposerInsertAcked: vi.fn(async () => true),
  requestComposerSubmit: vi.fn(() => true)
}))

vi.mock('@/store/coding-status', () => ({ refreshRepoStatus: vi.fn(), repoStatusForCwd: () => ({ get: () => null }) }))

const ANCHOR = { contextHash: 'x', endLine: 2, line: 2, revision: '1..2', side: 'new' as const }

function deferred<T>() {
  let resolve!: (value: T) => void
  const promise = new Promise<T>(res => (resolve = res))

  return { promise, resolve }
}

function stubBridge(diff: ReturnType<typeof vi.fn>) {
  ;(window as unknown as { hermesDesktop?: unknown }).hermesDesktop = {
    git: {
      review: {
        diff,
        list: vi.fn(async () => ({ files: [] })),
        shipInfo: vi.fn(async () => ({ ghReady: false, pr: null }))
      }
    }
  }
}

function renderComments() {
  render(
    <I18nProvider configClient={null} initialLocale="en">
      <ReviewComments />
    </I18nProvider>
  )
}

const note = (id: string, path: string, line: number, body: string): ReviewComment => ({
  body,
  id,
  kind: 'add',
  line,
  path,
  side: 'new',
  snippet: `line ${line}`
})

beforeEach(() => {
  $reviewFiles.set([])
  $reviewScopeTarget.set('main')
  $reviewCommentDraft.set(null)
  resetReviewCommentOwners()
  $reviewComments.set([
    note('a', 'src/math.ts', 2, 'guard NaN'),
    note('b', 'docs/notes.md', 3, 'not yet'),
    note('c', 'src/format.ts', 1, 'rename')
  ])
})

afterEach(() => {
  cleanup()
  vi.mocked(requestComposerSubmit).mockClear()
  vi.mocked(requestComposerInsertAcked).mockClear()
  $reviewScopeCwd.set(null)
  delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
})

describe('sending a chosen subset of review notes', () => {
  it('sends only the checked notes as one follow-up and keeps the held one for later', async () => {
    render(
      <I18nProvider configClient={null} initialLocale="en">
        <ReviewComments />
      </I18nProvider>
    )

    fireEvent.click(screen.getAllByRole('checkbox', { name: 'Include in the next send' })[1])
    expect(screen.getByText('2 of 3 comments selected')).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: 'Send comments to Hermes' }))

    await waitFor(() => expect(requestComposerSubmit).toHaveBeenCalledTimes(1))

    const [prompt, opts] = vi.mocked(requestComposerSubmit).mock.calls[0]

    expect(opts).toEqual({ target: 'main' })
    expect(prompt).toContain('src/math.ts:2')
    expect(prompt).toContain('src/format.ts:1')
    expect(prompt).not.toContain('docs/notes.md')
    expect($reviewComments.get().map(comment => comment.id)).toEqual(['b'])
  })

  // The pane moves to chat B while chat A's pre-send re-check is still
  // reading diffs: A's hand-off must not pick up (and remove) B's note.
  it.each([
    ['Send comments to Hermes', 'send'],
    ['Edit in composer instead of sending', 'edit']
  ])('a delayed %s for chat A never carries chat B’s note', async (label, _kind) => {
    const read = deferred<string>()
    stubBridge(vi.fn(() => read.promise))
    $currentCwd.set('/repo-a')
    $reviewScopeTarget.set('tile:A')
    $reviewFiles.set([{ added: 1, path: 'src/math.ts', removed: 0, staged: false, status: 'M' } as HermesReviewFile])
    $reviewComments.set([{ ...note('a', 'src/math.ts', 2, 'guard NaN'), anchor: ANCHOR }])
    renderComments()

    fireEvent.click(screen.getByRole('button', { name: label }))

    // Focus moves to chat B, which writes its own note before A's read returns.
    openReview('/repo-b', 'tile:B')
    $reviewComments.set([note('b1', 'src/other.ts', 4, 'chat B only')])

    read.resolve('')
    await new Promise(resolve => setTimeout(resolve, 0))
    await new Promise(resolve => setTimeout(resolve, 0))

    expect(requestComposerSubmit).not.toHaveBeenCalled()
    expect(requestComposerInsertAcked).not.toHaveBeenCalled()
    expect($reviewComments.get().map(comment => comment.id)).toEqual(['b1'])
  })

  // Two chats take turns in the main slot on one checkout: the target is
  // 'main' both times, but A's hand-off must not land in B.
  it.each([
    ['Send comments to Hermes', 'send'],
    ['Edit in composer instead of sending', 'edit']
  ])('a delayed %s for main chat A never goes to main chat B', async (label, _kind) => {
    const read = deferred<string>()
    stubBridge(vi.fn(() => read.promise))
    $currentCwd.set('/repo')
    $selectedStoredSessionId.set('A')
    $reviewFiles.set([{ added: 1, path: 'src/math.ts', removed: 0, staged: false, status: 'M' } as HermesReviewFile])
    $reviewComments.set([{ ...note('a', 'src/math.ts', 2, 'guard NaN'), anchor: ANCHOR }])
    renderComments()

    fireEvent.click(screen.getByRole('button', { name: label }))
    $selectedStoredSessionId.set('B')
    read.resolve('')
    await new Promise(resolve => setTimeout(resolve, 0))
    await new Promise(resolve => setTimeout(resolve, 0))

    expect(requestComposerSubmit).not.toHaveBeenCalled()
    expect(requestComposerInsertAcked).not.toHaveBeenCalled()
    // B's pane shows B's (empty) queue; A's note is back when A is.
    expect($reviewComments.get()).toEqual([])
    $selectedStoredSessionId.set('A')
    expect($reviewComments.get().map(comment => comment.id)).toEqual(['a'])
    $selectedStoredSessionId.set(null)
  })

  // A failed re-read must not send the old snippet as if it were current.
  it.each([
    ['Send comments to Hermes', 'send'],
    ['Edit in composer instead of sending', 'edit']
  ])('%s sends nothing and keeps every note when a noted file cannot be re-read', async (label, _kind) => {
    stubBridge(vi.fn(async () => Promise.reject(new Error('git failed'))))
    $currentCwd.set('/repo')
    $reviewFiles.set([{ added: 1, path: 'src/math.ts', removed: 0, staged: false, status: 'M' } as HermesReviewFile])
    $reviewComments.set([
      { ...note('a', 'src/math.ts', 2, 'guard NaN'), anchor: ANCHOR },
      note('c', 'src/format.ts', 1, 'rename')
    ])
    renderComments()

    fireEvent.click(screen.getByRole('button', { name: label }))
    await new Promise(resolve => setTimeout(resolve, 0))
    await new Promise(resolve => setTimeout(resolve, 0))

    expect(requestComposerSubmit).not.toHaveBeenCalled()
    expect(requestComposerInsertAcked).not.toHaveBeenCalled()
    expect($reviewComments.get().map(comment => [comment.id, Boolean(comment.stale)])).toEqual([
      ['a', false],
      ['c', false]
    ])
  })

  // Chat A's notes are queued, then the main slot moves to chat B BEFORE
  // the click: B's pane shows B's (empty) queue, and A's notes come back
  // when A is selected again.
  it.each([
    ['Send comments to Hermes', 'send'],
    ['Edit in composer instead of sending', 'edit']
  ])('%s after switching main chat A to B never carries A’s notes; A gets them back', async (label, _kind) => {
    stubBridge(vi.fn(async () => ''))
    $currentCwd.set('/repo')
    $selectedStoredSessionId.set('A')
    $reviewComments.set([note('a', 'src/math.ts', 2, 'only A')])
    renderComments()

    $selectedStoredSessionId.set('B')
    await new Promise(resolve => setTimeout(resolve, 0))
    expect($reviewComments.get()).toEqual([])
    $reviewComments.set([note('b', 'src/util.ts', 1, 'only B')])
    await waitFor(() => expect(screen.getByRole('button', { name: label })).toBeTruthy())
    fireEvent.click(screen.getByRole('button', { name: label }))
    await new Promise(resolve => setTimeout(resolve, 0))
    await new Promise(resolve => setTimeout(resolve, 0))

    const sent = [
      ...vi.mocked(requestComposerSubmit).mock.calls.map(call => call[0]),
      ...vi.mocked(requestComposerInsertAcked).mock.calls.map(call => call[0])
    ].join('\n')

    expect(sent).toContain('only B')
    expect(sent).not.toContain('only A')

    $selectedStoredSessionId.set('A')
    await new Promise(resolve => setTimeout(resolve, 0))
    expect($reviewComments.get().map(comment => comment.body)).toEqual(['only A'])
    $selectedStoredSessionId.set(null)
  })

  it('keeps an unfinished comment open after every saved note is sent', async () => {
    stubBridge(vi.fn(async () => ''))
    $currentCwd.set('/repo')
    $reviewComments.set([note('a', 'src/math.ts', 2, 'guard NaN')])
    $reviewCommentDraft.set({ kind: 'add', line: 4, path: 'src/format.ts', side: 'new', snippet: 'line 4' })
    renderComments()

    fireEvent.click(screen.getByRole('button', { name: 'Send comments to Hermes' }))
    await waitFor(() => expect(requestComposerSubmit).toHaveBeenCalledTimes(1))

    expect($reviewComments.get()).toEqual([])
    expect($reviewCommentDraft.get()?.path).toBe('src/format.ts')
  })

  it('sends nothing when every checked note was removed during the re-check', async () => {
    const read = deferred<string>()
    stubBridge(vi.fn(() => read.promise))
    $currentCwd.set('/repo-a')
    $reviewFiles.set([{ added: 1, path: 'src/math.ts', removed: 0, staged: false, status: 'M' } as HermesReviewFile])
    $reviewComments.set([{ ...note('a', 'src/math.ts', 2, 'guard NaN'), anchor: ANCHOR }])
    renderComments()

    fireEvent.click(screen.getByRole('button', { name: 'Send comments to Hermes' }))
    $reviewComments.set([])
    read.resolve('')
    await new Promise(resolve => setTimeout(resolve, 0))

    expect(requestComposerSubmit).not.toHaveBeenCalled()
  })

  it('keeps every note when no chat takes the batch', async () => {
    vi.mocked(requestComposerSubmit).mockReturnValueOnce(false)
    render(
      <I18nProvider configClient={null} initialLocale="en">
        <ReviewComments />
      </I18nProvider>
    )

    fireEvent.click(screen.getByRole('button', { name: 'Send comments to Hermes' }))

    await waitFor(() => expect(requestComposerSubmit).toHaveBeenCalledTimes(1))
    expect($reviewComments.get()).toHaveLength(3)
  })
})
