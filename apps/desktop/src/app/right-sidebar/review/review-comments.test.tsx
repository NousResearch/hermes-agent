// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { requestComposerInsertAcked, requestComposerSubmit } from '@/app/chat/composer/focus'
import { adoptNewSessionDraft } from '@/app/session/hooks/use-session-actions/draft-adoption'
import type { HermesRepoStatus, HermesReviewFile } from '@/global'
import { I18nProvider } from '@/i18n'
import { $repoStatusByCwd, refreshRepoStatus } from '@/store/coding-status'
import { $reviewFiles, $reviewScopeCwd, $reviewScopeTarget, closeReview, openReview } from '@/store/review'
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

vi.mock('@/store/coding-status', async () => {
  const { atom } = await import('nanostores')
  const $repoStatusByCwd = atom<Record<string, null | { branch: string }>>({})

  return {
    $repoStatusByCwd,
    refreshRepoStatus: vi.fn(),
    repoStatusForCwd: (cwd: string) => ({ get: () => $repoStatusByCwd.get()[cwd] ?? null })
  }
})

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

const onBranch = (branch: string) => ({ branch }) as HermesRepoStatus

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

    expect(opts).toEqual({ requireAccepted: true, target: 'main' })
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

  // Chat A has half-typed text on its line, chat B on another: each chat
  // gets back its own words under its own line.
  it('keeps each chat’s half-typed comment text with that chat', async () => {
    stubBridge(vi.fn(async () => ''))
    $currentCwd.set('/repo')
    $selectedStoredSessionId.set('A')
    $reviewComments.set([])
    renderComments()

    const type = async (line: number, text: string) => {
      $reviewCommentDraft.set({ kind: 'add', line, path: 'src/format.ts', side: 'new', snippet: `line ${line}` })
      const box = await screen.findByRole('textbox')

      fireEvent.change(box, { target: { value: text } })
    }

    await type(4, 'A half-typed')
    $selectedStoredSessionId.set('B')
    await new Promise(resolve => setTimeout(resolve, 0))
    expect(screen.queryByRole('textbox')).toBeNull()
    await type(9, 'B half-typed')

    $selectedStoredSessionId.set('A')
    await waitFor(() => expect((screen.getByRole('textbox') as HTMLTextAreaElement).value).toBe('A half-typed'))
    expect($reviewCommentDraft.get()?.line).toBe(4)

    $selectedStoredSessionId.set('B')
    await waitFor(() => expect((screen.getByRole('textbox') as HTMLTextAreaElement).value).toBe('B half-typed'))
    expect($reviewCommentDraft.get()?.line).toBe(9)
    $selectedStoredSessionId.set(null)
  })

  // A new chat's first message saves it: the same conversation gets its
  // stored id and keeps the held note and the open comment. A different
  // chat opened from the unsaved draft does not take them.
  it('keeps held notes and the open comment when a new chat is first saved', async () => {
    stubBridge(vi.fn(async () => ''))
    $currentCwd.set('/repo')
    $selectedStoredSessionId.set(null)
    $reviewComments.set([{ ...note('h', 'src/math.ts', 2, 'held for later'), held: true }])
    renderComments()
    $reviewCommentDraft.set({ kind: 'add', line: 4, path: 'src/format.ts', side: 'new', snippet: 'line 4' })
    fireEvent.change(await screen.findByRole('textbox'), { target: { value: 'still typing' } })

    adoptNewSessionDraft('S1', null)
    $selectedStoredSessionId.set('S1')
    await new Promise(resolve => setTimeout(resolve, 0))

    expect($reviewComments.get().map(comment => comment.body)).toEqual(['held for later'])
    expect($reviewCommentDraft.get()?.line).toBe(4)
    await waitFor(() => expect((screen.getByRole('textbox') as HTMLTextAreaElement).value).toBe('still typing'))

    // Another unsaved draft, then an unrelated chat: nothing carries over.
    $selectedStoredSessionId.set(null)
    await new Promise(resolve => setTimeout(resolve, 0))
    $reviewComments.set([note('d', 'src/util.ts', 1, 'second draft note')])
    $selectedStoredSessionId.set('OTHER')
    await new Promise(resolve => setTimeout(resolve, 0))
    expect($reviewComments.get()).toEqual([])
    $selectedStoredSessionId.set(null)
  })

  // A checkout move from main to feat while chat A stays open: notes written
  // on feat belong to A on feat, and come back after a trip to chat B.
  it('switches the queue when only the branch changes', async () => {
    stubBridge(vi.fn(async () => ''))
    $currentCwd.set('/repo')
    $repoStatusByCwd.set({ '/repo': onBranch('main') })
    $selectedStoredSessionId.set('A')
    $reviewComments.set([note('m', 'src/math.ts', 2, 'on main')])
    await new Promise(resolve => setTimeout(resolve, 0))

    $repoStatusByCwd.set({ '/repo': onBranch('feat') })
    await new Promise(resolve => setTimeout(resolve, 0))
    expect($reviewComments.get()).toEqual([])
    $reviewComments.set([note('f', 'src/math.ts', 3, 'on feat')])

    $selectedStoredSessionId.set('B')
    await new Promise(resolve => setTimeout(resolve, 0))
    $selectedStoredSessionId.set('A')
    await new Promise(resolve => setTimeout(resolve, 0))
    expect($reviewComments.get().map(comment => comment.body)).toEqual(['on feat'])

    $repoStatusByCwd.set({ '/repo': onBranch('main') })
    await new Promise(resolve => setTimeout(resolve, 0))
    expect($reviewComments.get().map(comment => comment.body)).toEqual(['on main'])
    $repoStatusByCwd.set({})
    $selectedStoredSessionId.set(null)
  })

  // Two clicks before the re-check returns: the batch goes out once.
  it.each([
    ['Send comments to Hermes', 'Send comments to Hermes'],
    ['Edit in composer instead of sending', 'Send comments to Hermes']
  ])('%s followed at once by %s hands the batch over once', async (first, second) => {
    renderComments()

    fireEvent.click(screen.getByRole('button', { name: first }))
    fireEvent.click(screen.getByRole('button', { name: second }))
    await waitFor(() => expect($reviewComments.get()).toEqual([]))

    const handOffs =
      vi.mocked(requestComposerSubmit).mock.calls.length + vi.mocked(requestComposerInsertAcked).mock.calls.length

    expect(handOffs).toBe(1)
  })

  // Diffs load before the slower Git status: a note and a half-typed comment
  // written meanwhile, and a Send already running, survive the branch name's
  // arrival and a later failed probe. A real checkout still puts them aside.
  it('keeps notes, draft and a running Send when the branch name arrives late or a probe fails', async () => {
    const read = deferred<string>()
    stubBridge(vi.fn(() => read.promise))
    $currentCwd.set('/late')
    $selectedStoredSessionId.set('A')
    $reviewFiles.set([{ added: 1, path: 'src/math.ts', removed: 0, staged: false, status: 'M' } as HermesReviewFile])
    $reviewComments.set([{ ...note('a', 'src/math.ts', 2, 'guard NaN'), anchor: ANCHOR }])
    $reviewCommentDraft.set({ kind: 'add', line: 4, path: 'src/format.ts', side: 'new', snippet: 'line 4' })
    renderComments()

    // Chat B is looked at while the status is still unknown.
    $selectedStoredSessionId.set('B')
    expect($reviewComments.get()).toEqual([])
    $repoStatusByCwd.set({ '/late': onBranch('main') })
    $selectedStoredSessionId.set('A')
    expect($reviewComments.get()).toHaveLength(1)
    expect($reviewCommentDraft.get()?.line).toBe(4)

    $repoStatusByCwd.set({ '/late': null })
    expect($reviewComments.get()).toHaveLength(1)

    $repoStatusByCwd.set({ '/late': onBranch('feat') })
    expect($reviewComments.get()).toEqual([])
    $repoStatusByCwd.set({ '/late': onBranch('main') })

    // Same late arrival, this time under a running Send.
    $currentCwd.set('/late-2')
    $reviewFiles.set([{ added: 1, path: 'src/math.ts', removed: 0, staged: false, status: 'M' } as HermesReviewFile])
    $reviewComments.set([{ ...note('s', 'src/math.ts', 2, 'send me'), anchor: ANCHOR }])
    fireEvent.click(await screen.findByRole('button', { name: 'Send comments to Hermes' }))
    $repoStatusByCwd.set({ '/late-2': onBranch('main') })
    read.resolve('')

    await waitFor(() => expect(requestComposerSubmit).toHaveBeenCalledTimes(1))
    expect(vi.mocked(requestComposerSubmit).mock.calls[0][0]).toContain('send me')
    $repoStatusByCwd.set({})
    $selectedStoredSessionId.set(null)
  })

  // `git checkout` in a terminal: the app still shows the old branch when Send
  // is clicked, and learns the new one from the check the Send makes.
  it('withholds the old branch’s notes when the checkout moved before Send', async () => {
    stubBridge(vi.fn(async () => ''))
    $currentCwd.set('/moved')
    $repoStatusByCwd.set({ '/moved': onBranch('main') })
    $reviewComments.set([note('m', 'src/math.ts', 2, 'on main')])
    vi.mocked(refreshRepoStatus).mockImplementationOnce(async () => {
      $repoStatusByCwd.set({ '/moved': onBranch('feat') })
    })
    renderComments()

    fireEvent.click(screen.getByRole('button', { name: 'Send comments to Hermes' }))
    await waitFor(() => expect($reviewComments.get()).toEqual([]))
    await new Promise(resolve => setTimeout(resolve, 0))

    expect(requestComposerSubmit).not.toHaveBeenCalled()
    $repoStatusByCwd.set({ '/moved': onBranch('main') })
    expect($reviewComments.get().map(comment => comment.body)).toEqual(['on main'])
    $repoStatusByCwd.set({})
  })

  it('keeps notes and the open comment when a split chat’s pane is closed and reopened', () => {
    stubBridge(vi.fn(async () => ''))
    $currentCwd.set('/repo')
    $selectedStoredSessionId.set('A')
    $reviewComments.set([])
    openReview('/repo', 'tile:T')
    $reviewComments.set([note('t', 'src/math.ts', 2, 'from the split chat')])
    $reviewCommentDraft.set({ kind: 'add', line: 4, path: 'src/format.ts', side: 'new', snippet: 'line 4' })

    closeReview()
    // Closed, the pane is the main chat's again: that chat never gets the notes.
    expect($reviewComments.get()).toEqual([])

    openReview('/repo', 'tile:T')
    expect($reviewComments.get().map(comment => comment.body)).toEqual(['from the split chat'])
    expect($reviewCommentDraft.get()?.line).toBe(4)
    closeReview()
    $selectedStoredSessionId.set(null)
  })
})
