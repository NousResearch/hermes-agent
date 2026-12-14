// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { requestComposerSubmit } from '@/app/chat/composer/focus'
import { I18nProvider } from '@/i18n'
import { $reviewCommentDraft, $reviewComments, $reviewFiles, $reviewScopeTarget, type ReviewComment } from '@/store/review'

import { ReviewComments } from './review-comments'

vi.mock('@/app/chat/composer/focus', () => ({
  requestComposerFocus: vi.fn(),
  requestComposerInsertAcked: vi.fn(async () => true),
  requestComposerSubmit: vi.fn(() => true)
}))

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
  $reviewComments.set([
    note('a', 'src/math.ts', 2, 'guard NaN'),
    note('b', 'docs/notes.md', 3, 'not yet'),
    note('c', 'src/format.ts', 1, 'rename')
  ])
})

afterEach(() => {
  cleanup()
  vi.mocked(requestComposerSubmit).mockClear()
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
