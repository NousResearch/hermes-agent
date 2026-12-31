import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import type { HermesConnection, HermesReviewFile } from '@/global'
import { I18nProvider } from '@/i18n'
import { $reviewFiles, $reviewScope, $reviewScopeCwd, $reviewShipInfo } from '@/store/review'
import { $commitDraftKey, clearCommittedDraft, setCommitDraft } from '@/store/review-commit-draft'
import { $connection } from '@/store/session'

import { ReviewShipBar } from './ship-bar'

const file = (path: string): HermesReviewFile => ({
  added: 1,
  path,
  removed: 0,
  staged: false,
  status: 'M'
})

function renderBar() {
  return render(
    <I18nProvider configClient={null} initialLocale="en">
      <ReviewShipBar />
    </I18nProvider>
  )
}

describe('ReviewShipBar', () => {
  beforeEach(() => {
    $reviewFiles.set([file('a.ts')])
    $reviewShipInfo.set({ ghReady: false, pr: null })
    $reviewScope.set('uncommitted')
  })

  afterEach(() => {
    cleanup()
    $reviewFiles.set([])
    $reviewScope.set('uncommitted')
    $reviewScopeCwd.set(null)
    $connection.set(null)
  })

  it('renders the commit bar for the uncommitted scope', () => {
    renderBar()

    expect(screen.getByText('Commit')).toBeTruthy()
  })

  it('renders a read-only note for the branch scope (no working-tree actions)', () => {
    $reviewScope.set('branch')

    const { container } = renderBar()

    // The bar itself must be gone (no Commit button), replaced by the note
    // explaining why — not silently vanishing.
    expect(screen.queryByText('Commit')).toBeNull()
    expect(screen.getByText(/Read-only view/)).toBeTruthy()
    expect(container.firstChild).not.toBeNull()
  })

  it('renders nothing for the uncommitted scope when there are no files', () => {
    $reviewFiles.set([])

    const { container } = renderBar()

    expect(container.firstChild).toBeNull()
  })

  it('keeps an unsent message per repository across closing the pane and switching repositories', () => {
    const box = () => screen.getByRole<HTMLTextAreaElement>('textbox')
    $reviewScopeCwd.set('/repo-a')

    const first = renderBar()
    fireEvent.change(box(), { target: { value: 'fix: half-written' } })
    first.unmount()
    renderBar()
    expect(box().value).toBe('fix: half-written')

    // Re-pointed at another worktree without a rebuild: that repository has its own message.
    act(() => $reviewScopeCwd.set('/repo-b'))
    expect(box().value).toBe('')

    act(() => $reviewScopeCwd.set('/repo-a'))
    expect(box().value).toBe('fix: half-written')
  })

  it('keeps the message through a reconnect and a profile switch, but not on another machine', () => {
    const connect = (connection: Partial<HermesConnection> | null) =>
      act(() => $connection.set(connection as HermesConnection | null))

    const box = () => screen.getByRole<HTMLTextAreaElement>('textbox')
    $reviewScopeCwd.set('/repo-d')
    renderBar()
    connect({ baseUrl: 'http://127.0.0.1:4001', mode: 'local', profile: 'default' })
    fireEvent.change(box(), { target: { value: 'fix: half-written' } })

    connect(null)
    fireEvent.change(box(), { target: { value: 'fix: finished while reconnecting' } })
    connect({ baseUrl: 'http://127.0.0.1:4002', mode: 'local', profile: 'work' })
    expect(box().value).toBe('fix: finished while reconnecting')

    connect({ baseUrl: 'https://server.example', mode: 'remote', profile: 'default' })
    expect(box().value).toBe('')
  })

  it('clears only the message a commit used, not one edited while it ran', () => {
    $reviewScopeCwd.set('/repo-c')
    const key = $commitDraftKey.get()
    renderBar()

    act(() => setCommitDraft(key, 'next change'))
    act(() => clearCommittedDraft(key, 'first change'))
    expect(screen.getByRole<HTMLTextAreaElement>('textbox').value).toBe('next change')

    act(() => clearCommittedDraft(key, 'next change'))
    expect(screen.getByRole<HTMLTextAreaElement>('textbox').value).toBe('')
  })
})
