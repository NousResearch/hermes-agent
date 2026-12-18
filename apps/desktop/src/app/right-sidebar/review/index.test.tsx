import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeAll, beforeEach, describe, expect, it } from 'vitest'

import { group } from '@/components/pane-shell/tree/model'
import { $layoutTree, noteActiveTreeGroup } from '@/components/pane-shell/tree/store'
import type { HermesReviewFile } from '@/global'
import { I18nProvider } from '@/i18n'
import { $panesFlipped } from '@/store/layout'
import {
  $reviewDiff,
  $reviewDiffFailed,
  $reviewDiffLoading,
  $reviewFiles,
  $reviewIsRepo,
  $reviewLoading,
  $reviewOpen,
  $reviewRangeReadFailed,
  $reviewScope,
  $reviewScopeTarget,
  $reviewSelectedPath
} from '@/store/review'
import { $cronSessions, $selectedStoredSessionId, $sessions } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'

import { ReviewPane } from './index'

const file = (path: string): HermesReviewFile => ({ added: 1, path, removed: 0, staged: false, status: 'M' })

// Radix menus use pointer capture and scrollIntoView; jsdom has neither.
beforeAll(() => {
  Element.prototype.hasPointerCapture ??= () => false
  Element.prototype.releasePointerCapture ??= () => undefined
  Element.prototype.scrollIntoView ??= () => undefined
})

function renderPane() {
  return render(
    <I18nProvider configClient={null} initialLocale="en">
      <ReviewPane />
    </I18nProvider>
  )
}

describe('ReviewPane header gating', () => {
  beforeEach(() => {
    $panesFlipped.set(false)
    $reviewFiles.set([file('a.ts')])
    $reviewIsRepo.set(true)
    $reviewLoading.set(false)
    $reviewDiff.set(null)
    $reviewDiffLoading.set(false)
    $reviewSelectedPath.set(null)
    $reviewScope.set('uncommitted')
  })

  afterEach(() => {
    cleanup()
    $reviewFiles.set([])
    $reviewScope.set('uncommitted')
  })

  // Main caps the selected file's diff at 55% under the tree; the redesign's panel gives it 2/3.
  it.each([
    [false, ['max-h-[55%]', 'shrink-0']],
    [true, ['flex-[2]', 'min-h-0']]
  ])('sizes the selected diff as each shell does (redesign=%s)', (redesign, classes) => {
    $shellChoice.set(redesign)
    $reviewSelectedPath.set('a.ts')
    const { container } = renderPane()

    const diff = container.querySelector('[data-slot="review-diff"]')

    expect(classes.every(name => diff?.classList.contains(name))).toBe(true)
    $shellChoice.set(null)
  })

  it('offers retry rather than reporting no diffs after the first pinned read failed', () => {
    $reviewScope.set('range')
    $reviewFiles.set([])
    $reviewRangeReadFailed.set(true)
    try {
      renderPane()
      expect(screen.getByRole('button', { name: 'Retry' })).toBeTruthy()
      expect(screen.queryByText('No diffs')).toBeNull()
    } finally {
      $reviewRangeReadFailed.set(false)
    }
  })

  it('shows a failed diff read with Retry instead of No diff', () => {
    $reviewSelectedPath.set('a.ts')
    $reviewDiffFailed.set(true)
    try {
      const { container } = renderPane()
      const failed = container.querySelector('[data-slot="review-diff-failed"]')
      expect(failed?.textContent).toContain('Retry')
      expect(screen.queryByText('No diff to show')).toBeNull()
    } finally {
      $reviewDiffFailed.set(false)
    }
  })

  it('enables stage-all / revert-all under the uncommitted scope', () => {
    renderPane()

    expect((screen.getByLabelText('Stage all') as HTMLButtonElement).disabled).toBe(false)
    expect((screen.getByLabelText('Revert all') as HTMLButtonElement).disabled).toBe(false)
  })

  it('disables stage-all / revert-all under the branch scope (read-only)', () => {
    $reviewScope.set('branch')

    renderPane()

    expect((screen.getByLabelText('Stage all') as HTMLButtonElement).disabled).toBe(true)
    expect((screen.getByLabelText('Revert all') as HTMLButtonElement).disabled).toBe(true)
  })

  it('renders the three scope tabs and switches scope on selection', () => {
    renderPane()

    expect(screen.getByRole('button', { name: 'Uncommitted', pressed: true })).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Last turn', pressed: false })).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: 'Branch', pressed: false }))

    expect($reviewScope.get()).toBe('branch')
  })

  it('narrow-pane dropdown names the active scope and switches it', () => {
    $reviewScope.set('lastTurn')
    renderPane()

    const trigger = screen.getByRole('button', { name: 'Last turn', expanded: false })
    fireEvent.keyDown(trigger, { key: 'Enter' })
    fireEvent.click(screen.getByRole('menuitem', { name: 'Uncommitted' }))

    expect($reviewScope.get()).toBe('uncommitted')
  })
})

describe('ReviewPane pinned chat', () => {
  beforeEach(() => {
    $reviewFiles.set([file('a.ts')])
    $reviewIsRepo.set(true)
    $reviewLoading.set(false)
    $selectedStoredSessionId.set('chat-a')
    $sessions.set([
      { id: 'chat-a', title: 'Chat A repo-a' } as never,
      { id: 'chat-b', title: 'Chat B repo-b' } as never
    ])
    $reviewOpen.set(true)
  })

  afterEach(() => {
    cleanup()
    $reviewOpen.set(false)
    $reviewScopeTarget.set('main')
    $layoutTree.set(null)
    $sessions.set([])
    $cronSessions.set([])
    $selectedStoredSessionId.set(null)
  })

  const focus = (pane: string) => {
    $layoutTree.set(group(['workspace', 'session-tile:chat-b'], { active: pane, id: 'pinned-main' }))
    noteActiveTreeGroup('pinned-main')
  }

  // A Review opened for a split chat stays on that chat when focus moves back to the main chat
  // (the pin is deliberate); the header says whose diff is on screen.
  it('names the chat it belongs to while another chat is focused, and nothing while it is focused', () => {
    $reviewScopeTarget.set('tile:chat-b')
    focus('workspace')
    const { container } = renderPane()

    expect(container.querySelector('[data-slot="review-pinned-chat"]')?.textContent).toBe('Pinned to Chat B repo-b')

    cleanup()
    focus('session-tile:chat-b')
    const again = renderPane()

    expect(again.container.querySelector('[data-slot="review-pinned-chat"]')).toBeNull()
  })

  // A fresh main-chat draft has no stored id yet; it is still not the chat the pane belongs to.
  it('names the pane chat while a main-chat draft is focused', () => {
    $selectedStoredSessionId.set(null)
    $reviewScopeTarget.set('tile:chat-b')
    focus('workspace')
    const { container } = renderPane()

    expect(container.querySelector('[data-slot="review-pinned-chat"]')?.textContent).toBe('Pinned to Chat B repo-b')
  })

  // The title comes from every loaded slice, not only recents (a cron or messaging chat can own it).
  it('finds the title of a chat outside the recents list', () => {
    $sessions.set([{ id: 'chat-a', title: 'Chat A repo-a' } as never])
    $cronSessions.set([{ id: 'chat-b', title: 'Nightly cron repo-b' } as never])
    $reviewScopeTarget.set('tile:chat-b')
    focus('workspace')
    const { container } = renderPane()

    expect(container.querySelector('[data-slot="review-pinned-chat"]')?.textContent).toBe(
      'Pinned to Nightly cron repo-b'
    )
  })
})
