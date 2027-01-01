import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import { group } from '@/components/pane-shell/tree/model'
import { $layoutTree, noteActiveTreeGroup } from '@/components/pane-shell/tree/store'
import type { HermesReviewFile } from '@/global'
import { I18nProvider } from '@/i18n'
import { $panesFlipped } from '@/store/layout'
import {
  $reviewDetectedRepos,
  $reviewDiff,
  $reviewDiffFromTurn,
  $reviewDiffLoading,
  $reviewFallbackMode,
  $reviewFiles,
  $reviewIsRepo,
  $reviewLoading,
  $reviewNewFolders,
  $reviewOpen,
  $reviewScope,
  $reviewScopeCwd,
  $reviewScopeSource,
  $reviewScopeTarget,
  $reviewSelectedPath,
  $reviewTotal,
  requestRevert
} from '@/store/review'
import { $cronSessions, $currentCwd, $selectedStoredSessionId, $sessions } from '@/store/session'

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
    $reviewOpen.set(false)
    $currentCwd.set('/repo-a')
    $reviewScopeCwd.set(null)
    $reviewScopeSource.set('session')
    $reviewDetectedRepos.set([])
    $reviewFiles.set([file('a.ts')])
    $reviewIsRepo.set(true)
    $reviewLoading.set(false)
    $reviewDiff.set(null)
    $reviewDiffFromTurn.set(false)
    $reviewDiffLoading.set(false)
    $reviewFallbackMode.set(false)
    $reviewSelectedPath.set(null)
    $reviewScope.set('uncommitted')
  })

  afterEach(() => {
    cleanup()
    $reviewOpen.set(false)
    $reviewFiles.set([])
    $reviewScope.set('uncommitted')
    $reviewScopeCwd.set(null)
    $reviewScopeSource.set('session')
    $reviewDetectedRepos.set([])
    $reviewFallbackMode.set(false)
    $reviewDiffFromTurn.set(false)
    $reviewSelectedPath.set(null)
    $reviewDiff.set(null)
    delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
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

  it('says how much Revert all discards, and when the list is not every change', () => {
    $reviewFiles.set([file('a.ts'), { ...file('env/'), status: '?' }])
    $reviewTotal.set(2011)
    $reviewNewFolders.set(3)
    renderPane()

    expect(screen.getByText(/Showing 2 of 2011 changes/)).toBeTruthy()

    fireEvent.click(screen.getByLabelText('Revert all'))

    expect(screen.getByText('Discards 2011 changes, including 3 new folders and everything inside.')).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
    act(() => requestRevert('env/'))

    expect(screen.getByText(/This whole folder is new\. Delete it and everything inside\?/)).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
    $reviewTotal.set(0)
    $reviewNewFolders.set(0)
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

  it('hides git repo chrome and empty scope tabs when cwd is not a git repo', () => {
    $reviewIsRepo.set(false)
    $reviewFallbackMode.set(false)
    $reviewFiles.set([])

    renderPane()

    expect(screen.getByText('Not a git repository')).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'Uncommitted' })).toBeNull()
    expect(screen.queryByRole('button', { name: 'Branch' })).toBeNull()
    expect(screen.queryByRole('button', { name: 'Last turn' })).toBeNull()
    expect(screen.queryByLabelText('Stage all')).toBeNull()
  })

  it('renders captured turn diff read-only in FileDiffPanel without git scope tabs on non-repo fallback', () => {
    $reviewIsRepo.set(false)
    $reviewFallbackMode.set(true)
    $reviewDiffFromTurn.set(true)
    $reviewFiles.set([file('/home/user/.hermes/config.yaml')])
    $reviewSelectedPath.set('/home/user/.hermes/config.yaml')
    $reviewDiff.set('@@ -1 +1 @@\n-old_value\n+new_value')

    const { container } = renderPane()

    // No empty git tabs or working-tree commit controls for a non-repo turn diff.
    expect(screen.queryByRole('button', { name: 'Uncommitted' })).toBeNull()
    expect(screen.queryByLabelText('Stage all')).toBeNull()
    expect(screen.queryByText('Commit')).toBeNull()

    // Clearly labeled as a read-only turn diff and renders the diff panel.
    expect(container.querySelector('[data-slot="review-turn-diff-badge"]')?.textContent).toBe('Turn diff · Read-only')
    expect(container.querySelector('[data-slot="file-diff-panel"]')).not.toBeNull()
    expect(screen.getByText(/Read-only turn diff/)).toBeTruthy()
  })

  it('shows active repo/worktree name and lets the user return to session cwd or switch repos', () => {
    const list = vi.fn(async () => ({ base: null, files: [] }))

    ;(window as unknown as { hermesDesktop?: unknown }).hermesDesktop = {
      git: {
        review: {
          diff: vi.fn(async () => ''),
          list,
          revParse: vi.fn(async () => null),
          shipInfo: vi.fn(async () => ({ ghReady: false, pr: null }))
        }
      },
      gitRoot: vi.fn(async (p: string) => p)
    }

    $currentCwd.set('/home/user/repo-a')
    $reviewScopeCwd.set('/home/user/worktrees/feat-b')
    $reviewScopeSource.set('turn')
    $reviewDetectedRepos.set(['/home/user/worktrees/feat-b', '/home/user/repo-c'])

    renderPane()

    // Repo bar shows the active worktree name and offers a repo switcher + return button.
    const switcher = screen.getByRole('button', { name: /Switch repository: feat-b/ })
    expect(switcher).toBeTruthy()

    // Switch to another detected repo via the dropdown.
    fireEvent.keyDown(switcher, { key: 'Enter' })
    fireEvent.click(screen.getByRole('menuitem', { name: /repo-c/ }))
    expect($reviewScopeCwd.get()).toBe('/home/user/repo-c')

    // Return to the chat folder via the one-click return button.
    fireEvent.click(screen.getByLabelText('Return to chat folder'))
    expect($reviewScopeCwd.get()).toBeNull()
    expect($reviewScopeSource.get()).toBe('session')
  })
})

const TWO_HUNKS = [
  'diff --git a/a.ts b/a.ts',
  '--- a/a.ts',
  '+++ b/a.ts',
  '@@ -1,3 +1,3 @@',
  ' one',
  '-two',
  '+TWO',
  ' three',
  '@@ -20,3 +20,3 @@',
  ' twenty',
  '-twentyone',
  '+TWENTYONE',
  ' twentytwo',
  ''
].join('\n')

describe('ReviewPane per-change actions', () => {
  afterEach(() => {
    cleanup()
    delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
    $reviewFiles.set([])
  })

  it('reverts only the chosen change after the confirm', async () => {
    const hunk = vi.fn(async () => ({ ok: true }))

    const revert = vi.fn(async () => ({ ok: true }))

    ;(window as unknown as { hermesDesktop?: unknown }).hermesDesktop = {
      git: { review: { diff: async () => TWO_HUNKS, hunk, list: async () => ({ files: [file('a.ts')] }), revert } }
    }
    $currentCwd.set('/repo')
    $reviewScope.set('uncommitted')
    $reviewFiles.set([file('a.ts')])
    $reviewSelectedPath.set('a.ts')
    $reviewDiff.set(TWO_HUNKS)
    $reviewDiffLoading.set(false)

    renderPane()

    expect(screen.getAllByLabelText('Stage this change')).toHaveLength(2)
    fireEvent.click(screen.getAllByLabelText('Revert this change')[1])
    fireEvent.click(await screen.findByRole('button', { name: 'Revert this change' }))

    await waitFor(() => expect(hunk).toHaveBeenCalledTimes(1))
    expect(hunk).toHaveBeenCalledWith('/repo', 'a.ts', TWO_HUNKS.split('\n').slice(8, 13).join('\n'), 'revert')
    expect(revert).not.toHaveBeenCalled()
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
