import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeAll, beforeEach, describe, expect, it } from 'vitest'

import { group } from '@/components/pane-shell/tree/model'
import { $layoutTree, noteActiveTreeGroup } from '@/components/pane-shell/tree/store'
import type { HermesReviewFile } from '@/global'
import { I18nProvider } from '@/i18n'
import { $panesFlipped } from '@/store/layout'
import {
  $reviewDiff,
  $reviewDiffLoading,
  $reviewFiles,
  $reviewIgnoreWhitespace,
  $reviewIsRepo,
  $reviewLoading,
  $reviewOpen,
  $reviewScope,
  $reviewScopeCwd,
  $reviewScopeTarget,
  $reviewSelectedPath,
  selectReviewFile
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

describe('ReviewPane whitespace filter', () => {
  const RAW = 'diff --git a/guard.js b/guard.js\n@@ -1,6 +1,6 @@\n function guard(x) {\n-  if (x > 0) {\n-    return x\n+    if (x >= 0) {\n+        return x\n'
  const QUIET = 'diff --git a/guard.js b/guard.js\n@@ -1,6 +1,6 @@\n function guard(x) {\n-  if (x > 0) {\n+    if (x >= 0) {\n'
  const requests: Array<{ ignoreWhitespace: boolean; path: string }> = []
  const guard: HermesReviewFile = { added: 4, path: 'guard.js', removed: 4, staged: false, status: 'M' }
  const spaces: HermesReviewFile = { added: 4, path: 'spaces.js', removed: 4, staged: false, status: 'M' }

  beforeEach(() => {
    requests.length = 0
    $reviewIgnoreWhitespace.set(false)
    $reviewScope.set('uncommitted')
    $reviewScopeCwd.set('/repo')
    $reviewIsRepo.set(true)
    $reviewLoading.set(false)
    $reviewFiles.set([guard, spaces])
    ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = {
      git: {
        review: {
          diff: async (_cwd: string, path: string, _scope: string, _base: unknown, _staged: boolean, options?: { ignoreWhitespace?: boolean }) => {
            const ignoreWhitespace = options?.ignoreWhitespace === true

            requests.push({ ignoreWhitespace, path })
            if (path === 'missing.js') {
              return ''
            }
            if (path === 'disconnected.js') {
              throw new Error('disconnected')
            }

            return ignoreWhitespace ? (path === 'spaces.js' ? '' : QUIET) : RAW
          }
        }
      }
    }
  })

  afterEach(() => {
    cleanup()
    delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
    $reviewIgnoreWhitespace.set(false)
    $reviewScopeCwd.set(null)
    $reviewFiles.set([])
    $reviewSelectedPath.set(null)
  })

  it('does not describe a failed read as a whitespace-only change', async () => {
    const lost = { ...guard, path: 'disconnected.js' }
    $reviewFiles.set([lost, spaces, { ...lost, path: 'missing.js' }])
    $reviewIgnoreWhitespace.set(true)
    await act(() => selectReviewFile(spaces))
    const { container } = renderPane()
    await act(() => selectReviewFile(lost))
    expect(container.textContent).not.toContain('Only whitespace changed in this file.')
    expect(container.textContent).toContain('Could not load the diff.')

    // An unavailable repository can resolve to empty text instead of rejecting.
    await act(() => selectReviewFile({ ...lost, path: 'missing.js' }))
    expect(container.textContent).not.toContain('Only whitespace changed in this file.')
    expect(container.textContent).toContain('Could not load the diff.')
  })

  it('hides whitespace per request, keeps raw counts, reveals one file and resets on demand', async () => {
    await act(() => selectReviewFile(guard))
    const { container } = renderPane()

    expect(requests.at(-1)).toEqual({ ignoreWhitespace: false, path: 'guard.js' })
    expect(container.querySelector('[data-slot="review-whitespace-chip"]')).toBeNull()

    fireEvent.click(screen.getByRole('button', { name: 'Hide whitespace changes', pressed: false }))

    await waitFor(() => expect(requests.at(-1)).toEqual({ ignoreWhitespace: true, path: 'guard.js' }))
    const chip = await screen.findByRole('button', { name: 'Show whitespace in this file' })

    expect(chip.textContent).toBe('Whitespace hidden')
    // The header's +/- stays the raw count: the reindent still touched four lines each way.
    expect(container.querySelector('[data-slot="review-diff"]')?.textContent).toContain('4')

    chip.focus()
    fireEvent.click(chip)
    expect(chip.ownerDocument.activeElement).toBe(chip)
    expect(chip.getAttribute('aria-busy')).toBe('true')
    const pendingCount = requests.length
    fireEvent.click(chip)
    expect(requests).toHaveLength(pendingCount)
    await waitFor(() => expect(chip.getAttribute('aria-busy')).toBe('false'))
    expect(chip.ownerDocument.activeElement).toBe(chip)
    expect(requests.at(-1)).toEqual({ ignoreWhitespace: false, path: 'guard.js' })
    expect((await screen.findByRole('button', { name: 'Hide whitespace in this file' })).textContent).toBe(
      'Whitespace shown'
    )

    // Another file keeps the pane-wide mode; one that only changed whitespace says so.
    await act(() => selectReviewFile(spaces))
    expect(requests.slice(-2)).toEqual([
      { ignoreWhitespace: true, path: 'spaces.js' },
      { ignoreWhitespace: false, path: 'spaces.js' }
    ])
    expect(container.querySelector('[data-slot="review-diff-empty"]')?.textContent).toBe(
      'Only whitespace changed in this file.'
    )

    fireEvent.click(screen.getByRole('button', { name: 'Show whitespace changes', pressed: true }))
    await waitFor(() => expect(requests.at(-1)).toEqual({ ignoreWhitespace: false, path: 'spaces.js' }))
    expect(container.querySelector('[data-slot="review-whitespace-chip"]')).toBeNull()
    expect($reviewIgnoreWhitespace.get()).toBe(false)
  })
})
