import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import {
  type ComposerScope,
  ComposerScopeProvider,
  MAIN_COMPOSER_SCOPE
} from '@/app/chat/composer/scope'
import {
  PRIMARY_SESSION_VIEW,
  type SessionView,
  SessionViewProvider
} from '@/app/chat/session-view'
import type { HermesReviewFile } from '@/global'
import { I18nProvider } from '@/i18n'
import {
  $reviewDetectedRepos,
  $reviewDiff,
  $reviewDiffFromTurn,
  $reviewFallbackMode,
  $reviewFiles,
  $reviewIsRepo,
  $reviewLoading,
  $reviewOpen,
  $reviewScope,
  $reviewScopeCwd,
  $reviewScopeSource,
  $reviewScopeTarget,
  $reviewSelectedPath,
  $reviewTurnBase,
  $reviewTurnFiles,
  $reviewTurnRoots,
  closeReview
} from '@/store/review'
import { $activeSessionId, $connection, $currentCwd, $selectedStoredSessionId } from '@/store/session'

import { ChangedFilesCard } from './changed-files-card'

function file(path: string, over: Partial<HermesReviewFile> = {}): HermesReviewFile {
  return { added: 1, path, removed: 0, staged: false, status: 'M', ...over }
}

function editPart(path: string, diff: string) {
  return {
    args: { path },
    result: { diff },
    toolName: 'patch',
    type: 'tool-call'
  }
}

function renderCard(
  parts: readonly unknown[],
  opts: { composerScope?: ComposerScope; view?: SessionView } = {}
) {
  return render(
    <I18nProvider configClient={null} initialLocale="en">
      <SessionViewProvider value={opts.view ?? PRIMARY_SESSION_VIEW}>
        <ComposerScopeProvider value={opts.composerScope ?? MAIN_COMPOSER_SCOPE}>
          <ChangedFilesCard parts={parts} />
        </ComposerScopeProvider>
      </SessionViewProvider>
    </I18nProvider>
  )
}

beforeEach(() => {
  closeReview()
  $reviewFiles.set([])
  $reviewLoading.set(false)
  $reviewIsRepo.set(true)
  $reviewScope.set('uncommitted')
  $reviewTurnBase.set({})
  $reviewDetectedRepos.set([])
  $reviewTurnFiles.set([])
  $reviewTurnRoots.set({})
  $reviewFallbackMode.set(false)
  $reviewDiffFromTurn.set(false)
  $connection.set({ mode: 'local' } as never)
  $currentCwd.set('/home/user')
  $selectedStoredSessionId.set(null)
  $activeSessionId.set(null)
})

afterEach(() => {
  cleanup()
  closeReview()
  delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
})

describe('ChangedFilesCard', () => {
  it('resolves the worktree via desktopGitRoot and opens its diff when primary cwd is not a git repo', async () => {
    const worktree = '/home/user/worktrees/feat-review'
    const edited = `${worktree}/src/app.ts`
    const list = vi.fn(async (cwd: string) => ({
      base: null,
      files: cwd === worktree ? [file('src/app.ts', { added: 2, removed: 1 })] : []
    }))
    const diff = vi.fn(async () => '@@ -1 +1 @@\n-old\n+new')
    const gitRoot = vi.fn(async (p: string) => (p.startsWith(worktree) ? worktree : null))

    ;(window as unknown as { hermesDesktop?: unknown }).hermesDesktop = {
      git: {
        review: {
          diff,
          list,
          revParse: vi.fn(async () => null),
          shipInfo: vi.fn(async () => ({ ghReady: false, pr: null }))
        }
      },
      gitRoot
    }

    renderCard([editPart(edited, '--- a/src/app.ts\n+++ b/src/app.ts\n@@ -1 +1 @@\n-old\n+new')])

    fireEvent.click(screen.getByRole('button', { name: /app\.ts/ }))

    await waitFor(() => {
      expect($reviewSelectedPath.get()).toBe('src/app.ts')
      expect($reviewDiff.get()).toBe('@@ -1 +1 @@\n-old\n+new')
    })

    expect(gitRoot).toHaveBeenCalledWith(edited)
    expect($reviewScopeCwd.get()).toBe(worktree)
    expect($reviewScopeSource.get()).toBe('turn')
    expect($reviewIsRepo.get()).toBe(true)
    expect(list).toHaveBeenCalledWith(worktree, 'uncommitted', null)
    expect(diff).toHaveBeenCalledWith(worktree, 'src/app.ts', 'uncommitted', null, false)
  })

  it('opens the resolved worktree on Review click from a non-repo primary cwd', async () => {
    const worktree = '/home/user/worktrees/feat-review'
    const edited = `${worktree}/src/index.ts`
    const list = vi.fn(async (cwd: string) => ({
      base: null,
      files: cwd === worktree ? [file('src/index.ts')] : []
    }))
    const gitRoot = vi.fn(async (p: string) => (p.startsWith(worktree) ? worktree : null))

    ;(window as unknown as { hermesDesktop?: unknown }).hermesDesktop = {
      git: {
        review: {
          diff: vi.fn(async () => ''),
          list,
          revParse: vi.fn(async () => null),
          shipInfo: vi.fn(async () => ({ ghReady: false, pr: null }))
        }
      },
      gitRoot
    }

    renderCard([editPart(edited, '@@ -1 +1 @@\n-a\n+b')])

    fireEvent.click(screen.getByRole('button', { name: 'Review' }))

    await waitFor(() => {
      expect($reviewOpen.get()).toBe(true)
      expect($reviewFiles.get().map(f => f.path)).toEqual(['src/index.ts'])
    })

    expect($reviewScopeCwd.get()).toBe(worktree)
    expect($reviewIsRepo.get()).toBe(true)
    expect($reviewDetectedRepos.get()).toEqual([worktree])
  })

  it('falls back to read-only turn diff when clicking a non-git file row', async () => {
    const edited = '/home/user/.hermes/config.yaml'
    const capturedDiff = '--- a/config.yaml\n+++ b/config.yaml\n@@ -1 +1 @@\n-mode: a\n+mode: b'
    const gitRoot = vi.fn(async () => null)

    ;(window as unknown as { hermesDesktop?: unknown }).hermesDesktop = {
      git: {
        review: {
          diff: vi.fn(async () => ''),
          list: vi.fn(async () => ({ base: null, files: [] })),
          revParse: vi.fn(async () => null),
          shipInfo: vi.fn(async () => ({ ghReady: false, pr: null }))
        }
      },
      gitRoot
    }

    renderCard([editPart(edited, capturedDiff)])

    fireEvent.click(screen.getByRole('button', { name: /config\.yaml/ }))

    await waitFor(() => {
      expect($reviewFallbackMode.get()).toBe(true)
      expect($reviewDiff.get()).toBe(capturedDiff)
    })

    expect($reviewIsRepo.get()).toBe(false)
    expect($reviewDiffFromTurn.get()).toBe(true)
    expect($reviewSelectedPath.get()).toBe(edited)
  })

  it('preserves tile pinning semantics and scope target for tile transcripts', async () => {
    const tileWorktree = '/home/user/worktrees/tile-1'
    const list = vi.fn(async () => ({ base: null, files: [file('tile.ts')] }))
    const diff = vi.fn(async () => '@@ -1 +1 @@\n-old\n+tile')
    const gitRoot = vi.fn(async () => tileWorktree)

    ;(window as unknown as { hermesDesktop?: unknown }).hermesDesktop = {
      git: {
        review: {
          diff,
          list,
          revParse: vi.fn(async () => null),
          shipInfo: vi.fn(async () => ({ ghReady: false, pr: null }))
        }
      },
      gitRoot
    }

    const tileView: SessionView = {
      ...PRIMARY_SESSION_VIEW,
      $cwd: atom(tileWorktree),
      kind: 'tile'
    }
    const tileScope: ComposerScope = {
      ...MAIN_COMPOSER_SCOPE,
      target: 'tile:tile-1'
    }

    renderCard([editPart(`${tileWorktree}/tile.ts`, '@@ -1 +1 @@\n-old\n+tile')], {
      composerScope: tileScope,
      view: tileView
    })

    fireEvent.click(screen.getByRole('button', { name: /tile\.ts/ }))

    await waitFor(() => {
      expect($reviewSelectedPath.get()).toBe('tile.ts')
    })

    expect($reviewScopeCwd.get()).toBe(tileWorktree)
    expect($reviewScopeSource.get()).toBe('tile')
    expect($reviewScopeTarget.get()).toBe('tile:tile-1')

    // Primary session hops cwd — tile-pinned review stays pinned to the tile.
    $currentCwd.set('/somewhere-else')
    expect($reviewScopeCwd.get()).toBe(tileWorktree)
  })
})
