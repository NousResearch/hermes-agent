// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { ClientSessionState } from '@/app/types'
import { group } from '@/components/pane-shell/tree/model'
import { $layoutTree, noteActiveTreeGroup } from '@/components/pane-shell/tree/store'
import type { HermesReviewFile, HermesReviewShipInfo } from '@/global'

import {
  $reviewCommitMsgBusy,
  $reviewDetectedRepos,
  $reviewDiff,
  $reviewDiffFromTurn,
  $reviewDiffLoading,
  $reviewFallbackMode,
  $reviewFiles,
  $reviewIsRepo,
  $reviewLoading,
  $reviewMaxChurn,
  $reviewNewFolders,
  $reviewOpen,
  $reviewRevertTarget,
  $reviewScope,
  $reviewScopeCwd,
  $reviewScopeSource,
  $reviewScopeTarget,
  $reviewSelectedPath,
  $reviewShipBusy,
  $reviewShipInfo,
  $reviewTotal,
  $reviewTurnBase,
  $reviewTurnFiles,
  $reviewTurnRoots,
  closeReview,
  commitChanges,
  confirmRevert,
  createOrOpenPr,
  generateCommitMessage,
  openReview,
  openReviewForPath,
  refreshReview,
  refreshShipInfo,
  requestRevert,
  resetReviewScopeToSession,
  revealReview,
  revertReviewFile,
  selectReviewFile,
  selectReviewScope,
  stageReviewFile,
  switchReviewRepo,
  toggleFocusedReview,
  toggleReview,
  unstageReviewFile
} from './review'
import { $activeSessionId, $busy, $connection, $currentCwd, $selectedStoredSessionId, $sessions } from './session'
import { $sessionStates, $sessionTiles } from './session-states'

// requestOneShot is the only cross-module dependency that must be faked (it
// reaches the gateway); everything else routes through window.hermesDesktop.git,
// which we stub per-test like the sibling coding-status.test.ts does.
const requestOneShot = vi.fn(async (_args: unknown) => 'generated message')
vi.mock('@/lib/oneshot', () => ({ requestOneShot: (args: unknown) => requestOneShot(args) }))
// refreshRepoStatus is a fire-and-forget side effect of mutations; stub it so it
// doesn't try to hit the (absent) probe and log. repoStatusForCwd is read when a
// new PR binds its session to the branch it came from — no probe here, so no
// branch either.
vi.mock('./coding-status', () => ({ refreshRepoStatus: vi.fn(), repoStatusForCwd: () => ({ get: () => null }) }))

function file(path: string, over: Partial<HermesReviewFile> = {}): HermesReviewFile {
  return { path, status: 'modified', staged: false, added: 1, removed: 0, ...over } as HermesReviewFile
}

function deferred<T>() {
  let reject!: (reason?: unknown) => void
  let resolve!: (value: T | PromiseLike<T>) => void

  const promise = new Promise<T>((res, rej) => {
    resolve = res
    reject = rej
  })

  return { promise, reject, resolve }
}

type ReviewStub = Record<string, ReturnType<typeof vi.fn>>

// Install a review bridge on window.hermesDesktop. Any op not supplied defaults
// to a resolved no-op so a test only declares what it exercises.
function stubReview(over: ReviewStub = {}) {
  const review: ReviewStub = {
    list: vi.fn(async () => ({ files: [] })),
    diff: vi.fn(async () => ''),
    stage: vi.fn(async () => undefined),
    unstage: vi.fn(async () => undefined),
    revert: vi.fn(async () => undefined),
    revParse: vi.fn(async () => null),
    commit: vi.fn(async () => undefined),
    commitContext: vi.fn(async () => ({ diff: 'd', recent: 'r' })),
    push: vi.fn(async () => undefined),
    shipInfo: vi.fn(async () => ({ ghReady: false, pr: null })),
    createPr: vi.fn(async () => ({ url: 'https://example.com/pr/1' })),
    ...over
  }

  ;(window as unknown as { hermesDesktop?: unknown }).hermesDesktop = {
    git: { review },
    openExternal: vi.fn()
  }

  return review
}

beforeEach(() => {
  requestOneShot.mockClear()
  requestOneShot.mockResolvedValue('generated message')
  // Reset stores touched across tests.
  $reviewOpen.set(false)
  $reviewFiles.set([])
  $reviewLoading.set(false)
  $reviewIsRepo.set(true)
  $reviewDiff.set(null)
  $reviewDiffLoading.set(false)
  $reviewSelectedPath.set(null)
  $reviewShipInfo.set({ ghReady: false, pr: null })
  $reviewShipBusy.set(false)
  $reviewCommitMsgBusy.set(false)
  $reviewRevertTarget.set(undefined)
  $reviewScope.set('uncommitted')
  $reviewTurnBase.set({})
  $reviewScopeCwd.set(null)
  $reviewScopeSource.set('session')
  $reviewScopeTarget.set('main')
  $reviewDetectedRepos.set([])
  $reviewTurnFiles.set([])
  $reviewTurnRoots.set({})
  $reviewFallbackMode.set(false)
  $reviewDiffFromTurn.set(false)
  $connection.set({ mode: 'local' } as never)
  $currentCwd.set('/repo')
  $selectedStoredSessionId.set(null)
  $activeSessionId.set(null)
  $sessions.set([])
  $sessionTiles.set([])
  $busy.set(false)
  $sessionStates.set({})
})

afterEach(() => {
  vi.clearAllTimers()
  vi.useRealTimers()
  delete document.documentElement.dataset.hermesDesktopHost
  delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
})

describe('refreshReview', () => {
  it('is a no-op that clears state when the pane is closed', async () => {
    const review = stubReview()
    $reviewOpen.set(false)
    $reviewFiles.set([file('a.ts')])

    await refreshReview()

    expect(review.list).not.toHaveBeenCalled()
    expect($reviewFiles.get()).toEqual([])
    expect($reviewLoading.get()).toBe(false)
  })

  it('flags not-a-repo (and clears loading) when there is no bridge/cwd', async () => {
    delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
    $reviewOpen.set(true)
    $reviewLoading.set(true)

    await refreshReview()

    expect($reviewIsRepo.get()).toBe(false)
    expect($reviewLoading.get()).toBe(false)
  })

  it('populates the changed-file list from the bridge', async () => {
    stubReview({ list: vi.fn(async () => ({ files: [file('a.ts'), file('b.ts')] })) })
    $reviewOpen.set(true)

    await refreshReview()

    expect($reviewFiles.get().map(f => f.path)).toEqual(['a.ts', 'b.ts'])
    expect($reviewIsRepo.get()).toBe(true)
    expect($reviewLoading.get()).toBe(false)
  })

  it('lists changes in folders the file tree hides, because Revert all and Commit act on them too', async () => {
    const changed = ['node_modules/', 'scripts/build/desktop.mjs', 'src/a.ts', 'vendor/parser/lexer.c']
    stubReview({ list: vi.fn(async () => ({ files: changed.map(path => file(path)) })) })
    $reviewOpen.set(true)

    await refreshReview()

    expect($reviewFiles.get().map(f => f.path)).toEqual(changed)
  })

  it('lists and counts every change when opened from the changed-files card too', async () => {
    stubReview({
      list: vi.fn(async () => ({
        base: null,
        files: [file('src/a.ts'), file('build/out.ts'), file('env/', { status: '?' })],
        newFolders: 4,
        total: 2011
      }))
    })

    await openReviewForPath('src/a.ts')

    expect($reviewFiles.get().map(f => f.path)).toEqual(['src/a.ts', 'build/out.ts', 'env/'])
    expect([$reviewTotal.get(), $reviewNewFolders.get()]).toEqual([2011, 4])
  })

  it('drops a selection whose file vanished from the new list', async () => {
    stubReview({ list: vi.fn(async () => ({ files: [file('kept.ts')] })) })
    $reviewOpen.set(true)
    $reviewSelectedPath.set('gone.ts')
    $reviewDiff.set('old diff')

    await refreshReview()

    expect($reviewSelectedPath.get()).toBeNull()
    expect($reviewDiff.get()).toBeNull()
  })

  it('clears the list but keeps isRepo true when the bridge throws', async () => {
    stubReview({
      list: vi.fn(async () => {
        throw new Error('git failed')
      })
    })
    $reviewOpen.set(true)
    $reviewFiles.set([file('stale.ts')])

    await refreshReview()

    expect($reviewFiles.get()).toEqual([])
    expect($reviewIsRepo.get()).toBe(true)
    expect($reviewLoading.get()).toBe(false)
  })

  it('keeps a new repository loading when the previous request rejects during the debounce gap', async () => {
    vi.useFakeTimers()

    const repoA = deferred<{ files: HermesReviewFile[] }>()
    const repoB = deferred<{ files: HermesReviewFile[] }>()

    const review = stubReview({
      list: vi.fn((cwd: string) => (cwd === '/repo-a' ? repoA.promise : repoB.promise))
    })

    $reviewOpen.set(true)
    $currentCwd.set('/repo-a')

    const staleRefresh = refreshReview()
    expect($reviewLoading.get()).toBe(true)

    $currentCwd.set('/repo-b')
    expect($reviewLoading.get()).toBe(true)

    repoA.reject(new Error('repo A disappeared'))
    await staleRefresh

    expect($reviewLoading.get()).toBe(true)
    expect($reviewFiles.get()).toEqual([])

    await vi.advanceTimersByTimeAsync(100)
    expect(review.list).toHaveBeenLastCalledWith('/repo-b', 'uncommitted', null)

    repoB.resolve({ files: [file('b.ts')] })
    await vi.runAllTimersAsync()
    await Promise.resolve()

    expect($reviewFiles.get().map(entry => entry.path)).toEqual(['b.ts'])
    expect($reviewLoading.get()).toBe(false)
  })

  it('does not let an older list response clear a newer direct selection', async () => {
    const pendingList = deferred<{ files: HermesReviewFile[] }>()
    stubReview({ list: vi.fn(() => pendingList.promise), diff: vi.fn(async () => 'new diff') })
    $reviewOpen.set(true)

    const staleRefresh = refreshReview()
    await selectReviewFile(file('b.ts'))

    pendingList.resolve({ files: [file('a.ts')] })
    await staleRefresh

    expect($reviewSelectedPath.get()).toBe('b.ts')
    expect($reviewDiff.get()).toBe('new diff')
  })

  it('does not let an older finally clear a newer in-flight refresh spinner', async () => {
    const first = deferred<{ files: HermesReviewFile[] }>()
    const second = deferred<{ files: HermesReviewFile[] }>()
    let call = 0
    stubReview({ list: vi.fn(() => (++call === 1 ? first.promise : second.promise)) })
    $reviewOpen.set(true)

    const staleRefresh = refreshReview()
    const currentRefresh = refreshReview()

    first.reject(new Error('older request failed'))
    await staleRefresh
    expect($reviewLoading.get()).toBe(true)

    second.resolve({ files: [file('current.ts')] })
    await currentRefresh

    expect($reviewFiles.get().map(entry => entry.path)).toEqual(['current.ts'])
    expect($reviewLoading.get()).toBe(false)
  })
})

describe('$reviewMaxChurn', () => {
  it('is the largest added+removed across files', () => {
    $reviewFiles.set([file('a', { added: 3, removed: 2 }), file('b', { added: 10, removed: 1 }), file('c')])
    expect($reviewMaxChurn.get()).toBe(11)
  })

  it('is 0 for an empty list', () => {
    $reviewFiles.set([])
    expect($reviewMaxChurn.get()).toBe(0)
  })
})

describe('selectReviewFile', () => {
  it('sets the selected path and fetches its diff', async () => {
    const review = stubReview({ diff: vi.fn(async () => 'the diff') })

    await selectReviewFile(file('a.ts'))

    expect($reviewSelectedPath.get()).toBe('a.ts')
    expect($reviewDiff.get()).toBe('the diff')
    expect($reviewDiffLoading.get()).toBe(false)
    expect(review.diff).toHaveBeenCalledWith('/repo', 'a.ts', 'uncommitted', null, false)
  })

  it('fetches the diff for the selected scope and base', async () => {
    const review = stubReview({ diff: vi.fn(async () => 'd') })
    $reviewScope.set('branch')

    await selectReviewFile(file('a.ts'))
    expect(review.diff).toHaveBeenCalledWith('/repo', 'a.ts', 'branch', null, false)

    $reviewScope.set('lastTurn')
    $reviewTurnBase.set({ '/repo': 'abc123' })
    await selectReviewFile(file('a.ts'))
    expect(review.diff).toHaveBeenCalledWith('/repo', 'a.ts', 'lastTurn', 'abc123', false)
  })

  it('sets diff null when there is no bridge', async () => {
    delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop

    await selectReviewFile(file('a.ts'))

    expect($reviewSelectedPath.get()).toBe('a.ts')
    expect($reviewDiff.get()).toBeNull()
  })

  it('does not let an older same-path diff overwrite a newer selection request', async () => {
    const first = deferred<string>()
    const second = deferred<string>()
    let call = 0
    stubReview({ diff: vi.fn(() => (++call === 1 ? first.promise : second.promise)) })

    const staleSelection = selectReviewFile(file('a.ts'))
    const currentSelection = selectReviewFile(file('a.ts'))

    second.resolve('current diff')
    await currentSelection
    first.resolve('stale diff')
    await staleSelection

    expect($reviewSelectedPath.get()).toBe('a.ts')
    expect($reviewDiff.get()).toBe('current diff')
    expect($reviewDiffLoading.get()).toBe(false)
  })
})

describe('view state', () => {
  it('openReview opens the pane and kicks off a refresh', async () => {
    const review = stubReview()
    openReview()
    expect($reviewOpen.get()).toBe(true)
    expect($reviewScopeCwd.get()).toBeNull()
    // openReview fires refreshReview + refreshShipInfo without awaiting.
    await Promise.resolve()
    await Promise.resolve()
    expect(review.list).toHaveBeenCalledWith('/repo', 'uncommitted', null)
  })

  it('openReview pins the pane to a tile worktree when scoped', async () => {
    const review = stubReview({
      list: vi.fn(async () => ({ files: [file('tile.ts')] }))
    })

    openReview('/tile-worktree')
    expect($reviewOpen.get()).toBe(true)
    expect($reviewScopeCwd.get()).toBe('/tile-worktree')
    await Promise.resolve()
    await Promise.resolve()
    expect(review.list).toHaveBeenCalledWith('/tile-worktree', 'uncommitted', null)
  })

  it('revealReview re-homes the origin when the repo stays the same', () => {
    stubReview()
    openReview('/tile-worktree', 'tile:project-a')

    revealReview('/tile-worktree', 'tile:project-b')

    expect($reviewScopeTarget.get()).toBe('tile:project-b')
  })

  it('narrow toggle re-homes the origin before showing the overlay', () => {
    const originalMatchMedia = window.matchMedia

    Object.defineProperty(window, 'matchMedia', {
      configurable: true,
      value: vi.fn(() => ({ matches: true }))
    })

    try {
      stubReview()
      openReview('/project-a', 'tile:project-a')

      toggleReview('/project-b', 'tile:project-b')

      expect($reviewScopeCwd.get()).toBe('/project-b')
      expect($reviewScopeTarget.get()).toBe('tile:project-b')
    } finally {
      Object.defineProperty(window, 'matchMedia', { configurable: true, value: originalMatchMedia })
    }
  })

  it('closeReview closes the pane, clears selection, and drops scope', () => {
    stubReview()
    $reviewOpen.set(true)
    $reviewScopeCwd.set('/tile-worktree')
    $reviewSelectedPath.set('a.ts')
    $reviewDiff.set('x')

    closeReview()

    expect($reviewOpen.get()).toBe(false)
    expect($reviewScopeCwd.get()).toBeNull()
    expect($reviewScopeTarget.get()).toBe('main')
    expect($reviewSelectedPath.get()).toBeNull()
    expect($reviewDiff.get()).toBeNull()
  })

  it("⌘G with a split tile focused reviews that tile's repo and ships to its composer", async () => {
    const review = stubReview()
    $selectedStoredSessionId.set('chat-a')
    $sessions.set([{ cwd: '/repo-b', id: 'chat-b' } as never])
    $layoutTree.set(group(['workspace', 'session-tile:chat-b'], { active: 'session-tile:chat-b', id: 'review-main' }))
    noteActiveTreeGroup('review-main')

    try {
      toggleFocusedReview()
      await Promise.resolve()
      await Promise.resolve()

      expect($reviewScopeCwd.get()).toBe('/repo-b')
      expect($reviewScopeTarget.get()).toBe('tile:chat-b')
      expect(review.list).toHaveBeenCalledWith('/repo-b', 'uncommitted', null)

      // Back on the main chat, ⌘G follows the main chat again.
      closeReview()
      $layoutTree.set(group(['workspace', 'session-tile:chat-b'], { active: 'workspace', id: 'review-main' }))
      toggleFocusedReview()

      expect($reviewScopeCwd.get()).toBeNull()
      expect($reviewScopeTarget.get()).toBe('main')

      // A tile whose folder is not known yet never pairs the main chat's repo with its composer.
      closeReview()
      $sessions.set([{ id: 'chat-b' } as never])
      $layoutTree.set(group(['workspace', 'session-tile:chat-b'], { active: 'session-tile:chat-b', id: 'review-main' }))
      toggleFocusedReview()

      expect($reviewScopeCwd.get()).toBeNull()
      expect($reviewScopeTarget.get()).toBe('main')
    } finally {
      $layoutTree.set(null)
      $sessions.set([])
      $selectedStoredSessionId.set(null)
    }
  })

  it('scoped pane ignores main-pane cwd changes', async () => {
    const review = stubReview({
      list: vi.fn(async (cwd: string) => ({ files: [file(cwd === '/tile' ? 'tile.ts' : 'main.ts')] }))
    })

    openReview('/tile')
    await Promise.resolve()
    await Promise.resolve()
    review.list.mockClear()

    // Main session hops repos; the pane is still pinned to the tile.
    $currentCwd.set('/somewhere-else')
    await Promise.resolve()
    await Promise.resolve()

    expect($reviewScopeCwd.get()).toBe('/tile')
    expect(review.list).not.toHaveBeenCalled()
  })

  it('keeps openReviewForPath ownership when a debounced refresh was already pending', async () => {
    vi.useFakeTimers()
    const directList = deferred<{ files: HermesReviewFile[] }>()
    const review = stubReview({ list: vi.fn(() => directList.promise), diff: vi.fn(async () => 'target diff') })
    $reviewOpen.set(true)

    // A repository move arms the debounce before the direct file-open intent.
    $currentCwd.set('/repo-next')
    const openTarget = openReviewForPath('/repo-next/target.ts', '/repo-next', 'tile:project-b')

    expect(review.list).toHaveBeenCalledTimes(1)
    expect($reviewScopeTarget.get()).toBe('tile:project-b')
    await vi.advanceTimersByTimeAsync(100)

    directList.resolve({ files: [file('target.ts')] })
    await openTarget

    expect(review.list).toHaveBeenCalledTimes(1)
    expect($reviewSelectedPath.get()).toBe('target.ts')
    expect($reviewDiff.get()).toBe('target diff')
  })
})

describe('mutations', () => {
  it('stageReviewFile forwards the path and re-syncs', async () => {
    const review = stubReview()
    $reviewOpen.set(true) // afterMutation's refreshReview only lists when the pane is open
    await stageReviewFile('a.ts')
    expect(review.stage).toHaveBeenCalledWith('/repo', 'a.ts')
    expect(review.list).toHaveBeenCalled()
  })
})

describe('revert confirm dialog', () => {
  it('requestRevert(null) encodes the "revert all" target distinctly from closed', () => {
    requestRevert(null)
    expect($reviewRevertTarget.get()).toEqual({ path: null })
  })

  it('confirmRevert closes the dialog then performs the revert', async () => {
    const review = stubReview()
    requestRevert('a.ts')

    await confirmRevert()

    expect($reviewRevertTarget.get()).toBeUndefined()
    expect(review.revert).toHaveBeenCalledWith('/repo', 'a.ts')
  })

  it('confirmRevert is a no-op when nothing is pending', async () => {
    const review = stubReview()
    $reviewRevertTarget.set(undefined)

    await confirmRevert()

    expect(review.revert).not.toHaveBeenCalled()
  })
})

describe('ship flow', () => {
  it('commitChanges commits the trimmed message and toggles the busy flag', async () => {
    const review = stubReview()
    const seen: boolean[] = []
    const unsub = $reviewShipBusy.subscribe(v => seen.push(v))

    await commitChanges('  a message  ', { push: true })

    expect(review.commit).toHaveBeenCalledWith('/repo', 'a message', true)
    expect(seen).toContain(true)
    expect($reviewShipBusy.get()).toBe(false)
    unsub()
  })

  it('commitChanges bails on a blank message', async () => {
    const review = stubReview()
    await commitChanges('   ')
    expect(review.commit).not.toHaveBeenCalled()
  })

  it('createOrOpenPr opens the existing PR without creating a new one', async () => {
    const review = stubReview()
    $reviewShipInfo.set({ ghReady: true, pr: { url: 'https://example.com/pr/9' } } as HermesReviewShipInfo)

    await createOrOpenPr()

    expect(review.createPr).not.toHaveBeenCalled()
    expect(
      (window.hermesDesktop as unknown as { openExternal: ReturnType<typeof vi.fn> }).openExternal
    ).toHaveBeenCalledWith('https://example.com/pr/9')
  })

  it('createOrOpenPr creates a PR when none exists, then opens it', async () => {
    const review = stubReview({ createPr: vi.fn(async () => ({ url: 'https://example.com/pr/new' })) })
    $reviewShipInfo.set({ ghReady: true, pr: null })

    await createOrOpenPr()

    expect(review.createPr).toHaveBeenCalledWith('/repo')
    expect(
      (window.hermesDesktop as unknown as { openExternal: ReturnType<typeof vi.fn> }).openExternal
    ).toHaveBeenCalledWith('https://example.com/pr/new')
  })
})

describe('refreshShipInfo', () => {
  it('rereads the Branch list and open diff once the pull request names its base; an older gateway names none', async () => {
    const pr = { number: 7, state: 'OPEN', url: 'https://example.com/pr/7' }
    const compare = 'release...feature'

    const review = stubReview({
      diff: vi.fn(async (_cwd, _path, _scope, base) => (base ? 'since release' : 'since main')),
      list: vi.fn(async (_cwd, _scope, base) => ({ base: base ? 'r1' : 'm1', files: [file('a.ts')] })),
      shipInfo: vi.fn(async () => ({ ghReady: true, pr }))
    })

    $reviewScope.set('branch')
    $reviewSelectedPath.set('a.ts')
    $reviewOpen.set(true)
    await refreshReview()
    await refreshShipInfo()
    await vi.waitFor(() => expect($reviewDiff.get()).toBe('since main'))
    review.list.mockClear()
    await refreshShipInfo()
    expect(review.list).not.toHaveBeenCalled()

    review.shipInfo.mockResolvedValue({ ghReady: true, pr: { ...pr, compare } })
    await refreshShipInfo()
    await vi.waitFor(() => expect($reviewDiff.get()).toBe('since release'))
    expect(review.list.mock.calls).toEqual([['/repo', 'branch', compare]])

    // Another branch checked out: the backend sets that pull request's base aside, and the open diff follows the list.
    review.list.mockResolvedValue({ base: 'm1', files: [file('a.ts')] })
    review.diff.mockResolvedValue('since main')
    await refreshReview()
    await vi.waitFor(() => expect($reviewDiff.get()).toBe('since main'))
  })

  it('resets ship info when there is no bridge', async () => {
    delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
    $reviewShipInfo.set({ ghReady: true, pr: { url: 'x' } } as HermesReviewShipInfo)

    await refreshShipInfo()

    expect($reviewShipInfo.get()).toEqual({ ghReady: false, pr: null })
  })

  it('resets ship info when the bridge throws', async () => {
    stubReview({
      shipInfo: vi.fn(async () => {
        throw new Error('gh missing')
      })
    })
    $reviewShipInfo.set({ ghReady: true, pr: { url: 'x' } } as HermesReviewShipInfo)

    await refreshShipInfo()

    expect($reviewShipInfo.get()).toEqual({ ghReady: false, pr: null })
  })
})

describe('generateCommitMessage', () => {
  it('returns a one-shot message from the working-tree diff', async () => {
    stubReview()

    const msg = await generateCommitMessage('avoid this')

    expect(msg).toBe('generated message')
    expect(requestOneShot).toHaveBeenCalledWith(
      expect.objectContaining({
        template: 'commit_message',
        variables: expect.objectContaining({ avoid: 'avoid this', diff: 'd', recent_commits: 'r' })
      })
    )
    expect($reviewCommitMsgBusy.get()).toBe(false)
  })

  it('returns empty (no model call) when the diff is blank', async () => {
    stubReview({ commitContext: vi.fn(async () => ({ diff: '   ', recent: '' })) })

    const msg = await generateCommitMessage()

    expect(msg).toBe('')
    expect(requestOneShot).not.toHaveBeenCalled()
  })

  it('returns empty when the bridge lacks commitContext', async () => {
    const review = stubReview()
    delete review.commitContext

    const msg = await generateCommitMessage()

    expect(msg).toBe('')
  })
})

describe('$reviewTurnBase', () => {
  it('caps tracked baselines at MAX_TURN_BASES, evicting the least-recently captured', async () => {
    stubReview({ revParse: vi.fn(async (cwd: string) => `sha-${cwd}`) })

    // Start with the map already full of older baselines.
    $reviewTurnBase.set(Object.fromEntries(Array.from({ length: 8 }, (_, i) => [`/old-${i}`, `sha-${i}`])))

    // A fresh turn in a ninth repo must evict the oldest (/old-0), not grow.
    $sessionStates.set({ rt_cap: sessionState(true, '/new-repo') })

    await new Promise(resolve => setTimeout(resolve, 0))

    const bases = $reviewTurnBase.get()
    expect(Object.keys(bases)).toHaveLength(8)
    expect(bases['/new-repo']).toBe('sha-/new-repo')
    expect(bases['/old-0']).toBeUndefined()
    expect(bases['/old-7']).toBeDefined()

    // Re-capturing an existing cwd refreshes it without growing the map.
    $sessionStates.set({ rt_recapture: sessionState(true, '/old-1') })

    await new Promise(resolve => setTimeout(resolve, 0))

    expect($reviewTurnBase.get()['/old-1']).toBe('sha-/old-1')
    expect(Object.keys($reviewTurnBase.get())).toHaveLength(8)
  })
})

// Minimal session state: the baseline capture only reads `busy` and `cwd`.
const sessionState = (busy: boolean, cwd = '/repo'): ClientSessionState => ({ busy, cwd }) as ClientSessionState

describe('turn baseline capture', () => {
  it('keys baselines by cwd so background / tile worktrees get their own', async () => {
    stubReview({ revParse: vi.fn(async (cwd: string) => (cwd === '/tile' ? 'tile-sha' : 'main-sha')) })

    $sessionStates.set({ rt_main: sessionState(true, '/repo'), rt_tile: sessionState(true, '/tile') })

    await new Promise(resolve => setTimeout(resolve, 0))
    expect($reviewTurnBase.get()).toEqual({ '/repo': 'main-sha', '/tile': 'tile-sha' })
  })

  it('leaves the baseline empty when there is no git bridge', async () => {
    delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop

    $sessionStates.set({ rt_nobridge: sessionState(true, '/repo') })

    await new Promise(resolve => setTimeout(resolve, 0))
    expect($reviewTurnBase.get()).toEqual({})
  })

  it('also keys the baseline by git root when the turn started below it', async () => {
    stubReview({ revParse: vi.fn(async () => 'turn-sha') })
    ;(window as unknown as { hermesDesktop: Record<string, unknown> }).hermesDesktop.gitRoot = vi.fn(
      async () => '/repo'
    )

    $sessionStates.set({ rt_sub: sessionState(true, '/repo/pkg') })

    await vi.waitFor(() => expect($reviewTurnBase.get()).toEqual({ '/repo/pkg': 'turn-sha', '/repo': 'turn-sha' }))
  })

  it('publishes the cwd baseline before the root lookup and never lets an older root alias win', async () => {
    const pkgRoot = deferred<null | string>()
    stubReview({ revParse: vi.fn(async (cwd: string) => (cwd === '/repo/pkg' ? 'older-sha' : 'newer-sha')) })
    ;(window as unknown as { hermesDesktop: Record<string, unknown> }).hermesDesktop.gitRoot = vi.fn(
      async (p: string) => (p === '/repo/pkg' ? pkgRoot.promise : '/repo')
    )

    // A turn starts in /repo/pkg; its root lookup is slow.
    $sessionStates.set({ rt_pkg: sessionState(true, '/repo/pkg') })
    await vi.waitFor(() => expect($reviewTurnBase.get()['/repo/pkg']).toBe('older-sha'))

    // A newer turn starts at the root and captures first.
    $sessionStates.set({ rt_pkg: sessionState(true, '/repo/pkg'), rt_root: sessionState(true, '/repo') })
    await vi.waitFor(() => expect($reviewTurnBase.get()['/repo']).toBe('newer-sha'))

    pkgRoot.resolve('/repo')
    await new Promise(resolve => setTimeout(resolve, 0))

    expect($reviewTurnBase.get()['/repo']).toBe('newer-sha')
  })
})

describe('mutation gating', () => {
  it('skips stage/unstage/revert when the scope is not uncommitted', async () => {
    const review = stubReview()
    $reviewScope.set('branch')

    await stageReviewFile('a.ts')
    await unstageReviewFile('a.ts')
    await revertReviewFile('a.ts')

    expect(review.stage).not.toHaveBeenCalled()
    expect(review.unstage).not.toHaveBeenCalled()
    expect(review.revert).not.toHaveBeenCalled()
  })

  it('still mutates under the default uncommitted scope', async () => {
    const review = stubReview()

    await stageReviewFile('a.ts')

    expect(review.stage).toHaveBeenCalledWith('/repo', 'a.ts')
  })

  it('blocks mutations and revert confirm in turn-diff fallback mode', async () => {
    const review = stubReview()
    $reviewScope.set('uncommitted')
    $reviewFallbackMode.set(true)

    await stageReviewFile('a.ts')
    await unstageReviewFile('a.ts')
    await revertReviewFile('a.ts')
    requestRevert('a.ts')

    expect(review.stage).not.toHaveBeenCalled()
    expect(review.unstage).not.toHaveBeenCalled()
    expect(review.revert).not.toHaveBeenCalled()
    expect($reviewRevertTarget.get()).toBeUndefined()
  })
})

describe('non-repo detection, repo resolution, smart scope fallback, and turn diffs', () => {
  const turnFile = (path: string, diff = '@@ -1 +1 @@\n-old\n+new') => ({
    added: 1,
    diffs: [diff],
    diskPath: path,
    name: path.split('/').pop() ?? path,
    path,
    removed: 1
  })

  it('sets $reviewIsRepo false when desktopGitRoot reports cwd is not a git repo', async () => {
    stubReview({ list: vi.fn(async () => ({ base: null, files: [] })) })
    ;(window as unknown as { hermesDesktop: Record<string, unknown> }).hermesDesktop.gitRoot = vi.fn(async () => null)

    $currentCwd.set('/home/user')
    $reviewOpen.set(true)

    await refreshReview()

    expect($reviewIsRepo.get()).toBe(false)
    expect($reviewFiles.get()).toEqual([])
    expect($reviewLoading.get()).toBe(false)
  })

  it('re-homes Review from Repo A to Repo B without corrupting Repo A and resets on session change', async () => {
    const review = stubReview({
      diff: vi.fn(async (cwd: string, p: string) => `diff:${cwd}:${p}`),
      list: vi.fn(async (cwd: string) => ({
        base: null,
        files: cwd === '/repo-b' ? [file('src/b.ts')] : [file('src/a.ts')]
      }))
    })
    ;(window as unknown as { hermesDesktop: Record<string, unknown> }).hermesDesktop.gitRoot = vi.fn(
      async (p: string) => (p.startsWith('/repo-b') ? '/repo-b' : '/repo-a')
    )

    $currentCwd.set('/repo-a')
    $selectedStoredSessionId.set('session-1')
    openReview()
    await refreshReview()
    await selectReviewFile(file('src/a.ts'))

    expect($reviewDiff.get()).toBe('diff:/repo-a:src/a.ts')

    await openReviewForPath('/repo-b/src/b.ts', null, 'main', {
      baseCwd: '/repo-a',
      turnFiles: [turnFile('/repo-b/src/b.ts')]
    })

    expect($currentCwd.get()).toBe('/repo-a')
    expect($reviewScopeCwd.get()).toBe('/repo-b')
    expect($reviewScopeSource.get()).toBe('turn')
    expect($reviewSelectedPath.get()).toBe('src/b.ts')
    expect($reviewDiff.get()).toBe('diff:/repo-b:src/b.ts')

    // Switching sessions clears the turn-pinned repo so the new session isn't stuck on Repo B.
    $selectedStoredSessionId.set('session-2')

    expect($reviewScopeCwd.get()).toBeNull()
    expect($reviewScopeSource.get()).toBe('session')
    expect($reviewDetectedRepos.get()).toEqual([])
    expect(review.list).toHaveBeenCalledWith('/repo-b', 'uncommitted', null)
  })

  it('keeps the open diff when switching to another chat in the same repo', async () => {
    stubReview({
      diff: vi.fn(async (cwd: string, p: string) => `diff:${cwd}:${p}`),
      list: vi.fn(async () => ({ base: null, files: [file('a.ts')] }))
    })
    $selectedStoredSessionId.set('session-1')
    openReview()
    await refreshReview()
    await selectReviewFile(file('a.ts'))

    $selectedStoredSessionId.set('session-2')
    await new Promise(resolve => setTimeout(resolve, 150))

    expect($reviewSelectedPath.get()).toBe('a.ts')
    expect($reviewDiff.get()).toBe('diff:/repo:a.ts')
  })

  it('keeps a turn-pinned repo when the same chat rebinds to a resumed runtime', async () => {
    stubReview({
      diff: vi.fn(async (cwd: string, p: string) => `diff:${cwd}:${p}`),
      list: vi.fn(async (cwd: string) => ({ base: null, files: cwd === '/repo-b' ? [file('src/b.ts')] : [] }))
    })
    ;(window as unknown as { hermesDesktop: Record<string, unknown> }).hermesDesktop.gitRoot = vi.fn(
      async (p: string) => (p.startsWith('/repo-b') ? '/repo-b' : null)
    )
    $currentCwd.set('/home/user')
    $selectedStoredSessionId.set('session-1')
    $activeSessionId.set('rt-1')

    await openReviewForPath('/repo-b/src/b.ts', null, 'main', {
      baseCwd: '/home/user',
      turnFiles: [turnFile('/repo-b/src/b.ts')]
    })

    // A resumed or recovered runtime rebinds the same stored chat.
    $activeSessionId.set('rt-1b')

    expect($reviewScopeCwd.get()).toBe('/repo-b')
    expect($reviewSelectedPath.get()).toBe('src/b.ts')
  })

  it('drops a session-scoped turn-diff fallback when switching chats', async () => {
    stubReview({ list: vi.fn(async () => ({ base: null, files: [] })) })
    ;(window as unknown as { hermesDesktop: Record<string, unknown> }).hermesDesktop.gitRoot = vi.fn(async () => null)
    $currentCwd.set('/home/user')
    $selectedStoredSessionId.set('session-1')

    await openReviewForPath('/home/user/.hermes/config.yaml', null, 'main', {
      baseCwd: '/home/user',
      turnFiles: [turnFile('/home/user/.hermes/config.yaml')]
    })

    expect($reviewFallbackMode.get()).toBe(true)

    $selectedStoredSessionId.set('session-2')
    await new Promise(resolve => setTimeout(resolve, 150))

    expect($reviewFallbackMode.get()).toBe(false)
    expect($reviewFiles.get()).toEqual([])
    expect($reviewSelectedPath.get()).toBeNull()
  })

  it('keeps the open diff when the chat switches during an ordinary refresh', async () => {
    const pendingList = deferred<{ base: null; files: HermesReviewFile[] }>()
    const list = vi.fn(async () => ({ base: null, files: [file('a.ts')] }))
    stubReview({ diff: vi.fn(async (cwd: string, p: string) => `diff:${cwd}:${p}`), list })
    $selectedStoredSessionId.set('session-1')
    openReview()
    await refreshReview()
    await selectReviewFile(file('a.ts'))

    list.mockImplementationOnce(() => pendingList.promise)
    const refreshing = refreshReview()

    $selectedStoredSessionId.set('session-2')
    pendingList.resolve({ base: null, files: [file('a.ts')] })
    await refreshing
    await new Promise(resolve => setTimeout(resolve, 150))

    expect($reviewSelectedPath.get()).toBe('a.ts')
    expect($reviewDiff.get()).toBe('diff:/repo:a.ts')
  })

  it('settles a card open whose repo discovery spans a chat switch', async () => {
    const root = deferred<null | string>()
    stubReview({ list: vi.fn(async () => ({ base: null, files: [file('a.ts')] })) })
    ;(window as unknown as { hermesDesktop: Record<string, unknown> }).hermesDesktop.gitRoot = vi.fn(() => root.promise)
    $selectedStoredSessionId.set('session-1')

    const pending = openReviewForPath('/repo/a.ts', null, 'main', {
      baseCwd: '/repo',
      turnFiles: [turnFile('/repo/a.ts')]
    })

    $selectedStoredSessionId.set('session-2')
    root.resolve('/repo')
    await pending
    await new Promise(resolve => setTimeout(resolve, 150))

    expect($reviewLoading.get()).toBe(false)
    expect($reviewFiles.get().map(f => f.path)).toEqual(['a.ts'])
  })

  it('does not install the previous chat turn diff from a card open still listing', async () => {
    const firstList = deferred<{ base: null; files: HermesReviewFile[] }>()
    const list = vi
      .fn()
      .mockImplementationOnce(() => firstList.promise)
      .mockImplementation(async () => ({ base: null, files: [] }))
    stubReview({ list })
    ;(window as unknown as { hermesDesktop: Record<string, unknown> }).hermesDesktop.gitRoot = vi.fn(
      async () => '/repo'
    )
    $selectedStoredSessionId.set('session-1')

    const pending = openReviewForPath('/repo/x.ts', null, 'main', {
      baseCwd: '/repo',
      turnFiles: [turnFile('/repo/x.ts')]
    })

    await vi.waitFor(() => expect(list).toHaveBeenCalledTimes(1))
    $selectedStoredSessionId.set('session-2')
    firstList.resolve({ base: null, files: [] })
    await pending
    await new Promise(resolve => setTimeout(resolve, 150))

    expect($reviewFallbackMode.get()).toBe(false)
    expect($reviewDiffFromTurn.get()).toBe(false)
  })

  it('keeps a finished card open when only a superseded one is still probing', async () => {
    const slowRoot = deferred<null | string>()
    stubReview({
      diff: vi.fn(async (cwd: string, p: string) => `diff:${cwd}:${p}`),
      list: vi.fn(async (cwd: string) => ({ base: null, files: cwd === '/repo' ? [file('a.ts')] : [] }))
    })
    ;(window as unknown as { hermesDesktop: Record<string, unknown> }).hermesDesktop.gitRoot = vi.fn(
      async (p: string) => (p.startsWith('/repo-b') ? slowRoot.promise : '/repo')
    )
    $selectedStoredSessionId.set('session-1')

    const first = openReviewForPath('/repo-b/b.ts', null, 'main', {
      baseCwd: '/repo',
      turnFiles: [turnFile('/repo-b/b.ts')]
    })

    await openReviewForPath('/repo/a.ts', null, 'main', { baseCwd: '/repo', turnFiles: [turnFile('/repo/a.ts')] })

    expect($reviewDiff.get()).toBe('diff:/repo:a.ts')

    $selectedStoredSessionId.set('session-2')
    await new Promise(resolve => setTimeout(resolve, 150))

    expect($reviewSelectedPath.get()).toBe('a.ts')
    expect($reviewDiff.get()).toBe('diff:/repo:a.ts')

    slowRoot.resolve('/repo-b')
    await first
  })

  it('auto-falls back from uncommitted to lastTurn when edits were committed and baseline exists', async () => {
    const review = stubReview({
      diff: vi.fn(async (_cwd: string, _p: string, scope: string) => `diff-${scope}`),
      list: vi.fn(async (_cwd: string, scope: string) => ({
        base: scope === 'lastTurn' ? 'base-sha' : null,
        files: scope === 'lastTurn' ? [file('src/committed.ts')] : []
      }))
    })
    ;(window as unknown as { hermesDesktop: Record<string, unknown> }).hermesDesktop.gitRoot = vi.fn(
      async () => '/repo'
    )

    $reviewTurnBase.set({ '/repo': 'base-sha' })

    await openReviewForPath('/repo/src/committed.ts', null, 'main', {
      baseCwd: '/repo',
      turnFiles: [turnFile('/repo/src/committed.ts')]
    })

    expect($reviewScope.get()).toBe('lastTurn')
    expect($reviewSelectedPath.get()).toBe('src/committed.ts')
    expect($reviewDiff.get()).toBe('diff-lastTurn')
    expect(review.list).toHaveBeenCalledWith('/repo', 'uncommitted', null)
    expect(review.list).toHaveBeenCalledWith('/repo', 'lastTurn', 'base-sha')
  })

  it('does not stop the scope probe on a same-named file elsewhere in the repo', async () => {
    stubReview({
      diff: vi.fn(async (_cwd: string, p: string, scope: string) => `diff-${scope}:${p}`),
      list: vi.fn(async (_cwd: string, scope: string) => ({
        base: null,
        files: scope === 'uncommitted' ? [file('a.ts')] : scope === 'branch' ? [file('src/a.ts')] : []
      }))
    })
    ;(window as unknown as { hermesDesktop: Record<string, unknown> }).hermesDesktop.gitRoot = vi.fn(
      async () => '/repo'
    )

    await openReviewForPath('/repo/src/a.ts', null, 'main', {
      baseCwd: '/repo',
      turnFiles: [turnFile('/repo/src/a.ts')]
    })

    expect($reviewScope.get()).toBe('branch')
    expect($reviewSelectedPath.get()).toBe('src/a.ts')
    expect($reviewDiff.get()).toBe('diff-branch:src/a.ts')
  })

  it('matches a dotted absolute tool path exactly', async () => {
    stubReview({ list: vi.fn(async () => ({ base: null, files: [file('a.ts'), file('src/a.ts')] })) })
    ;(window as unknown as { hermesDesktop: Record<string, unknown> }).hermesDesktop.gitRoot = vi.fn(
      async () => '/repo'
    )

    for (const dotted of ['/repo/./src/a.ts', '/repo/src/./a.ts', '/repo/lib/../src/a.ts']) {
      await openReviewForPath(dotted, null, 'main', { baseCwd: '/repo', turnFiles: [turnFile(dotted)] })

      expect($reviewScope.get()).toBe('uncommitted')
      expect($reviewSelectedPath.get()).toBe('src/a.ts')
    }
  })

  it('selects the clicked captured row when its tool path is dotted', async () => {
    stubReview({ list: vi.fn(async () => ({ base: null, files: [] })) })
    ;(window as unknown as { hermesDesktop: Record<string, unknown> }).hermesDesktop.gitRoot = vi.fn(
      async () => '/repo'
    )

    await openReviewForPath('/repo/src/./a.ts', null, 'main', {
      baseCwd: '/repo',
      turnFiles: [turnFile('/repo/x.ts', '@@ -1 +1 @@\n-x\n+y'), turnFile('/repo/src/./a.ts', '@@ -1 +1 @@\n-a\n+b')]
    })

    expect($reviewFallbackMode.get()).toBe(true)
    expect($reviewDiff.get()).toBe('@@ -1 +1 @@\n-a\n+b')

    // Two captured spellings of one file are two rows: each click shows its own diff.
    const spellings = [
      turnFile('/repo/src/./a.ts', '@@ -1 +1 @@\n-a\n+b'),
      turnFile('/repo/src/a.ts', '@@ -1 +1 @@\n-b\n+c')
    ]

    await openReviewForPath('/repo/src/a.ts', null, 'main', { baseCwd: '/repo', turnFiles: spellings })

    expect($reviewDiff.get()).toBe('@@ -1 +1 @@\n-b\n+c')
  })

  it('auto-falls back to branch when uncommitted is clean and no lastTurn baseline exists', async () => {
    const worktree = '/home/user/worktrees/committed-branch'
    const review = stubReview({
      diff: vi.fn(async (_cwd: string, _p: string, scope: string) => `diff-${scope}`),
      list: vi.fn(async (_cwd: string, scope: string) => ({
        base: scope === 'branch' ? 'merge-base' : null,
        files: scope === 'branch' ? [file('src/feature.ts')] : []
      }))
    })
    ;(window as unknown as { hermesDesktop: Record<string, unknown> }).hermesDesktop.gitRoot = vi.fn(
      async (p: string) => (p.startsWith(worktree) ? worktree : null)
    )

    $currentCwd.set('/home/user')

    await openReviewForPath(`${worktree}/src/feature.ts`, null, 'main', {
      baseCwd: '/home/user',
      turnFiles: [turnFile(`${worktree}/src/feature.ts`)]
    })

    expect($reviewScopeCwd.get()).toBe(worktree)
    expect($reviewScope.get()).toBe('branch')
    expect($reviewSelectedPath.get()).toBe('src/feature.ts')
    expect($reviewDiff.get()).toBe('diff-branch')
    expect(review.list).toHaveBeenCalledWith(worktree, 'uncommitted', null)
    expect(review.list).toHaveBeenCalledWith(worktree, 'branch', null)
  })

  it('puts the chosen scope back on close after the automatic scope fallback', async () => {
    stubReview({
      diff: vi.fn(async (_cwd: string, _p: string, scope: string) => `diff-${scope}`),
      list: vi.fn(async (_cwd: string, scope: string) => ({
        base: scope === 'branch' ? 'merge-base' : null,
        files: scope === 'branch' ? [file('src/feature.ts')] : []
      }))
    })
    ;(window as unknown as { hermesDesktop: Record<string, unknown> }).hermesDesktop.gitRoot = vi.fn(
      async () => '/repo'
    )

    await openReviewForPath('/repo/src/feature.ts', null, 'main', {
      baseCwd: '/repo',
      turnFiles: [turnFile('/repo/src/feature.ts')]
    })

    expect($reviewScope.get()).toBe('branch')

    closeReview()

    expect($reviewScope.get()).toBe('uncommitted')

    await openReviewForPath('/repo/src/feature.ts', null, 'main', {
      baseCwd: '/repo',
      turnFiles: [turnFile('/repo/src/feature.ts')]
    })
    // An explicit tab choice after the fallback is the user's, so it stays.
    selectReviewScope('lastTurn')
    closeReview()

    expect($reviewScope.get()).toBe('lastTurn')
  })

  it('drops the previous scope diff when the fallback lands on another scope', async () => {
    let committed = false
    stubReview({
      diff: vi.fn(async (_cwd: string, _p: string, scope: string) => `diff-${scope}`),
      list: vi.fn(async (_cwd: string, scope: string) => ({
        base: null,
        files: (scope === 'uncommitted') !== committed ? [file('src/a.ts')] : []
      }))
    })
    ;(window as unknown as { hermesDesktop: Record<string, unknown> }).hermesDesktop.gitRoot = vi.fn(
      async () => '/repo'
    )

    openReview()
    await refreshReview()
    await selectReviewFile(file('src/a.ts'))

    expect($reviewDiff.get()).toBe('diff-uncommitted')

    // The agent commits; the card's Review button probes past the now-clean uncommitted scope.
    committed = true
    revealReview(null, 'main', { baseCwd: '/repo', turnFiles: [turnFile('/repo/src/a.ts')] })
    await vi.waitFor(() => expect($reviewScope.get()).toBe('branch'))

    expect($reviewDiff.get()).not.toBe('diff-uncommitted')
  })

  it('falls back to read-only turn diff when git has no diff across all three scopes', async () => {
    const captured = '--- a/src/merged.ts\n+++ b/src/merged.ts\n@@ -1 +1 @@\n-old\n+merged'
    stubReview({
      diff: vi.fn(async () => ''),
      list: vi.fn(async () => ({ base: null, files: [] }))
    })
    ;(window as unknown as { hermesDesktop: Record<string, unknown> }).hermesDesktop.gitRoot = vi.fn(
      async () => '/repo'
    )

    await openReviewForPath('/repo/src/merged.ts', null, 'main', {
      baseCwd: '/repo',
      turnFiles: [turnFile('/repo/src/merged.ts', captured)]
    })

    expect($reviewIsRepo.get()).toBe(true)
    expect($reviewFallbackMode.get()).toBe(true)
    expect($reviewDiffFromTurn.get()).toBe(true)
    expect($reviewSelectedPath.get()).toBe('src/merged.ts')
    expect($reviewDiff.get()).toBe(captured)

    // Switching manually to Last turn when no git baseline exists still surfaces the captured turn diff.
    selectReviewScope('lastTurn')
    await new Promise(resolve => setTimeout(resolve, 0))

    expect($reviewFallbackMode.get()).toBe(true)
    expect($reviewFiles.get().map(f => f.path)).toEqual(['src/merged.ts'])
  })

  it('reads the lastTurn baseline of a turn that started below the repo root', async () => {
    const review = stubReview({
      revParse: vi.fn(async () => 'turn-sha'),
      diff: vi.fn(async (_cwd: string, p: string, scope: string) => `diff-${scope}:${p}`),
      list: vi.fn(async (_cwd: string, scope: string, baseRef: null | string) => ({
        base: baseRef,
        files: scope === 'lastTurn' && baseRef === 'turn-sha' ? [file('pkg/x.ts')] : []
      }))
    })
    ;(window as unknown as { hermesDesktop: Record<string, unknown> }).hermesDesktop.gitRoot = vi.fn(
      async () => '/repo'
    )
    $currentCwd.set('/repo/pkg')
    $sessionStates.set({ rt_sub: { busy: true, cwd: '/repo/pkg' } as ClientSessionState })
    await vi.waitFor(() => expect($reviewTurnBase.get()['/repo/pkg']).toBe('turn-sha'))
    await new Promise(resolve => setTimeout(resolve, 0))

    await openReviewForPath('/repo/pkg/x.ts', null, 'main', {
      baseCwd: '/repo/pkg',
      turnFiles: [turnFile('/repo/pkg/x.ts')]
    })

    expect(review.list).toHaveBeenCalledWith('/repo', 'lastTurn', 'turn-sha')
    expect($reviewScope.get()).toBe('lastTurn')
    expect($reviewDiff.get()).toBe('diff-lastTurn:pkg/x.ts')
  })

  it('switches between multiple detected repos and resets cleanly to session folder', async () => {
    stubReview({
      diff: vi.fn(async (cwd: string, p: string) => `diff:${cwd}:${p}`),
      list: vi.fn(async (cwd: string) => ({
        base: null,
        files: cwd === '/repo-a' ? [file('a.ts')] : cwd === '/repo-b' ? [file('b.ts')] : []
      }))
    })
    ;(window as unknown as { hermesDesktop: Record<string, unknown> }).hermesDesktop.gitRoot = vi.fn(
      async (p: string) => (p.startsWith('/repo-a') ? '/repo-a' : p.startsWith('/repo-b') ? '/repo-b' : null)
    )

    $currentCwd.set('/home/user')
    revealReview(null, 'main', {
      baseCwd: '/home/user',
      turnFiles: [turnFile('/repo-a/a.ts'), turnFile('/repo-b/b.ts')]
    })

    await new Promise(resolve => setTimeout(resolve, 0))

    expect($reviewDetectedRepos.get()).toEqual(['/repo-a', '/repo-b'])
    expect($reviewScopeCwd.get()).toBe('/repo-a')
    expect($reviewFiles.get().map(f => f.path)).toEqual(['a.ts'])

    await switchReviewRepo('/repo-b')

    expect($reviewScopeCwd.get()).toBe('/repo-b')
    expect($reviewFiles.get().map(f => f.path)).toEqual(['b.ts'])

    resetReviewScopeToSession()
    await new Promise(resolve => setTimeout(resolve, 0))

    expect($reviewScopeCwd.get()).toBeNull()
    expect($reviewIsRepo.get()).toBe(false)
  })

  it('hands the main composer back when returning to the chat folder from a tile pin', async () => {
    stubReview({ list: vi.fn(async () => ({ base: null, files: [] })) })
    openReview('/tile-worktree', 'tile:1')
    $reviewDetectedRepos.set(['/tile-worktree', '/other'])
    $reviewTurnRoots.set({ '/other/a.ts': '/other' })

    resetReviewScopeToSession()

    expect($reviewDetectedRepos.get()).toEqual([])
    expect($reviewTurnRoots.get()).toEqual({})

    expect($reviewScopeCwd.get()).toBeNull()
    expect($reviewScopeTarget.get()).toBe('main')
  })

  it('works over the remote/Webapp REST gateway without Electron-only gitRoot IPC', async () => {
    const worktree = '/srv/worktrees/webapp-branch'
    const api = vi.fn(async (req: { path: string }) => {
      if (req.path.startsWith('/api/fs/git-root?')) {
        return { root: req.path.includes('webapp-branch') ? worktree : null }
      }

      if (req.path.startsWith('/api/git/review/list?')) {
        return { base: null, files: [file('src/web.ts')] }
      }

      if (req.path.startsWith('/api/git/review/diff?')) {
        return { diff: '@@ -1 +1 @@\n-before\n+after' }
      }

      if (req.path.startsWith('/api/git/review/ship-info?')) {
        return { ghReady: false, pr: null }
      }

      return {}
    })

    document.documentElement.dataset.hermesDesktopHost = 'browser'
    $connection.set({ mode: 'remote', profile: 'remote-box' } as never)
    ;(window as unknown as { hermesDesktop?: unknown }).hermesDesktop = { api }
    $currentCwd.set('/home/user')

    await openReviewForPath(`${worktree}/src/web.ts`, null, 'main', {
      baseCwd: '/home/user',
      turnFiles: [turnFile(`${worktree}/src/web.ts`)]
    })

    expect($reviewScopeCwd.get()).toBe(worktree)
    expect($reviewSelectedPath.get()).toBe('src/web.ts')
    expect($reviewDiff.get()).toBe('@@ -1 +1 @@\n-before\n+after')
    expect(api).toHaveBeenCalledWith(
      expect.objectContaining({ path: expect.stringContaining('/api/fs/git-root?path=') })
    )
    expect(api).toHaveBeenCalledWith(
      expect.objectContaining({ path: expect.stringContaining('/api/git/review/list?') })
    )
    expect(api).toHaveBeenCalledWith(
      expect.objectContaining({ path: expect.stringContaining('/api/git/review/diff?') })
    )
  })

  it('preserves tile-pinned review when primary session switches', async () => {
    stubReview({
      list: vi.fn(async () => ({ base: null, files: [file('tile.ts')] }))
    })
    $selectedStoredSessionId.set('primary-1')
    openReview('/tile-worktree', 'tile:1')
    await new Promise(resolve => setTimeout(resolve, 0))

    $selectedStoredSessionId.set('primary-2')
    $activeSessionId.set('rt-2')

    expect($reviewScopeCwd.get()).toBe('/tile-worktree')
    expect($reviewScopeSource.get()).toBe('tile')
    expect($reviewScopeTarget.get()).toBe('tile:1')
  })

  it('drops the previous repo rows and diff as soon as the pane re-homes', async () => {
    stubReview({
      diff: vi.fn(async (cwd: string, p: string) => `diff:${cwd}:${p}`),
      list: vi.fn(async () => ({ base: null, files: [file('src/app.ts')] }))
    })
    openReview()
    await refreshReview()
    await selectReviewFile(file('src/app.ts'))

    // A tile opens the already-open pane on its worktree, which changed the same path.
    openReview('/repo-b', 'tile:1')

    expect($reviewFiles.get()).toEqual([])

    await new Promise(resolve => setTimeout(resolve, 0))

    expect($reviewFiles.get().map(f => f.path)).toEqual(['src/app.ts'])
    expect($reviewDiff.get()).not.toBe('diff:/repo:src/app.ts')

    // Stage all / revert all act on the new cwd: the old rows must not stay actionable meanwhile.
    const pending = switchReviewRepo('/repo-c')

    expect($reviewFiles.get()).toEqual([])
    await pending
  })

  it('keeps primary session tracking when openReview receives $currentCwd with main target', async () => {
    const review = stubReview({
      list: vi.fn(async (cwd: string) => ({
        base: null,
        files: cwd === '/home/user/project-repo' ? [file('docs/guide.md')] : []
      }))
    })
    ;(window as unknown as { hermesDesktop: Record<string, unknown> }).hermesDesktop.gitRoot = vi.fn(
      async (p: string) => (p === '/home/user/project-repo' ? p : null)
    )

    // Portal's `+` menu calls openReview($focusedWorkspaceCwd) while on a non-repo primary chat.
    $currentCwd.set('/home/user')
    openReview('/home/user')
    await new Promise(resolve => setTimeout(resolve, 0))

    expect($reviewScopeCwd.get()).toBeNull()
    expect($reviewScopeSource.get()).toBe('session')
    expect($reviewIsRepo.get()).toBe(false)

    // Switching primary chat to a git repo updates Review instead of staying frozen on /home/user.
    $currentCwd.set('/home/user/project-repo')
    await new Promise(resolve => setTimeout(resolve, 150))

    expect($reviewIsRepo.get()).toBe(true)
    expect($reviewFiles.get().map(f => f.path)).toEqual(['docs/guide.md'])
    expect(review.list).toHaveBeenCalledWith('/home/user/project-repo', 'uncommitted', null)
  })

  it('refreshes stale non-repo state when $reviewOpen flips true directly or connection switches', async () => {
    const worktree = '/home/user/project-repo'
    let activeHost = 'gateway-a'
    const api = vi.fn(async (req: { path: string }) => {
      if (req.path.startsWith('/api/fs/git-root?')) {
        return { root: activeHost === 'gateway-b' ? worktree : null }
      }

      if (req.path.startsWith('/api/git/review/list?')) {
        return {
          base: activeHost === 'gateway-b' ? 'origin/main' : null,
          files: activeHost === 'gateway-b' ? [file('docs/guide.md')] : []
        }
      }

      if (req.path.startsWith('/api/git/review/ship-info?')) {
        return { ghReady: false, pr: null }
      }

      return {}
    })

    ;(window as unknown as { hermesDesktop?: unknown }).hermesDesktop = { api }
    $connection.set({ connectionId: 'gateway-a', mode: 'remote', profile: 'default' } as never)
    $currentCwd.set(worktree)
    $reviewIsRepo.set(false)

    // Direct `$reviewOpen.set(true)` (chat-tool-panel restore) triggers a refresh against current connection.
    $reviewOpen.set(true)
    await new Promise(resolve => setTimeout(resolve, 150))
    expect($reviewIsRepo.get()).toBe(false)

    // Switching connection to gateway-b re-runs refreshReview and detects the repo.
    activeHost = 'gateway-b'
    $connection.set({ connectionId: 'gateway-b', mode: 'remote', profile: 'default' } as never)
    await new Promise(resolve => setTimeout(resolve, 150))

    expect($reviewIsRepo.get()).toBe(true)
    expect($reviewFiles.get().map(f => f.path)).toEqual(['docs/guide.md'])
  })

  it('keeps $reviewIsRepo true when review.list returns files or a base even if gitRoot returns null', async () => {
    stubReview({
      list: vi.fn(async () => ({ base: 'origin/main', files: [file('docs/guide.md')] }))
    })
    ;(window as unknown as { hermesDesktop: Record<string, unknown> }).hermesDesktop.gitRoot = vi.fn(async () => null)

    $currentCwd.set('/home/user/project-repo')
    $reviewOpen.set(true)
    await refreshReview()

    expect($reviewIsRepo.get()).toBe(true)
    expect($reviewFiles.get().map(f => f.path)).toEqual(['docs/guide.md'])
  })

  describe('review-context follow-ups', () => {
    const setGitRoot = (fn: (p: string) => Promise<null | string>) => {
      ;(window as unknown as { hermesDesktop: Record<string, unknown> }).hermesDesktop.gitRoot = vi.fn(fn)
    }

    it('shows the active repo capture when a same-named file changed in another repo (fallback rows)', async () => {
      stubReview({ list: vi.fn(async () => ({ base: null, files: [] })) })
      setGitRoot(async p => (p.startsWith('/repo-a') ? '/repo-a' : p.startsWith('/repo-b') ? '/repo-b' : null))
      $currentCwd.set('/home/user')

      await openReviewForPath('/repo-b/src/app.ts', null, 'main', {
        baseCwd: '/home/user',
        turnFiles: [
          turnFile('/repo-a/src/app.ts', '@@ -1 +1 @@\n-a\n+A'),
          turnFile('/repo-b/src/app.ts', '@@ -1 +1 @@\n-b\n+B')
        ]
      })

      expect($reviewFallbackMode.get()).toBe(true)
      expect($reviewDiff.get()).toBe('@@ -1 +1 @@\n-b\n+B')

      await selectReviewFile(file('src/app.ts'))

      expect($reviewDiff.get()).toBe('@@ -1 +1 @@\n-b\n+B')
    })

    it('shows the active repo capture when git has an empty diff for a same-named file', async () => {
      stubReview({
        diff: vi.fn(async () => ''),
        list: vi.fn(async (cwd: string) => ({ base: null, files: cwd === '/repo-b' ? [file('src/app.ts')] : [] }))
      })
      setGitRoot(async p => (p.startsWith('/repo-a') ? '/repo-a' : p.startsWith('/repo-b') ? '/repo-b' : null))
      $currentCwd.set('/home/user')

      await openReviewForPath('/repo-b/src/app.ts', null, 'main', {
        baseCwd: '/home/user',
        turnFiles: [
          turnFile('/repo-a/src/app.ts', '@@ -1 +1 @@\n-a\n+A'),
          turnFile('/repo-b/src/app.ts', '@@ -1 +1 @@\n-b\n+B')
        ]
      })

      expect($reviewFallbackMode.get()).toBe(false)
      expect($reviewDiffFromTurn.get()).toBe(true)
      expect($reviewDiff.get()).toBe('@@ -1 +1 @@\n-b\n+B')
    })

    it('keeps a repo-backed captured fallback when a background refresh still finds a clean repo', async () => {
      const captured = '@@ -1 +1 @@\n-old\n+merged'
      stubReview({ list: vi.fn(async () => ({ base: null, files: [] })) })
      setGitRoot(async () => '/repo')

      await openReviewForPath('/repo/src/merged.ts', null, 'main', {
        baseCwd: '/repo',
        turnFiles: [turnFile('/repo/src/merged.ts', captured)]
      })

      expect($reviewScope.get()).toBe('uncommitted')
      expect($reviewFallbackMode.get()).toBe(true)

      // Window focus / workspace tick.
      await refreshReview()

      expect($reviewFallbackMode.get()).toBe(true)
      expect($reviewFiles.get().map(f => f.path)).toEqual(['src/merged.ts'])
      expect($reviewSelectedPath.get()).toBe('src/merged.ts')
      expect($reviewDiff.get()).toBe(captured)
    })

    it('replaces the captured diff with the live diff once git lists the file again', async () => {
      const captured = '@@ -1 +1 @@\n-old\n+merged'
      let live = false
      stubReview({
        diff: vi.fn(async () => 'live-diff'),
        list: vi.fn(async () => ({ base: null, files: live ? [file('src/merged.ts')] : [file('other.ts')] }))
      })
      setGitRoot(async () => '/repo')

      await openReviewForPath('/repo/src/merged.ts', null, 'main', {
        baseCwd: '/repo',
        turnFiles: [turnFile('/repo/src/merged.ts', captured)]
      })

      expect($reviewDiff.get()).toBe(captured)

      await refreshReview()
      expect($reviewDiff.get()).toBe(captured)
      expect($reviewFallbackMode.get()).toBe(true)

      live = true
      await refreshReview()

      await vi.waitFor(() => expect($reviewDiff.get()).toBe('live-diff'))
      expect($reviewFallbackMode.get()).toBe(false)
      expect($reviewDiffFromTurn.get()).toBe(false)
      expect($reviewSelectedPath.get()).toBe('src/merged.ts')
    })

    it('does not let a slow card open override Return to chat folder', async () => {
      const root = deferred<null | string>()
      stubReview({ list: vi.fn(async () => ({ base: null, files: [file('b.ts')] })) })
      setGitRoot(() => root.promise)

      const pending = openReviewForPath('/repo-b/b.ts', null, 'main', {
        baseCwd: '/repo',
        turnFiles: [turnFile('/repo-b/b.ts')]
      })

      resetReviewScopeToSession()
      root.resolve('/repo-b')
      await pending

      expect($reviewScopeSource.get()).toBe('session')
      expect($reviewScopeCwd.get()).toBeNull()
    })

    it('does not let a slow card open override a repo switch', async () => {
      const root = deferred<null | string>()
      stubReview({ list: vi.fn(async () => ({ base: null, files: [file('b.ts')] })) })
      setGitRoot(() => root.promise)

      const pending = openReviewForPath('/repo-b/b.ts', null, 'main', {
        baseCwd: '/repo',
        turnFiles: [turnFile('/repo-b/b.ts')]
      })

      const switching = switchReviewRepo('/repo-c')
      root.resolve('/repo-b')
      await Promise.all([pending, switching])

      expect($reviewScopeCwd.get()).toBe('/repo-c')
    })

    it('resolves a relative tool path against the chat folder before matching', async () => {
      stubReview({
        diff: vi.fn(async (_cwd: string, p: string) => `diff:${p}`),
        list: vi.fn(async () => ({ base: null, files: [file('src/app.ts'), file('pkg/src/app.ts')] }))
      })
      setGitRoot(async p => (p.startsWith('/repo') ? '/repo' : null))
      $currentCwd.set('/repo/pkg')

      await openReviewForPath('src/app.ts', null, 'main', {
        baseCwd: '/repo/pkg',
        turnFiles: [turnFile('src/app.ts')]
      })

      expect($reviewSelectedPath.get()).toBe('pkg/src/app.ts')
      expect($reviewDiff.get()).toBe('diff:pkg/src/app.ts')
      expect($reviewTurnFiles.get().map(f => f.path)).toEqual(['/repo/pkg/src/app.ts'])
    })

    it('treats a failed git-root lookup as unknown and reads the chat folder instead of a non-repo', async () => {
      stubReview({
        diff: vi.fn(async (_cwd: string, p: string) => `diff:${p}`),
        list: vi.fn(async () => ({ base: null, files: [file('a.ts')] }))
      })
      setGitRoot(async () => {
        throw new Error('bridge unavailable')
      })

      await openReviewForPath('/repo/a.ts', null, 'main', { baseCwd: '/repo', turnFiles: [turnFile('/repo/a.ts')] })

      expect($reviewIsRepo.get()).toBe(true)
      expect($reviewFallbackMode.get()).toBe(false)
      expect($reviewSelectedPath.get()).toBe('a.ts')
      expect($reviewDiff.get()).toBe('diff:a.ts')
    })

    it('moves past a failed scope read to the next scope', async () => {
      stubReview({
        diff: vi.fn(async (_cwd: string, p: string, scope: string) => `diff-${scope}:${p}`),
        list: vi.fn(async (_cwd: string, scope: string) => {
          if (scope === 'uncommitted') {
            throw new Error('list failed')
          }

          return { base: null, files: scope === 'branch' ? [file('src/a.ts')] : [] }
        })
      })
      setGitRoot(async () => '/repo')

      await openReviewForPath('/repo/src/a.ts', null, 'main', {
        baseCwd: '/repo',
        turnFiles: [turnFile('/repo/src/a.ts')]
      })

      expect($reviewScope.get()).toBe('branch')
      expect($reviewDiff.get()).toBe('diff-branch:src/a.ts')
    })

    it('falls back to the captured turn diff when every scope read fails', async () => {
      const captured = '@@ -1 +1 @@\n-x\n+y'
      stubReview({
        list: vi.fn(async () => {
          throw new Error('list failed')
        })
      })
      setGitRoot(async () => '/repo')

      await openReviewForPath('/repo/src/a.ts', null, 'main', {
        baseCwd: '/repo',
        turnFiles: [turnFile('/repo/src/a.ts', captured)]
      })

      expect($reviewFallbackMode.get()).toBe(true)
      expect($reviewDiff.get()).toBe(captured)
      expect($reviewLoading.get()).toBe(false)
    })

    it('keeps a tile-owned non-git fallback when the primary chat switches', async () => {
      const captured = '@@ -1 +1 @@\n-a\n+b'
      stubReview({ list: vi.fn(async () => ({ base: null, files: [] })) })
      setGitRoot(async () => null)
      $selectedStoredSessionId.set('session-1')

      await openReviewForPath('/tile-dir/notes.md', '/tile-dir', 'tile:1', {
        baseCwd: '/tile-dir',
        turnFiles: [turnFile('/tile-dir/notes.md', captured)]
      })

      expect($reviewScopeSource.get()).toBe('tile')
      expect($reviewScopeCwd.get()).toBe('/tile-dir')
      expect($reviewFallbackMode.get()).toBe(true)

      $selectedStoredSessionId.set('session-2')
      await new Promise(resolve => setTimeout(resolve, 150))

      expect($reviewFallbackMode.get()).toBe(true)
      expect($reviewDiff.get()).toBe(captured)
    })

    it('answers the root row with its own capture when a nested same-named capture comes first', async () => {
      stubReview()
      setGitRoot(async () => '/repo')

      await openReviewForPath('/repo/app.ts', null, 'main', {
        turnFiles: [turnFile('/repo/src/app.ts', 'nested body'), turnFile('/repo/app.ts', 'root body')]
      })

      expect([$reviewSelectedPath.get(), $reviewDiff.get()]).toEqual(['app.ts', 'root body'])
    })

    it('loads the live diff for a row picked while a refresh leaves the captured fallback', async () => {
      const review = stubReview({ diff: vi.fn(async () => 'live body') })
      setGitRoot(async () => '/repo')

      await openReviewForPath('/repo/a.ts', null, 'main', {
        turnFiles: [turnFile('/repo/a.ts', 'capture a'), turnFile('/repo/b.ts', 'capture b')]
      })

      const gate = deferred<{ base: null; files: HermesReviewFile[] }>()
      review.list.mockImplementationOnce(() => gate.promise)

      const pending = refreshReview()
      await selectReviewFile($reviewFiles.get()[1])
      gate.resolve({ base: null, files: [file('b.ts')] })
      await pending

      expect([$reviewSelectedPath.get(), $reviewDiff.get()]).toEqual(['b.ts', 'live body'])
    })

    it('keeps the persisted scope preference when the module reloads during an automatic pick', async () => {
      stubReview({
        list: vi.fn(async (_cwd: string, scope: string) => ({
          base: null,
          files: scope === 'branch' ? [file('a.ts')] : []
        }))
      })
      setGitRoot(async () => '/repo')

      selectReviewScope('uncommitted')
      await openReviewForPath('/repo/a.ts', null, 'main', { turnFiles: [turnFile('/repo/a.ts', 'capture')] })

      expect($reviewScope.get()).toBe('branch')

      vi.resetModules()
      const fresh = await import('./review')

      expect(fresh.$reviewScope.get()).toBe('uncommitted')
      fresh.closeReview()
      expect(fresh.$reviewScope.get()).toBe('uncommitted')
    })

    it('keeps a tile card open that is still discovering when the primary chat switches', async () => {
      stubReview()
      const gate = deferred<null | string>()
      setGitRoot(() => gate.promise)

      const pending = openReviewForPath('/other/a.ts', '/other', 'tile:1', {
        turnFiles: [turnFile('/other/a.ts', 'tile body')]
      })

      $selectedStoredSessionId.set('different-main-chat')
      gate.resolve(null)
      await pending

      expect([$reviewScopeSource.get(), $reviewDiff.get()]).toEqual(['tile', 'tile body'])
    })

    it('cancels a primary card open begun over a tile when the primary chat switches', async () => {
      stubReview()
      openReview('/tile', 'tile:1')
      await refreshReview()

      const gate = deferred<null | string>()
      setGitRoot(() => gate.promise)

      const pending = openReviewForPath('/repo/a.ts', null, 'main', {
        turnFiles: [turnFile('/repo/a.ts', 'old chat body')]
      })

      $selectedStoredSessionId.set('different-main-chat')
      gate.resolve('/repo')
      await pending

      expect($reviewDiff.get()).not.toBe('old chat body')
      expect($reviewScopeSource.get()).toBe('tile')
      expect($reviewScopeCwd.get()).toBe('/tile')
      expect($reviewScopeTarget.get()).toBe('tile:1')
    })

    it('lets revealing the chat folder supersede a pending card discovery', async () => {
      stubReview()
      openReview()
      await refreshReview()

      const gate = deferred<null | string>()
      setGitRoot(() => gate.promise)

      const pending = openReviewForPath('/other/a.ts', null, 'main', {
        turnFiles: [turnFile('/other/a.ts', 'other body')]
      })

      revealReview(null, 'main')
      gate.resolve('/other')
      await pending

      expect($reviewScopeCwd.get()).toBeNull()
    })
  })

  describe('session-owner gateway routing', () => {
    it('routes git-root and review.list to the owning remote gateway on a remote-primary window', async () => {
      const calls: Array<{ connectionId?: string; path: string; profile?: string }> = []
      const api = vi.fn(async (req: { connectionId?: string; path: string; profile?: string }) => {
        calls.push({ connectionId: req.connectionId, path: req.path, profile: req.profile })

        if (req.path.startsWith('/api/fs/git-root')) {
          return { root: req.connectionId === 'gateway-b' ? '/home/user/project' : null }
        }

        if (req.path.startsWith('/api/git/review/list')) {
          return req.connectionId === 'gateway-b'
            ? { files: [file('src/app.ts')], base: 'abc1234' }
            : { files: [], base: null }
        }

        return {}
      })

      ;(window as unknown as { hermesDesktop?: unknown }).hermesDesktop = {
        api,
        gitRoot: vi.fn(async () => null),
        openExternal: vi.fn()
      }
      $connection.set({ mode: 'remote', remote: { url: 'https://gateway-a.example' } } as never)
      $sessions.set([
        {
          id: 'sess-b',
          connection_id: 'gateway-b',
          profile: 'default',
          cwd: '/home/user/project'
        } as never
      ])
      $selectedStoredSessionId.set('sess-b')
      $currentCwd.set('/home/user/project')

      openReview()
      await refreshReview()

      expect($reviewIsRepo.get()).toBe(true)
      expect($reviewFiles.get().map(f => f.path)).toEqual(['src/app.ts'])
      expect(calls.some(c => c.path.startsWith('/api/fs/git-root') && c.connectionId === 'gateway-b')).toBe(true)
      expect(calls.some(c => c.path.startsWith('/api/git/review/list') && c.connectionId === 'gateway-b')).toBe(true)

      // In a browser the serving gateway is called local, but still needs an
      // explicit REST route while the main chat points elsewhere.
      const host = document.documentElement.dataset.hermesDesktopHost
      document.documentElement.dataset.hermesDesktopHost = 'browser'
      try {
        $sessions.set([...$sessions.get(), { id: 'pinned', connection_id: 'local', profile: 'work' } as never])
        calls.length = 0
        openReview('/home/user/project', 'tile:pinned')
        await refreshReview()

        for (const prefix of ['/api/fs/git-root', '/api/git/review/list']) {
          expect(calls.find(call => call.path.startsWith(prefix))).toMatchObject({ connectionId: 'local', profile: 'work' })
        }
      } finally {
        if (host === undefined) {
          delete document.documentElement.dataset.hermesDesktopHost
        } else {
          document.documentElement.dataset.hermesDesktopHost = host
        }
      }
    })

    it('routes git-root and review.list to a remote session owner without touching the local bridge', async () => {
      const localList = vi.fn(async () => ({ files: [file('local.ts')] }))
      const localGitRoot = vi.fn(async () => '/local/repo')
      const api = vi.fn(async (req: { connectionId?: string; path: string }) => {
        if (req.path.startsWith('/api/fs/git-root')) {
          return { root: '/remote/repo' }
        }

        if (req.path.startsWith('/api/git/review/list')) {
          return { files: [file('remote.ts')], base: null }
        }

        return {}
      })

      ;(window as unknown as { hermesDesktop?: unknown }).hermesDesktop = {
        api,
        git: { review: { list: localList, diff: vi.fn(async () => '') } },
        gitRoot: localGitRoot,
        openExternal: vi.fn()
      }
      $connection.set({ mode: 'local' } as never)
      $sessions.set([
        {
          id: 'sess-remote',
          connection_id: 'gateway-b',
          profile: 'work',
          cwd: '/remote/repo'
        } as never
      ])
      $selectedStoredSessionId.set('sess-remote')
      $currentCwd.set('/remote/repo')

      openReview()
      await refreshReview()

      expect($reviewIsRepo.get()).toBe(true)
      expect($reviewFiles.get().map(f => f.path)).toEqual(['remote.ts'])
      expect(localList).not.toHaveBeenCalled()
      expect(localGitRoot).not.toHaveBeenCalled()
      expect(api).toHaveBeenCalledWith(expect.objectContaining({ connectionId: 'gateway-b', profile: 'work' }))
    })

    it('re-reads from the owning gateway once $sessions hydrates after cold boot', async () => {
      vi.useFakeTimers()
      const api = vi.fn(async (req: { connectionId?: string; path: string }) => {
        if (req.path.startsWith('/api/fs/git-root')) {
          return { root: req.connectionId === 'gateway-b' ? '/home/user/project' : null }
        }

        if (req.path.startsWith('/api/git/review/list')) {
          return req.connectionId === 'gateway-b'
            ? { files: [file('hydrated.ts')], base: 'def5678' }
            : { files: [], base: null }
        }

        return {}
      })

      ;(window as unknown as { hermesDesktop?: unknown }).hermesDesktop = {
        api,
        openExternal: vi.fn()
      }
      $connection.set({ mode: 'remote', remote: { url: 'https://gateway-a.example' } } as never)
      $selectedStoredSessionId.set('sess-late')
      $currentCwd.set('/home/user/project')

      openReview()
      await refreshReview()
      expect($reviewIsRepo.get()).toBe(false)

      $sessions.set([
        {
          id: 'sess-late',
          connection_id: 'gateway-b',
          profile: 'default',
          cwd: '/home/user/project'
        } as never
      ])
      await vi.advanceTimersByTimeAsync(250)

      expect($reviewIsRepo.get()).toBe(true)
      expect($reviewFiles.get().map(f => f.path)).toEqual(['hydrated.ts'])
    })
  })
})
