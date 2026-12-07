// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { ClientSessionState } from '@/app/types'
import type { HermesReviewFile, HermesReviewShipInfo } from '@/global'

import {
  $reviewCommitDefault,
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
  $reviewOpen,
  $reviewRevertTarget,
  $reviewScope,
  $reviewScopeCwd,
  $reviewScopeSource,
  $reviewScopeTarget,
  $reviewSelectedPath,
  $reviewShipBusy,
  $reviewShipInfo,
  $reviewTurnBase,
  $reviewTurnFiles,
  $reviewTurnRoots,
  clearReviewSelection,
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
  toggleReview,
  unstageReviewFile
} from './review'
import { $activeSessionId, $busy, $connection, $currentCwd, $selectedStoredSessionId } from './session'
import { $sessionStates } from './session-states'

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

  it('filters excluded paths (node_modules et al.) out of the list', async () => {
    stubReview({ list: vi.fn(async () => ({ files: [file('src/a.ts'), file('node_modules/x/index.js')] })) })
    $reviewOpen.set(true)

    await refreshReview()

    expect($reviewFiles.get().map(f => f.path)).toEqual(['src/a.ts'])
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

  it('coerces a falsy diff to empty string (not null)', async () => {
    stubReview({ diff: vi.fn(async () => '') })

    await selectReviewFile(file('a.ts'))

    expect($reviewDiff.get()).toBe('')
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

  it('clears path, diff and loading', () => {
    $reviewSelectedPath.set('a.ts')
    $reviewDiff.set('x')
    $reviewDiffLoading.set(true)

    clearReviewSelection()

    expect($reviewSelectedPath.get()).toBeNull()
    expect($reviewDiff.get()).toBeNull()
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

describe('$reviewCommitDefault', () => {
  it('remembers the split-button default action', () => {
    $reviewCommitDefault.set('commitPush')
    expect($reviewCommitDefault.get()).toBe('commitPush')
    $reviewCommitDefault.set('commit')
    expect($reviewCommitDefault.get()).toBe('commit')
  })
})

describe('$reviewScope', () => {
  it('round-trips the three diff scopes', () => {
    expect($reviewScope.get()).toBe('uncommitted')
    $reviewScope.set('branch')
    expect($reviewScope.get()).toBe('branch')
    $reviewScope.set('lastTurn')
    expect($reviewScope.get()).toBe('lastTurn')
    $reviewScope.set('uncommitted')
    expect($reviewScope.get()).toBe('uncommitted')
  })
})

describe('$reviewTurnBase', () => {
  it('maps each repo cwd to its last-turn HEAD baseline', () => {
    expect($reviewTurnBase.get()).toEqual({})
    $reviewTurnBase.set({ '/repo': 'abc123' })
    expect($reviewTurnBase.get()).toEqual({ '/repo': 'abc123' })
  })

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
  it('captures HEAD per-cwd when a session turn starts', async () => {
    stubReview({ revParse: vi.fn(async () => 'deadbeef') })

    $sessionStates.set({ rt_capture: sessionState(true, '/repo') })

    await new Promise(resolve => setTimeout(resolve, 0))
    expect($reviewTurnBase.get()).toEqual({ '/repo': 'deadbeef' })
  })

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
    expect(api).toHaveBeenCalledWith(expect.objectContaining({ path: expect.stringContaining('/api/fs/git-root?path=') }))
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
})
