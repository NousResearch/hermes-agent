// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { HermesReviewFile, HermesReviewShipInfo } from '@/global'

import {
  $reviewDiff,
  $reviewFiles,
  $reviewOpen,
  $reviewScope,
  $reviewSelectedPath,
  $reviewShipInfo,
  openReviewForPath,
  refreshReview,
  refreshShipInfo
} from './review'
import { $connection, $currentCwd } from './session'

vi.mock('./coding-status', () => ({ refreshRepoStatus: vi.fn(), repoStatusForCwd: () => ({ get: () => null }) }))

const file = (path: string) => ({ path, status: 'modified', staged: false, added: 1, removed: 0 }) as HermesReviewFile

const turnFile = (path: string, diff = '@@ -1 +1 @@\n-old\n+new') => ({
  added: 1,
  diffs: [diff],
  diskPath: path,
  name: path.split('/').pop() ?? path,
  path,
  removed: 1
})

function stubReview<T extends object>(review: T): T {
  ;(window as unknown as { hermesDesktop?: unknown }).hermesDesktop = { git: { review } }

  return review
}

beforeEach(() => {
  $reviewOpen.set(false)
  $reviewFiles.set([])
  $reviewDiff.set(null)
  $reviewSelectedPath.set(null)
  $reviewShipInfo.set({ ghReady: false, pr: null })
  $reviewScope.set('uncommitted')
  $connection.set({ mode: 'local' } as never)
  $currentCwd.set('/repo')
})

afterEach(() => {
  delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
})

describe('the Branch scope and the base of the pull request', () => {
  it('rereads the Branch list and open diff once the pull request names its base; an older gateway names none', async () => {
    const pr = { number: 7, state: 'OPEN', url: 'https://example.com/pr/7' }
    const compare = 'release...feature'

    const review = stubReview({
      diff: vi.fn(async (_cwd, _path, _scope, base) => (base ? 'since release' : 'since main')),
      list: vi.fn(async (_cwd, _scope, base) => ({ base: base ? 'r1' : 'm1', files: [file('a.ts')] })),
      shipInfo: vi.fn(async (): Promise<HermesReviewShipInfo> => ({ ghReady: true, pr }))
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

  it('keeps the Branch list on the base the diffs use when the lookup lands during a card open, or fails', async () => {
    const info = {
      ghReady: true,
      pr: { compare: 'release...feature', number: 7, state: 'OPEN', url: 'https://example.com/pr/7' }
    }
    let answer = (_info: HermesReviewShipInfo) => {}

    const review = stubReview({
      diff: vi.fn(async (_cwd, _path, _scope, base) => (base ? 'since release' : 'since main')),
      list: vi.fn(async (_cwd, scope, base) => {
        if (scope !== 'branch') {
          return { base: null, files: [] }
        }

        // The pull request is read while the card's own Branch read is under way.
        answer(info)
        await new Promise(resolve => setTimeout(resolve, 0))

        return { base: base ? 'r1' : 'm1', files: base ? [file('a.ts')] : [file('a.ts'), file('release.ts')] }
      }),
      shipInfo: vi.fn(() => new Promise<HermesReviewShipInfo>(resolve => (answer = resolve)))
    })

    const listed = () => $reviewFiles.get().map(f => f.path)

    await openReviewForPath('/repo/a.ts', null, 'main', { baseCwd: '/repo', turnFiles: [turnFile('/repo/a.ts')] })
    expect($reviewScope.get()).toBe('branch')
    await vi.waitFor(() => expect(listed()).toEqual(['a.ts']))
    await vi.waitFor(() => expect($reviewDiff.get()).toBe('since release'))

    review.shipInfo.mockRejectedValue(new Error('connection lost'))
    await refreshShipInfo()
    await vi.waitFor(() => expect(listed()).toEqual(['a.ts', 'release.ts']))
    await vi.waitFor(() => expect($reviewDiff.get()).toBe('since main'))
  })
})
