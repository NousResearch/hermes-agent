// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { HermesReviewFile } from '@/global'

import {
  $reviewDiff,
  $reviewDiffFromTurn,
  $reviewDiffProblem,
  $reviewFallbackMode,
  $reviewFiles,
  $reviewScope,
  $reviewSelectedPath,
  openReviewForPath,
  refreshReview,
  selectReviewFile,
  selectReviewScope
} from './review'
import { $connection, $currentCwd } from './session'

vi.mock('./coding-status', () => ({ refreshRepoStatus: vi.fn(), repoStatusForCwd: () => ({ get: () => null }) }))

const file = (path: string) => ({ added: 1, path, removed: 0, staged: false, status: 'modified' }) as HermesReviewFile

const turnFile = (path: string) => ({
  added: 1,
  diffs: ['@@ -1 +1 @@\n-old\n+new'],
  diskPath: path,
  name: path.split('/').pop() ?? path,
  path,
  removed: 1
})

function stubReview(diff: () => Promise<string>, files: HermesReviewFile[]) {
  const review = {
    diff,
    list: async () => ({ base: null, files }),
    revParse: async () => null,
    shipInfo: async () => ({ ghReady: false, pr: null })
  }

  ;(window as { hermesDesktop?: unknown }).hermesDesktop = { git: { review } }
}

beforeEach(() => {
  $connection.set(null)
  $reviewScope.set('uncommitted')
  $reviewSelectedPath.set(null)
  $reviewDiff.set(null)
})

afterEach(() => {
  delete (window as { hermesDesktop?: unknown }).hermesDesktop
})

it.each([
  ['403: {"detail":"Path is outside the managed read boundary"}', 'outside'],
  ['Error invoking remote method \'hermes:api\': Error: 403: {"detail":"Path outside managed files root"}', 'outside'],
  ['403: {"detail":"Access to sensitive files is not allowed"}', 'refused']
])('shows only the reason for a file the gateway refuses: %s', async (message, problem) => {
  stubReview(
    vi.fn(async () => Promise.reject(new Error(message))),
    [file('a.ts')]
  )
  $currentCwd.set('/repo-refused')

  await openReviewForPath('/repo-refused/a.ts', null, 'main', {
    baseCwd: '/repo-refused',
    turnFiles: [turnFile('/repo-refused/a.ts')]
  })
  expect($reviewDiffProblem.get()).toBe(problem)
  expect($reviewDiff.get()).toBe('')
  expect($reviewDiffFromTurn.get()).toBe(false)
})

it.each(['500: {"detail":"boom"}', 'Request timed out', 'fetch failed'])(
  'falls back to what the chat changed when the read fails: %s',
  async message => {
    stubReview(
      vi.fn(async () => Promise.reject(new Error(message))),
      [file('a.ts'), file('older.ts')]
    )
    $currentCwd.set('/repo')

    await openReviewForPath('/repo/a.ts', null, 'main', { baseCwd: '/repo', turnFiles: [turnFile('/repo/a.ts')] })
    expect($reviewDiff.get()).toContain('+new')
    expect($reviewDiffFromTurn.get()).toBe(true)

    await selectReviewFile(file('older.ts'))
    expect($reviewDiffProblem.get()).toBe('failed')
    expect($reviewDiff.get()).toBe('')
  }
)

it('still shows the recorded change, or no diff, for a read that succeeds empty', async () => {
  stubReview(
    vi.fn(async () => ''),
    [file('a.ts'), file('older.ts')]
  )
  $currentCwd.set('/repo')

  await openReviewForPath('/repo/a.ts', null, 'main', { baseCwd: '/repo', turnFiles: [turnFile('/repo/a.ts')] })
  expect($reviewDiff.get()).toContain('+new')
  expect($reviewDiffFromTurn.get()).toBe(true)

  await selectReviewFile(file('older.ts'))
  expect([$reviewDiff.get(), $reviewDiffFromTurn.get()]).toEqual(['', false])
})

it('keeps a refused file hidden when the chat change stands in for Git, until the gateway shows it', async () => {
  const diff = vi.fn(async (): Promise<string> => {
    throw new Error('403: {"detail":"Path is outside the managed read boundary"}')
  })

  const files = [file('a.ts')]
  stubReview(diff, files)
  $currentCwd.set('/repo-locked')

  const turnFiles = [turnFile('/repo-locked/a.ts'), turnFile('/repo-locked/b.ts')]
  await openReviewForPath('/repo-locked/a.ts', null, 'main', { baseCwd: '/repo-locked', turnFiles })

  diff.mockRejectedValueOnce(new Error('Request timed out'))
  await selectReviewFile(file('a.ts'))
  expect([$reviewDiffProblem.get(), $reviewDiff.get()]).toEqual(['outside', ''])

  // Committed since: Git lists nothing, so Last turn shows what the chat recorded.
  files.length = 0
  selectReviewScope('lastTurn')
  await vi.waitFor(() => expect($reviewFallbackMode.get()).toBe(true))
  await selectReviewFile(file('a.ts'))
  expect([$reviewDiffProblem.get(), $reviewDiff.get(), $reviewDiffFromTurn.get()]).toEqual(['outside', '', false])

  await selectReviewFile(file('b.ts'))
  expect([$reviewDiffProblem.get(), $reviewDiffFromTurn.get()]).toEqual([null, true])
  expect($reviewDiff.get()).toContain('+new')

  files.push(file('a.ts'))
  diff.mockResolvedValue('live')
  selectReviewScope('uncommitted')
  await vi.waitFor(() => expect($reviewFiles.get()).toHaveLength(1))
  await selectReviewFile(file('a.ts'))
  expect([$reviewDiffProblem.get(), $reviewDiff.get()]).toEqual([null, 'live'])
})

it.each([
  ['/repo-dots', '/repo-dots/src/./a.ts'],
  ['/repo-dots', '/repo-dots/lib/../src/a.ts'],
  ['C:/Repo-dots', 'c:\\repo-dots\\src\\.\\A.ts']
])('knows a refused file by every spelling of its path: %s, %s', async (cwd, spelled) => {
  const files = [file('src/a.ts')]
  stubReview(
    vi.fn(async () => Promise.reject(new Error('403: {"detail":"Path is outside the managed read boundary"}'))),
    files
  )
  $currentCwd.set(cwd)

  await openReviewForPath(`${cwd}/src/a.ts`, null, 'main', { baseCwd: cwd, turnFiles: [turnFile(spelled)] })
  expect($reviewDiffProblem.get()).toBe('outside')

  files.length = 0
  selectReviewScope('lastTurn')
  await vi.waitFor(() => expect($reviewFallbackMode.get()).toBe(true))
  // The row keeps the spelling the tool used.
  const [row] = $reviewFiles.get()
  expect(row.path).not.toBe('src/a.ts')
  await selectReviewFile(row)
  expect([$reviewDiffProblem.get(), $reviewDiff.get(), $reviewDiffFromTurn.get()]).toEqual(['outside', '', false])
})

it('reads the file again on Refresh after a failed read', async () => {
  const diff = vi.fn(async () => 'live')
  diff.mockRejectedValueOnce(new Error('fetch failed'))
  stubReview(diff, [file('a.ts')])
  $currentCwd.set('/repo-back')

  await openReviewForPath('/repo-back/a.ts', null, 'main', { baseCwd: '/repo-back' })
  expect($reviewDiffProblem.get()).toBe('failed')

  await refreshReview()
  await vi.waitFor(() => expect($reviewDiff.get()).toBe('live'))
  expect($reviewDiffProblem.get()).toBeNull()
})
