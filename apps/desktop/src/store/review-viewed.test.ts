// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { HermesReviewFile } from '@/global'
import type { SessionInfo } from '@/types/hermes'

import { $activeGatewayProfile, $newChatProfile } from './profile'
import {
  $reviewFiles,
  $reviewOpen,
  $reviewScope,
  $reviewScopeCwd,
  $reviewScopeTarget,
  $reviewSelectedPath,
  $reviewViewedPaths,
  closeReview,
  nextUnviewedReviewFile,
  openReview,
  refreshReview,
  refreshShipInfo,
  selectReviewFile,
  toggleReviewViewed
} from './review'
import {
  $reviewViewedMarks,
  $reviewViewedRenames,
  dropReviewViewedForProfile,
  migrateReviewViewedForProfile
} from './review-viewed'
import { $currentCwd, $selectedStoredSessionId, $sessions, setSessionOwnerHint } from './session'

vi.mock('@/lib/oneshot', () => ({ requestOneShot: vi.fn() }))
const checkout = vi.hoisted(() => ({ branch: 'feat/a', pr: null as null | number }))

vi.mock('./coding-status', async () => ({
  $repoStatusByCwd: (await import('nanostores')).atom({}),
  refreshRepoStatus: vi.fn(),
  repoStatusForCwd: () => ({ get: () => ({ branch: checkout.branch }) })
}))

function diffFor(path: string, blobs: string): string {
  return [
    `diff --git a/${path} b/${path}`,
    `index ${blobs} 100644`,
    `--- a/${path}`,
    `+++ b/${path}`,
    '@@ -1 +1 @@',
    '-a',
    '+b'
  ].join('\n')
}

function file(path: string, status = 'M'): HermesReviewFile {
  return { path, status, staged: false, added: 1, removed: 1 }
}

// A branch-scope review: `files` is what `git diff base...HEAD` lists, each
// with the blob pair its diff prints.
function stubRepo(files: Record<string, { blobs: string; status?: string }>) {
  const review = {
    list: vi.fn(async () => ({ base: 'abc', files: Object.entries(files).map(([p, f]) => file(p, f.status)) })),
    diff: vi.fn(async (_cwd: string, path: string) => (files[path] ? diffFor(path, files[path].blobs) : '')),
    shipInfo: vi.fn(async () => ({
      ghReady: true,
      pr: checkout.pr == null ? null : { number: checkout.pr, state: 'OPEN', url: `https://example.test/pull/${checkout.pr}` }
    }))
  }

  ;(window as unknown as { hermesDesktop?: unknown }).hermesDesktop = { git: { review } }

  return files
}

async function settle() {
  await refreshReview()
  // syncReviewViewed runs after the list lands.
  await new Promise(resolve => setTimeout(resolve, 0))
  await new Promise(resolve => setTimeout(resolve, 0))
}

async function markViewed(path: string) {
  await selectReviewFile(file(path))
  toggleReviewViewed(path)
}

beforeEach(() => {
  checkout.branch = 'feat/a'
  checkout.pr = null
  $reviewViewedMarks.set({})
  $reviewScope.set('branch')
  $reviewScopeCwd.set(null)
  $currentCwd.set('/repo')
  $reviewOpen.set(true)
  $reviewFiles.set([])
  $reviewSelectedPath.set(null)
  $reviewScopeTarget.set('main')
  $sessions.set([])
  $selectedStoredSessionId.set(null)
  $newChatProfile.set(null)
  $activeGatewayProfile.set('default')
})

afterEach(() => {
  delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
})

describe('viewed marks follow the revision that was read', () => {
  it('after a force-push only files whose blob pair is unchanged stay viewed, across a reopen', async () => {
    const repo = stubRepo({
      'a.ts': { blobs: '1111111..aaaaaaa' },
      'b.ts': { blobs: '2222222..bbbbbbb' },
      'c.ts': { blobs: '3333333..ccccccc' },
      'd.ts': { blobs: '4444444..ddddddd' }
    })

    await settle()
    await markViewed('a.ts')
    await markViewed('b.ts')
    await markViewed('c.ts')
    expect([...$reviewViewedPaths.get()].sort()).toEqual(['a.ts', 'b.ts', 'c.ts'])
    expect(nextUnviewedReviewFile()?.path).toBe('d.ts')

    // The branch is rewritten (amend + force-push): b.ts changed, the rest did not.
    repo['b.ts'] = { blobs: '2222222..eeeeeee' }
    closeReview()
    openReview()
    await settle()

    expect([...$reviewViewedPaths.get()].sort()).toEqual(['a.ts', 'c.ts'])
    // The stale mark is gone from storage, not just hidden.
    expect(Object.keys(Object.values($reviewViewedMarks.get())[0]).sort()).toEqual(['a.ts', 'c.ts'])
  })

  it('flags a new path with the same content as a viewed file that left the list, without carrying the mark', async () => {
    const repo = stubRepo({ 'old/name.ts': { blobs: '1111111..aaaaaaa' }, 'other.ts': { blobs: '2222222..bbbbbbb' } })

    await settle()
    await markViewed('old/name.ts')

    // A committed `git mv`: the branch list reports both paths as `M` (it carries no
    // add/delete status), the old one now deleted, the new one added.
    repo['old/name.ts'] = { blobs: '1111111..0000000' }
    repo['new/name.ts'] = { blobs: '0000000..aaaaaaa' }
    await settle()

    expect($reviewViewedRenames.get()).toEqual({ 'new/name.ts': 'old/name.ts' })
    expect($reviewViewedPaths.get().size).toBe(0)

    // The flag survives the next refresh (the mark is gone by then) until the file is marked.
    await settle()
    expect($reviewViewedRenames.get()).toEqual({ 'new/name.ts': 'old/name.ts' })
    await markViewed('new/name.ts')
    expect($reviewViewedRenames.get()).toEqual({})
    expect($reviewViewedPaths.get().has('new/name.ts')).toBe(true)
  })

  it('keeps the open diff markable when the list moves to another scope', async () => {
    stubRepo({ 'a.ts': { blobs: '1111111..aaaaaaa' } })
    $reviewScope.set('uncommitted')
    await settle()
    await selectReviewFile(file('a.ts'))

    $reviewScope.set('branch')
    await settle()
    toggleReviewViewed('a.ts')
    expect($reviewViewedPaths.get().has('a.ts')).toBe(true)
  })

  it('keeps marks per pull request: another PR reviewed from the same checkout starts unread', async () => {
    stubRepo({ 'a.ts': { blobs: '1111111..aaaaaaa' }, 'b.ts': { blobs: '2222222..bbbbbbb' } })
    await settle()

    // Marked before the PR lookup answered, then adopted by PR #1.
    await markViewed('a.ts')
    checkout.pr = 1
    await refreshShipInfo()
    await settle()
    expect([...$reviewViewedPaths.get()]).toEqual(['a.ts'])

    // Same worktree, other branch and PR, identical blobs: nothing carries over.
    checkout.branch = 'feat/b'
    checkout.pr = 2
    await refreshShipInfo()
    await settle()
    expect($reviewViewedPaths.get().size).toBe(0)
    await markViewed('b.ts')

    checkout.branch = 'feat/a'
    checkout.pr = 1
    await refreshShipInfo()
    await settle()
    expect([...$reviewViewedPaths.get()]).toEqual(['a.ts'])
    expect(Object.keys($reviewViewedMarks.get()).map(key => key.split('\u001f')[3]).sort()).toEqual(['feat/a#1', 'feat/b#2'])
  })

  it('hands marks made before the PR lookup to that PR only, even when it already has marks', async () => {
    stubRepo({
      'a.ts': { blobs: '1111111..aaaaaaa' },
      'b.ts': { blobs: '2222222..bbbbbbb' },
      'c.ts': { blobs: '3333333..ccccccc' }
    })
    checkout.pr = 1
    await refreshShipInfo()
    await settle()
    await markViewed('a.ts')

    // The branch is reopened before its PR lookup answers: c.ts is marked on the
    // branch alone, then the lookup names #1, which already has a.ts.
    checkout.branch = 'feat/other'
    await refreshShipInfo()
    checkout.branch = 'feat/a'
    await settle()
    await markViewed('c.ts')
    await refreshShipInfo()
    await settle()
    expect([...$reviewViewedPaths.get()].sort()).toEqual(['a.ts', 'c.ts'])

    // #1 is closed and #2 opened from the same branch with identical blobs: it starts unread.
    checkout.pr = 2
    await refreshShipInfo()
    await settle()
    expect($reviewViewedPaths.get().size).toBe(0)
  })

  it("keeps marks with the pinned chat's agent when focus moves to another agent's chat", async () => {
    $sessions.set([
      { id: 'A', profile: 'alpha' },
      { id: 'B', profile: 'beta' }
    ] as unknown as SessionInfo[])
    $selectedStoredSessionId.set('A')
    stubRepo({ 'a.ts': { blobs: '1111111..aaaaaaa' }, 'b.ts': { blobs: '2222222..bbbbbbb' } })
    checkout.pr = 1
    openReview('/repo', 'tile:A')
    await refreshShipInfo()
    await settle()
    await markViewed('a.ts')

    // Focus moves to B's chat; the pane stays pinned to A. A refresh and a
    // new mark still belong to A's agent.
    $selectedStoredSessionId.set('B')
    await refreshShipInfo()
    await settle()
    expect([...$reviewViewedPaths.get()]).toEqual(['a.ts'])
    await markViewed('b.ts')

    // B's own review of the same checkout and PR starts unread...
    openReview('/repo', 'tile:B')
    await refreshShipInfo()
    await settle()
    expect($reviewViewedPaths.get().size).toBe(0)
    await markViewed('a.ts')

    // ...and returning to A shows exactly A's marks.
    openReview('/repo', 'tile:A')
    await refreshShipInfo()
    await settle()
    expect([...$reviewViewedPaths.get()].sort()).toEqual(['a.ts', 'b.ts'])

    const byProfile = Object.fromEntries(
      Object.entries($reviewViewedMarks.get()).map(([key, marks]) => [key.split('\u001f')[0], Object.keys(marks).sort()])
    )

    expect(byProfile).toEqual({ alpha: ['a.ts', 'b.ts'], beta: ['a.ts'] })
  })

  it("keeps a draft's marks with the agent chosen for it through a profile switch, the save and a reopen", async () => {
    stubRepo({ 'a.ts': { blobs: '1111111..aaaaaaa' }, 'b.ts': { blobs: '2222222..bbbbbbb' } })
    // An unsaved main chat whose agent is beta; the window's agent is default.
    $newChatProfile.set('beta')
    openReview('/repo', 'main')
    await settle()
    await markViewed('a.ts')

    // Switching the draft to gamma shows gamma's (empty) marks; back to beta restores a.ts.
    $newChatProfile.set('gamma')
    await settle()
    expect($reviewViewedPaths.get().size).toBe(0)
    $newChatProfile.set('beta')
    await settle()
    expect([...$reviewViewedPaths.get()]).toEqual(['a.ts'])

    // The first send saves the draft as a beta chat: the marks stay.
    $sessions.set([{ id: 'N', profile: 'beta' }] as unknown as SessionInfo[])
    $selectedStoredSessionId.set('N')
    $newChatProfile.set(null)
    await settle()
    expect([...$reviewViewedPaths.get()]).toEqual(['a.ts'])

    closeReview()
    openReview('/repo', 'main')
    await settle()
    expect([...$reviewViewedPaths.get()]).toEqual(['a.ts'])
    expect(Object.keys($reviewViewedMarks.get()).map(key => key.split('\u001f')[0])).toEqual(['beta'])
  })

  it("keeps beta's marks across a move to alpha's checkout and back", async () => {
    $sessions.set([
      { id: 'A', profile: 'alpha' },
      { id: 'B', profile: 'beta' }
    ] as unknown as SessionInfo[])
    stubRepo({ 'a.ts': { blobs: '1111111..aaaaaaa' } })
    openReview('/repoB', 'tile:B')
    await settle()
    await markViewed('a.ts')
    expect([...$reviewViewedPaths.get()]).toEqual(['a.ts'])

    // The pane moves to alpha's checkout: its list is cleared while it loads.
    $reviewScopeCwd.set('/repoA')
    $reviewScopeTarget.set('tile:A')
    await settle()
    $reviewScopeCwd.set('/repoB')
    $reviewScopeTarget.set('tile:B')
    await settle()

    expect([...$reviewViewedPaths.get()]).toEqual(['a.ts'])
  })

  it('moves the marks to the agent a late owner hint names', async () => {
    stubRepo({ 'a.ts': { blobs: '1111111..aaaaaaa' } })
    $selectedStoredSessionId.set('H')
    openReview('/repo', 'main')
    await settle()

    setSessionOwnerHint('H', { connectionId: 'local', profile: 'beta' })
    await settle()
    await markViewed('a.ts')

    expect(Object.keys($reviewViewedMarks.get()).map(key => key.split('\u001f')[0])).toEqual(['beta'])
  })

  it('keeps marks per profile: a profile delete drops only its own, a rename moves them', async () => {
    stubRepo({ 'a.ts': { blobs: '1111111..aaaaaaa' } })
    await settle()
    await markViewed('a.ts')

    const [key] = Object.keys($reviewViewedMarks.get())

    migrateReviewViewedForProfile('default', 'work')
    expect(Object.keys($reviewViewedMarks.get())[0]).toBe(key.replace(/^default/, 'work'))
    dropReviewViewedForProfile('other')
    expect(Object.keys($reviewViewedMarks.get())).toHaveLength(1)
    dropReviewViewedForProfile('work')
    expect($reviewViewedMarks.get()).toEqual({})
  })
})
