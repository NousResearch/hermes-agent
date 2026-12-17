// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { ClientSessionState } from '@/app/types'

import {
  $reviewDiff,
  $reviewDiffFailed,
  $reviewFiles,
  $reviewOpen,
  $reviewRangeReadFailed,
  $reviewScope,
  $reviewScopeCwd,
  $reviewSelectedPath,
  adoptMovedReviewTarget,
  clearReviewPin,
  closeReview,
  openReview,
  pinnedReviewEnds,
  pinReviewRange,
  pinReviewTarget,
  refreshReview,
  selectReviewFile
} from './review'
import {
  $reviewPin,
  $reviewPinDrift,
  $reviewPinUnavailable,
  $reviewTurnRecords,
  recordedTurnForMessage,
  settledTurnsIn,
  turnPin
} from './review-range'
import { $currentCwd } from './session'
import { $sessionStates } from './session-states'

vi.mock('@/lib/oneshot', () => ({ requestOneShot: vi.fn() }))
vi.mock('./coding-status', () => ({ refreshRepoStatus: vi.fn(), repoStatusForCwd: () => ({ get: () => null }) }))

const tree = (n: number) => String(n).repeat(40)
const flush = () => new Promise(resolve => setTimeout(resolve, 0))

type Stub = Record<string, ReturnType<typeof vi.fn>>

function stubReview(over: Stub = {}): Stub {
  const review: Stub = {
    list: vi.fn(async () => ({ base: null, files: [] })),
    diff: vi.fn(async () => ''),
    revParse: vi.fn(async () => null),
    shipInfo: vi.fn(async () => ({ ghReady: false, pr: null })),
    ...over
  }

  ;(window as unknown as { hermesDesktop?: unknown }).hermesDesktop = { git: { review } }

  return review
}

const state = (busy: boolean, prompt: string, cwd = '/repo'): ClientSessionState =>
  ({
    busy,
    cwd,
    messages: [{ id: `u-${prompt}`, parts: [{ text: prompt, type: 'text' }], role: 'user' }]
  }) as unknown as ClientSessionState

/** Play one turn on runtime `rt`: busy rises (start snapshot), then settles (end snapshot). */
async function playTurn(prompt: string) {
  $sessionStates.set({ rt: state(true, prompt) })
  await flush()
  $sessionStates.set({ rt: state(false, prompt) })
  await flush()
  await flush()
}

beforeEach(() => {
  $reviewOpen.set(true)
  $reviewScope.set('uncommitted')
  $reviewScopeCwd.set(null)
  $currentCwd.set('/repo')
  $sessionStates.set({})
  $reviewTurnRecords.set([])
  clearReviewPin()
})

afterEach(() => {
  delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
})

describe('a past turn', () => {
  it('offers a historical diff only for its exact reply, runtime and working directory', async () => {
    let shot = 0
    stubReview({ snapshot: vi.fn(async () => ({ head: 'h', tree: tree(++shot) })) })
    for (const id of ['first', 'second']) {
      $sessionStates.set({ rt: state(true, 'same prompt') })
      const settled = state(false, 'same prompt')
      const reply = { id, role: 'assistant' as const, parts: [] }
      $sessionStates.set({ rt: { ...settled, messages: [...settled.messages, reply] } })
      await flush()
    }
    const records = $reviewTurnRecords.get()
    const shown = [{ id: 'first', role: 'assistant' }, { id: 'missing', role: 'assistant' }]
    const scope = (runtimeId: string, cwd: string) => ({ conversation: null, cwd, owner: null, runtimeId })
    const linked = (runtimeId: string, cwd: string, id: string) =>
      recordedTurnForMessage(records, scope(runtimeId, cwd), shown, id)
    expect(linked('rt', '/repo', 'first')).toMatchObject({ base: tree(1), head: tree(2) })
    expect(linked('other', '/repo', 'first')).toBeNull()
    expect(linked('rt', '/other', 'first')).toBeNull()
    expect(linked('rt', '/repo', 'missing')).toBeNull()
  })

  it('pins exactly that turn after later turns ran, and says so when its snapshot is gone', async () => {
    // Trees advance one per snapshot; 4→5 is an edit made outside the agent between turns two and three.
    const trees = [1, 2, 2, 3, 5, 6, 6, 7, 7, 8].map(tree)
    const heads = ['h1', 'h1', 'h1', 'h2', 'h2', 'h2', 'h2', 'h2', 'h2', 'h2']
    let shot = 0
    const review = stubReview({ snapshot: vi.fn(async () => ({ head: heads[shot], tree: trees[shot++] })) })

    for (const prompt of ['one', 'two', 'three', 'four', 'five']) {
      await playTurn(prompt)
    }

    const turns = settledTurnsIn('/repo', null, $reviewTurnRecords.get())
    expect(turns.map(record => record.prompt)).toEqual(['five', 'four', 'three', 'two', 'one'])

    const two = turnPin(turns[3], $reviewTurnRecords.get())
    expect(two).toMatchObject({ base: tree(2), head: tree(3), startHead: 'h1', endHead: 'h2', changedBefore: false })
    expect(turnPin(turns[2], $reviewTurnRecords.get())?.changedBefore).toBe(true)

    review.list.mockResolvedValueOnce({
      base: tree(2),
      files: [{ added: 1, path: 'turn2.py', removed: 0, staged: false, status: 'M' }]
    })
    pinReviewRange(two!)
    await flush()

    expect($reviewScope.get()).toBe('range')
    expect(review.list).toHaveBeenLastCalledWith('/repo', 'range', `${tree(2)}..${tree(3)}`)
    expect($reviewPinUnavailable.get()).toBe(false)

    review.list.mockResolvedValueOnce({ base: null, files: [], unavailable: 'missing' })
    await refreshReview()
    expect($reviewPinUnavailable.get()).toBe(true)

    clearReviewPin()
    expect($reviewScope.get()).toBe('uncommitted')
    expect($reviewPin.get()).toBeNull()
  })

  it('drops historical rows before the working tree becomes editable', async () => {
    const row = { added: 1, path: 'historical.py', removed: 0, staged: false, status: 'M' }
    stubReview({ list: vi.fn(async () => ({ base: tree(1), files: [row] })) })
    pinReviewRange({ base: tree(1), cwd: '/repo', head: tree(2), kind: 'turn', owner: null } as never)
    await flush()
    expect($reviewFiles.get()).toEqual([row])
    clearReviewPin()
    expect($reviewScope.get()).toBe('uncommitted')
    expect($reviewFiles.get()).toEqual([])
    await flush()
  })

  it('cannot reopen editable rows from a folder left while closed', async () => {
    const row = { added: 1, path: 'old.py', removed: 0, staged: false, status: 'M' }
    const review = stubReview({ list: vi.fn(async () => ({ base: null, files: [row] })) })
    await refreshReview()
    expect($reviewFiles.get()).toEqual([row])
    closeReview()
    $currentCwd.set('/elsewhere')
    review.list.mockResolvedValue({ base: null, files: [] })
    openReview()
    expect($reviewFiles.get()).toEqual([])
    await flush()
  })

  it('retains only the same snapshot on a failed refresh and retries a failed first read', async () => {
    const row = { added: 1, path: 'old.py', removed: 0, staged: false, status: 'M' }
    const pin = { base: tree(1), cwd: '/repo', head: tree(2), kind: 'turn', owner: null } as const
    const review = stubReview({ list: vi.fn(async () => ({ base: tree(1), files: [row] })) })
    pinReviewRange(pin as never)
    await flush()
    review.list.mockRejectedValueOnce(new Error('Review range read failed'))
    await refreshReview()
    expect($reviewFiles.get()).toEqual([row])
    expect($reviewPinUnavailable.get()).toBe(false)

    review.list.mockRejectedValueOnce(new Error('Review range read failed'))
    pinReviewRange({ ...pin, head: tree(3) } as never)
    await flush()
    expect($reviewFiles.get()).toEqual([])
    expect($reviewPinUnavailable.get()).toBe(false)
    expect($reviewRangeReadFailed.get()).toBe(true)
    await refreshReview()
    expect($reviewRangeReadFailed.get()).toBe(false)
    expect($reviewFiles.get()).toEqual([row])
  })

  it('says a pinned turn is gone when its snapshot disappears between the list and a diff', async () => {
    const row = { added: 1, path: 'turn.py', removed: 0, staged: false, status: 'M' }
    const pin = { base: tree(1), cwd: '/repo', head: tree(2), kind: 'turn', owner: null } as const
    const newer = { ...pin, base: tree(3), head: tree(4) }
    let failDiff: (error: Error) => void = () => {}
    let answerOldList: (value: unknown) => void = () => {}
    const review = stubReview({ list: vi.fn(async () => ({ base: tree(1), files: [row] })) })

    // The list answered, then the snapshot went: the diff fails. Unavailable, rows and selection cleared,
    // and an older list still in flight (read before the prune) cannot restore them.
    pinReviewRange(pin as never)
    await flush()
    review.list.mockImplementationOnce(() => new Promise(resolve => (answerOldList = resolve)))
    void refreshReview()
    review.diff.mockRejectedValueOnce(new Error('Review range unavailable: missing'))
    await selectReviewFile(row)
    answerOldList({ base: tree(1), files: [row] })
    await flush()
    expect($reviewPinUnavailable.get()).toBe(true)
    expect($reviewFiles.get()).toEqual([])
    expect($reviewSelectedPath.get()).toBeNull()
    expect($reviewDiff.get()).toBeNull()

    // A failing diff for the old pin that answers after a newer pin and selection touches neither.
    pinReviewRange(pin as never)
    await flush()
    review.diff.mockImplementationOnce(() => new Promise((_, reject) => (failDiff = reject)))
    const stale = selectReviewFile(row)
    pinReviewRange(newer as never)
    await flush()
    review.diff.mockResolvedValueOnce('newer diff')
    await selectReviewFile(row)
    failDiff(new Error('Review range unavailable: missing'))
    await stale
    expect($reviewPin.get()).toMatchObject({ base: tree(3) })
    expect($reviewPinUnavailable.get()).toBe(false)
    expect($reviewFiles.get()).toEqual([row])
    expect($reviewSelectedPath.get()).toBe('turn.py')
    expect($reviewDiff.get()).toBe('newer diff')

    // A connection error says nothing about snapshot retention. Leave the list available to retry.
    review.diff.mockRejectedValueOnce(new Error('Connection lost'))
    await selectReviewFile(row)
    expect($reviewPinUnavailable.get()).toBe(false)
    expect($reviewFiles.get()).toEqual([row])
    expect($reviewDiffFailed.get()).toBe(true)

    // Outside a pin a failed diff is a failed read too, never an empty diff.
    clearReviewPin()
    await flush()
    review.diff.mockRejectedValueOnce(new Error('git failed'))
    await selectReviewFile(row)
    expect($reviewPinUnavailable.get()).toBe(false)
    expect($reviewSelectedPath.get()).toBe('turn.py')
    expect($reviewDiff.get()).toBeNull()
    expect($reviewDiffFailed.get()).toBe(true)
  })

  it('clears the selection when the list confirms the current pin gone, even past a newer selection', async () => {
    const row = { added: 1, path: 'turn.py', removed: 0, staged: false, status: 'M' }
    const pin = { base: tree(1), cwd: '/repo', head: tree(2), kind: 'turn', owner: null } as const
    const newer = { ...pin, base: tree(3), head: tree(4) }
    let answerList: (value: unknown) => void = () => {}
    const review = stubReview({ list: vi.fn(async () => ({ base: tree(1), files: [row] })) })

    pinReviewRange(pin as never)
    await flush()

    // The list is in flight when a newer selection (persisted) starts; the list then says the
    // pinned snapshot is gone. The selection still goes: it can never diff in this range.
    review.list.mockImplementationOnce(() => new Promise(resolve => (answerList = resolve)))
    const listing = refreshReview()
    review.diff.mockImplementationOnce(() => new Promise(() => {}))
    void selectReviewFile(row)
    expect($reviewSelectedPath.get()).toBe('turn.py')
    answerList({ base: null, files: [], unavailable: 'missing' })
    await listing
    expect($reviewPinUnavailable.get()).toBe(true)
    expect($reviewSelectedPath.get()).toBeNull()
    expect(localStorage.getItem('hermes.desktop.reviewSelectedPath')).toBeNull()
    expect($reviewDiff.get()).toBeNull()

    // A missing answer for a pin the pane has since left touches nothing on the new pin.
    pinReviewRange(pin as never)
    await flush()
    review.list.mockImplementationOnce(() => new Promise(resolve => (answerList = resolve)))
    const stale = refreshReview()
    pinReviewRange(newer as never)
    await flush()
    review.diff.mockResolvedValueOnce('newer diff')
    await selectReviewFile(row)
    answerList({ base: null, files: [], unavailable: 'missing' })
    await stale
    expect($reviewPinUnavailable.get()).toBe(false)
    expect($reviewFiles.get()).toEqual([row])
    expect($reviewSelectedPath.get()).toBe('turn.py')
    expect($reviewDiff.get()).toBe('newer diff')
  })

  it('keeps a turn whose snapshot failed listed as not recorded instead of guessing its range', async () => {
    stubReview({ snapshot: vi.fn(async () => null) })
    await playTurn('huge untracked tree')

    const [record] = settledTurnsIn('/repo', null, $reviewTurnRecords.get())
    expect(record?.prompt).toBe('huge untracked tree')
    expect(turnPin(record!, $reviewTurnRecords.get())).toBeNull()
  })
})

describe('a chosen base', () => {
  it('pins the resolved id, discloses a moved ref without changing the comparison, and refuses unknown refs', async () => {
    const review = stubReview({
      resolveTarget: vi
        .fn()
        .mockResolvedValueOnce({ error: 'unknown' })
        .mockResolvedValueOnce({ head: tree(9), mode: 'mergeBase', ref: 'release/1.2', sha: tree(1), target: tree(2) })
        .mockResolvedValue({ head: tree(9), mode: 'mergeBase', ref: 'release/1.2', sha: tree(3), target: tree(4) })
    })

    expect(await pinReviewTarget('nope', 'mergeBase')).toBe('unknown')
    expect($reviewScope.get()).toBe('uncommitted')
    expect($reviewPin.get()).toBeNull()

    expect(await pinReviewTarget('release/1.2', 'mergeBase')).toBeNull()
    await flush()
    expect(review.list).toHaveBeenLastCalledWith('/repo', 'range', `${tree(1)}..${tree(9)}`)
    expect($reviewPinDrift.get()).toEqual({ gone: false, head: tree(9), sha: tree(3), target: tree(4) })
    expect($reviewPin.get()).toMatchObject({ base: tree(1), head: tree(9), target: tree(2) })

    adoptMovedReviewTarget()
    await flush()
    expect($reviewPin.get()).toMatchObject({ base: tree(3), head: tree(9), target: tree(4) })
    expect(review.list).toHaveBeenLastCalledWith('/repo', 'range', `${tree(3)}..${tree(9)}`)
  })

  it('names one tip for the list, a diff and the review request after HEAD moves, and discloses a new merge base with the ref unchanged', async () => {
    // Pinned at HEAD=8 (base 1); then HEAD advances to 9 and a merge moves the merge base to 5,
    // while release/1.2 itself still names commit 2.
    const resolveTarget = vi
      .fn()
      .mockResolvedValueOnce({ head: tree(8), mode: 'mergeBase', ref: 'release/1.2', sha: tree(1), target: tree(2) })
      .mockResolvedValue({ head: tree(9), mode: 'mergeBase', ref: 'release/1.2', sha: tree(5), target: tree(2) })
    const review = stubReview({
      list: vi.fn(async () => ({
        base: tree(1),
        files: [{ added: 1, path: 'a.py', removed: 0, staged: false, status: 'M' }]
      })),
      resolveTarget,
      revParse: vi.fn(async () => tree(9))
    })

    expect(await pinReviewTarget('release/1.2', 'mergeBase')).toBeNull()
    await flush()

    const spec = `${tree(1)}..${tree(8)}`
    expect(review.list).toHaveBeenLastCalledWith('/repo', 'range', spec)
    await selectReviewFile($reviewFiles.get()[0]!)
    expect(review.diff).toHaveBeenLastCalledWith('/repo', 'a.py', 'range', spec, false)
    await expect(pinnedReviewEnds()).resolves.toMatchObject({ base: tree(1), head: tree(8) })
    expect(review.revParse).not.toHaveBeenCalledWith('/repo', 'HEAD')

    expect($reviewPinDrift.get()).toEqual({ gone: false, head: tree(9), sha: tree(5), target: tree(2) })
    expect($reviewPin.get()).toMatchObject({ base: tree(1), head: tree(8), target: tree(2) })

    adoptMovedReviewTarget()
    await flush()
    expect(review.list).toHaveBeenLastCalledWith('/repo', 'range', `${tree(5)}..${tree(9)}`)
    await expect(pinnedReviewEnds()).resolves.toMatchObject({ base: tree(5), head: tree(9) })
    expect($reviewPinDrift.get()).toBeNull()
  })

  it('drops a base that answers after a newer choice in the same repository', async () => {
    // Each submission waits until the test answers it; a pinned ref's drift re-check never answers.
    const answers = new Map<string, (value: unknown) => void>()
    stubReview({ resolveTarget: vi.fn((_cwd: string, ref: string) => new Promise(resolve => answers.set(ref, resolve))) })
    const answer = (n: number) =>
      answers.get(`r${n}`)!({ head: tree(9), mode: 'mergeBase', ref: `r${n}`, sha: tree(n), target: tree(n) })

    // Two submissions answered out of order: only the later one pins.
    const older = pinReviewTarget('r1', 'mergeBase')
    const newer = pinReviewTarget('r2', 'mergeBase')
    answer(2)
    expect(await newer).toBeNull()
    answer(1)
    expect(await older).toBeNull()
    expect($reviewPin.get()).toMatchObject({ base: tree(2), ref: 'r2' })

    // A pin chosen while a base resolves wins; so does a reset; so does a scope tab.
    const overtakenByPin = pinReviewTarget('r3', 'mergeBase')
    pinReviewRange({
      base: tree(5),
      cwd: '/repo',
      head: tree(9),
      kind: 'target',
      mode: 'mergeBase',
      owner: null,
      ref: 'r5',
      target: tree(5)
    })
    answer(3)
    await overtakenByPin
    expect($reviewPin.get()).toMatchObject({ base: tree(5), ref: 'r5' })

    const overtakenByReset = pinReviewTarget('r4', 'mergeBase')
    clearReviewPin()
    answer(4)
    await overtakenByReset
    expect($reviewPin.get()).toBeNull()
    expect($reviewScope.get()).toBe('uncommitted')

    const overtakenByScope = pinReviewTarget('r6', 'mergeBase')
    $reviewScope.set('branch')
    answers.get('r6')!({ error: 'unknown' })
    expect(await overtakenByScope).toBeNull()
    expect($reviewPin.get()).toBeNull()
    expect($reviewScope.get()).toBe('branch')
  })

  it('never follows the pane to another repository', async () => {
    stubReview({
      resolveTarget: vi.fn(async () => ({ head: tree(2), mode: 'commit', ref: 'v1', sha: tree(1), target: tree(1) }))
    })

    await pinReviewTarget('v1', 'commit')
    expect($reviewScope.get()).toBe('range')

    $currentCwd.set('/other-repo')
    expect($reviewPin.get()).toBeNull()
    expect($reviewScope.get()).toBe('uncommitted')
  })
})
