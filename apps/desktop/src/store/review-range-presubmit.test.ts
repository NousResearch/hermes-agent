// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import {
  $reviewTurnRecords,
  beginReviewTurn,
  endReviewTurn,
  type ReviewGitOwner,
  snapshotTurnStartBeforeSubmit
} from './review-range'

// A send's pre-submit snapshot binds only the turn that send starts, on the same machine and
// folder, and only if it arrived before the prompt left. Anything else leaves the start unavailable
// rather than taking a later snapshot or reading another machine.

const east: ReviewGitOwner = { connectionId: 'gw-east', profile: 'default' }
const west: ReviewGitOwner = { connectionId: 'gw-west', profile: 'default' }
const tree = (name: string) => name.padEnd(40, '0')

const bridges = vi.hoisted(() => new Map<string, { review: { snapshot: ReturnType<typeof vi.fn> } }>())

vi.mock('@/lib/desktop-git', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  desktopGitFor: (owner: { connectionId: string }) => bridges.get(owner.connectionId)
}))

let release: (() => void) | null = null
let eastSnapshot: ReturnType<typeof vi.fn>
let westSnapshot: ReturnType<typeof vi.fn>

beforeEach(() => {
  eastSnapshot = vi.fn(async () => ({ head: 'h', tree: tree('east') }))
  westSnapshot = vi.fn(async () => ({ head: 'h', tree: tree('west') }))
  bridges.set('gw-east', { review: { snapshot: eastSnapshot } })
  bridges.set('gw-west', { review: { snapshot: westSnapshot } })
  $reviewTurnRecords.set([])
})

afterEach(() => {
  release?.()
  bridges.clear()
})

it('leaves the start unavailable past the bounded wait, or on another machine, never snapshotting again', async () => {
  // Slow: the snapshot answers (with the agent's edit in it) only after the send stopped waiting.
  eastSnapshot.mockImplementationOnce(
    () => new Promise(resolve => (release = () => resolve({ head: 'h', tree: tree('edited') })))
  )
  const slow = snapshotTurnStartBeforeSubmit('rt-slow', '/repo', east, 10)
  await slow.ready
  beginReviewTurn('rt-slow', '/repo', 'slow', east)
  release!()
  await endReviewTurn('rt-slow', { id: 'reply-slow' })

  // Wrong machine: the turn's events prove it runs on west, not where the send snapshotted.
  const moved = snapshotTurnStartBeforeSubmit('rt-moved', '/repo', east)
  await moved.ready
  beginReviewTurn('rt-moved', '/repo', 'moved', west)
  await endReviewTurn('rt-moved', { id: 'reply-moved' })

  expect($reviewTurnRecords.get()).toMatchObject([
    { prompt: 'slow', start: null, end: { tree: tree('east') } },
    { prompt: 'moved', start: null, end: { tree: tree('west') } }
  ])
  // east: the two sends' pre-submit snapshots and the slow turn's settle, nothing at either begin.
  expect(eastSnapshot).toHaveBeenCalledTimes(3)
  // west: only the moved turn's settle, never a substitute start.
  expect(westSnapshot).toHaveBeenCalledTimes(1)
})

it('drops a refused send’s snapshot, so a retry or later turn binds its own', async () => {
  const refused = snapshotTurnStartBeforeSubmit('rt-a', '/repo', east)
  await refused.ready
  refused.discard()

  eastSnapshot.mockResolvedValueOnce({ head: 'h', tree: tree('retry') })
  const retry = snapshotTurnStartBeforeSubmit('rt-a', '/repo', east)
  await retry.ready
  refused.discard() // a late cleanup of the refused attempt never drops the retry's snapshot
  beginReviewTurn('rt-a', '/repo', 'retry', east)
  await endReviewTurn('rt-a', { id: 'reply-retry' })

  expect($reviewTurnRecords.get()).toMatchObject([{ prompt: 'retry', start: { tree: tree('retry') } }])
  // refused start + retry start + settle: the retried turn's begin took nothing more.
  expect(eastSnapshot).toHaveBeenCalledTimes(3)
})
