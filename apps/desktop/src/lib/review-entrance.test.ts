import { beforeEach, describe, expect, it } from 'vitest'

import {
  claimReviewEntrance,
  markReviewArrival,
  resetReviewEntrancesForTests,
  REVIEW_ENTRANCE_DURATION_MS,
  REVIEW_ENTRANCE_FRESH_MS,
  settleReviewEntrance
} from './review-entrance'

beforeEach(() => resetReviewEntrancesForTests())

describe('review entrance registry', () => {
  it('never plays a review the live handler did not mark (history, hydration)', () => {
    expect(claimReviewEntrance('review-summary-1', 10)).toBeNull()
  })

  it('plays a freshly arrived review from the start on its first mount', () => {
    markReviewArrival('review-summary-1', 1000)

    expect(claimReviewEntrance('review-summary-1', 1016)).toBe(0)
  })

  it('resumes the same clock on a remount mid-flight instead of restarting', () => {
    markReviewArrival('review-summary-1', 1000)
    claimReviewEntrance('review-summary-1', 1000)

    expect(claimReviewEntrance('review-summary-1', 1300)).toBe(300)
  })

  it('renders settled on every mount after the entrance has run out', () => {
    markReviewArrival('review-summary-1', 1000)
    claimReviewEntrance('review-summary-1', 1000)

    expect(claimReviewEntrance('review-summary-1', 1000 + REVIEW_ENTRANCE_DURATION_MS)).toBeNull()
    // Forgotten: even a clock that ran backwards cannot revive it.
    expect(claimReviewEntrance('review-summary-1', 1001)).toBeNull()
  })

  it('treats a review first seen long after it arrived (opened from another chat) as history', () => {
    markReviewArrival('review-summary-1', 1000)

    expect(claimReviewEntrance('review-summary-1', 1001 + REVIEW_ENTRANCE_FRESH_MS)).toBeNull()
    expect(claimReviewEntrance('review-summary-1', 1002 + REVIEW_ENTRANCE_FRESH_MS)).toBeNull()
  })

  it('spends the entrance for good once settled early (reduced motion, paused renderer)', () => {
    markReviewArrival('review-summary-1', 1000)
    claimReviewEntrance('review-summary-1', 1000)
    settleReviewEntrance('review-summary-1')

    expect(claimReviewEntrance('review-summary-1', 1010)).toBeNull()
  })

  it('prunes arrivals nobody ever mounted', () => {
    markReviewArrival('review-summary-old', 0)
    markReviewArrival('review-summary-new', 120_000)

    expect(claimReviewEntrance('review-summary-old', 120_000)).toBeNull()
    expect(claimReviewEntrance('review-summary-new', 120_000)).toBe(0)
  })
})
