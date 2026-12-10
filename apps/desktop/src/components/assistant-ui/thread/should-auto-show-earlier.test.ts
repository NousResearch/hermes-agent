import { describe, expect, it } from 'vitest'

import {
  PREFETCH_EDGE_PX,
  resolveShowEarlierAction,
  shouldAutoShowEarlier,
  shouldAutoShowNewer
} from './transcript-window'

const settledTop = {
  action: 'dom' as const,
  isAtBottom: false,
  loadSettled: true,
  restorePending: false,
  scrollTop: 0
}

describe('shouldAutoShowEarlier', () => {
  it('pages only for a settled reader at the top edge with older content to show', () => {
    // Reading intent: a scroll into the top edge, or an upward wheel while
    // already clamped there (browsers emit no scroll event at scrollTop 0).
    expect(shouldAutoShowEarlier(settledTop)).toBe(true)
    expect(shouldAutoShowEarlier({ ...settledTop, scrollTop: PREFETCH_EDGE_PX })).toBe(true)
    expect(shouldAutoShowEarlier({ ...settledTop, wheelDeltaY: -40 })).toBe(true)
    expect(shouldAutoShowEarlier({ ...settledTop, action: resolveShowEarlierAction(0, true) })).toBe(true)

    // Every gate that must keep a page from loading on its own.
    expect(shouldAutoShowEarlier({ ...settledTop, action: resolveShowEarlierAction(0, false) })).toBe(false)
    expect(shouldAutoShowEarlier({ ...settledTop, loadSettled: false })).toBe(false)
    expect(shouldAutoShowEarlier({ ...settledTop, restorePending: true })).toBe(false)
    expect(shouldAutoShowEarlier({ ...settledTop, isAtBottom: true })).toBe(false)
    expect(shouldAutoShowEarlier({ ...settledTop, scrollTop: PREFETCH_EDGE_PX + 1 })).toBe(false)
    expect(shouldAutoShowEarlier({ ...settledTop, wheelDeltaY: 40 })).toBe(false)
    expect(shouldAutoShowEarlier({ ...settledTop, wheelDeltaY: 0 })).toBe(false)
  })
})

describe('shouldAutoShowNewer', () => {
  const settledBottom = {
    newerAvailable: true,
    loadSettled: true,
    restorePending: false,
    remaining: 0
  }

  it('pages newer historical content only for a settled reader at the bottom edge moving down', () => {
    expect(shouldAutoShowNewer(settledBottom)).toBe(true)
    expect(shouldAutoShowNewer({ ...settledBottom, remaining: PREFETCH_EDGE_PX })).toBe(true)
    expect(shouldAutoShowNewer({ ...settledBottom, wheelDeltaY: 40 })).toBe(true)

    expect(shouldAutoShowNewer({ ...settledBottom, newerAvailable: false })).toBe(false)
    expect(shouldAutoShowNewer({ ...settledBottom, loadSettled: false })).toBe(false)
    expect(shouldAutoShowNewer({ ...settledBottom, restorePending: true })).toBe(false)
    expect(shouldAutoShowNewer({ ...settledBottom, remaining: PREFETCH_EDGE_PX + 1 })).toBe(false)
    expect(shouldAutoShowNewer({ ...settledBottom, wheelDeltaY: -40 })).toBe(false)
    expect(shouldAutoShowNewer({ ...settledBottom, wheelDeltaY: 0 })).toBe(false)
  })
})
