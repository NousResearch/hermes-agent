// @vitest-environment jsdom
import { beforeEach, describe, expect, it } from 'vitest'

import type { HermesReviewInboxItem } from '@/global'
import { $activeGatewayProfile } from '@/store/profile'

import { $reviewInboxPins, filterReviewInbox, toggleReviewInboxPin } from './review-inbox'

const item = (number: number, reasons: HermesReviewInboxItem['reasons']): HermesReviewInboxItem => ({
  author: 'octo-author',
  draft: false,
  number,
  reasons,
  repo: 'example/widgets',
  title: `Change ${number}`,
  updatedAt: '2026-12-01T00:00:00Z',
  url: `https://github.com/example/widgets/pull/${number}`
})

const items = [item(7, ['personal', 'assigned']), item(9, ['team']), item(12, ['authored'])]

describe('review inbox filters', () => {
  beforeEach(() => {
    localStorage.clear()
    $activeGatewayProfile.set('default')
  })

  it('shows a dual assignment once under each of its reasons and keeps team asks apart from authored work', () => {
    expect(filterReviewInbox(items, 'all', new Set()).map(i => i.number)).toEqual([7, 9, 12])
    expect(filterReviewInbox(items, 'personal', new Set()).map(i => i.number)).toEqual([7])
    expect(filterReviewInbox(items, 'assigned', new Set()).map(i => i.number)).toEqual([7])
    expect(filterReviewInbox(items, 'team', new Set()).map(i => i.number)).toEqual([9])
    expect(filterReviewInbox(items, 'authored', new Set()).map(i => i.number)).toEqual([12])
  })

  it('hides every pin when the profile switches and brings them back on return', () => {
    toggleReviewInboxPin(items[1])
    expect(filterReviewInbox(items, 'pinned', $reviewInboxPins.get()).map(i => i.number)).toEqual([9])

    $activeGatewayProfile.set('work')
    expect($reviewInboxPins.get().size).toBe(0)
    expect(filterReviewInbox(items, 'pinned', $reviewInboxPins.get())).toEqual([])

    $activeGatewayProfile.set('default')
    expect(filterReviewInbox(items, 'pinned', $reviewInboxPins.get()).map(i => i.number)).toEqual([9])
  })
})
