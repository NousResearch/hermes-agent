import { describe, expect, it } from 'vitest'

import { mergeReviewInbox, reviewInboxQuery } from './review-inbox'

const pr = (number: number, updatedAt = '2026-12-01T00:00:00Z') => ({
  author: { login: 'octo-author' },
  isDraft: false,
  number,
  repository: { nameWithOwner: 'example/widgets' },
  title: `Change ${number}`,
  updatedAt,
  url: `https://github.com/example/widgets/pull/${number}`
})

describe('mergeReviewInbox', () => {
  it('separates a team review request from authored work and folds a dual assignment into one row', () => {
    const items = mergeReviewInbox({
      // #7 asks me by name and is also assigned to me.
      personal: { nodes: [pr(7)] },
      // review-requested also matches #7 (named) and #9 (via my team).
      requested: { nodes: [pr(7), pr(9)] },
      assigned: { nodes: [pr(7)] },
      authored: { nodes: [pr(12)] }
    })

    expect(items.map(item => [item.number, item.reasons])).toEqual([
      [7, ['personal', 'assigned']],
      [9, ['team']],
      [12, ['authored']]
    ])
  })

  it('tolerates a missing or malformed bucket', () => {
    expect(mergeReviewInbox({ personal: null, authored: { nodes: [null, pr(3)] } })).toHaveLength(1)
  })
})

describe('reviewInboxQuery', () => {
  it('scopes every search to the one repository the pane shows', () => {
    const query = reviewInboxQuery('example/widgets')

    expect(query.match(/repo:example\/widgets is:pr is:open/g)).toHaveLength(4)
    expect(query).toContain('user-review-requested:@me')
  })
})
