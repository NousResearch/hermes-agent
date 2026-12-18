// The Review pane's pull-request inbox: open PRs in one repository, sorted by
// why they are yours. One `gh api graphql` request carries four searches; this
// module builds it and folds the answers into one row per PR. Reads only.

/** Why a PR is in your inbox. A PR can carry several. */
export type ReviewResponsibility = 'assigned' | 'authored' | 'personal' | 'team'

export interface ReviewInboxItem {
  author: string
  draft: boolean
  number: number
  reasons: ReviewResponsibility[]
  repo: string
  title: string
  updatedAt: string
  url: string
}

const SEARCH_LIMIT = 50

const PR_FIELDS = 'number title url isDraft updatedAt author { login } repository { nameWithOwner }'

// `user-review-requested` matches only requests naming you; `review-requested`
// also matches requests to a team you are on. The difference is the team ask.
const SEARCHES = {
  personal: 'user-review-requested:@me',
  requested: 'review-requested:@me',
  assigned: 'assignee:@me',
  authored: 'author:@me'
} as const

export type ReviewInboxBucket = keyof typeof SEARCHES

/** One GraphQL document asking all four questions about one repository. */
export function reviewInboxQuery(nameWithOwner: string): string {
  const fields = Object.entries(SEARCHES).map(([alias, qualifier]) => {
    const q = `repo:${nameWithOwner} is:pr is:open ${qualifier}`

    return (
      `${alias}: search(query: ${JSON.stringify(q)}, type: ISSUE, first: ${SEARCH_LIMIT}) ` +
      `{ nodes { ... on PullRequest { ${PR_FIELDS} } } }`
    )
  })

  return `query {\n${fields.join('\n')}\n}`
}

const ORDER: ReviewResponsibility[] = ['personal', 'team', 'assigned', 'authored']

/** Fold the four search answers into one row per PR. A PR both assigned to you
 *  and awaiting your review is one row with both reasons, never two. A review
 *  request reached through a team is `team` only when no request names you. */
export function mergeReviewInbox(data: Partial<Record<ReviewInboxBucket, unknown>>): ReviewInboxItem[] {
  const byKey = new Map<string, ReviewInboxItem>()
  const reasonsFor = new Map<string, Set<ReviewResponsibility>>()

  const nodesOf = (bucket: ReviewInboxBucket): Record<string, unknown>[] => {
    const nodes = (data[bucket] as { nodes?: unknown } | undefined)?.nodes

    return Array.isArray(nodes) ? nodes.filter((n): n is Record<string, unknown> => !!n && typeof n === 'object') : []
  }

  const add = (node: Record<string, unknown>, reason: ReviewResponsibility) => {
    const repo = String((node.repository as { nameWithOwner?: unknown } | undefined)?.nameWithOwner ?? '')
    const number = Number(node.number) || 0

    if (!repo || !number) {
      return
    }

    const key = `${repo}#${number}`

    if (!byKey.has(key)) {
      byKey.set(key, {
        author: String((node.author as { login?: unknown } | undefined)?.login ?? ''),
        draft: Boolean(node.isDraft),
        number,
        reasons: [],
        repo,
        title: String(node.title ?? ''),
        updatedAt: String(node.updatedAt ?? ''),
        url: String(node.url ?? '')
      })
      reasonsFor.set(key, new Set())
    }

    reasonsFor.get(key)!.add(reason)
  }

  const personal = new Set<string>()

  for (const node of nodesOf('personal')) {
    add(node, 'personal')
    personal.add(`${(node.repository as { nameWithOwner?: string })?.nameWithOwner}#${Number(node.number)}`)
  }

  for (const node of nodesOf('requested')) {
    const key = `${(node.repository as { nameWithOwner?: string })?.nameWithOwner}#${Number(node.number)}`

    if (!personal.has(key)) {
      add(node, 'team')
    }
  }

  for (const node of nodesOf('assigned')) {
    add(node, 'assigned')
  }

  for (const node of nodesOf('authored')) {
    add(node, 'authored')
  }

  const items = [...byKey.entries()].map(([key, item]) => ({
    ...item,
    reasons: ORDER.filter(reason => reasonsFor.get(key)!.has(reason))
  }))

  // Most pressing responsibility first, then most recently touched.
  return items.sort(
    (a, b) => ORDER.indexOf(a.reasons[0]) - ORDER.indexOf(b.reasons[0]) || b.updatedAt.localeCompare(a.updatedAt)
  )
}
