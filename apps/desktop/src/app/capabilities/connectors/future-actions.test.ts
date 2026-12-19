import type { ConnectorPolicyGetResult } from '@hermes/shared'
import { describe, expect, it } from 'vitest'

import { connectorFutureActions, connectorToolRows, readPolicy } from './data/join'

const policyWith = (orgTags: { disable?: string[]; enable?: string[] } | null): ConnectorPolicyGetResult => ({
  effective: { issued_at_ms: 0, mode: 'unrestricted', revision: 'r', version: 1 },
  layers: [
    ...(orgTags
      ? [
          {
            body: { connectors: ['linear'], mode: 'allow' as const, tags: orgTags, tools: {} },
            kind: 'org' as const,
            revision: 'o1'
          }
        ]
      : []),
    {
      body: { disabled_connectors: [], mode: 'deny' as const, tools: { linear: ['delete_issue'] } },
      kind: 'member' as const,
      revision: 'm1'
    }
  ]
})

const tool = (slug: string, facet: string, hints: string[]) => ({
  categories: [],
  deprecated: false,
  description: slug,
  facet,
  hints,
  name: slug,
  slug
})

describe('what a hosted app does with actions it adds later', () => {
  it('says new actions arrive on and marks review-before-on unsupported when no org rule applies', () => {
    const future = connectorFutureActions(readPolicy(policyWith(null)), true)

    expect(future).toEqual({ orgAllowsOnly: [], orgBlocks: [], reviewedOnly: 'unsupported', rulesKnown: true })
  })

  it('quotes an org read-only rule, and that rule keeps a new write and an unclassified action locked off', () => {
    const policy = readPolicy(policyWith({ enable: ['readOnlyHint'] }))
    const future = connectorFutureActions(policy, true)

    expect(future.orgAllowsOnly).toEqual([['readOnlyHint']])

    // The same server rule, applied to actions that were not in the list when it was written.
    const rows = connectorToolRows(policy, 'linear', [
      tool('list_issues', 'read', ['readOnlyHint']),
      tool('create_issue', 'write', ['createHint']),
      tool('mystery_action', 'unclassified', [])
    ])

    expect(rows.map(row => [row.slug, row.on, row.lockedBy])).toEqual([
      ['list_issues', true, null],
      ['create_issue', false, 'org'],
      ['mystery_action', false, 'org']
    ])
  })

  it('reports the org rules unknown instead of guessing when they could not be read', () => {
    const future = connectorFutureActions(readPolicy(policyWith({ disable: ['destructiveHint'] })), false)

    expect(future).toMatchObject({ orgAllowsOnly: [], orgBlocks: [], rulesKnown: false })
  })
})
