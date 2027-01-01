import assert from 'node:assert/strict'

import { test } from 'vitest'

import { fetchAllProfilesAggregatePerProfile } from './profile-session-routing'

test('a folder shared by two profiles is archived only when both archived it', async () => {
  for (const archived of [['default'], ['work'], ['default', 'work']]) {
    const result = (await fetchAllProfilesAggregatePerProfile(
      '/api/profiles/projects/tree?preview_limit=2',
      ['default', 'work'],
      async profile => ({
        projects: [
          {
            id: '/repo',
            mergeKey: '/repo',
            path: '/repo',
            isAuto: true,
            ...(archived.includes(profile) && { inArchivedProject: true })
          }
        ],
        errors: []
      })
    )) as any

    assert.equal(Boolean(result.projects[0].inArchivedProject), archived.length === 2)
  }
})
