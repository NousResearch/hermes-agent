import { afterEach, describe, expect, it } from 'vitest'

import { removeProjectTreeSessionRow } from './project-tree-delta'
import { $projectTree } from './projects'

afterEach(() => {
  $projectTree.set([])
})

describe('removeProjectTreeSessionRow truncation ambiguity', () => {
  it('returns ambiguous: true when a deleted session is absent from a truncated owner project', () => {
    $projectTree.set([
      {
        connectionId: 'local',
        hasMore: true,
        id: 'proj-1',
        label: 'App',
        path: '/app',
        previewSessions: [],
        profile: 'default',
        repos: [],
        sessionCount: 30,
        sessionIds: ['s-1']
      }
    ])

    const result = removeProjectTreeSessionRow({ connectionId: 'local', profile: 'default' }, 'off-page-deleted')
    expect(result).toEqual({ ambiguous: true, removed: false })
  })

  it('returns ambiguous: false when no owner project is truncated and the session is absent', () => {
    $projectTree.set([
      {
        connectionId: 'local',
        hasMore: false,
        id: 'proj-1',
        label: 'App',
        path: '/app',
        previewSessions: [],
        profile: 'default',
        repos: [],
        sessionCount: 1,
        sessionIds: ['s-1']
      }
    ])

    const result = removeProjectTreeSessionRow({ connectionId: 'local', profile: 'default' }, 'other-session')
    expect(result).toEqual({ ambiguous: false, removed: false })
  })
})
