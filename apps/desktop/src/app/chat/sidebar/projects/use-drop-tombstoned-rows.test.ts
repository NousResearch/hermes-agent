// @vitest-environment jsdom
import { act, cleanup, renderHook } from '@testing-library/react'
import { useState } from 'react'
import { afterEach, describe, expect, it } from 'vitest'

import { $removedSessionIds, tombstoneSessions, untombstoneSessions } from '@/store/session-removal'
import { makeCwdSession } from '@/test/session-info'

import { dropTombstonedProjectRows, useDropTombstonedRows } from './use-drop-tombstoned-rows'
import type { SidebarProjectTree } from './workspace-groups'

afterEach(() => {
  cleanup()
  untombstoneSessions([...$removedSessionIds.get()])
})

const project = (ids: string[]): SidebarProjectTree => ({
  id: '/www/app',
  label: 'app',
  path: '/www/app',
  repos: [
    {
      groups: [
        {
          id: 'main',
          isMain: true,
          label: 'main',
          path: '/www/app',
          sessions: ids.map(id => makeCwdSession('/www/app', { id }))
        }
      ],
      id: '/www/app',
      label: 'app',
      path: '/www/app',
      sessionCount: ids.length
    }
  ],
  sessionCount: ids.length
})

const ids = (tree: SidebarProjectTree | null) =>
  tree?.repos.flatMap(repo => repo.groups.flatMap(group => group.sessions.map(session => session.id))) ?? []

describe('dropTombstonedProjectRows', () => {
  it('removes only the newly tombstoned rows and recounts', () => {
    const next = dropTombstonedProjectRows(project(['keep', 'gone']), new Set(['gone']))

    expect(ids(next)).toEqual(['keep'])
    expect(next?.sessionCount).toBe(1)
  })

  it('keeps the same reference when nothing matched', () => {
    const tree = project(['keep'])

    expect(dropTombstonedProjectRows(tree, new Set(['other']))).toBe(tree)
    expect(dropTombstonedProjectRows(null, new Set(['gone']))).toBeNull()
  })
})

describe('useDropTombstonedRows', () => {
  // The held snapshot must not resurrect an archived row once the tree refresh
  // prunes its tombstone: eviction happens on the ADD edge, so the prune (and
  // any later tombstone churn) cannot bring it back.
  it('evicts an archived row from a held snapshot and keeps it out after the tombstone is pruned', () => {
    const { result } = renderHook(() => {
      const [snapshot, setSnapshot] = useState<SidebarProjectTree | null>(project(['keep', 'archived']))
      useDropTombstonedRows(setSnapshot)

      return snapshot
    })

    expect(ids(result.current)).toEqual(['keep', 'archived'])

    act(() => tombstoneSessions(['archived']))
    expect(ids(result.current)).toEqual(['keep'])

    // projects.tree refresh no longer lists the id -> tombstone pruned.
    act(() => $removedSessionIds.set(new Set()))
    expect(ids(result.current)).toEqual(['keep'])
  })
})
