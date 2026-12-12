// @vitest-environment jsdom
import { beforeEach, describe, expect, it } from 'vitest'

import type { SidebarProjectTree, SidebarSessionGroup } from '@/app/chat/sidebar/projects/workspace-groups'
import type { SessionInfo } from '@/hermes'
import { agentSidebarKey } from '@/store/agent-sidebar-preferences'
import { $portalProjectTrees, setPortalProjectTrees } from '@/store/portal-project-trees'
import { makeSessionInfo } from '@/test/session-info'

const owner = { connectionId: null, profile: 'default' }

function lane(id: string, label: string, sessions: SessionInfo[] = []): SidebarSessionGroup {
  return { id, label, path: `/repo/${id}`, sessions }
}

function tree(id: string, groups: SidebarSessionGroup[]): SidebarProjectTree {
  const sessionCount = groups.reduce((count, group) => count + group.sessions.length, 0)

  return {
    id,
    label: id,
    path: '/repo',
    repos: [{ groups, id: '/repo', label: 'repo', path: '/repo', sessionCount }],
    sessionCount
  }
}

function storedSnapshots() {
  return $portalProjectTrees.get()[agentSidebarKey(owner)] ?? {}
}

describe('setPortalProjectTrees (HADESK-531)', () => {
  beforeEach(() => {
    $portalProjectTrees.set({})
  })

  it('rebuilds hydrated lanes from the fresh tree while keeping their session rows', () => {
    const mainSession = makeSessionInfo({ id: 'main-chat' })
    const featureSession = makeSessionInfo({ id: 'feature-chat' })

    setPortalProjectTrees(
      owner,
      [tree('p1', [lane('main', 'main', [mainSession]), lane('feature', 'fix-dark-mode', [featureSession])])],
      true
    )

    // A full projects.tree refresh adds a lane and relabels an existing one; its preview-only
    // groups carry no rows, so the prior hydrated rows must survive on matching lane ids.
    setPortalProjectTrees(owner, [
      tree('p1', [lane('main', 'main'), lane('feature', 'renamed-feature'), lane('new', 'new-worktree')])
    ])

    const snapshot = storedSnapshots().p1
    const lanes = snapshot.node.repos[0].groups

    expect(snapshot.hydrated).toBe(true)
    expect(lanes.map(entry => entry.id)).toEqual(['main', 'feature', 'new'])
    expect(lanes[0].sessions).toEqual([mainSession])
    expect(lanes[1]).toEqual(expect.objectContaining({ label: 'renamed-feature', path: '/repo/feature' }))
    expect(lanes[1].sessions).toEqual([featureSession])
    expect(lanes[2].sessions).toEqual([])
  })

  it('evicts projects missing from a full projects.tree sync', () => {
    setPortalProjectTrees(
      owner,
      [tree('p1', [lane('main', 'main')]), tree('p2', [lane('feature', 'fix-dark-mode')])],
      true
    )

    expect(Object.keys(storedSnapshots()).sort()).toEqual(['p1', 'p2'])

    setPortalProjectTrees(owner, [tree('p1', [lane('main', 'main')])])

    expect(Object.keys(storedSnapshots())).toEqual(['p1'])
  })
})
