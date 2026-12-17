import { describe, expect, it } from 'vitest'

import type { AgentSidebarOwner } from '@/store/agent-sidebar-preferences'
import type { PortalMembershipUndoTarget } from '@/store/portal-projects-sync'

import {
  applySearchMove,
  hitKey,
  planSearchMove,
  type SearchMoveHit,
  type SearchMoveTarget,
  type SearchMoveWriter,
  undoSearchMove
} from './search-move'

const hermes: AgentSidebarOwner = { connectionId: null, profile: 'default' }
const team: AgentSidebarOwner = { connectionId: 'team-box', profile: 'default' }

const hit = (sessionId: string, owner = hermes): SearchMoveHit => ({
  owner,
  ownerLabel: owner === hermes ? 'Hermes' : 'Hermes · Team box',
  sessionId,
  title: `Chat ${sessionId}`
})

const target: SearchMoveTarget = {
  owner: hermes,
  ownerLabel: 'Hermes',
  project: { backend: true, id: 'launch', name: 'Launch', path: null }
}

/** An in-memory owner: each chat's project, keyed by machine + agent + id like the real store. */
function fakeOwner(busy: Set<string>, failing = new Set<string>()) {
  const projects = new Map<string, null | string>()
  const writes: string[] = []

  const writer: SearchMoveWriter = {
    busy: h => busy.has(h.sessionId),
    currentProjectId: h => projects.get(hitKey(h)) ?? null,
    move: async (h, t) => {
      writes.push(h.sessionId)

      if (failing.has(h.sessionId)) {
        return null
      }

      const before = projects.get(hitKey(h)) ?? null
      projects.set(hitKey(h), t.project.id)

      return { backendSupported: true, fallbackProject: null, storedProjectId: before } as PortalMembershipUndoTarget
    }
  }

  const restore = async (h: SearchMoveHit, undo: PortalMembershipUndoTarget) => {
    projects.set(hitKey(h), (undo.storedProjectId as null | string) ?? null)

    return true
  }

  return { projects, restore, writer, writes }
}

describe('moving checked search results into one project', () => {
  it('moves the movable ones, explains the rest, leaves unchecked hits alone and undoes only its own moves', async () => {
    const busy = new Set(['c3'])
    const owner = fakeOwner(busy)
    owner.projects.set(hitKey(hit('c6')), 'inbox') // listed in the search, never checked
    const checked = [hit('c1'), hit('c2'), hit('c3'), hit('c4'), hit('c5'), hit('t1', team)]

    const preview = planSearchMove(checked, target, owner.writer)
    expect(
      preview.map(group => [group.ownerLabel, group.items.map(item => [item.hit.sessionId, item.verdict])])
    ).toEqual([
      [
        'Hermes',
        [
          ['c1', 'move'],
          ['c2', 'move'],
          ['c3', 'busy'],
          ['c4', 'move'],
          ['c5', 'move']
        ]
      ],
      ['Hermes · Team box', [['t1', 'other-agent']]]
    ])
    expect(owner.writes).toEqual([]) // the preview writes nothing

    const results = await applySearchMove(checked, target, owner.writer)
    const statuses = results.flatMap(group => group.items.map(item => [item.hit.sessionId, item.status]))
    expect(statuses).toEqual([
      ['c1', 'moved'],
      ['c2', 'moved'],
      ['c3', 'skipped'],
      ['c4', 'moved'],
      ['c5', 'moved'],
      ['t1', 'skipped']
    ])
    expect(owner.writes).toEqual(['c1', 'c2', 'c4', 'c5'])
    expect(owner.projects.get(hitKey(hit('c6')))).toBe('inbox')

    // The busy chat finishes its turn before Undo: it was never moved, so Undo does not touch it.
    busy.clear()
    const undone = await undoSearchMove(results, owner.restore)
    expect([...undone.keys()]).toEqual(['c1', 'c2', 'c4', 'c5'].map(id => hitKey(hit(id))))
    expect(['c1', 'c2', 'c3', 'c4', 'c5'].map(id => owner.projects.get(hitKey(hit(id))) ?? null)).toEqual([
      null,
      null,
      null,
      null,
      null
    ])
    expect(owner.projects.get(hitKey(hit('c6')))).toBe('inbox')
    expect(owner.projects.has(hitKey(hit('t1', team)))).toBe(false)
  })

  it('re-judges each chat at its write: one that started a turn after the preview stays, a failed write is reported', async () => {
    const busy = new Set<string>()
    const owner = fakeOwner(busy, new Set(['c2']))
    const checked = [hit('c1'), hit('c2'), hit('c3')]
    expect(planSearchMove(checked, target, owner.writer)[0].items.every(item => item.verdict === 'move')).toBe(true)

    busy.add('c3')
    const results = await applySearchMove(checked, target, owner.writer)
    expect(results[0].items.map(item => [item.hit.sessionId, item.status, item.verdict])).toEqual([
      ['c1', 'moved', 'move'],
      ['c2', 'failed', 'move'],
      ['c3', 'skipped', 'busy']
    ])
    const undone = await undoSearchMove(results, owner.restore)
    expect([...undone.entries()]).toEqual([[hitKey(hit('c1')), 'restored']])
  })
})
