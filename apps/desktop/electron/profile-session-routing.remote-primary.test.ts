import assert from 'node:assert/strict'

import { test } from 'vitest'

import {
  canAggregatePinnedRegistryRead,
  uncoveredRegistryConnections,
  withUncoveredConnections
} from './profile-session-routing'

// A remote URL gateway as the registry primary with This device saved beside it (a laptop whose
// Desktop points at a home server). The e2e twin is e2e/core/remote-primary-sidebar-machines.spec.ts.

test('a window on a URL primary keeps This device listed (remote primary, local secondary)', async () => {
  // The registry primary "studio" is a URL gateway the primary backend serves, so it is never a pooled
  // registry source; This device is the one pooled source. Opening a chat on the primary pins the window there.
  const local = {
    connectionId: 'local',
    kind: 'local',
    backends: [{ descriptor: 'local', profileLabel: 'orchestrator' }]
  }
  const owners: string[] = []
  const owner = (id: null | string) => async () => {
    owners.push(String(id))

    return id
  }

  // The pinned primary is what the base aggregate reads: take the aggregate, which splices This device in.
  assert.equal(await canAggregatePinnedRegistryRead('studio', 'orchestrator', [local], false, owner('studio')), true)
  // Any other unpooled gateway still falls back to its own route.
  assert.equal(await canAggregatePinnedRegistryRead('office', 'orchestrator', [local], false, owner('studio')), false)
  assert.equal(await canAggregatePinnedRegistryRead('studio', 'orchestrator', [local], false, owner(null)), false)
  // A pooled pin never resolves the primary's owner.
  owners.length = 0
  assert.equal(await canAggregatePinnedRegistryRead('local', 'orchestrator', [local], false, owner('studio')), true)
  assert.equal(await canAggregatePinnedRegistryRead(null, 'orchestrator', [local], false, owner('studio')), true)
  assert.deepEqual(owners, [])

  // The aggregate names This device uncovered when its source did not answer, so the renderer keeps its rows
  // instead of dropping them; once it answered it is covered.
  const saved = [
    { id: 'local', kind: 'local' },
    { id: 'studio', kind: 'remote' }
  ]
  assert.deepEqual(uncoveredRegistryConnections(saved, new Set(['studio']), false), ['local'])
  assert.deepEqual(uncoveredRegistryConnections(saved, new Set(['studio', 'local']), false), [])
  // A local primary's aggregate read This device itself.
  assert.deepEqual(uncoveredRegistryConnections(saved, new Set(['studio']), true), [])

  // The primary's own route (no pooled source, or the old guard) never read This device either.
  const path = '/api/profiles/sessions/sidebar?recents_profile=all&recents_limit=50'
  const slices = () => ({ recents: { sessions: [] }, cron: { sessions: [] }, messaging: { sessions: [] } })
  const pinnedStudio = withUncoveredConnections({ path }, slices(), saved, 'studio', false) as any
  assert.deepEqual(
    [pinnedStudio.recents, pinnedStudio.cron, pinnedStudio.messaging].map(s => s.uncovered_connections),
    [['local'], ['local'], ['local']]
  )
  // Pinned to This device, its own route covers it and names the primary.
  assert.deepEqual(
    (withUncoveredConnections({ path }, slices(), saved, 'local', false) as any).recents.uncovered_connections,
    ['studio']
  )
  // Unpinned, a remote primary's answer did not read This device; a local primary's did.
  assert.equal(
    (withUncoveredConnections({ path }, slices(), saved, null, false) as any).recents.uncovered_connections.includes(
      'local'
    ),
    true
  )
  assert.equal(
    (withUncoveredConnections({ path }, slices(), saved, null, true) as any).recents.uncovered_connections.includes(
      'local'
    ),
    false
  )
})
