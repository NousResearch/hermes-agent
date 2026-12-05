import { beforeEach, describe, expect, it } from 'vitest'

import {
  $projectsChangeTick,
  $sessionsChangeTick,
  createProjectsChangeBatch,
  createSessionsChangeBatch,
  isDeltaTargetCurrent,
  mergeProjectsChangeBatch,
  mergeSessionsChangeBatch,
  nextDeltaFenceTick,
  noteChangeNoticeConnectionReady,
  notifyProjectsChanged,
  notifySessionsChanged,
  projectsChangeNoticeForTick,
  projectsNoticeMatchesOwner,
  recordDeltaRefreshCommit,
  resetLiveSync,
  sessionsChangeNoticeForTick,
  sessionsNoticeMatchesOwner
} from './live-sync'

describe('live-sync scoped change notices (HADESK-357)', () => {
  beforeEach(() => {
    resetLiveSync()
    $sessionsChangeTick.set(0)
    $projectsChangeTick.set(0)
  })

  it('keeps legacy empty payloads unscoped with fullRefresh=true', () => {
    notifySessionsChanged()
    const notice = sessionsChangeNoticeForTick($sessionsChangeTick.get())

    expect(notice.profiles).toBeNull()
    expect(notice.changes).toBeNull()
    expect(notice.fullRefresh).toBe(true)
    expect(sessionsNoticeMatchesOwner(notice, 'local', 'default')).toBe(true)
    expect(sessionsNoticeMatchesOwner(notice, 'homelab', 'coder')).toBe(true)
  })

  it('falls back to legacy unscoped when tests bump $sessionsChangeTick directly', () => {
    $sessionsChangeTick.set(42)
    const notice = sessionsChangeNoticeForTick(42)

    expect(notice.fullRefresh).toBe(true)
    expect(notice.profiles).toBeNull()
    expect(sessionsNoticeMatchesOwner(notice, 'local', 'default')).toBe(true)
  })

  it('deduplicates repeated broadcast_id across primary and secondary sockets on one connection', () => {
    notifySessionsChanged(
      {
        broadcast_id: 'bcast-1',
        changes: [{ profile: 'default', seq: 1, session_ids: ['s1'], tree_changed: false }],
        profiles: ['default']
      },
      { connectionId: 'local', replayEpoch: 'ep-1' }
    )
    expect($sessionsChangeTick.get()).toBe(1)

    // Same broadcast arriving on a multiplexed secondary socket (normalized connectionId: null).
    notifySessionsChanged(
      {
        broadcast_id: 'bcast-1',
        changes: [{ profile: 'default', seq: 1, session_ids: ['s1'], tree_changed: false }],
        profiles: ['default']
      },
      { connectionId: null, replayEpoch: 'ep-1' }
    )
    expect($sessionsChangeTick.get()).toBe(1)

    // Same broadcast_id on a DIFFERENT remote connection is distinct and admitted.
    notifySessionsChanged(
      {
        broadcast_id: 'bcast-1',
        changes: [{ profile: 'default', seq: 1, session_ids: ['s9'], tree_changed: false }],
        profiles: ['default']
      },
      { connectionId: 'homelab', replayEpoch: 'ep-home' }
    )
    expect($sessionsChangeTick.get()).toBe(2)
  })

  it('preserves steady-state delta in order, upgrades to fullRefresh on seq gap, and drops stale duplicates', () => {
    notifySessionsChanged(
      {
        broadcast_id: 'b-1',
        changes: [{ profile: 'default', seq: 1, session_ids: ['s1'], tree_changed: false }],
        profiles: ['default']
      },
      { connectionId: 'local', replayEpoch: 'ep-1' }
    )
    let notice = sessionsChangeNoticeForTick($sessionsChangeTick.get())
    expect(notice.fullRefresh).toBe(false)
    expect(notice.changes?.[0]).toMatchObject({
      fullRefresh: false,
      profile: 'default',
      seq: 1,
      sessionIds: ['s1'],
      treeChanged: false
    })

    // In-order seq=2 stays targeted.
    notifySessionsChanged(
      {
        broadcast_id: 'b-2',
        changes: [{ profile: 'default', seq: 2, session_ids: ['s2'], tree_changed: false }],
        profiles: ['default']
      },
      { connectionId: 'local', replayEpoch: 'ep-1' }
    )
    notice = sessionsChangeNoticeForTick($sessionsChangeTick.get())
    expect(notice.fullRefresh).toBe(false)
    expect(notice.changes?.[0]?.sessionIds).toEqual(['s2'])

    // Stale duplicate seq=2 with same replayEpoch is dropped without bumping the tick.
    const tickBeforeStale = $sessionsChangeTick.get()
    notifySessionsChanged(
      {
        broadcast_id: 'b-2-dup',
        changes: [{ profile: 'default', seq: 2, session_ids: ['s2'], tree_changed: false }],
        profiles: ['default']
      },
      { connectionId: 'local', replayEpoch: 'ep-1' }
    )
    expect($sessionsChangeTick.get()).toBe(tickBeforeStale)

    // Sequence gap (seq=2 -> seq=4) forces fullRefresh and treeChanged=true.
    notifySessionsChanged(
      {
        broadcast_id: 'b-4',
        changes: [{ profile: 'default', seq: 4, session_ids: ['s4'], tree_changed: false }],
        profiles: ['default']
      },
      { connectionId: 'local', replayEpoch: 'ep-1' }
    )
    notice = sessionsChangeNoticeForTick($sessionsChangeTick.get())
    expect(notice.fullRefresh).toBe(true)
    expect(notice.changes?.[0]).toMatchObject({
      fullRefresh: true,
      profile: 'default',
      seq: 4,
      treeChanged: true
    })
    expect(notice.changes?.[0]?.sessionIds).toBeUndefined()
  })

  it('handles backend restart replay_epoch reset without misclassifying seq=1 as stale', () => {
    noteChangeNoticeConnectionReady('local', 'epoch-1')
    notifySessionsChanged(
      {
        broadcast_id: 'e1-1',
        changes: [{ profile: 'default', seq: 5, session_ids: ['s1'], tree_changed: false }],
        profiles: ['default']
      },
      { connectionId: 'local', replayEpoch: 'epoch-1' }
    )
    expect($sessionsChangeTick.get()).toBe(1)

    // Backend restarts with a new replay_epoch and seq resets to 1.
    noteChangeNoticeConnectionReady('local', 'epoch-2')
    notifySessionsChanged(
      {
        broadcast_id: 'e2-1',
        changes: [{ profile: 'default', seq: 1, session_ids: ['s2'], tree_changed: false }],
        profiles: ['default']
      },
      { connectionId: 'local', replayEpoch: 'epoch-2' }
    )
    expect($sessionsChangeTick.get()).toBe(2)
    const afterRestart = sessionsChangeNoticeForTick(2)
    expect(afterRestart.fullRefresh).toBe(true)

    // Subsequent in-order seq=2 on epoch-2 resumes targeted delta mode.
    notifySessionsChanged(
      {
        broadcast_id: 'e2-2',
        changes: [{ profile: 'default', seq: 2, session_ids: ['s3'], tree_changed: false }],
        profiles: ['default']
      },
      { connectionId: 'local', replayEpoch: 'epoch-2' }
    )
    const steady = sessionsChangeNoticeForTick($sessionsChangeTick.get())
    expect(steady.fullRefresh).toBe(false)
    expect(steady.changes?.[0]?.sessionIds).toEqual(['s3'])
  })

  it('isolates profiles and connections in owner matchers and batch merging', () => {
    notifySessionsChanged(
      {
        broadcast_id: 'm-1',
        changes: [{ profile: 'coder', seq: 1, session_ids: ['s-c1'], tree_changed: false }],
        profiles: ['coder']
      },
      { connectionId: 'local', replayEpoch: 'ep-1' }
    )
    const n1 = sessionsChangeNoticeForTick($sessionsChangeTick.get())
    expect(sessionsNoticeMatchesOwner(n1, 'local', 'default')).toBe(false)
    expect(sessionsNoticeMatchesOwner(n1, 'local', 'coder')).toBe(true)
    expect(sessionsNoticeMatchesOwner(n1, 'local', '__all__')).toBe(true)
    expect(sessionsNoticeMatchesOwner(n1, 'homelab', 'coder')).toBe(false)

    notifySessionsChanged(
      {
        broadcast_id: 'm-2',
        changes: [{ deleted_ids: ['s-c2'], profile: 'coder', seq: 2, tree_changed: true }],
        profiles: ['coder']
      },
      { connectionId: 'local', replayEpoch: 'ep-1' }
    )
    const n2 = sessionsChangeNoticeForTick($sessionsChangeTick.get())

    const batch = createSessionsChangeBatch()
    mergeSessionsChangeBatch(batch, n1)
    mergeSessionsChangeBatch(batch, n2)
    expect(batch.unscoped).toBe(false)
    const entry = [...batch.byOwner.values()][0]
    expect(entry?.profile).toBe('coder')
    expect([...(entry?.sessionIds ?? [])]).toEqual(['s-c1'])
    expect([...(entry?.deletedIds ?? [])]).toEqual(['s-c2'])
    expect(entry?.treeChanged).toBe(true)
    expect(entry?.fullRefresh).toBe(false)

    notifyProjectsChanged(
      { broadcast_id: 'p-1', profile_seqs: { coder: 1 }, profiles: ['coder'] },
      { connectionId: 'homelab', replayEpoch: 'ep-home' }
    )
    const pNotice = projectsChangeNoticeForTick($projectsChangeTick.get())
    expect(projectsNoticeMatchesOwner(pNotice, 'local', 'coder')).toBe(false)
    expect(projectsNoticeMatchesOwner(pNotice, 'homelab', 'default')).toBe(false)
    expect(projectsNoticeMatchesOwner(pNotice, 'homelab', 'coder')).toBe(true)

    const pBatch = createProjectsChangeBatch()
    mergeProjectsChangeBatch(pBatch, pNotice)
    expect(pBatch.owners.size).toBe(1)
  })

  it('keeps sessionIds and deletedIds mutually exclusive in arrival order during batch merges', () => {
    notifySessionsChanged(
      {
        broadcast_id: 'del-then-create-1',
        changes: [
          {
            deleted_ids: ['s-recreated'],
            profile: 'default',
            seq: 1,
            session_ids: ['s-then-deleted'],
            tree_changed: true
          }
        ],
        profiles: ['default']
      },
      { connectionId: 'local', replayEpoch: 'ep-1' }
    )
    const n1 = sessionsChangeNoticeForTick($sessionsChangeTick.get())

    notifySessionsChanged(
      {
        broadcast_id: 'del-then-create-2',
        changes: [
          {
            deleted_ids: ['s-then-deleted'],
            profile: 'default',
            seq: 2,
            session_ids: ['s-recreated'],
            tree_changed: true
          }
        ],
        profiles: ['default']
      },
      { connectionId: 'local', replayEpoch: 'ep-1' }
    )
    const n2 = sessionsChangeNoticeForTick($sessionsChangeTick.get())

    const batch = createSessionsChangeBatch()
    mergeSessionsChangeBatch(batch, n1)
    mergeSessionsChangeBatch(batch, n2)
    const entry = [...batch.byOwner.values()][0]
    expect([...(entry?.sessionIds ?? [])]).toEqual(['s-recreated'])
    expect([...(entry?.deletedIds ?? [])]).toEqual(['s-then-deleted'])
  })

  it('retains per-owner watermarks across >64 refreshes of other owners without discarding untouched owners', () => {
    const olderTick = nextDeltaFenceTick()

    for (let i = 0; i < 75; i += 1) {
      recordDeltaRefreshCommit({
        connectionId: 'local',
        kind: 'owner',
        profile: `agent-${i}`,
        startedAt: nextDeltaFenceTick(),
        target: 'portalProjects'
      })
    }

    // Untouched owner must remain current even after 75 commits on other owners.
    expect(isDeltaTargetCurrent('portalProjects', { connectionId: 'local', profile: 'untouched' }, olderTick)).toBe(
      true
    )
    // Earliest refreshed owner (agent-0) must still be fenced.
    expect(isDeltaTargetCurrent('portalProjects', { connectionId: 'local', profile: 'agent-0' }, olderTick)).toBe(false)
  })

  it('scopes projectId watermarks independently per project within the same owner', () => {
    const olderTick = nextDeltaFenceTick()

    recordDeltaRefreshCommit({
      connectionId: 'local',
      kind: 'owner',
      profile: 'default',
      projectId: 'proj-a',
      startedAt: nextDeltaFenceTick(),
      target: 'portalProjects'
    })

    expect(
      isDeltaTargetCurrent('portalProjects', { connectionId: 'local', profile: 'default' }, olderTick, 'proj-a')
    ).toBe(false)
    expect(
      isDeltaTargetCurrent('portalProjects', { connectionId: 'local', profile: 'default' }, olderTick, 'proj-b')
    ).toBe(true)
  })
})
