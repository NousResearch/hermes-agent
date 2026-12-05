import { beforeEach, describe, expect, it } from 'vitest'

import {
  $projectsChangeTick,
  $sessionsChangeTick,
  beginDeltaFenceRead,
  createSessionsChangeBatch,
  deltaSessionExclusionKey,
  endDeltaFenceRead,
  isDeltaTargetCurrent,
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

  it('retains a covering partial-exclusion watermark for an active delta even after >64 subsequent partial refreshes', () => {
    const owner = { connectionId: 'local', profile: 'default' }
    const olderTick = nextDeltaFenceTick()

    // Commit 1 covers s-x (only carries s-other).
    recordDeltaRefreshCommit({
      connectionId: 'local',
      excludedSessionKeys: [deltaSessionExclusionKey(owner, 's-other')],
      kind: 'owner',
      profile: 'default',
      startedAt: nextDeltaFenceTick(),
      target: 'recents'
    })

    // 70 later refreshes carry s-x (plus distinct carried IDs) without covering s-x.
    for (let i = 0; i < 70; i += 1) {
      recordDeltaRefreshCommit({
        connectionId: 'local',
        excludedSessionKeys: [
          deltaSessionExclusionKey(owner, 's-x'),
          deltaSessionExclusionKey(owner, `s-carried-${i}`)
        ],
        kind: 'owner',
        profile: 'default',
        startedAt: nextDeltaFenceTick(),
        target: 'recents'
      })
    }

    // Commit 1's covering watermark for s-x must still fence olderTick.
    expect(isDeltaTargetCurrent('recents', owner, olderTick, { sessionId: 's-x' })).toBe(false)
  })

  it('retains coverage from an earlier partial refresh when a later unified refresh carries X forward', () => {
    const owner = { connectionId: 'local', profile: 'default' }
    const deltaTick = beginDeltaFenceRead()

    try {
      // 1. Refresh 1 returns fresh local/default/s-x while remote 'homelab' is uncovered.
      recordDeltaRefreshCommit({
        connectionId: 'local',
        excludedConnections: ['homelab'],
        kind: 'all',
        startedAt: nextDeltaFenceTick(),
        target: 'recents'
      })

      // 2. Refresh 2 is a full unified refresh (no uncovered connections) that carries local/default/s-x forward.
      recordDeltaRefreshCommit({
        connectionId: 'local',
        excludedSessionKeys: [deltaSessionExclusionKey(owner, 's-x')],
        kind: 'all',
        startedAt: nextDeltaFenceTick(),
        target: 'recents'
      })

      // Refresh 1 already covered local/default/s-x after deltaTick -> deltaTick must stay fenced!
      expect(isDeltaTargetCurrent('recents', owner, deltaTick, { sessionId: 's-x' })).toBe(false)
    } finally {
      endDeltaFenceRead(deltaTick)
    }
  })

  it('prunes exclusionCommits only through an exclusion-free refresh startedAt, not globalMax', () => {
    const owner = { connectionId: 'local', profile: 'default' }
    // Seed an existing carried watermark for s-x before the race begins.
    recordDeltaRefreshCommit({
      connectionId: 'local',
      excludedSessionKeys: [deltaSessionExclusionKey(owner, 's-x')],
      kind: 'all',
      startedAt: nextDeltaFenceTick(),
      target: 'messaging'
    })

    // 1. Slow exclusion-free refresh starts BEFORE the delta GET.
    const slowRefreshStart = nextDeltaFenceTick()

    // 2. Delta GET for s-x starts next.
    const deltaTick = beginDeltaFenceRead()

    try {
      // 3. Partial refresh covers local/default/s-x while 'homelab' is uncovered.
      recordDeltaRefreshCommit({
        connectionId: 'local',
        excludedConnections: ['homelab'],
        kind: 'all',
        startedAt: nextDeltaFenceTick(),
        target: 'messaging'
      })

      // 4. Unified refresh advances globalMax while carrying s-x forward.
      recordDeltaRefreshCommit({
        connectionId: 'local',
        excludedSessionKeys: [deltaSessionExclusionKey(owner, 's-x')],
        kind: 'all',
        startedAt: nextDeltaFenceTick(),
        target: 'messaging'
      })

      // 5. The slow older exclusion-free refresh (started BEFORE deltaTick) finally finishes.
      //    It must NOT prune step 3's partial fence using step 4's newer globalMax!
      recordDeltaRefreshCommit({
        connectionId: 'local',
        kind: 'all',
        startedAt: slowRefreshStart,
        target: 'messaging'
      })

      expect(isDeltaTargetCurrent('messaging', owner, deltaTick, { sessionId: 's-x' })).toBe(false)
    } finally {
      endDeltaFenceRead(deltaTick)
    }
  })
})
