import { beforeEach, describe, expect, it } from 'vitest'

import {
  beginDeltaFenceRead,
  deltaSessionExclusionKey,
  endDeltaFenceRead,
  isDeltaTargetCurrent,
  nextDeltaFenceTick,
  recordDeltaRefreshCommit,
  resetDeltaRefreshWatermarks
} from './delta-refresh-watermarks'
import { resetLiveSync } from './live-sync'

describe('delta-refresh-watermarks (HADESK-357)', () => {
  beforeEach(() => {
    resetDeltaRefreshWatermarks()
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

  it('clears all watermarks when resetLiveSync runs on gateway wipe/reconnect', () => {
    const owner = { connectionId: 'local', profile: 'default' }
    const olderTick = nextDeltaFenceTick()

    recordDeltaRefreshCommit({
      connectionId: 'local',
      kind: 'all',
      startedAt: nextDeltaFenceTick(),
      target: 'recents'
    })
    expect(isDeltaTargetCurrent('recents', owner, olderTick)).toBe(false)

    resetLiveSync()
    expect(isDeltaTargetCurrent('recents', owner, olderTick)).toBe(true)
  })

  it('keeps carried older-page project sessions eligible while fencing fresh page-1 project rows', () => {
    const owner = { connectionId: 'local', profile: 'default' }
    const deltaBeforePage1 = nextDeltaFenceTick()

    recordDeltaRefreshCommit({
      connectionId: 'local',
      excludedSessionKeys: [deltaSessionExclusionKey(owner, 's-tail')],
      kind: 'owner',
      profile: 'default',
      projectId: 'proj-paged',
      startedAt: nextDeltaFenceTick(),
      target: 'portalProjects'
    })

    // Fresh page-1 row is fenced; carried tail row remains eligible for its pending edit; other project untouched.
    expect(
      isDeltaTargetCurrent('portalProjects', owner, deltaBeforePage1, { projectId: 'proj-paged', sessionId: 's-head' })
    ).toBe(false)
    expect(
      isDeltaTargetCurrent('portalProjects', owner, deltaBeforePage1, { projectId: 'proj-paged', sessionId: 's-tail' })
    ).toBe(true)
    expect(
      isDeltaTargetCurrent('portalProjects', owner, deltaBeforePage1, { projectId: 'proj-other', sessionId: 's-head' })
    ).toBe(true)

    // A later full refresh that covers s-tail clears the carry exemption and fences it too.
    recordDeltaRefreshCommit({
      connectionId: 'local',
      kind: 'owner',
      profile: 'default',
      projectId: 'proj-paged',
      startedAt: nextDeltaFenceTick(),
      target: 'portalProjects'
    })
    expect(
      isDeltaTargetCurrent('portalProjects', owner, deltaBeforePage1, { projectId: 'proj-paged', sessionId: 's-tail' })
    ).toBe(false)
  })
})
