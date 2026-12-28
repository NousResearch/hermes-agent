import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import type { HermesConnection } from '@/global'
import type { SessionInfo } from '@/types/hermes'

const patch = vi.fn<(id: string, pinned: boolean, scope?: unknown) => Promise<{ ok: boolean }>>(() =>
  Promise.resolve({ ok: true })
)

vi.mock('@/hermes', () => ({
  // The layout store reaches the profile store, which sets the request profile
  // at import time; this suite only cares about the pin call.
  setApiRequestProfile: () => {},
  setSessionPinnedRemote: (id: string, pinned: boolean, scope?: unknown) => patch(id, pinned, scope)
}))

import { simplifiedPins } from '@/app/chat/sidebar/simplified-session-model'
import { $primaryGatewayRoute } from '@/store/gateway-primary-route'
import { $pinnedSessionIds, unpinSession } from '@/store/layout'
import { $portalNonExplicitShelfSessions, $portalProjectSessions } from '@/store/portal-projects'
import { $portalCarriedSessions, $portalNoProjectPreviewSessions } from '@/store/portal-projects-carried'
import { $activeGatewayProfile } from '@/store/profile'
import {
  $cronSessions,
  $messagingSessions,
  $sessions,
  applySessionTitle,
  mergeSessionPage,
  setConnection,
  touchSessionActivity
} from '@/store/session'
import {
  $removedSessionIds,
  beginSessionMutation,
  captureSessionTombstoneGenerations,
  endSessionMutation,
  tombstoneSessions
} from '@/store/session-removal'

import { createSessionMutationClient } from '../../../shared/src/session-http-mutations'

import { readPinIntents, updatePinIntent, withoutPinIntent } from './pinned-sessions'
import {
  $unconfirmedPinWrites,
  capturePinEdits,
  forgetPinSyncState,
  localPinToggleCount,
  resetSessionPinMirror,
  settleRemotePinWrite,
  watchSessionPins
} from './session-pin-sync'
import { keepUnchangedRows } from './session-row-identity'

const row = (id: string, extra: Partial<SessionInfo> = {}): SessionInfo =>
  ({ id, message_count: 1, source: 'cli', started_at: 0, title: id, ...extra }) as SessionInfo

const remote = (connectionId: string): HermesConnection =>
  ({
    baseUrl: 'https://gw.example:8443',
    connectionId,
    mode: 'remote',
    profile: 'default',
    token: 't',
    wsUrl: 'ws://x'
  }) as unknown as HermesConnection

const flush = () => Promise.resolve()

beforeAll(() => {
  ;(globalThis as { window?: unknown }).window ??= {}
  ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = {}
  // Attach the listeners once — module state is process-global.
  watchSessionPins()
})

beforeEach(() => {
  $sessions.set([])
  $cronSessions.set([])
  $messagingSessions.set([])
  $pinnedSessionIds.set([])
  $portalProjectSessions.set({})
  $portalNonExplicitShelfSessions.set({})
  $portalCarriedSessions.set({})
  $portalNoProjectPreviewSessions.set({})
  $primaryGatewayRoute.set({ connectionId: null, mode: null })
  $removedSessionIds.set(new Set())
  // Pin sync only reconciles for a published connection whose scope the
  // connection-scoped stores are on; the local connection is the bare key.
  setConnection({ mode: 'local' } as unknown as HermesConnection)
  // The mirror/pending/unconfirmed maps are module-global, so one test's
  // bookkeeping would otherwise suppress the next test's PATCH (or fence out
  // its page). Same reset the gateway switch uses.
  resetSessionPinMirror()
  patch.mockClear()
})

afterEach(() => {
  $sessions.set([])
  $cronSessions.set([])
  $messagingSessions.set([])
  $pinnedSessionIds.set([])
  // That clear journals an unpin for each pin whose row never loaded; with no row to name its owner
  // it is never sent (flushUnpinIntents), so drop it rather than leak it into the next case.
  for (const id of Object.keys(readPinIntents())) {
    updatePinIntent(id, null)
  }
  $portalProjectSessions.set({})
  $portalNonExplicitShelfSessions.set({})
  $portalCarriedSessions.set({})
  $portalNoProjectPreviewSessions.set({})
  $primaryGatewayRoute.set({ connectionId: null, mode: null })
  $removedSessionIds.set(new Set())
  setConnection(null)
})

describe('watchSessionPins', () => {
  it('mirrors a new pin as pinned=true with the row profile', async () => {
    $sessions.set([row('a', { profile: 'work' })])
    $pinnedSessionIds.set(['a'])
    await flush()

    expect(patch).toHaveBeenCalledWith('a', true, 'work')
  })

  it('mirrors an unpin as pinned=false', async () => {
    $sessions.set([row('b')])
    $pinnedSessionIds.set(['b'])
    await flush()
    patch.mockClear()

    $pinnedSessionIds.set([])
    await flush()

    expect(patch).toHaveBeenCalledWith('b', false, undefined)
  })

  it('defers a pin whose row is not loaded, then flushes once it appears', async () => {
    $pinnedSessionIds.set(['c'])
    await flush()
    // No row yet -> nothing sent.
    expect(patch).not.toHaveBeenCalled()

    $sessions.set([row('c', { profile: 'p2' })])
    await flush()

    expect(patch).toHaveBeenCalledWith('c', true, 'p2')
  })

  it('matches a pin id against the lineage root', async () => {
    // pin id is the lineage root; the live row carries it as _lineage_root_id.
    $sessions.set([row('tip', { _lineage_root_id: 'root' })])
    $pinnedSessionIds.set(['root'])
    await flush()

    expect(patch).toHaveBeenCalledWith('root', true, undefined)
  })

  it('does not re-PATCH an already-mirrored pin on unrelated session updates', async () => {
    $sessions.set([row('d')])
    $pinnedSessionIds.set(['d'])
    await flush()
    patch.mockClear()

    // A session-list refresh that doesn't change the pinned set.
    $sessions.set([row('d'), row('e')])
    await flush()

    expect(patch).not.toHaveBeenCalled()
  })

  it('forgetPinSyncState suppresses the re-PATCH of a rowless pin being pruned', async () => {
    // The dead-session prune unpins a rowless (dead) pin; without forgetting
    // its pending bookkeeping first, the reconcile would re-PATCH the dead id
    // (a fresh 404 on every boot — the noise the prune exists to remove).
    $pinnedSessionIds.set(['c'])
    await flush()
    expect(patch).not.toHaveBeenCalled()

    forgetPinSyncState('c')
    $pinnedSessionIds.set([])
    await flush()

    expect(patch).not.toHaveBeenCalled()
  })

  describe('forgetPinSyncState with a pre-request pin snapshot', () => {
    const shared = { connectionId: 'local', pinned: true }

    beforeEach(() => updatePinIntent('shared', null))
    afterEach(() => updatePinIntent('shared', null))

    it('keeps an edit journaled for another profile on the same id', () => {
      updatePinIntent('shared', { ...shared, profile: 'work', rev: 1 })
      const captured = capturePinEdits(row('shared', { connection_id: 'local', profile: 'default' }))

      forgetPinSyncState('shared', captured)

      expect(readPinIntents().shared).toEqual({ ...shared, profile: 'work', rev: 1 })
    })

    it('keeps a newer revision written after the snapshot, and clears an unchanged one', () => {
      updatePinIntent('shared', { ...shared, profile: 'default', rev: 1 })
      const captured = capturePinEdits(row('shared', { connection_id: 'local', profile: 'default' }))
      updatePinIntent('shared', { ...shared, profile: 'default', rev: 2 })

      forgetPinSyncState('shared', captured)

      expect(readPinIntents().shared?.rev).toBe(2)

      const unchanged = capturePinEdits(row('shared', { connection_id: 'local', profile: 'default' }))
      forgetPinSyncState('shared', unchanged)

      expect(readPinIntents().shared).toBeUndefined()
    })

    it('leaves the pin set and write guard alone for another profile’s edit', () => {
      const owner = row('shared', { connection_id: 'local', profile: 'default' })
      $pinnedSessionIds.set(['shared'])
      updatePinIntent('shared', { ...shared, profile: 'work', rev: 1 })
      settleRemotePinWrite(owner, true)
      const captured = capturePinEdits(owner)

      forgetPinSyncState('shared', captured)

      expect(readPinIntents().shared).toEqual({ ...shared, profile: 'work', rev: 1 })
      expect($pinnedSessionIds.get()).toEqual(['shared'])
      expect($unconfirmedPinWrites.get().has('shared')).toBe(true)
    })

    it('settles only the captured gateway’s journal after a scope switch', () => {
      const ownerA = row('shared', { connection_id: 'local', profile: 'default' })
      const ownerB = row('shared', { connection_id: 'remote-b', profile: 'default' })
      updatePinIntent('shared', { ...shared, profile: 'default', rev: 1 })
      const captured = capturePinEdits(ownerA)

      setConnection(remote('remote-b'))
      resetSessionPinMirror()
      withoutPinIntent(() => $pinnedSessionIds.set(['shared']))
      settleRemotePinWrite(ownerB, true)
      expect($unconfirmedPinWrites.get().has('shared')).toBe(true)

      forgetPinSyncState('shared', captured)

      expect($pinnedSessionIds.get()).toEqual(['shared'])
      expect($unconfirmedPinWrites.get().has('shared')).toBe(true)
      expect(readPinIntents('')['shared']).toBeUndefined()
    })

    it('never drops the active gateway’s pin for an unowned secondary row', () => {
      const secondary = row('shared', { connection_id: 'remote-b', profile: 'default' })
      withoutPinIntent(() => $pinnedSessionIds.set(['shared']))
      const captured = capturePinEdits(secondary)

      forgetPinSyncState('shared', captured)

      expect($pinnedSessionIds.get()).toEqual(['shared'])
    })

    it('leaves the pin set and write guard alone when a newer revision superseded the snapshot', () => {
      const owner = row('shared', { connection_id: 'local', profile: 'default' })
      $pinnedSessionIds.set(['shared'])
      updatePinIntent('shared', { ...shared, profile: 'default', rev: 1 })
      const captured = capturePinEdits(owner)
      settleRemotePinWrite(owner, true)
      updatePinIntent('shared', { ...shared, profile: 'default', rev: 2 })

      forgetPinSyncState('shared', captured)

      expect(readPinIntents().shared?.rev).toBe(2)
      expect($pinnedSessionIds.get()).toEqual(['shared'])
      expect($unconfirmedPinWrites.get().has('shared')).toBe(true)
    })
  })

  it('does not re-pin an older chat unpinned elsewhere once its row loads', async () => {
    // A local pin for a chat outside the loaded window waits, pending, for its row.
    $pinnedSessionIds.set(['old'])
    await flush()
    expect(patch).not.toHaveBeenCalled()

    // The sidebar unpinned it on the backend directly.
    settleRemotePinWrite(row('old', { pinned: false }), false)
    await flush()
    expect($pinnedSessionIds.get()).not.toContain('old')
    expect(patch).not.toHaveBeenCalled()

    // The chat loads later (opened, or back in the recents window).
    $sessions.set([row('old', { pinned: false })])
    await flush()

    expect(patch).not.toHaveBeenCalled()
    expect($pinnedSessionIds.get()).not.toContain('old')
  })

  it('keeps a settled unpin when the loaded row, or a late page, still says pinned', async () => {
    $sessions.set([row('stale', { pinned: true })])
    await flush()
    expect($pinnedSessionIds.get()).toContain('stale')
    patch.mockClear()

    settleRemotePinWrite(row('stale', { pinned: false }), false)
    await flush()
    expect($pinnedSessionIds.get()).not.toContain('stale')
    expect($sessions.get()[0].pinned).toBe(false)

    // A page requested before the sidebar's PATCH lands after it.
    $sessions.set([row('stale', { pinned: true })])
    await flush()

    expect($pinnedSessionIds.get()).not.toContain('stale')
    expect(patch).not.toHaveBeenCalled()
  })

  it('settles an unpin under an older tip of the lineage the pin set holds', async () => {
    // Held under an earlier tip, from before a compression rotated the id.
    $pinnedSessionIds.set(['tip1'])
    await flush()
    const current = { _lineage_ids: ['root', 'tip1', 'tip2'], _lineage_root_id: 'root' }

    settleRemotePinWrite(row('tip2', { ...current, pinned: false }), false)
    await flush()
    expect($pinnedSessionIds.get()).toEqual([])

    // The chat loads; a page from before the write still says pinned.
    $sessions.set([row('tip2', { ...current, pinned: true })])
    await flush()

    expect($pinnedSessionIds.get()).toEqual([])
    expect(patch).not.toHaveBeenCalled()
  })

  it("keeps an older tip's pin when that id is a same-id chat in the active profile", async () => {
    $activeGatewayProfile.set('work')
    // 'tip1' is both an older tip of home's chat and a pinned chat of its own in work.
    $sessions.set([row('tip1', { profile: 'work', pinned: true })])
    await flush()
    $pinnedSessionIds.set(['tip1', 'root'])
    await flush()

    settleRemotePinWrite(
      row('tip2', { _lineage_ids: ['root', 'tip1', 'tip2'], _lineage_root_id: 'root', profile: 'home', pinned: false }),
      false
    )
    await flush()

    expect($pinnedSessionIds.get()).toEqual(['tip1'])
    $activeGatewayProfile.set('default')
  })

  it('settles an unpin under the lineage root the pin set holds', async () => {
    $pinnedSessionIds.set(['root'])
    await flush()

    settleRemotePinWrite(row('tip', { _lineage_root_id: 'root', pinned: false }), false)
    await flush()

    expect($pinnedSessionIds.get()).toEqual([])
    expect(patch).not.toHaveBeenCalled()
  })

  it('fences a late pinned page for a chat the pin set does not hold', async () => {
    $sessions.set([row('recent', { pinned: false })])
    await flush()

    settleRemotePinWrite(row('recent', { pinned: false }), false)
    await flush()

    // A page requested before the sidebar's PATCH lands after it.
    $sessions.set([row('recent', { pinned: true })])
    await flush()

    expect($pinnedSessionIds.get()).not.toContain('recent')
    expect(patch).not.toHaveBeenCalled()
  })

  it('lets a sidebar pin right after a sidebar unpin show, without a PATCH from here', async () => {
    $sessions.set([row('again', { pinned: true })])
    await flush()
    patch.mockClear()

    settleRemotePinWrite(row('again', { pinned: false }), false)
    await flush()
    settleRemotePinWrite(row('again', { pinned: true }), true)
    await flush()

    // A page from between the two writes still says unpinned.
    $sessions.set([row('again', { pinned: false })])
    await flush()

    expect($pinnedSessionIds.get()).toEqual(['again'])
    expect(patch).not.toHaveBeenCalled()
  })

  it('takes a sidebar pin of a chat that is not loaded without PATCHing it again', async () => {
    settleRemotePinWrite(row('unloaded', { pinned: true }), true)
    await flush()
    expect($pinnedSessionIds.get()).toEqual(['unloaded'])

    $sessions.set([row('unloaded', { pinned: true })])
    await flush()

    expect(patch).not.toHaveBeenCalled()
  })

  it('makes no pin PATCH when a sidebar unpin settles over a failed pin', async () => {
    $sessions.set([row('failed', { pinned: false })])
    await flush()
    patch.mockRejectedValueOnce(new Error('offline'))
    $pinnedSessionIds.set(['failed'])
    await flush()
    await flush()
    expect(patch).toHaveBeenCalledWith('failed', true, undefined)
    patch.mockClear()

    // The pin waits, pending, for a retry; the sidebar unpins the chat meanwhile.
    settleRemotePinWrite(row('failed', { pinned: false }), false)
    await flush()

    expect(patch).not.toHaveBeenCalled()
    expect($pinnedSessionIds.get()).not.toContain('failed')
  })

  it('counts pins made in the app, not ones adopted from a page or settled from the sidebar', async () => {
    const count = localPinToggleCount
    const before = { mine: count('mine'), theirs: count('theirs'), side: count('side') }

    $pinnedSessionIds.set(['mine'])
    await flush()
    $sessions.set([row('theirs', { pinned: true })])
    await flush()
    settleRemotePinWrite(row('side', { pinned: true }), true)
    await flush()
    $pinnedSessionIds.set($pinnedSessionIds.get().filter(id => id !== 'mine'))
    await flush()

    expect($pinnedSessionIds.get()).toEqual(['theirs', 'side'])
    expect(count('mine') - before.mine).toBe(2)
    expect(count('theirs') - before.theirs).toBe(0)
    expect(count('side') - before.side).toBe(0)
  })

  it('does not take a row cached before the sidebar re-pin as its confirmation', async () => {
    $sessions.set([row('flip', { pinned: false })])
    await flush()
    settleRemotePinWrite(row('flip', { pinned: false }), false)
    await flush()
    // A page from before that unpin lands: fenced, but now cached as pinned.
    $sessions.set([row('flip', { pinned: true })])
    await flush()
    patch.mockClear()

    settleRemotePinWrite(row('flip', { pinned: true }), true)
    await flush()
    // An unrelated update reconciles against the cached row.
    $pinnedSessionIds.set([...$pinnedSessionIds.get(), 'unrelated'])
    await flush()
    // A still older page, from before both writes.
    $sessions.set([row('flip', { pinned: false })])
    await flush()

    expect($pinnedSessionIds.get()).toContain('flip')
  })

  it("leaves the pin set alone for another gateway's row", async () => {
    $pinnedSessionIds.set(['shared'])
    await flush()

    settleRemotePinWrite(row('shared', { connection_id: 'other-gateway', pinned: false }), false)
    await flush()

    expect($pinnedSessionIds.get()).toEqual(['shared'])
  })

  it('settles an ssh unpin as this window’s when the roster folds it to the local install', async () => {
    const installIdOf = (connectionId: string) =>
      connectionId === 'ssh' || connectionId === 'local' ? 'gw-shared' : undefined
    $pinnedSessionIds.set(['shared'])
    await flush()

    // The sidebar PATCHed the chat over `ssh`, which reaches the same gateway the local pin set follows.
    settleRemotePinWrite(row('shared', { connection_id: 'ssh', pinned: true }), false, undefined, installIdOf)
    await flush()

    expect($pinnedSessionIds.get()).toEqual([])
    expect($unconfirmedPinWrites.get().has('shared')).toBe(true)

    // A list page fetched before the PATCH still carries the pinned row; the guard must outrank it.
    $sessions.set([row('shared', { pinned: true })])
    await flush()

    expect($pinnedSessionIds.get()).toEqual([])
    expect(patch).not.toHaveBeenCalled()
  })

  it.each([
    ['the local route', { connectionId: 'local' }],
    ['the locked primary route', { connectionId: null, routeLocked: true as const }]
  ])('clears a journaled pin when an ssh route on the same install unpins the chat (%s)', async (_label, route) => {
    const installIdOf = (connectionId: string) =>
      connectionId === 'ssh' || connectionId === 'local' ? 'gw-shared' : undefined
    $sessions.set([row('shared', { connection_id: 'local', pinned: true })])
    $pinnedSessionIds.set(['shared'])
    await flush()
    patch.mockClear()

    // A header menu pinned the same chat through the local route while the sidebar's write is out.
    updatePinIntent('shared', { ...route, pinned: true, profile: 'default', rev: 1 })
    const captured = capturePinEdits(row('shared', { connection_id: 'ssh', pinned: true }), installIdOf)

    // The sidebar's PATCH landed on the same chat over `ssh`, the gateway's second route.
    settleRemotePinWrite(row('shared', { connection_id: 'ssh', pinned: true }), false, captured, installIdOf)
    await flush()

    // The unpin settles the local edit too: nothing is left for the pull to re-adopt and re-PATCH pinned.
    expect(readPinIntents().shared).toBeUndefined()
    expect($pinnedSessionIds.get()).toEqual([])
    expect(patch).not.toHaveBeenCalled()
    updatePinIntent('shared', null)
  })

  it('sees a local toggle made while an ssh route’s PATCH is out as superseding it', () => {
    const installIdOf = (connectionId: string) =>
      connectionId === 'ssh' || connectionId === 'local' ? 'gw-shared' : undefined
    const sshRow = row('shared', { connection_id: 'ssh', profile: 'default', pinned: true })
    updatePinIntent('shared', { connectionId: 'local', pinned: true, profile: 'default', rev: 1 })
    const captured = capturePinEdits(sshRow, installIdOf)

    expect(captured.superseded()).toBe(false)

    // The user pinned the same chat again through the local route, the same gateway's other route.
    updatePinIntent('shared', { connectionId: 'local', pinned: true, profile: 'default', rev: 2 })

    expect(captured.superseded()).toBe(true)
    updatePinIntent('shared', null)
  })

  it('keeps a distinct install out of this window’s pin set', async () => {
    const installIdOf = (connectionId: string) => (connectionId === 'other-gateway' ? 'gw-other' : 'gw-local')
    $pinnedSessionIds.set(['shared'])
    await flush()

    settleRemotePinWrite(row('shared', { connection_id: 'other-gateway', pinned: true }), false, undefined, installIdOf)
    await flush()

    expect($pinnedSessionIds.get()).toEqual(['shared'])
    expect($unconfirmedPinWrites.get().has('shared')).toBe(false)
  })

  it('keeps the pin when the id resolves to a same-id chat in the active profile', async () => {
    $activeGatewayProfile.set('work')
    $sessions.set([row('twin', { profile: 'work', pinned: true }), row('twin', { profile: 'home', pinned: false })])
    await flush()
    expect($pinnedSessionIds.get()).toEqual(['twin'])

    settleRemotePinWrite(row('twin', { profile: 'home', pinned: false }), false)
    await flush()

    expect($pinnedSessionIds.get()).toEqual(['twin'])
    $activeGatewayProfile.set('default')
  })
})

describe('watchSessionPins remote pull', () => {
  it('adopts and durably unpins a backend-only messaging pin', async () => {
    $messagingSessions.set([row('photon-pin', { pinned: true, profile: 'messages', source: 'photon' })])
    await flush()

    expect($pinnedSessionIds.get()).toEqual(['photon-pin'])
    patch.mockClear()

    $pinnedSessionIds.set([])
    await flush()

    expect(patch).toHaveBeenCalledWith('photon-pin', false, 'messages')
  })

  it('adopts and durably unpins a backend-only cron pin', async () => {
    $cronSessions.set([row('cron-pin', { pinned: true, profile: 'jobs', source: 'cron' })])
    await flush()

    expect($pinnedSessionIds.get()).toEqual(['cron-pin'])
    patch.mockClear()

    $pinnedSessionIds.set([])
    await flush()

    expect(patch).toHaveBeenCalledWith('cron-pin', false, 'jobs')
  })

  it('routes a cross-slice unpin to the active profile', async () => {
    $activeGatewayProfile.set('work')

    try {
      $sessions.set([row('shared', { pinned: true, profile: 'default' })])
      $messagingSessions.set([row('shared', { pinned: true, profile: 'work', source: 'photon' })])
      await flush()
      expect($pinnedSessionIds.get()).toEqual(['shared'])
      patch.mockClear()

      $pinnedSessionIds.set([])
      await flush()

      expect(patch).toHaveBeenCalledWith('shared', false, 'work')
    } finally {
      $activeGatewayProfile.set('default')
    }
  })

  it('adopts a remote pin on the durable lineage root, not the live tip', async () => {
    $sessions.set([row('tip', { _lineage_root_id: 'root', pinned: true })])
    await flush()

    expect($pinnedSessionIds.get()).toEqual(['root'])
  })

  it('does not echo an adopted pin back as a redundant write', async () => {
    $sessions.set([row('adopted', { pinned: true })])
    await flush()

    expect(patch).not.toHaveBeenCalled()
  })

  it('drops a local pin the server reports as unpinned', async () => {
    $pinnedSessionIds.set(['gone'])
    $sessions.set([row('gone', { pinned: true })])
    await flush()
    patch.mockClear()

    // Another app unpinned it; our next refresh carries the new truth.
    $sessions.set([row('gone', { pinned: false })])
    await flush()

    expect($pinnedSessionIds.get()).not.toContain('gone')
  })

  it('leaves the local set alone when the backend omits the flag', async () => {
    $pinnedSessionIds.set(['legacy'])
    // No `pinned` key at all — a runtime predating the column.
    $sessions.set([row('legacy')])
    await flush()

    expect($pinnedSessionIds.get()).toContain('legacy')
  })

  it('does not revert a fresh local pin while the loaded row is still stale (#74570)', async () => {
    // The row is already loaded and says pinned=false when the user pins.
    // The pin listener fires reconcile synchronously — before any PATCH — and
    // the stale row must not win over the local intent.
    $sessions.set([row('fresh', { pinned: false })])
    await flush()
    patch.mockClear()

    $pinnedSessionIds.set(['fresh'])
    await flush()

    expect($pinnedSessionIds.get()).toContain('fresh')
    expect(patch).toHaveBeenCalledWith('fresh', true, undefined)
  })

  it('does not revert a fresh local unpin while the loaded row still says pinned (#74570)', async () => {
    // Adopt a server-side pin first, so it's held locally and mirrored.
    $sessions.set([row('sticky', { pinned: true })])
    await flush()
    expect($pinnedSessionIds.get()).toContain('sticky')
    patch.mockClear()

    // User unpins while the loaded row still says pinned=true.
    $pinnedSessionIds.set([])
    await flush()

    expect($pinnedSessionIds.get()).not.toContain('sticky')
    expect(patch).toHaveBeenCalledWith('sticky', false, undefined)
  })

  it('ignores a stale page that contradicts a write still in flight', async () => {
    let settle: (v: { ok: boolean }) => void = () => {}

    patch.mockImplementationOnce(() => new Promise(resolve => (settle = resolve)))

    $sessions.set([row('race')])
    $pinnedSessionIds.set(['race'])
    await flush()
    expect(patch).toHaveBeenCalledWith('race', true, undefined)

    // A list request issued before the PATCH lands still says pinned=false.
    // Honouring it would silently undo the pin the user just made.
    $sessions.set([row('race', { pinned: false })])
    await flush()

    expect($pinnedSessionIds.get()).toContain('race')

    settle({ ok: true })
    await flush()
    await flush()

    expect($pinnedSessionIds.get()).toContain('race')
  })

  it('still ignores a pre-write page that lands AFTER the ack (#76919)', async () => {
    // The ack is not proof: a list request issued before the PATCH is slower
    // than the PATCH itself, so it can arrive afterwards still carrying the
    // old value. Reverting on it un-pins the session AND pushes the wrong
    // value back to the server, making the mistake durable.
    $sessions.set([row('acked')])
    $pinnedSessionIds.set(['acked'])
    await flush()
    await flush()
    expect(patch).toHaveBeenCalledWith('acked', true, undefined)
    patch.mockClear()

    // Post-ack, but this page predates the write.
    $sessions.set([row('acked', { pinned: false })])
    await flush()

    expect($pinnedSessionIds.get()).toContain('acked')
    expect(patch).not.toHaveBeenCalled()
  })

  it('lets a page that reads like the painted row confirm the write', async () => {
    $sessions.set([row('kept')])
    $pinnedSessionIds.set(['kept'])
    await flush()
    await flush()
    expect($sessions.get()[0]?.pinned ?? true).toBe(true)

    // The refresh keeps rows that did not change, but this one carries our own mark.
    $sessions.set([row('kept', { pinned: false })])
    $pinnedSessionIds.set([])
    $pinnedSessionIds.set(['kept'])
    await flush()
    await flush()
    const painted = $sessions.get()
    const page = [row('kept', { pinned: true })]
    expect(painted[0]).toEqual(expect.objectContaining({ id: 'kept', pinned: true }))
    expect(keepUnchangedRows(painted, page)[0]).toBe(page[0])

    $sessions.set(keepUnchangedRows(painted, page))
    await flush()
    expect($unconfirmedPinWrites.get().has('kept')).toBe(false)
    // Confirmed: the next equal page keeps the row, so it does not redraw.
    expect(keepUnchangedRows(page, [row('kept', { pinned: true })])[0]).toBe(page[0])
  })

  it('releases the guard once a page confirms the written value', async () => {
    $sessions.set([row('confirmed')])
    $pinnedSessionIds.set(['confirmed'])
    await flush()
    await flush()

    // The server catches up and echoes our value back.
    $sessions.set([row('confirmed', { pinned: true })])
    await flush()
    patch.mockClear()

    // With the write confirmed, a genuine remote unpin is authoritative again.
    $sessions.set([row('confirmed', { pinned: false })])
    await flush()

    expect($pinnedSessionIds.get()).not.toContain('confirmed')
  })

  it('stops fencing once the guard cooldown expires', async () => {
    vi.useFakeTimers()

    try {
      $sessions.set([row('stale')])
      $pinnedSessionIds.set(['stale'])
      await flush()
      await flush()

      // No page ever confirms the write. The guard must not fence forever —
      // after the cooldown the server's answer wins again.
      vi.advanceTimersByTime(11_000)

      $sessions.set([row('stale', { pinned: false })])
      await flush()

      expect($pinnedSessionIds.get()).not.toContain('stale')
    } finally {
      vi.useRealTimers()
    }
  })

  it('does not resurrect an unpin from a stale row that outlives the guard', async () => {
    // A just-unpinned chat drops out of the backend's pinned back-fill, but it
    // stays in $sessions as a SURVIVOR (open tile / selected / recently
    // settled) — the same object that said pinned=true before the unpin. No
    // page ever replaces it, so once the write guard's cooldown expires the
    // next unrelated refresh must not read that frozen flag as a remote pin.
    vi.useFakeTimers()

    try {
      const sticky = row('survivor', { pinned: true })
      $sessions.set([sticky])
      await flush()
      expect($pinnedSessionIds.get()).toEqual(['survivor'])

      $pinnedSessionIds.set([])
      await flush()
      expect(patch).toHaveBeenCalledWith('survivor', false, undefined)

      vi.advanceTimersByTime(11_000)

      // An unrelated refresh: the survivor row object is carried forward.
      $sessions.set([...$sessions.get(), row('other')])
      await flush()

      expect($pinnedSessionIds.get()).not.toContain('survivor')
    } finally {
      vi.useRealTimers()
    }
  })

  it('does not re-pin an unpinned row when the next shift-click lands after the guard', async () => {
    // The reported workflow: shift-click A to unpin, keep working through the
    // list, shift-click B more than 10 s later. A PATCH emits no list refresh,
    // so $sessions still holds A's pre-unpin row; B's toggle fires reconcile,
    // the guard has lapsed, and that frozen pinned=true used to re-adopt A.
    vi.useFakeTimers()

    try {
      $sessions.set([row('A', { pinned: true }), row('B', { pinned: false })])
      await flush()
      expect($pinnedSessionIds.get()).toEqual(['A'])

      $pinnedSessionIds.set([])
      await flush()

      vi.advanceTimersByTime(11_000)

      $pinnedSessionIds.set(['B'])
      await flush()

      expect($pinnedSessionIds.get()).toEqual(['B'])
      expect($unconfirmedPinWrites.get().has('A')).toBe(false)
    } finally {
      vi.useRealTimers()
    }
  })

  it('does not let a value-copied painted row confirm the guard while the PATCH is in flight', async () => {
    // applyRowPinned paints the local intent onto a row object, but SessionInfo
    // rows are re-spread by value on ordinary user paths (touchSessionActivity on
    // send, applySessionTitle on rename). A copy carries the painted `pinned`
    // but not the optimistic marker, so it used to read as "a page agreeing
    // with what we wrote" and released the write guard while the PATCH was
    // still in flight — the exact revert this fix exists to close.
    let settle: (v: { ok: boolean }) => void = () => {}

    patch.mockImplementationOnce(() => new Promise(resolve => (settle = resolve)))

    $sessions.set([row('in-use', { pinned: true })])
    await flush()
    expect($pinnedSessionIds.get()).toEqual(['in-use'])

    // User unpins; the PATCH is held in flight so the guard stays armed.
    $pinnedSessionIds.set([])
    await flush()
    expect(patch).toHaveBeenCalledWith('in-use', false, undefined)

    // The very next message re-spreads the painted row by VALUE.
    touchSessionActivity('in-use', { at: 12345, preview: 'next message' })
    await flush()

    // The copied row agrees with what we wrote, but it is still OUR intent,
    // not a server confirmation. The guard must stay armed...
    expect($unconfirmedPinWrites.get().has('in-use')).toBe(true)
    // ...and a stale pre-PATCH page landing now must not resurrect the pin.
    $sessions.set([row('in-use', { pinned: true }), row('other')])
    await flush()

    expect($pinnedSessionIds.get()).not.toContain('in-use')

    settle({ ok: true })
    await flush()
    await flush()
  })

  it('does not let a title-applied copy of a painted row confirm the guard', async () => {
    // Same class, rename path: applySessionTitle re-spreads every matching row.
    let settle: (v: { ok: boolean }) => void = () => {}

    patch.mockImplementationOnce(() => new Promise(resolve => (settle = resolve)))

    $sessions.set([row('renamed', { pinned: true })])
    await flush()
    expect($pinnedSessionIds.get()).toEqual(['renamed'])

    $pinnedSessionIds.set([])
    await flush()
    expect(patch).toHaveBeenCalledWith('renamed', false, undefined)

    applySessionTitle('renamed', 'New Title')
    await flush()

    expect($unconfirmedPinWrites.get().has('renamed')).toBe(true)

    $sessions.set([row('renamed', { pinned: true, title: 'New Title' })])
    await flush()

    expect($pinnedSessionIds.get()).not.toContain('renamed')

    settle({ ok: true })
    await flush()
    await flush()
  })

  it('keeps the pin and retries when the write itself fails', async () => {
    patch.mockImplementationOnce(() => Promise.reject(new Error('offline')))

    $sessions.set([row('failed')])
    $pinnedSessionIds.set(['failed'])
    await flush()
    await flush()
    patch.mockClear()

    // The PATCH never landed, so the server legitimately still says unpinned —
    // but that's OUR undelivered intent, not a remote decision. The pin stays
    // and the next reconcile retries it rather than silently dropping it.
    $sessions.set([row('failed', { pinned: false })])
    await flush()

    expect($pinnedSessionIds.get()).toContain('failed')
    expect(patch).toHaveBeenCalledWith('failed', true, { connectionId: null, pinnedRoute: true, profile: 'default' })
  })

  it.each([true, false])(
    'paces a pin=%s the gateway cannot store, keeps it, and sends a new edit at once',
    async pinned => {
      // #155582: a chat whose stored receipt is refused answered 503 to one PATCH per list refresh, for days.
      vi.useFakeTimers()

      try {
        const writes = () => patch.mock.calls.filter(call => call[0] === 'stuck').length
        const refresh = async () => {
          $sessions.set([row('stuck', { pinned: !pinned })])
          await vi.advanceTimersByTimeAsync(10_000)
        }

        patch.mockImplementation(() => Promise.reject(new Error('503: {"detail":"storage_unavailable"}')))
        $sessions.set([row('stuck', { pinned: !pinned })])
        withoutPinIntent(() => $pinnedSessionIds.set(pinned ? [] : ['stuck']))
        patch.mockClear()
        $pinnedSessionIds.set(pinned ? ['stuck'] : [])

        if (!pinned) {
          unpinSession('stuck')
        }

        for (let i = 0; i < 360; i += 1) {
          await refresh() // one hour of list refreshes
        }

        expect(writes()).toBeGreaterThan(5)
        expect(writes()).toBeLessThan(15)
        expect(readPinIntents().stuck?.pinned ?? pinned).toBe(pinned)

        patch.mockClear()
        patch.mockImplementation(() => Promise.resolve({ ok: true }))
        updatePinIntent('stuck', { connectionId: null, pinned, profile: 'default', rev: Date.now() + 1 })
        await refresh()
        expect(writes()).toBe(1)
      } finally {
        vi.useRealTimers()
        patch.mockImplementation(() => Promise.resolve({ ok: true }))
        updatePinIntent('stuck', null)
      }
    }
  )

  it('settles an unpin the gateway answers not_found once, and paces such a pin', async () => {
    // #155582: the mutation route refuses a deleted chat with the bare reason (`{"detail":"not_found"}`),
    // not the read routes' "Session not found". Unrecognized, the journaled unpin was resent every refresh.
    vi.useFakeTimers()

    try {
      const writes = (id: string) => patch.mock.calls.filter(call => call[0] === id).length
      patch.mockImplementation(() => Promise.reject(new Error('404: {"detail":"not_found"}')))

      $sessions.set([row('gone', { pinned: true }), row('cold', { pinned: false })])
      withoutPinIntent(() => $pinnedSessionIds.set(['gone']))
      patch.mockClear()
      $pinnedSessionIds.set(['cold'])
      unpinSession('gone')

      for (let i = 0; i < 360; i += 1) {
        $sessions.set([row('cold', { pinned: false })]) // one hour of list refreshes
        await vi.advanceTimersByTimeAsync(10_000)
      }

      expect(writes('gone')).toBe(1)
      expect(readPinIntents().gone).toBeUndefined()
      expect(writes('cold')).toBeGreaterThan(5)
      expect(writes('cold')).toBeLessThan(15)
      expect(readPinIntents().cold?.pinned).toBe(true)
    } finally {
      vi.useRealTimers()
      patch.mockImplementation(() => Promise.resolve({ ok: true }))
      updatePinIntent('gone', null)
      updatePinIntent('cold', null)
    }
  })

  it('settles an unpin of a chat the mutation snapshot says is gone', async () => {
    // #155582: a chat deleted after its unpin was journaled fails the shared client's snapshot check
    // before any PATCH. Unclassified, that unpin re-read the snapshot on every list refresh.
    vi.useFakeTimers()

    try {
      const mutate = createSessionMutationClient()
      const send = vi.fn(() => Promise.resolve({ ok: true }))
      patch.mockImplementation(id =>
        mutate(
          JSON.stringify([null, id, { pinned: false }]),
          () => Promise.resolve({ exists: false, runtime_generation: null, runtime_revision: 0, session_id: id }),
          send
        )
      )

      $sessions.set([row('deleted', { pinned: true })])
      withoutPinIntent(() => $pinnedSessionIds.set(['deleted']))
      patch.mockClear()
      unpinSession('deleted')

      for (let i = 0; i < 360; i += 1) {
        $sessions.set([]) // one hour of list refreshes after the chat was deleted
        await vi.advanceTimersByTimeAsync(10_000)
      }

      expect(send).not.toHaveBeenCalled()
      expect(patch.mock.calls.filter(call => call[0] === 'deleted')).toHaveLength(1)
      expect(readPinIntents().deleted).toBeUndefined()
    } finally {
      vi.useRealTimers()
      patch.mockImplementation(() => Promise.resolve({ ok: true }))
      updatePinIntent('deleted', null)
    }
  })

  it('does not oscillate when two profiles share a session id with conflicting pins', async () => {
    // The cross-profile list can hold the same durable id twice with opposite
    // `pinned` flags (copied/imported profile DBs). A profile-blind pull would
    // pin then unpin the id in one pass and re-fire reconcile forever,
    // overflowing nanostores' listenerQueue (RangeError: Invalid array length).
    $sessions.set([
      row('shared', { profile: 'default', pinned: true }),
      row('shared', { profile: 'hcoder', pinned: false })
    ])
    await flush()

    // Deterministic: exactly one row wins, so the local set settles and no
    // runaway re-entrant reconcile occurs.
    expect($pinnedSessionIds.get()).toEqual(['shared'])
  })

  it('publishes the fence so the sidebar can ignore the rows it covers', async () => {
    // The Pinned section falls back to the server flag for pins the local set
    // doesn't hold. Without the fence it reads a just-unpinned row's stale
    // pinned=true as a foreign pin and re-lists the session.
    $sessions.set([row('exposed', { pinned: true })])
    await flush()
    expect($pinnedSessionIds.get()).toContain('exposed')

    $pinnedSessionIds.set([])
    await flush()

    expect($unconfirmedPinWrites.get().has('exposed')).toBe(true)

    // Server catches up; nothing left to fence.
    $sessions.set([row('exposed', { pinned: false })])
    await flush()

    expect($unconfirmedPinWrites.get().has('exposed')).toBe(false)
  })

  it('keeps the published fence reference stable across an unrelated refresh', async () => {
    // The sidebar memoizes the Pinned section on this set; a fresh Set every
    // session refresh would rebuild the list for nothing.
    $sessions.set([row('quiet')])
    await flush()

    const before = $unconfirmedPinWrites.get()
    $sessions.set([row('quiet'), row('another')])
    await flush()

    expect($unconfirmedPinWrites.get()).toBe(before)
  })

  it('prefers the active gateway profile when duplicate ids disagree', async () => {
    $activeGatewayProfile.set('hcoder')
    $sessions.set([
      row('shared', { profile: 'default', pinned: true }),
      row('shared', { profile: 'hcoder', pinned: false })
    ])
    await flush()

    // The active profile's row is authoritative, so the pin is dropped.
    expect($pinnedSessionIds.get()).toEqual([])
    $activeGatewayProfile.set('default')
  })
})

describe('Portal session caches', () => {
  // A pinned chat that fell past the `$sessions` page limit: the Portal sidebar
  // keeps rendering it from its own caches, which no `$sessions` page replaces.
  const portalRow = () => row('portal-only', { pinned: true, profile: 'research' })

  it('repaints every Portal cache on unpin so the chat never returns to Pinned', async () => {
    vi.useFakeTimers()

    try {
      const cached = portalRow()
      $portalProjectSessions.set({
        'owner::project': {
          failed: false,
          loading: false,
          sessionCount: 1,
          sessionIds: [cached.id],
          sessions: [cached],
          shelfSessions: [cached]
        }
      })
      $portalNonExplicitShelfSessions.set({ owner: [cached] })
      $portalCarriedSessions.set({
        'owner\u0000portal-only': { agent: 'owner', carriedAt: 1, row: cached, tombstones: new Map() }
      })
      $portalNoProjectPreviewSessions.set({ owner: [cached] })
      await flush()

      // The pull adopts the cache's pin; now unpin it outside the sidebar.
      expect($pinnedSessionIds.get()).toEqual(['portal-only'])
      unpinSession('portal-only')
      await flush()
      // The untagged cache row resolves to its key's machine, so the write names `local`
      // explicitly instead of falling back to the ambient profile alone.
      expect(patch).toHaveBeenCalledWith('portal-only', false, { connectionId: 'local', profile: 'research' })

      expect($portalProjectSessions.get()['owner::project'].sessions?.[0].pinned).toBe(false)
      expect($portalProjectSessions.get()['owner::project'].shelfSessions?.[0].pinned).toBe(false)
      expect($portalNonExplicitShelfSessions.get().owner[0].pinned).toBe(false)
      expect(Object.values($portalCarriedSessions.get())[0].row.pinned).toBe(false)
      expect($portalNoProjectPreviewSessions.get().owner[0].pinned).toBe(false)

      // The 10 s guard lapses and an unrelated refresh reconciles the caches.
      vi.advanceTimersByTime(11_000)
      $sessions.set([row('unrelated')])
      await flush()

      expect($pinnedSessionIds.get()).toEqual([])
      expect(
        simplifiedPins(
          $portalNoProjectPreviewSessions.get().owner,
          $pinnedSessionIds.get(),
          $unconfirmedPinWrites.get()
        )
      ).toEqual([])
    } finally {
      vi.useRealTimers()
    }
  })

  it('resolves a Portal-only row owner for a non-sidebar unpin', async () => {
    setConnection({
      baseUrl: 'https://gw-b.example',
      connectionId: 'gateway-b',
      mode: 'remote',
      profile: 'default',
      token: 't',
      wsUrl: 'ws://x'
    } as unknown as HermesConnection)
    $portalProjectSessions.set({
      'owner::project': {
        failed: false,
        loading: false,
        sessionCount: 1,
        sessionIds: ['older-portal'],
        sessions: [row('older-portal', { connection_id: 'gateway-b', pinned: true, profile: 'research' })]
      }
    })
    await flush()
    expect($pinnedSessionIds.get()).toEqual(['older-portal'])

    unpinSession('older-portal')
    await flush()

    // Not the ambient active profile: the portal row names the owner to PATCH.
    expect(patch).toHaveBeenCalledWith('older-portal', false, {
      connectionId: 'gateway-b',
      profile: 'research'
    })
  })

  it('does not re-pin a Portal row the user just archived', async () => {
    const cached = row('portal-archived', { pinned: true, profile: 'research' })
    $portalProjectSessions.set({
      '["local","research"]::project': {
        failed: false,
        loading: false,
        sessionCount: 1,
        sessionIds: [cached.id],
        sessions: [cached],
        shelfSessions: [cached]
      }
    })
    await flush()
    expect($pinnedSessionIds.get()).toEqual(['portal-archived'])

    // archiveSession/removeSession: tombstones the row, claims the mutation and
    // clears the pin, without touching the Portal caches. Their stale
    // `pinned: true` copy is what the very next pull pass reads.
    tombstoneSessions([cached.id], cached)
    const lease = beginSessionMutation([cached.id])
    unpinSession(cached.id)
    await flush()

    expect($pinnedSessionIds.get()).toEqual([])
    expect(patch).not.toHaveBeenCalledWith('portal-archived', false, expect.anything())

    // The RPC settles while the cache still holds the row: the tombstone alone
    // keeps it out until a refresh replaces the cache.
    endSessionMutation([cached.id], lease)
    $sessions.set([row('unrelated')])
    await flush()

    expect($pinnedSessionIds.get()).toEqual([])
  })

  it('does not re-pin a carried Portal row archived after it was carried', async () => {
    const cached = row('carried-archived', { pinned: true, profile: 'research' })
    const tombstones = captureSessionTombstoneGenerations()
    $portalCarriedSessions.set({
      '["local","research"]\u0000carried-archived': {
        agent: '["local","research"]',
        carriedAt: 1,
        row: cached,
        tombstones
      }
    })
    await flush()
    expect($pinnedSessionIds.get()).toEqual(['carried-archived'])

    tombstoneSessions([cached.id], cached)
    unpinSession(cached.id)
    await flush()

    // A later tree refresh prunes the tombstone; the entry's own snapshot still
    // hides the stale copy.
    $removedSessionIds.set(new Set())
    $sessions.set([row('unrelated')])
    await flush()

    expect($pinnedSessionIds.get()).toEqual([])
  })

  it('does not adopt a leftover local Portal row into a newly-fronted remote primary', async () => {
    // The primary switch never clears the Portal caches, and the local rows they
    // hold are bare (`connection_id` unset) because that is how the Portal
    // writes this machine's rows.
    $primaryGatewayRoute.set({ connectionId: 'gw-b', mode: 'remote' })
    setConnection(remote('gw-b'))
    $portalNoProjectPreviewSessions.set({
      '[null,"default"]': [row('shared', { pinned: true, profile: 'default' })],
      '["gw-b","default"]': [row('shared', { connection_id: 'gw-b', pinned: false, profile: 'default' })]
    })
    await flush()

    expect($pinnedSessionIds.get()).toEqual([])
  })

  it("leaves a local Portal copy alone when another gateway's same-id row is unpinned", async () => {
    $primaryGatewayRoute.set({ connectionId: 'gw-b', mode: 'remote' })
    setConnection(remote('gw-b'))
    $portalNoProjectPreviewSessions.set({
      '[null,"default"]': [row('shared', { pinned: true, profile: 'default' })]
    })
    $sessions.set([row('shared', { connection_id: 'gw-b', pinned: true, profile: 'default' })])
    await flush()
    expect($pinnedSessionIds.get()).toEqual(['shared'])

    unpinSession('shared')
    await flush()

    expect($pinnedSessionIds.get()).toEqual([])
    // Same (profile, id), different machine: the gw-b write must not flip the
    // [null, profile] local cache entry.
    expect($portalNoProjectPreviewSessions.get()['[null,"default"]'][0].pinned).toBe(true)
  })

  it("paints a secondary gateway's Portal cache on settle without touching this window's pins", async () => {
    setConnection(remote('gateway-a'))
    const secondary = row('older', { connection_id: 'gateway-b', pinned: true, profile: 'research' })
    const localTwin = row('older', { pinned: true, profile: 'research' })
    $portalProjectSessions.set({
      '["gateway-b","research"]::project': {
        failed: false,
        loading: false,
        sessionCount: 1,
        sessionIds: ['older'],
        sessions: [secondary]
      }
    })
    $portalNonExplicitShelfSessions.set({ '[null,"research"]': [localTwin] })
    expect($pinnedSessionIds.get()).toEqual([])

    // A direct sidebar unpin of the kept gateway's row settled on this window.
    settleRemotePinWrite(secondary, false)

    expect($pinnedSessionIds.get()).toEqual([])
    expect($unconfirmedPinWrites.get().has('older')).toBe(false)
    expect(patch).not.toHaveBeenCalled()
    expect($portalProjectSessions.get()['["gateway-b","research"]::project'].sessions?.[0].pinned).toBe(false)
    expect($portalNonExplicitShelfSessions.get()['[null,"research"]'][0].pinned).toBe(true)
  })

  it.each(['remote', 'confirmed local'])('keeps a %s unpin when the row leaves recents', async source => {
    // A pinned chat the Portal shelf caches: the pull adopts the pin from recents.
    const cached = row('falls-off', { pinned: true, profile: 'research' })
    $sessions.set([cached])
    await flush()
    expect($pinnedSessionIds.get()).toEqual(['falls-off'])

    if (source === 'remote') {
      // The shelf caches the pinned chat, then recents reports a remote unpin.
      $portalNonExplicitShelfSessions.set({ '["local","research"]': [cached] })
      await flush()
      $sessions.set([row('falls-off', { pinned: false, profile: 'research' })])
      await flush()
      // Adopting the unpin is not a write: the server already holds `false`.
      expect(patch).not.toHaveBeenCalled()
    } else {
      // Unpinning here paints the rows loaded now. A shelf read issued before
      // the write lands afterwards carrying the stale flag; the write guard
      // fences it until a real page confirms the value this window wrote.
      unpinSession('falls-off')
      await flush()
      expect(patch).toHaveBeenCalledWith('falls-off', false, 'research')
      $portalNonExplicitShelfSessions.set({ '["local","research"]': [cached] })
      await flush()
      expect($portalNonExplicitShelfSessions.get()['["local","research"]'][0].pinned).toBe(true)
      $sessions.set([row('falls-off', { pinned: false, profile: 'research' })])
      await flush()
    }

    expect($pinnedSessionIds.get()).toEqual([])
    // The accepted unpin is carried onto the shelf copy while that copy is
    // still identifiable as the row recents just confirmed.
    expect($portalNonExplicitShelfSessions.get()['["local","research"]'][0].pinned).toBe(false)

    const calls = patch.mock.calls.length
    // The next recents page omits the chat. With the pin gone it is no
    // survivor, so `$sessions` drops it and the shelf copy is the only row
    // left to reconcile — a stale `pinned: true` here puts the chat back.
    $sessions.set(mergeSessionPage($sessions.get(), [], $pinnedSessionIds.get()))
    await flush()

    expect($sessions.get()).toEqual([])
    expect($pinnedSessionIds.get()).toEqual([])
    expect($portalNonExplicitShelfSessions.get()['["local","research"]'][0].pinned).toBe(false)
    // Clearing the cached copy is a repaint, never another PATCH.
    expect(patch.mock.calls.length).toBe(calls)
  })
})
