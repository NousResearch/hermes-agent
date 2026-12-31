// health: allow FILE_LINES -- pin-sync tests share one module-global harness (store atoms, resetSessionPinMirror, watchSessionPins listeners); splitting the cross-owner/cross-profile regressions would duplicate that fixture and let one file's bookkeeping leak into another's
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import type { HermesConnection } from '@/global'
import type * as NotificationsApi from '@/store/notifications'
import type { SessionInfo } from '@/types/hermes'

const patch = vi.fn<(id: string, pinned: boolean, scope?: unknown) => Promise<{ ok: boolean }>>(() =>
  Promise.resolve({ ok: true })
)

/** The options each pin PATCH carried (the shared retry gate), in call order. */
const patchOptions: Array<{ shouldRetry?: () => boolean } | undefined> = []

const { notifyErrorMock } = vi.hoisted(() => ({ notifyErrorMock: vi.fn() }))

vi.mock('@/store/notifications', async importOriginal => ({
  ...(await importOriginal<typeof NotificationsApi>()),
  notifyError: notifyErrorMock
}))

vi.mock('@/hermes', () => ({
  // The layout store reaches the profile store, which sets the request profile
  // at import time; this suite only cares about the pin call.
  setApiRequestProfile: () => {},
  setSessionPinnedRemote: (id: string, pinned: boolean, scope?: unknown, options?: { shouldRetry?: () => boolean }) => {
    patchOptions.push(options)

    return patch(id, pinned, scope)
  }
}))

import type { SidebarProjectTree } from '@/app/chat/sidebar/projects/workspace-groups'
import { simplifiedPins } from '@/app/chat/sidebar/simplified-session-model'
import { translateNow } from '@/i18n'
import { $primaryGatewayRoute } from '@/store/gateway-primary-route'
import { $pinnedSessionIds, pinSession, unpinSession } from '@/store/layout'
import { $portalNonExplicitShelfSessions, $portalProjectSessions } from '@/store/portal-projects'
import { $portalCarriedSessions, $portalNoProjectPreviewSessions } from '@/store/portal-projects-carried'
import { $activeGatewayProfile } from '@/store/profile'
import { $projectTree } from '@/store/projects'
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
import { $archivedSessions } from '@/store/sidebar-archive'

import { createSessionMutationClient } from '../../../shared/src/session-http-mutations'
import { deferred } from '../test/deferred'

import { pinIntentKey, readPinIntents, updatePinIntent, withoutPinIntent } from './pinned-sessions'
import {
  $unconfirmedPinWrites,
  capturePinEdits,
  forgetPinSyncState,
  localPinToggleCount,
  resetSessionPinMirror,
  settleRemotePinWrite,
  unpinSessionDurable,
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
  $archivedSessions.set([])
  $pinnedSessionIds.set([])
  $portalProjectSessions.set({})
  $portalNonExplicitShelfSessions.set({})
  $portalCarriedSessions.set({})
  $portalNoProjectPreviewSessions.set({})
  $projectTree.set([])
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
  patchOptions.length = 0
  notifyErrorMock.mockClear()
})

afterEach(() => {
  $sessions.set([])
  $cronSessions.set([])
  $messagingSessions.set([])
  $archivedSessions.set([])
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
  $projectTree.set([])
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

    expect(patch).toHaveBeenCalledWith('b', false, 'default')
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

    expect(patch).toHaveBeenCalledWith('root', true, 'default')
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
    expect(patch).toHaveBeenCalledWith('failed', true, 'default')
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
  it('unpins an archived-only chat on its own profile and keeps it unpinned', async () => {
    vi.useFakeTimers()

    try {
      $archivedSessions.set([row('older', { archived: true, pinned: true, profile: 'research' })])
      await flush()
      expect($pinnedSessionIds.get()).toEqual(['older'])

      unpinSession('older')
      await flush()

      expect(patch).toHaveBeenCalledWith('older', false, 'research')
      expect($archivedSessions.get()[0]).toMatchObject({ archived: true, pinned: false })

      vi.advanceTimersByTime(11_000)
      $sessions.set([row('another')])
      await flush()

      expect($pinnedSessionIds.get()).toEqual([])
      expect(patch).toHaveBeenCalledTimes(1)
    } finally {
      vi.useRealTimers()
    }
  })

  it('keeps an accepted server unpin after the live row rolls off the page', async () => {
    $archivedSessions.set([row('older', { archived: true, pinned: true, profile: 'research' })])
    await flush()
    expect($pinnedSessionIds.get()).toEqual(['older'])

    $sessions.set([row('older', { pinned: false, profile: 'research' })])
    await flush()
    $sessions.set([])
    await flush()

    expect($archivedSessions.get()[0].pinned).toBe(false)
    expect($pinnedSessionIds.get()).toEqual([])
    expect(patch).not.toHaveBeenCalled()
  })

  it('ignores live back-fills, hidden rows and another gateway’s archive', async () => {
    $archivedSessions.set([
      row('live', { archived: false, pinned: true }),
      row('hidden', { archived: true, hidden: true, pinned: true }),
      row('remote', { archived: true, connection_id: 'another', pinned: true })
    ])
    await flush()

    expect($pinnedSessionIds.get()).toEqual([])
    expect(patch).not.toHaveBeenCalled()
  })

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

  it('unpins a server-flag-only row on another connection with exactly one PATCH', async () => {
    const remoteRow = row('remote-only', { connection_id: 'remote-b', pinned: true, profile: 'default' })
    $sessions.set([remoteRow])
    await flush()

    expect($pinnedSessionIds.get()).toEqual([])

    patch.mockClear()
    unpinSessionDurable('remote-only', remoteRow)

    // One journaled intent, routed to the machine that owns the row. Another machine's copy of the
    // same id keeps its own entry, so the key names the owner.
    expect(
      readPinIntents()[pinIntentKey('remote-only', { connectionId: 'remote-b', profile: 'default' })]
    ).toMatchObject({
      connectionId: 'remote-b',
      pinned: false,
      profile: 'default'
    })
    await flush()

    expect(patch.mock.calls).toEqual([['remote-only', false, { connectionId: 'remote-b', profile: 'default' }]])
  })

  it("never unpins the active same-id chat when another connection's copy is unpinned", async () => {
    const active = row('twin', { pinned: true, profile: 'default' })
    const remoteRow = row('twin', { connection_id: 'remote-b', pinned: true, profile: 'default' })
    $sessions.set([active, remoteRow])
    await flush()

    expect($pinnedSessionIds.get()).toEqual(['twin'])

    patch.mockClear()
    unpinSessionDurable('twin', remoteRow)
    await flush()

    // The active connection's pin survives; the PATCH names the remote copy only.
    expect($pinnedSessionIds.get()).toEqual(['twin'])
    expect(patch.mock.calls).toEqual([['twin', false, { connectionId: 'remote-b', profile: 'default' }]])
  })

  it('surfaces a permanent refusal once and settles the intent instead of retrying each refresh', async () => {
    const remoteRow = row('denied', { connection_id: 'remote-b', pinned: true, profile: 'default' })
    $sessions.set([remoteRow])
    await flush()
    patch.mockClear()
    patch.mockImplementationOnce(() => Promise.reject(new Error('403: {"detail":"permission_denied"}')))

    unpinSessionDurable('denied', remoteRow)
    await flush()
    await flush()

    expect(notifyErrorMock).toHaveBeenCalledTimes(1)
    // The toast title is the active shell's catalog copy, not a hardcoded English sentence.
    expect(notifyErrorMock.mock.calls[0][1]).toBe(translateNow('sidebar.row.unpinFailed'))
    expect(readPinIntents()[pinIntentKey('denied', { connectionId: 'remote-b', profile: 'default' })]).toBeUndefined()
    expect(patch).toHaveBeenCalledTimes(1)

    // The settled intent is never sent again by a list refresh.
    patch.mockClear()
    $sessions.set([row('denied', { connection_id: 'remote-b', pinned: true, profile: 'default' })])
    await flush()

    expect(patch).not.toHaveBeenCalled()
  })

  it('lets an explicit unpin click retry after a transient write failure', async () => {
    const remoteRow = row('flaky', { connection_id: 'remote-b', pinned: true, profile: 'default' })
    $sessions.set([remoteRow])
    await flush()
    patch.mockClear()
    patch.mockImplementationOnce(() => Promise.reject(new Error('503: upstream unavailable')))

    unpinSessionDurable('flaky', remoteRow)
    await flush()
    await flush()

    expect(patch).toHaveBeenCalledTimes(1)
    // The failed write keeps the intent: the click is still the latest word.
    const key = pinIntentKey('flaky', { connectionId: 'remote-b', profile: 'default' })
    const firstRev = readPinIntents()[key]?.rev
    expect(readPinIntents()[key]).toMatchObject({ pinned: false })

    // The user clicks Unpin again. A second journal entry under a NEW revision would be the only
    // thing that re-sends it, so the early return must not swallow the click.
    unpinSessionDurable('flaky', remoteRow)
    await flush()

    expect(patch).toHaveBeenCalledTimes(2)
    expect(readPinIntents()[key]?.rev).toBeGreaterThan(firstRev ?? 0)
  })

  it('surfaces a permanent refusal again when the user retries the click', async () => {
    const remoteRow = row('denied-again', { connection_id: 'remote-b', pinned: true, profile: 'default' })
    $sessions.set([remoteRow])
    await flush()
    patch.mockClear()
    const denied = () => Promise.reject(new Error('403: {"detail":"permission_denied"}'))
    patch.mockImplementationOnce(denied)
    patch.mockImplementationOnce(denied)

    unpinSessionDurable('denied-again', remoteRow)
    await flush()
    await flush()

    expect(notifyErrorMock).toHaveBeenCalledTimes(1)
    expect(
      readPinIntents()[pinIntentKey('denied-again', { connectionId: 'remote-b', profile: 'default' })]
    ).toBeUndefined()

    // A fresh edit is a fresh verdict: the previous revision's dedup must not silence this one.
    unpinSessionDurable('denied-again', remoteRow)
    await flush()
    await flush()

    expect(notifyErrorMock).toHaveBeenCalledTimes(2)
    expect(
      readPinIntents()[pinIntentKey('denied-again', { connectionId: 'remote-b', profile: 'default' })]
    ).toBeUndefined()
  })

  it('settles a permanent refusal on the gateway it was sent to, leaving the new one alone', async () => {
    const hangA = deferred<{ ok: boolean }>()
    patch.mockImplementationOnce(() => hangA.promise)
    $sessions.set([row('shared', { pinned: false })])
    $pinnedSessionIds.set(['shared'])
    await flush()
    expect(patch).toHaveBeenCalledTimes(1)

    // The gateway is switched while that PATCH is still out: the live bookkeeping now describes B.
    setConnection(remote('remote-b'))
    resetSessionPinMirror()
    withoutPinIntent(() => $pinnedSessionIds.set(['shared']))
    const remoteRow = row('shared', { connection_id: 'remote-b', pinned: false, profile: 'default' })
    updatePinIntent('shared', { connectionId: 'remote-b', pinned: true, profile: 'default', rev: Date.now() })
    const hangB = deferred<{ ok: boolean }>()
    patch.mockImplementationOnce(() => hangB.promise)
    $sessions.set([remoteRow])
    await flush()
    expect(patch).toHaveBeenCalledTimes(2)
    patch.mockClear()

    // A's refusal lands after the switch: it must settle A's journal entry, and nothing on B's.
    hangA.reject(new Error('403: {"detail":"permission_denied"}'))
    await flush()
    await flush()

    expect(readPinIntents('')['shared']).toBeUndefined()
    expect(readPinIntents().shared).toMatchObject({ pinned: true })

    // B already has that same pin out: a late `mirrored.delete` would send a second PATCH for it.
    $sessions.set([{ ...remoteRow, message_count: 3 }])
    await flush()

    expect(patch).not.toHaveBeenCalled()
    hangB.resolve({ ok: true })
    await flush()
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
    expect(patch).toHaveBeenCalledWith('fresh', true, 'default')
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
    expect(patch).toHaveBeenCalledWith('sticky', false, 'default')
  })

  it('ignores a stale page that contradicts a write still in flight', async () => {
    let settle: (v: { ok: boolean }) => void = () => {}

    patch.mockImplementationOnce(() => new Promise(resolve => (settle = resolve)))

    $sessions.set([row('race')])
    $pinnedSessionIds.set(['race'])
    await flush()
    expect(patch).toHaveBeenCalledWith('race', true, 'default')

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
    expect(patch).toHaveBeenCalledWith('acked', true, 'default')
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
      expect(patch).toHaveBeenCalledWith('survivor', false, 'default')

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
    expect(patch).toHaveBeenCalledWith('in-use', false, 'default')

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
    expect(patch).toHaveBeenCalledWith('renamed', false, 'default')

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
    expect(notifyErrorMock.mock.calls[0][1]).toBe(translateNow('sidebar.row.pinFailed'))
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

describe('pin write intent races', () => {
  it("never re-pins a chat after an older pin loses the revision to the user's newer unpin", async () => {
    const pinWrite = deferred<{ ok: boolean }>()
    patch.mockImplementationOnce(() => pinWrite.promise)

    $sessions.set([row('race', { pinned: false })])
    $pinnedSessionIds.set(['race'])
    await flush()

    expect(patch.mock.calls.map(call => call.slice(0, 2))).toEqual([['race', true]])
    // The shared client asks this before re-reading the fence for a stale precondition.
    const options = patchOptions[0]
    expect(typeof options?.shouldRetry).toBe('function')

    // The user unpins while the pin is still on the wire: the newer edit owns the chat.
    patch.mockImplementationOnce(() => Promise.resolve({ ok: true }))
    $pinnedSessionIds.set([])
    await flush()

    expect(patch.mock.calls.map(call => call.slice(0, 2))).toEqual([
      ['race', true],
      ['race', false]
    ])
    expect(options?.shouldRetry?.()).toBe(false)

    // The older pin gets the conflict a newer unpin causes. Re-sending its stale `pinned: true`
    // would silently undo the unpin, so it must end here, quietly.
    pinWrite.reject(new Error('409: {"detail":"revision_conflict"}'))
    await flush()
    await flush()

    expect(patch).toHaveBeenCalledTimes(2)
    expect($pinnedSessionIds.get()).toEqual([])
    expect(readPinIntents().race).toBeUndefined()
    expect(notifyErrorMock).not.toHaveBeenCalled()
  })

  it('retires only the clicked machine’s pending unpin when the sidebar pins it again', async () => {
    // Two machines list one id. A tab on B had its Unpin out when the sidebar pinned B's copy; B's
    // write must not replay the unpin over that Pin, while C's same-id unpin keeps its own retry.
    const b = row('copy', { connection_id: 'b', pinned: true, profile: 'default' })
    const c = row('copy', { connection_id: 'c', pinned: true, profile: 'default' })
    $sessions.set([b, c])
    const delayed = deferred<{ ok: boolean }>()
    patch.mockImplementationOnce(() => delayed.promise).mockImplementationOnce(() => delayed.promise)

    unpinSessionDurable(b.id, b)
    unpinSessionDurable(c.id, c)
    await flush()

    const clicked = { ...b, pinned: false }
    settleRemotePinWrite(clicked, true, capturePinEdits(clicked))
    const retries = patchOptions.map(options => options?.shouldRetry?.())

    delayed.resolve({ ok: true })
    await flush()

    expect(retries).toEqual([false, true])
  })

  it('sends independent unpins for same-id copies on two machines', async () => {
    const bRow = row('same-id', { connection_id: 'remote-b', pinned: true, profile: 'default' })
    const cRow = row('same-id', { connection_id: 'remote-c', pinned: true, profile: 'default' })
    $sessions.set([bRow, cRow])
    await flush()

    const bWrite = deferred<{ ok: boolean }>()
    patch.mockClear()
    patch.mockImplementationOnce(() => bWrite.promise)

    unpinSessionDurable('same-id', bRow)
    await flush()
    expect(patch).toHaveBeenCalledTimes(1)

    // C's copy is a different chat. B's write still being out must not skip or overwrite it.
    unpinSessionDurable('same-id', cRow)
    await flush()

    expect(patch.mock.calls.map(call => call.slice(0, 3))).toEqual([
      ['same-id', false, { connectionId: 'remote-b', profile: 'default' }],
      ['same-id', false, { connectionId: 'remote-c', profile: 'default' }]
    ])

    const bKey = pinIntentKey('same-id', { connectionId: 'remote-b', profile: 'default' })
    const cKey = pinIntentKey('same-id', { connectionId: 'remote-c', profile: 'default' })

    // B fails after C acknowledged: B's intent survives for a retry, and C's settled one stays gone.
    bWrite.reject(new Error('503: upstream unavailable'))
    await flush()
    await flush()

    expect(readPinIntents()[bKey]).toMatchObject({ connectionId: 'remote-b', pinned: false })
    expect(readPinIntents()[cKey]).toBeUndefined()
  })

  it('unpins the clicked chat, not a lineage alias that is a chat of its own', async () => {
    // `tip1` is separately pinned; `root`'s lineage also carries it (a compression segment that
    // later became a chat of its own).
    const tip = row('tip1', { pinned: true })
    const root = row('root', { _lineage_ids: ['tip1', 'root'], _lineage_root_id: 'root', pinned: true })
    $sessions.set([tip, root])
    await flush()
    $pinnedSessionIds.set(['tip1', 'root'])
    await flush()
    patch.mockClear()

    unpinSessionDurable('root', root)
    await flush()

    // The clicked row's own id wins over the alias: `tip1` keeps its pin.
    expect($pinnedSessionIds.get()).toEqual(['tip1'])
    expect(patch.mock.calls.map(call => call.slice(0, 2))).toEqual([['root', false]])
  })

  it('never takes an alias that resolves to a chat in another profile', async () => {
    $activeGatewayProfile.set('work')

    try {
      const tip = row('tip1', { pinned: true, profile: 'work' })
      const root = row('root', { _lineage_ids: ['tip1'], _lineage_root_id: 'root', pinned: true, profile: 'home' })
      $sessions.set([tip, root])
      await flush()
      // The pins are a cache here, not this test's edits: the click below is the only edit.
      withoutPinIntent(() => $pinnedSessionIds.set(['tip1']))
      await flush()
      patch.mockClear()

      // Clicking Unpin on home's `root` does not reach work's pinned `tip1`.
      unpinSessionDurable('root', root)
      await flush()

      expect($pinnedSessionIds.get()).toEqual(['tip1'])
      expect(patch.mock.calls.map(call => call.slice(0, 2))).toEqual([['root', false]])
    } finally {
      $activeGatewayProfile.set('default')
    }
  })
})

describe('durable unpin owner and journal key', () => {
  it.each([true, false])('releases a held pin for a secondary row with server flag %s', async pinned => {
    const other = row('kept', { connection_id: 'remote-b', profile: 'default', pinned })
    $sessions.set([other])
    withoutPinIntent(() => $pinnedSessionIds.set(['kept']))
    await flush()
    patch.mockClear()
    unpinSessionDurable('kept', other)
    await flush()

    // The menu stops offering Unpin: the hold belonged to this window, not the remote chat.
    expect($pinnedSessionIds.get()).toEqual([])

    if (pinned) {
      expect(patch.mock.calls).toEqual([['kept', false, { connectionId: 'remote-b', profile: 'default' }]])
    } else {
      // The remote copy already says unpinned; a local release is the whole edit.
      expect(patch).not.toHaveBeenCalled()
    }
  })

  it('keeps a held pin while the active connection has its own copy of the id', async () => {
    const active = row('twinned', { pinned: true, profile: 'default' })
    const other = row('twinned', { connection_id: 'remote-b', profile: 'default', pinned: true })
    $sessions.set([active, other])
    await flush()
    expect($pinnedSessionIds.get()).toEqual(['twinned'])
    patch.mockClear()

    unpinSessionDurable('twinned', other)
    await flush()

    // The active chat keeps its pin; only the remote copy is written.
    expect($pinnedSessionIds.get()).toEqual(['twinned'])
    expect(patch.mock.calls).toEqual([['twinned', false, { connectionId: 'remote-b', profile: 'default' }]])
  })

  it('routes an untagged primary row to the primary after a gateway pick', async () => {
    $primaryGatewayRoute.set({ connectionId: null, mode: 'local' })
    setConnection(remote('gw-b'))
    const primary = row('primary-copy', { profile: 'default', pinned: true })
    $sessions.set([primary])
    await flush()
    patch.mockClear()

    unpinSessionDurable('primary-copy', primary)
    await flush()

    // The primary route, not the foreground gateway (gw-b) and not a literal `local`: the pinned
    // route lets the main process resolve the primary's own machine and profile override.
    expect(patch.mock.calls).toEqual([
      ['primary-copy', false, { connectionId: null, pinnedRoute: true, profile: 'default' }]
    ])
  })

  it('paints and restores only the primary pool while a foreground gateway holds its own copy', async () => {
    $primaryGatewayRoute.set({ connectionId: null, mode: 'remote' })
    setConnection(remote('gw-b'))
    $activeGatewayProfile.set('work')

    try {
      const primary = row('twin', { pinned: true, profile: 'default' })
      const foreground = row('twin', { connection_id: 'gw-b', pinned: true, profile: 'work' })
      $sessions.set([primary, foreground])
      await flush()

      // gw-b's copy is the pin this window's set follows; the untagged row is the primary's.
      expect($pinnedSessionIds.get()).toEqual(['twin'])

      const write = deferred<{ ok: boolean }>()
      patch.mockClear()
      patch.mockImplementationOnce(() => write.promise)

      unpinSessionDurable('twin', primary)

      expect(patch.mock.calls).toEqual([['twin', false, { connectionId: null, pinnedRoute: true, profile: 'default' }]])
      // Only the primary's untagged row is painted; gw-b's same-id copy keeps its server flag.
      expect($sessions.get().find(candidate => !candidate.connection_id)?.pinned).toBe(false)
      expect($sessions.get().find(candidate => candidate.connection_id === 'gw-b')?.pinned).toBe(true)
      // The write is not this window's to fence, and its held pin is not the primary's to drop.
      expect($unconfirmedPinWrites.get()).not.toContain('twin')
      expect($pinnedSessionIds.get()).toEqual(['twin'])

      write.reject(new Error('503: upstream unavailable'))
      await flush()
      await flush()

      expect($sessions.get().find(candidate => !candidate.connection_id)?.pinned).toBe(true)
      expect($sessions.get().find(candidate => candidate.connection_id === 'gw-b')?.pinned).toBe(true)
      expect($pinnedSessionIds.get()).toEqual(['twin'])
    } finally {
      $activeGatewayProfile.set('default')
    }
  })

  it('never fences the active same-id chat when another connection copy is unpinned', async () => {
    const active = row('twin', { pinned: true, profile: 'default' })
    const other = row('twin', { connection_id: 'remote-b', pinned: true, profile: 'default' })
    $sessions.set([active, other])
    await flush()

    const write = deferred<{ ok: boolean }>()
    patch.mockClear()
    patch.mockImplementationOnce(() => write.promise)

    unpinSessionDurable('twin', other)

    // The guard would hide/patch the active chat's own same-id pin while remote-b's write is out.
    expect($unconfirmedPinWrites.get()).not.toContain('twin')

    write.reject(new Error('503: upstream unavailable'))
    await flush()
    await flush()

    expect($unconfirmedPinWrites.get()).not.toContain('twin')
    expect($sessions.get().find(candidate => !candidate.connection_id)?.pinned).toBe(true)
  })

  it('journals an untagged row as the primary route, never as literal `local`', async () => {
    // The primary route resolves to an unnamed remote (or a legacy per-profile remote override), and
    // a kept gateway is in front: the untagged row names no machine, and the renderer must not
    // invent `local` for it.
    $primaryGatewayRoute.set({ connectionId: null, mode: 'remote' })
    setConnection(remote('gw-b'))
    const primary = row('primary-copy', { profile: 'default', pinned: true })
    $sessions.set([primary])
    await flush()
    const write = deferred<{ ok: boolean }>()
    patch.mockImplementationOnce(() => write.promise)
    patch.mockClear()

    unpinSessionDurable('primary-copy', primary)
    await flush()

    // Journaled while the write is out: the primary route is recorded, never a literal `local`, in
    // the owner slot for the unnamed primary (not the bare id, which belongs to the gw-b in front).
    expect(readPinIntents()[pinIntentKey('primary-copy', { connectionId: null, profile: 'default' })]).toMatchObject({
      connectionId: null,
      pinned: false,
      primaryRoute: true,
      profile: 'default'
    })
    expect(patch.mock.calls).toEqual([
      ['primary-copy', false, { connectionId: null, pinnedRoute: true, profile: 'default' }]
    ])

    write.resolve({ ok: true })
    await flush()
  })

  it('journals an active row under the same bare key a later pin uses', async () => {
    const active = row('one-key', { connection_id: 'local', profile: 'work', pinned: true })
    $sessions.set([active])
    await flush()
    const unpinWrite = deferred<{ ok: boolean }>()
    patch.mockImplementationOnce(() => unpinWrite.promise)
    patch.mockClear()

    unpinSessionDurable('one-key', active)
    await flush()

    // The unpin lives under the bare id, exactly where `pinSession` would put the next edit.
    expect(Object.keys(readPinIntents())).toEqual(['one-key'])
    expect(readPinIntents()['one-key']).toMatchObject({ pinned: false })

    // The user pins again while that unpin is still on the wire: one entry, one newer rev.
    $pinnedSessionIds.set(['one-key'])
    await flush()
    expect(Object.keys(readPinIntents())).toEqual(['one-key'])
    expect(readPinIntents()['one-key']).toMatchObject({ pinned: true })

    // The older unpin acknowledging must not clear the newer pin or undo it.
    unpinWrite.resolve({ ok: true })
    await flush()
    await flush()

    expect(readPinIntents()['one-key']?.pinned ?? true).toBe(true)
    expect(patch.mock.calls.map(call => call.slice(0, 2))).toEqual([
      ['one-key', false],
      ['one-key', true]
    ])
  })

  it('retires a stale owner-qualified unpin when a non-active profile is pinned again', async () => {
    const home = row('shared-id', { pinned: false, profile: 'default' })
    const work = row('shared-id', { connection_id: 'local', pinned: true, profile: 'work' })
    $sessions.set([home, work])
    await flush()

    const unpinWrite = deferred<{ ok: boolean }>()
    const pinWrite = deferred<{ ok: boolean }>()
    patch.mockClear()
    patch.mockImplementationOnce(() => unpinWrite.promise)
    patch.mockImplementationOnce(() => pinWrite.promise)

    unpinSessionDurable('shared-id', work)
    await flush()

    const qualified = pinIntentKey('shared-id', { connectionId: 'local', profile: 'work' })
    expect(readPinIntents()[qualified]).toMatchObject({ pinned: false, profile: 'work' })

    // The page the user is looking at now holds only work's copy, unpinned.
    $sessions.set([{ ...work, pinned: false }])
    await flush()
    pinSession('shared-id')
    await flush()

    // The pin replaced the stale qualified unpin instead of racing it under a second key.
    expect(readPinIntents()[qualified]).toBeUndefined()
    expect(readPinIntents()['shared-id']).toMatchObject({ pinned: true, profile: 'work' })
    expect(patch.mock.calls.at(-1)?.slice(0, 3)).toEqual([
      'shared-id',
      true,
      { connectionId: 'local', profile: 'work' }
    ])

    unpinWrite.resolve({ ok: true })
    pinWrite.resolve({ ok: true })
    await flush()
  })

  it('sees an owner-qualified edit of a non-active profile supersede a captured write', async () => {
    const work = row('shared-id', { connection_id: 'local', pinned: false, profile: 'work' })
    $sessions.set([work])
    await flush()

    const captured = capturePinEdits(work)
    expect(captured.superseded()).toBe(false)

    // Another window's edit lands in the qualified slot this row's write belongs to, not the bare
    // pin slot the captured toggle counts read before.
    updatePinIntent(pinIntentKey('shared-id', { connectionId: 'local', profile: 'work' }), {
      connectionId: 'local',
      pinned: false,
      profile: 'work',
      rev: Date.now() + 1
    })

    expect(captured.superseded()).toBe(true)
  })

  it('sees a bare-slot toggle of a non-active profile supersede a captured write', async () => {
    const work = row('shared-id', { connection_id: 'local', pinned: false, profile: 'work' })
    $sessions.set([work])
    await flush()

    const captured = capturePinEdits(work)
    expect(captured.superseded()).toBe(false)

    // `pinSession` journals and counts under the bare id, while this row's own slot is qualified.
    pinSession('shared-id')
    await flush()

    expect(captured.superseded()).toBe(true)
  })

  it('routes a row with no profile to default, never to the active twin profile', async () => {
    $activeGatewayProfile.set('work')

    try {
      const twin = row('shared', { connection_id: 'local', pinned: true, profile: 'work' })
      const remoteRow = row('shared', { connection_id: 'remote-b', pinned: true })
      $sessions.set([twin, remoteRow])
      await flush()
      patch.mockClear()

      unpinSessionDurable('shared', remoteRow)
      await flush()

      // The journal names an omitted profile as `default`; the loaded work-profile twin must not
      // lend its profile to remote-b's PATCH.
      expect(patch.mock.calls).toEqual([['shared', false, { connectionId: 'remote-b', profile: 'default' }]])
      expect($sessions.get().find(candidate => candidate.connection_id === 'local')?.pinned).toBe(true)
      expect($pinnedSessionIds.get()).toEqual(['shared'])
      expect($unconfirmedPinWrites.get()).not.toContain('shared')
    } finally {
      $activeGatewayProfile.set('default')
    }
  })

  it('unpins every held id of one conversation in a single batch', async () => {
    const root = row('root', { _lineage_ids: ['old-tip', 'root'], _lineage_root_id: 'root', pinned: true })
    $sessions.set([root])
    await flush()
    withoutPinIntent(() => $pinnedSessionIds.set(['old-tip', 'root']))
    await flush()
    patch.mockClear()

    unpinSessionDurable('root', root)
    await flush()

    // No alias is left holding the chat in Pinned, so nothing re-PATCHes it later.
    expect($pinnedSessionIds.get()).toEqual([])
    expect(patch.mock.calls.map(call => call.slice(0, 2)).sort()).toEqual([
      ['old-tip', false],
      ['root', false]
    ])
  })

  it('keeps a 503 owner_unavailable refusal journaled for a retry', async () => {
    const remoteRow = row('ownerless', { connection_id: 'remote-b', pinned: true, profile: 'default' })
    $sessions.set([remoteRow])
    await flush()
    patch.mockClear()
    // The standalone server's retryable answer: the nested `profile_mismatch` is not the verdict.
    patch.mockImplementationOnce(() =>
      Promise.reject(new Error('503: owner_unavailable: profile_mismatch: owner unknown'))
    )

    unpinSessionDurable('ownerless', remoteRow)
    await flush()
    await flush()

    const key = pinIntentKey('ownerless', { connectionId: 'remote-b', profile: 'default' })
    expect(readPinIntents()[key]).toMatchObject({ connectionId: 'remote-b', pinned: false })
  })

  it('waits for a refresh instead of retrying one failed unpin on the other rollback', async () => {
    // Two unpins fail with a 409 the gateway asks to retry later. Each rollback repaints the list;
    // reading that repaint as a refresh made the two failures retry each other in a loop.
    const rows = [row('left', { pinned: true }), row('right', { pinned: true })]
    $sessions.set(rows)
    const busy = new Error('409: session_busy')
    patch.mockRejectedValueOnce(busy).mockRejectedValueOnce(busy)

    unpinSession('left')
    unpinSession('right')
    await flush()
    await flush()

    const beforeRefresh = patch.mock.calls.length

    // A real list refresh is what retries them, once each.
    $sessions.set([...rows])
    await flush()
    await flush()

    expect(beforeRefresh).toBe(2)
    expect(
      patch.mock.calls
        .slice(2)
        .map(([id]) => id)
        .sort()
    ).toEqual(['left', 'right'])
  })

  it('keeps another profile’s pending pin retry when the default copy is unpinned', async () => {
    // One machine lists the same id in `work` and `default`. `pinSession` journals the bare slot,
    // and unpinning the default copy must not replace (and so cancel) the work copy's pending pin.
    const work = row('shared', { connection_id: 'local', pinned: false, profile: 'work' })
    const home = row('shared', { connection_id: 'local', pinned: true, profile: 'default' })
    $sessions.set([work])
    $activeGatewayProfile.set('work')
    const offline = new Error('503: upstream unavailable')
    patch.mockImplementation(() => Promise.reject(offline))

    try {
      // Only the work row is loaded, so the bare edit records its profile even under `work`.
      $pinnedSessionIds.set(['shared'])
      await flush()
      await flush()

      const workRetry = patchOptions[0]?.shouldRetry
      expect(readPinIntents()['shared']).toMatchObject({ pinned: true, profile: 'work' })

      // The page now holds both copies and this window writes as `default`.
      $activeGatewayProfile.set('default')
      $sessions.set([work, home])
      await flush()
      await flush()
      patch.mockImplementation(() => Promise.resolve({ ok: true }))
      patch.mockClear()

      unpinSessionDurable('shared', home)
      await flush()

      // The work copy's pin is still the journal's latest word there, and its retry may still send.
      expect(workRetry?.()).toBe(true)
      expect(readPinIntents()['shared']).toMatchObject({ pinned: true, profile: 'work' })
      // The unpin went out for the default copy, never the work one it shares the id with.
      expect(patch.mock.calls.filter(call => call[1] === false)).toEqual([
        ['shared', false, { connectionId: 'local', profile: 'default' }]
      ])
    } finally {
      $activeGatewayProfile.set('default')
    }
  })

  it('restores the painted row after a transient unpin failure so a retry unpins again', async () => {
    const remoteRow = row('flaky', { connection_id: 'remote-b', pinned: true, profile: 'default' })
    $sessions.set([remoteRow])
    await flush()
    patch.mockClear()
    patch.mockImplementationOnce(() => Promise.reject(new Error('503: upstream unavailable')))

    unpinSessionDurable('flaky', remoteRow)
    await flush()
    await flush()

    // The server still holds the pin: the row says so again, so the next click repeats the unpin.
    expect($sessions.get()[0]?.pinned).toBe(true)

    patch.mockClear()
    unpinSessionDurable('flaky', remoteRow)
    await flush()

    expect(patch.mock.calls).toEqual([['flaky', false, { connectionId: 'remote-b', profile: 'default' }]])
  })

  it('restores the painted row after a permanent unpin refusal', async () => {
    const remoteRow = row('denied-row', { connection_id: 'remote-b', pinned: true, profile: 'default' })
    $sessions.set([remoteRow])
    await flush()
    patch.mockClear()
    patch.mockImplementationOnce(() => Promise.reject(new Error('403: {"detail":"permission_denied"}')))

    unpinSessionDurable('denied-row', remoteRow)
    await flush()
    await flush()

    expect($sessions.get()[0]?.pinned).toBe(true)
    expect(notifyErrorMock).toHaveBeenCalledTimes(1)
  })

  it('rolls back a refused pin and drops it from the pin set', async () => {
    $sessions.set([row('refused-pin', { pinned: false })])
    await flush()
    patch.mockImplementationOnce(() => Promise.reject(new Error('403: {"detail":"permission_denied"}')))

    $pinnedSessionIds.set(['refused-pin'])
    await flush()
    await flush()

    // The chat looks unpinned again, and the refused id is not left in the local set to be
    // re-adopted from the row this module painted itself.
    expect($sessions.get()[0]?.pinned).toBe(false)
    expect($pinnedSessionIds.get()).not.toContain('refused-pin')
  })

  it('unpins then re-pins a chat that exists only in the project tree', async () => {
    const projectRow = row('project-only', { pinned: true, profile: 'default' })
    $projectTree.set([
      {
        id: 'home',
        isNoProject: true,
        label: 'Home',
        name: 'Home',
        path: '/home',
        previewSessions: [projectRow],
        repos: [],
        sessionCount: 1
      } as unknown as SidebarProjectTree
    ])
    await flush()
    // A chat past the recents page keeps its pin in the local set; the tree is the only row.
    withoutPinIntent(() => $pinnedSessionIds.set(['project-only']))
    await flush()
    patch.mockClear()

    unpinSessionDurable('project-only', projectRow)
    await flush()

    expect(patch.mock.calls.map(call => call.slice(0, 2))).toEqual([['project-only', false]])
    // The tree's copy is the only one the tab menu reads: it must show the unpinned state.
    expect($projectTree.get()[0]?.previewSessions?.[0]?.pinned).toBe(false)

    $pinnedSessionIds.set(['project-only'])
    await flush()

    // The re-pin is sent, not left pending: `loadedRowFor` reaches the tree-only row.
    expect(patch.mock.calls.map(call => call.slice(0, 2))).toEqual([
      ['project-only', false],
      ['project-only', true]
    ])
  })

  it.each([true, false])(
    'retires the bare pin intent when releasing a secondary row (server flag %s)',
    async pinned => {
      const other = row('kept', { connection_id: 'remote-b', profile: 'default', pinned })
      $sessions.set([other])
      await flush()
      // Pinned here, before the row said it lives on another machine: a bare `pinned: true` intent.
      pinSession('kept')
      await flush()
      expect(readPinIntents().kept).toMatchObject({ pinned: true })
      patch.mockClear()

      unpinSessionDurable('kept', other)
      await flush()
      await flush()

      // The hold is released AND its intent retired, so reconcile cannot adopt the pin right back.
      expect($pinnedSessionIds.get()).toEqual([])
      expect(readPinIntents().kept).toBeUndefined()

      if (pinned) {
        expect(patch.mock.calls).toEqual([['kept', false, { connectionId: 'remote-b', profile: 'default' }]])
      } else {
        // The remote copy already says unpinned; releasing the local hold is the whole edit.
        expect(patch).not.toHaveBeenCalled()
      }
    }
  )

  it('sends separate unpins for the same id in two profiles of one machine', async () => {
    const work = row('shared-id', { connection_id: 'local', profile: 'work', pinned: true })
    const home = row('shared-id', { connection_id: 'local', profile: 'default', pinned: true })
    $sessions.set([work, home])
    await flush()
    expect($pinnedSessionIds.get()).toEqual(['shared-id'])

    const firstWrite = deferred<{ ok: boolean }>()
    patch.mockClear()
    patch.mockImplementationOnce(() => firstWrite.promise)

    unpinSessionDurable('shared-id', work)
    await flush()

    // work's copy is a different chat in a different state.db: the default profile's pin stays held.
    expect($pinnedSessionIds.get()).toEqual(['shared-id'])
    expect(patch.mock.calls.map(call => call.slice(0, 3))).toEqual([
      ['shared-id', false, { connectionId: 'local', profile: 'work' }]
    ])

    unpinSessionDurable('shared-id', home)
    await flush()

    // Two independent PATCHes, one per profile, even though the first has not answered.
    expect(patch.mock.calls.map(call => call.slice(0, 3))).toEqual([
      ['shared-id', false, { connectionId: 'local', profile: 'work' }],
      ['shared-id', false, { connectionId: 'local', profile: 'default' }]
    ])
    expect($pinnedSessionIds.get()).toEqual([])

    firstWrite.resolve({ ok: true })
    await flush()
  })

  it('does not read another machine’s unpin as superseding this window’s write', async () => {
    const active = row('twin', { pinned: true, profile: 'default' })
    const other = row('twin', { connection_id: 'remote-b', pinned: true, profile: 'default' })
    $sessions.set([active, other])
    await flush()

    const captured = capturePinEdits(active)
    expect(captured.superseded()).toBe(false)

    unpinSessionDurable('twin', other)
    await flush()

    // The remote copy moved; this window's own toggle count and journal slot did not.
    expect(captured.superseded()).toBe(false)
    expect(readPinIntents().twin).toBeUndefined()
  })

  it('defers an unpin retry while a Delete owns the chat, and sends it after the rollback', async () => {
    const remoteRow = row('deleting', { connection_id: 'remote-b', pinned: true, profile: 'default' })
    $sessions.set([remoteRow])
    await flush()
    patch.mockClear()

    patch.mockImplementationOnce(async (id, pinned) => {
      // The gateway answered a stale precondition; the shared client asks the gate before replaying.
      // A Delete began meanwhile, so the retry must not advance the revision the DELETE snapshotted.
      beginSessionMutation([id])
      expect(patchOptions.at(-1)?.shouldRetry?.()).toBe(false)

      throw new Error('session_mutation_superseded')
    })

    unpinSessionDurable('deleting', remoteRow)
    await flush()
    await flush()

    const key = pinIntentKey('deleting', { connectionId: 'remote-b', profile: 'default' })

    // Deferred, not superseded: the intent stays journaled and no retry PATCH follows the Delete.
    expect(readPinIntents()[key]).toMatchObject({ pinned: false })
    expect(patch).toHaveBeenCalledTimes(1)

    $sessions.set([remoteRow])
    await flush()
    expect(patch).toHaveBeenCalledTimes(1)

    // The Delete failed and rolled its claim back: the unpin is still the latest word and runs.
    endSessionMutation(['deleting'])
    $sessions.set([remoteRow])
    await flush()
    await flush()

    expect(patch).toHaveBeenCalledTimes(2)
    expect(readPinIntents()[key]).toBeUndefined()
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

  it('paints the primary Portal cache copy on primary-route durable unpin without touching remote caches', async () => {
    const localCopy = row('portal-only', { pinned: true, profile: 'default' })
    const remoteCopy = row('portal-only', { pinned: true, profile: 'default' })
    $portalNonExplicitShelfSessions.set({
      '["local","default"]': [localCopy],
      '["gw-b","default"]': [remoteCopy]
    })
    await flush()
    // Clear local held pin to exercise the server-flag-only primaryRoute unpin path.
    withoutPinIntent(() => $pinnedSessionIds.set([]))
    patch.mockClear()

    unpinSessionDurable('portal-only', localCopy)
    await flush()

    expect(patch).toHaveBeenCalledWith('portal-only', false, { connectionId: 'local', profile: 'default' })
    expect($portalNonExplicitShelfSessions.get()['["local","default"]'][0].pinned).toBe(false)
    expect($portalNonExplicitShelfSessions.get()['["gw-b","default"]'][0].pinned).toBe(true)
  })

  it('flushes a default-profile pin journaled under a qualified slot while a work unpin holds the bare slot', async () => {
    const workRow = row('shared', { pinned: true, profile: 'work' })
    const defaultRow = row('shared', { pinned: false, profile: 'default' })
    $sessions.set([workRow])
    await flush()
    expect($pinnedSessionIds.get()).toEqual(['shared'])

    const workReply = deferred<{ ok: boolean }>()
    patch.mockImplementationOnce(() => workReply.promise).mockResolvedValueOnce({ ok: true })

    // Unpin `work` first — holds the bare `'shared'` journal slot while in flight.
    unpinSession('shared')
    await flush()
    expect(patch).toHaveBeenCalledTimes(1)
    expect(patch.mock.calls[0]?.slice(0, 3)).toEqual(['shared', false, 'work'])

    // Switch to `default` and pin its unpinned same-ID copy while `work` is still pending.
    $sessions.set([defaultRow])
    await flush()
    pinSession('shared')
    await flush()

    workReply.resolve({ ok: true })
    await flush()
    await flush()

    expect(patch.mock.calls.map(c => c.slice(0, 3))).toEqual([
      ['shared', false, 'work'],
      ['shared', true, 'default']
    ])
    expect(readPinIntents()).toEqual({})

    // Refreshing default's confirmed row keeps it pinned cleanly.
    $sessions.set([row('shared', { pinned: true, profile: 'default' })])
    await flush()
    expect($pinnedSessionIds.get()).toEqual(['shared'])
  })
})
