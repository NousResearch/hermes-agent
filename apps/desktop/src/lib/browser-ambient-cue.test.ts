// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import {
  createBrowserAmbientCueTestEnv,
  installControllableIndexedDb,
  installDeferredOpenIndexedDb,
  installFailingIndexedDb,
  installMockIndexedDb,
  removeWebLocks,
  spyOnWebLocks
} from '@/test/mock-indexed-db'
import { stubBroadcastChannels } from '@/test/webapp-windows'

import { SPEECH_CLAIM_TTL_MS } from '../../electron/event-dedupe'

import { ambientCueEntryPrefix, ambientCueStorageKey } from './browser-ambient-cue-store'

function storedEntriesForPrefix(prefix: string): Array<[string, null | string]> {
  const matches: Array<[string, null | string]> = []

  for (let index = 0; index < window.localStorage.length; index += 1) {
    const key = window.localStorage.key(index)

    if (key?.startsWith(prefix)) {
      matches.push([key, window.localStorage.getItem(key)])
    }
  }

  return matches
}

const { cleanup, createArbiter } = createBrowserAmbientCueTestEnv()

afterEach(cleanup)

describe('browser ambient cue deduplication (IndexedDB primary ledger & mixed-backend arbitration)', () => {
  it('lets exactly one concurrent tab win a shared key without calling Web Locks and closes BroadcastChannel once persisted', async () => {
    const { request } = spyOnWebLocks()
    installMockIndexedDb()
    const channels = stubBroadcastChannels()
    const now = () => 1_000

    const tabs = Array.from({ length: 5 }, (_, index) =>
      createArbiter({ basePath: '/hermes', now, tabId: `tab-${index}` })
    )

    const results = await Promise.all(tabs.map(tab => tab.claim('sound:session-1')))

    expect(results.filter(Boolean)).toHaveLength(1)
    expect(results.filter(won => !won)).toHaveLength(4)
    expect(request).not.toHaveBeenCalled()
    expect(channels.size).toBe(0)
  })

  it('serializes concurrent tabs via IndexedDB readwrite transactions when navigator.locks is absent', async () => {
    removeWebLocks()
    installMockIndexedDb()
    const channels = stubBroadcastChannels()
    const now = () => 2_000

    const tabA = createArbiter({ basePath: '/lan', now, tabId: 'a' })
    const tabB = createArbiter({ basePath: '/lan', now, tabId: 'b' })
    const first = await Promise.all([tabA.claim('sound:lan-1'), tabB.claim('sound:lan-1')])
    expect(first.filter(Boolean)).toHaveLength(1)
    expect(channels.size).toBe(0)
  })

  it('matches Electron TTL semantics for sound cues (1 s) vs speech cues (10 min)', async () => {
    installMockIndexedDb()
    let clock = 10_000
    const tabA = createArbiter({ basePath: '/', now: () => clock, tabId: 'tab-a' })
    const tabB = createArbiter({ basePath: '/', now: () => clock, tabId: 'tab-b' })

    expect(await tabA.claim('sound:s1')).toBe(true)
    expect(await tabA.claim('speak:turn:t1')).toBe(true)
    expect(await tabA.claim('speak:seg-1')).toBe(true)

    clock += 999
    expect(await tabB.claim('sound:s1')).toBe(false)
    expect(await tabB.claim('speak:turn:t1')).toBe(false)
    expect(await tabB.claim('speak:seg-1')).toBe(false)

    // Exact 1 s boundary expires sound cues while speech claims remain active.
    clock += 1
    expect(await tabB.claim('sound:s1')).toBe(true)
    expect(await tabB.claim('speak:turn:t1')).toBe(false)
    // The winning tab can still claim a later message in the same turn.
    expect(await tabA.claim('speak:seg-2')).toBe(true)

    // One ms before the 10-minute speech TTL, peers still stay silent.
    clock = 10_000 + SPEECH_CLAIM_TTL_MS - 1
    expect(await tabB.claim('speak:turn:t1')).toBe(false)

    // At the exact 10-minute boundary, speech claims expire and can be claimed again.
    clock = 10_000 + SPEECH_CLAIM_TTL_MS
    expect(await tabB.claim('speak:turn:t1')).toBe(true)
  })

  it('isolates basePath scopes and normalizes trailing slashes', async () => {
    installMockIndexedDb()
    const now = () => 5_000

    const rootA = createArbiter({ basePath: '', now })
    const rootB = createArbiter({ basePath: '/', now })
    const alphaA = createArbiter({ basePath: '/alpha', now })
    const alphaB = createArbiter({ basePath: '/alpha/', now })
    const beta = createArbiter({ basePath: '/beta', now })

    expect(ambientCueStorageKey('')).toBe(ambientCueStorageKey('/'))
    expect(ambientCueStorageKey('/alpha')).toBe(ambientCueStorageKey('/alpha/'))
    expect(ambientCueStorageKey('/alpha')).not.toBe(ambientCueStorageKey('/beta'))

    expect(await rootA.claim('sound:s1')).toBe(true)
    expect(await rootB.claim('sound:s1')).toBe(false)

    expect(await alphaA.claim('sound:s1')).toBe(true)
    expect(await alphaB.claim('sound:s1')).toBe(false)

    expect(await beta.claim('sound:s1')).toBe(true)
  })

  it('prunes expired keys from IndexedDB without evicting older live claims within their TTL', async () => {
    const idb = installMockIndexedDb()
    let clock = 1_000
    const storageKey = ambientCueStorageKey('/hermes')
    const tabA = createArbiter({ basePath: '/hermes', contentionWindowMs: 0, now: () => clock })
    const tabB = createArbiter({ basePath: '/hermes', contentionWindowMs: 0, now: () => clock })

    expect(await tabA.claim('sound:old')).toBe(true)
    expect(idb.readLedger(storageKey)).toEqual({ 'sound:old': 1_000 })

    // Once sound:old expires, the next claim removes it cleanly.
    clock += 1_000
    expect(await tabA.claim('speak:m0')).toBe(true)
    expect(idb.readLedger(storageKey)).toEqual({ 'speak:m0': 2_000 })

    // Claiming >256 distinct live speech keys inside the 10-minute window must not evict the oldest live claim.
    for (let i = 1; i <= 260; i += 1) {
      clock += 10
      expect(await tabA.claim(`speak:m${i}`)).toBe(true)
    }

    expect(await tabB.claim('speak:m0')).toBe(false)
    expect(Object.keys(idb.readLedger(storageKey)!)).toHaveLength(261)
  })

  it('recovers from malformed or future-dated IndexedDB records and ignores prototype keys', async () => {
    const idb = installMockIndexedDb()
    const clock = 10_000
    const storageKey = ambientCueStorageKey('/recover')
    const arbiter = createArbiter({ basePath: '/recover', now: () => clock })

    idb.writeLedger(storageKey, ['not', 'an', 'object'])
    expect(await arbiter.claim('sound:s1')).toBe(true)

    // Future-dated or non-numeric entries cannot poison a key forever.
    idb.writeLedger(storageKey, { 'sound:future': clock + 999_999, 'sound:nan': 'bad' })
    expect(await arbiter.claim('sound:future')).toBe(true)
    expect(await arbiter.claim('sound:nan')).toBe(true)

    // Object.prototype property names are handled as ordinary cue keys without false collisions.
    expect(await arbiter.claim('toString')).toBe(true)
    expect(await arbiter.claim('toString')).toBe(false)
    expect(await arbiter.claim('constructor')).toBe(true)
    expect(await arbiter.claim('__proto__')).toBe(true)
    expect(await arbiter.claim('__proto__')).toBe(false)
  })

  it('keeps claims visible across transient IndexedDB failures in both fallback-to-IndexedDB and IndexedDB-to-fallback transitions', async () => {
    vi.useFakeTimers()
    stubBroadcastChannels()
    let clock = 40_000

    installFailingIndexedDb()
    const tabA = createArbiter({ basePath: '/bridge', contentionWindowMs: 25, now: () => clock, tabId: 'tab-a' })
    const fallbackWin = tabA.claim('speak:turn:from-fallback')
    await vi.advanceTimersByTimeAsync(30)
    expect(await fallbackWin).toBe(true)

    installMockIndexedDb()
    const tabB = createArbiter({ basePath: '/bridge', contentionWindowMs: 25, now: () => clock, tabId: 'tab-b' })
    clock += 5_000
    expect(await tabB.claim('speak:turn:from-fallback')).toBe(false)

    const idbWin = tabB.claim('speak:turn:from-idb')
    await vi.advanceTimersByTimeAsync(30)
    expect(await idbWin).toBe(true)

    installFailingIndexedDb()
    const tabC = createArbiter({ basePath: '/bridge', contentionWindowMs: 25, now: () => clock, tabId: 'tab-c' })
    clock += 5_000
    const fallbackAfterIdb = tabC.claim('speak:turn:from-idb')
    await vi.advanceTimersByTimeAsync(30)
    expect(await fallbackAfterIdb).toBe(false)
  })

  it('arbitrates mixed-backend claims when both tabs read empty localStorage before either write propagates', async () => {
    vi.useFakeTimers()
    stubBroadcastChannels()
    const clock = 45_000

    let freezeStorageReads = true
    const rawGetItem = window.localStorage.getItem.bind(window.localStorage)
    vi.spyOn(window.localStorage, 'getItem').mockImplementation(key => (freezeStorageReads ? null : rawGetItem(key)))

    const workingIdb = installMockIndexedDb()
    const workingOpen = workingIdb.factory.open
    let failingOpenCalls = 0
    let failNextOpens = 1
    Object.defineProperty(window, 'indexedDB', {
      configurable: true,
      value: {
        open: vi.fn((name: string, version?: number) => {
          if (failNextOpens > 0) {
            failNextOpens -= 1
            failingOpenCalls += 1
            throw new DOMException('Transient IDB failure', 'AbortError')
          }

          return workingOpen(name, version)
        })
      }
    })

    const tabA = createArbiter({ basePath: '/mixed-atomic', contentionWindowMs: 25, now: () => clock, tabId: 'tab-a' })
    const tabB = createArbiter({ basePath: '/mixed-atomic', contentionWindowMs: 25, now: () => clock, tabId: 'tab-b' })
    const claimA = tabA.claim('speak:turn:both-read-first')
    const claimB = tabB.claim('speak:turn:both-read-first')

    await vi.advanceTimersByTimeAsync(35)
    freezeStorageReads = false

    expect(await Promise.all([claimA, claimB])).toEqual([true, false])
    expect(failingOpenCalls).toBe(1)
  })

  it('keeps unmirrored IndexedDB wins audible to later fallback peers until TTL expiry when localStorage throws QuotaExceededError', async () => {
    vi.useFakeTimers()
    const channels = stubBroadcastChannels()
    installMockIndexedDb()
    let clock = 45_000

    vi.spyOn(window.localStorage, 'setItem').mockImplementation(() => {
      throw new DOMException('Quota exceeded', 'QuotaExceededError')
    })

    const winner = createArbiter({
      basePath: '/quota-mirror',
      contentionWindowMs: 25,
      now: () => clock,
      tabId: 'tab-idb'
    })
    const win = winner.claim('speak:turn:quota-mirror')
    await vi.advanceTimersByTimeAsync(30)
    expect(await win).toBe(true)
    expect(channels.size).toBe(1)

    const { open: peerOpen } = installFailingIndexedDb()
    clock += 5_000
    const peer = createArbiter({
      basePath: '/quota-mirror',
      contentionWindowMs: 25,
      now: () => clock,
      tabId: 'tab-fallback'
    })
    const peerClaim = peer.claim('speak:turn:quota-mirror')
    await vi.advanceTimersByTimeAsync(30)
    expect(await peerClaim).toBe(false)
    expect(peerOpen).not.toHaveBeenCalled()

    clock += SPEECH_CLAIM_TTL_MS
    await vi.advanceTimersByTimeAsync(SPEECH_CLAIM_TTL_MS)
    expect(channels.size).toBe(0)
  })

  it('holds a mid-commit fallback claim while a peer with working IndexedDB arrives before localStorage is written', async () => {
    vi.useFakeTimers()
    stubBroadcastChannels()
    const clock = 45_000

    const slowIdb = installDeferredOpenIndexedDb()
    const staggerA = createArbiter({
      basePath: '/mixed-stagger',
      contentionWindowMs: 25,
      now: () => clock,
      tabId: 'tab-z'
    })
    const staggerClaimA = staggerA.claim('speak:turn:stagger-commit')
    await vi.advanceTimersByTimeAsync(30)
    expect(slowIdb.open).toHaveBeenCalledTimes(1)
    expect(slowIdb.getRejectOpen()).toBeTypeOf('function')

    installMockIndexedDb()
    const staggerB = createArbiter({
      basePath: '/mixed-stagger',
      contentionWindowMs: 25,
      now: () => clock,
      tabId: 'tab-a'
    })
    const staggerClaimB = staggerB.claim('speak:turn:stagger-commit')
    await vi.advanceTimersByTimeAsync(30)
    slowIdb.getRejectOpen()!()
    await vi.advanceTimersByTimeAsync(30)

    expect(await Promise.all([staggerClaimA, staggerClaimB])).toEqual([true, false])
  })

  it('lets an already-waiting peer take over after >21 deferred rounds when a committing tab closes before IndexedDB commits', async () => {
    vi.useFakeTimers()
    stubBroadcastChannels()
    let clock = 45_000

    const idb = installControllableIndexedDb()
    const crashCuePrefix = ambientCueEntryPrefix('/crash-before-commit', 'speak:turn:crashed-before-commit')
    const crashingTab = createArbiter({
      basePath: '/crash-before-commit',
      contentionWindowMs: 25,
      now: () => clock,
      tabId: 'tab-crash'
    })
    void crashingTab.claim('speak:turn:crashed-before-commit')
    await vi.advanceTimersByTimeAsync(30)
    await Promise.resolve()
    await Promise.resolve()

    const survivor = createArbiter({
      basePath: '/crash-before-commit',
      contentionWindowMs: 25,
      now: () => clock,
      tabId: 'tab-survivor'
    })
    let survivorSettled = false
    const survivorClaim = survivor.claim('speak:turn:crashed-before-commit').then(won => {
      survivorSettled = true

      return won
    })

    for (let round = 0; round < 25; round += 1) {
      clock += 50
      await vi.advanceTimersByTimeAsync(25)
    }

    expect(survivorSettled).toBe(false)

    // Abrupt tab close before tx.oncomplete or tx.onabort runs drops uncommitted writes and closes its channel.
    idb.dropStagedWrite()
    crashingTab.dispose()
    expect(storedEntriesForPrefix(crashCuePrefix)).toEqual([])

    idb.setHoldCommit(false)
    await vi.advanceTimersByTimeAsync(60)
    expect(await survivorClaim).toBe(true)
    expect(storedEntriesForPrefix(crashCuePrefix).map(([, value]) => value)).toEqual([String(clock)])
  })

  it('bounds deferred waits by the cue TTL when a committing peer stalls past a short-TTL window', async () => {
    vi.useFakeTimers()
    stubBroadcastChannels()
    const clock = 45_000
    installControllableIndexedDb()

    const stalledTab = createArbiter({
      basePath: '/stalled-sound-ttl',
      contentionWindowMs: 25,
      intervalMs: 100,
      now: () => clock,
      tabId: 'tab-stalled'
    })
    void stalledTab.claim('sound:stalled-past-ttl')
    await vi.advanceTimersByTimeAsync(30)
    await Promise.resolve()
    await Promise.resolve()

    const boundedWaiter = createArbiter({
      basePath: '/stalled-sound-ttl',
      contentionWindowMs: 25,
      intervalMs: 100,
      now: () => clock,
      tabId: 'tab-bounded'
    })
    const boundedClaim = boundedWaiter.claim('sound:stalled-past-ttl')
    await vi.advanceTimersByTimeAsync(150)
    expect(await boundedClaim).toBe(false)
    stalledTab.dispose()
  })

  it('preserves saved fallback/mirror claims when another tab concurrently commits an unrelated cue with a stale localStorage snapshot', async () => {
    vi.useFakeTimers()
    const channels = stubBroadcastChannels()
    installMockIndexedDb()
    let clock = 50_000

    const tab1 = createArbiter({ basePath: '/unrelated-race', contentionWindowMs: 25, now: () => clock, tabId: 't1' })
    const win1 = tab1.claim('speak:turn:first')
    await vi.advanceTimersByTimeAsync(30)
    expect(await win1).toBe(true)
    expect(channels.size).toBe(0)

    const getItemSpy = vi.spyOn(window.localStorage, 'getItem').mockReturnValue(null)
    const tab2 = createArbiter({ basePath: '/unrelated-race', contentionWindowMs: 25, now: () => clock, tabId: 't2' })
    const win2 = tab2.claim('sound:other-session')
    await vi.advanceTimersByTimeAsync(30)
    expect(await win2).toBe(true)
    getItemSpy.mockRestore()

    installFailingIndexedDb()
    clock += 5_000
    const tab3 = createArbiter({ basePath: '/unrelated-race', contentionWindowMs: 25, now: () => clock, tabId: 't3' })
    const duplicateCheck = tab3.claim('speak:turn:first')
    await vi.advanceTimersByTimeAsync(30)
    expect(await duplicateCheck).toBe(false)
  })

  it('does not erase a renewed live claim when another tab sweeps or reads a stale expired timestamp', async () => {
    vi.useFakeTimers()
    const channels = stubBroadcastChannels()
    installMockIndexedDb()
    let clock = 50_000

    // 1. Tab 1 claims a speech cue at t=50_000, then renews it once its 10-minute TTL expires and closes its channel.
    const tab1 = createArbiter({ basePath: '/renew-race', contentionWindowMs: 25, now: () => clock, tabId: 't1' })
    const initialWin = tab1.claim('speak:turn:renewed')
    await vi.advanceTimersByTimeAsync(30)
    expect(await initialWin).toBe(true)

    const oldKeys = Array.from({ length: window.localStorage.length }, (_, i) => window.localStorage.key(i)!).filter(
      k => k.includes('renew-race')
    )
    expect(oldKeys.length).toBeGreaterThanOrEqual(1)

    clock += SPEECH_CLAIM_TTL_MS
    const renewWin = tab1.claim('speak:turn:renewed')
    await vi.advanceTimersByTimeAsync(30)
    expect(await renewWin).toBe(true)
    expect(channels.size).toBe(0)

    // 2. Tab 2 commits an unrelated cue while its stale localStorage snapshot still sees only the
    // old expired entry (key + timestamp '50000') from before Tab 1 renewed; also verify read-side
    // checks on expired entries never call removeItem.
    const rawGetItem = window.localStorage.getItem.bind(window.localStorage)
    const rawKey = window.localStorage.key.bind(window.localStorage)
    const getItemSpy = vi.spyOn(window.localStorage, 'getItem').mockImplementation(k => {
      if (oldKeys.includes(k)) {
        return '50000'
      }

      return k.includes('renew-race') && k.includes('renewed') ? null : rawGetItem(k)
    })
    const keySpy = vi.spyOn(window.localStorage, 'key').mockImplementation(i => {
      if (i < oldKeys.length) {
        return oldKeys[i]!
      }

      return rawKey(i)
    })
    const lengthSpy = vi.spyOn(Storage.prototype, 'length', 'get').mockReturnValue(oldKeys.length)

    const tab2 = createArbiter({ basePath: '/renew-race', contentionWindowMs: 25, now: () => clock, tabId: 't2' })
    const unrelatedWin = tab2.claim('sound:unrelated')
    await vi.advanceTimersByTimeAsync(30)
    expect(await unrelatedWin).toBe(true)

    // Non-destructive read check: a peer reading the stale expired generation while losing IDB must not remove keys.
    const removeSpy = vi.spyOn(window.localStorage, 'removeItem')
    const staleReader = createArbiter({
      basePath: '/renew-race',
      contentionWindowMs: 25,
      now: () => clock,
      tabId: 't-read'
    })
    const staleReadResult = staleReader.claim('speak:turn:renewed')
    await vi.advanceTimersByTimeAsync(30)
    expect(await staleReadResult).toBe(false)
    expect(removeSpy).not.toHaveBeenCalled()
    removeSpy.mockRestore()

    getItemSpy.mockRestore()
    keySpy.mockRestore()
    lengthSpy.mockRestore()

    // 3. Tab 3 hits a transient IndexedDB failure and checks fallback storage for Tab 1's renewed speech cue:
    // Tab 2's sweep of the stale expired generation must NOT have erased Tab 1's live renewal.
    installFailingIndexedDb()
    clock += 5_000
    const tab3 = createArbiter({ basePath: '/renew-race', contentionWindowMs: 25, now: () => clock, tabId: 't3' })
    const duplicateCheck = tab3.claim('speak:turn:renewed')
    await vi.advanceTimersByTimeAsync(30)
    expect(await duplicateCheck).toBe(false)
  })
})
