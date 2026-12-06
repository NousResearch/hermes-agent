// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import { stubBroadcastChannels } from '@/test/webapp-windows'

import { SPEECH_CLAIM_TTL_MS } from '../../electron/event-dedupe'

import {
  ambientCueEntryStorageKey,
  ambientCueStorageKey,
  type BrowserAmbientCueArbiter,
  createBrowserAmbientCueArbiter
} from './browser-ambient-cue'

const originalLocks = Object.getOwnPropertyDescriptor(navigator, 'locks')
const originalUserActivation = Object.getOwnPropertyDescriptor(navigator, 'userActivation')
const originalGetAutoplayPolicy = Object.getOwnPropertyDescriptor(navigator, 'getAutoplayPolicy')
const originalAudioContext = Object.getOwnPropertyDescriptor(window, 'AudioContext')
const originalVisibility = Object.getOwnPropertyDescriptor(document, 'visibilityState')
const originalLocalStorage = Object.getOwnPropertyDescriptor(window, 'localStorage')
const originalIndexedDb = Object.getOwnPropertyDescriptor(window, 'indexedDB')
const activeArbiters: BrowserAmbientCueArbiter[] = []

function createArbiter(options: Parameters<typeof createBrowserAmbientCueArbiter>[0] = {}): BrowserAmbientCueArbiter {
  const arbiter = createBrowserAmbientCueArbiter(options)
  activeArbiters.push(arbiter)

  return arbiter
}

/** Spy-only Web Locks stub for asserting IndexedDB claims never touch `navigator.locks`. */
function spyOnWebLocks() {
  const request = vi.fn()

  Object.defineProperty(navigator, 'locks', {
    configurable: true,
    value: { request }
  })

  return { request }
}

/**
 * In-memory IndexedDB fake whose `readwrite` transactions serialize per store
 * asynchronously across tabs, mirroring browser IndexedDB transaction scheduling.
 */
function installMockIndexedDb() {
  const stores = new Map<string, Map<string, unknown>>()
  let txTail: Promise<void> = Promise.resolve()

  const factory = {
    open: vi.fn((_name: string, _version?: number) => {
      const request: Record<string, unknown> = {
        error: null,
        onblocked: null,
        onerror: null,
        onsuccess: null,
        onupgradeneeded: null,
        result: null
      }

      const database = {
        close: vi.fn(),
        createObjectStore: (storeName: string) => {
          if (!stores.has(storeName)) {
            stores.set(storeName, new Map())
          }

          return {}
        },
        objectStoreNames: {
          contains: (storeName: string) => stores.has(storeName)
        },
        onclose: null as (() => void) | null,
        onversionchange: null as (() => void) | null,
        transaction: (storeName: string, _mode: IDBTransactionMode) => {
          const tx: Record<string, unknown> = {
            error: null,
            onabort: null,
            oncomplete: null,
            onerror: null
          }
          const getQueue: Array<{ key: string; req: Record<string, unknown> }> = []

          const store = {
            delete: (key: string) => {
              stores.get(storeName)?.delete(key)

              return {}
            },
            get: (key: string) => {
              const req: Record<string, unknown> = { onsuccess: null, result: undefined }
              getQueue.push({ key, req })

              return req
            },
            put: (value: unknown, key: string) => {
              stores.get(storeName)?.set(key, structuredClone(value))

              return {}
            }
          }

          tx.objectStore = () => store

          const prior = txTail
          let release!: () => void
          txTail = prior.then(
            () =>
              new Promise<void>(resolve => {
                release = resolve
              })
          )

          void prior.then(async () => {
            await Promise.resolve()

            for (const item of getQueue) {
              const existing = stores.get(storeName)?.get(item.key)
              item.req.result = existing === undefined ? undefined : structuredClone(existing)
              ;(item.req.onsuccess as (() => void) | null)?.()
            }

            await Promise.resolve()
            ;(tx.oncomplete as (() => void) | null)?.()
            release()
          })

          return tx
        }
      }

      queueMicrotask(() => {
        request.result = database

        if (stores.size === 0) {
          ;(request.onupgradeneeded as (() => void) | null)?.()
        }

        ;(request.onsuccess as (() => void) | null)?.()
      })

      return request
    })
  }

  Object.defineProperty(window, 'indexedDB', {
    configurable: true,
    value: factory
  })

  return {
    factory,
    readLedger: (key: string) => stores.get('ledgers')?.get(key) as Record<string, number> | undefined,
    writeLedger: (key: string, value: unknown) => {
      if (!stores.has('ledgers')) {
        stores.set('ledgers', new Map())
      }

      stores.get('ledgers')!.set(key, value)
    }
  }
}

function removeWebLocks() {
  Object.defineProperty(navigator, 'locks', {
    configurable: true,
    value: undefined
  })
}

function removeIndexedDb() {
  Object.defineProperty(window, 'indexedDB', {
    configurable: true,
    value: undefined
  })
}

function setVisibility(state: DocumentVisibilityState) {
  Object.defineProperty(document, 'visibilityState', {
    configurable: true,
    value: state
  })
}

afterEach(() => {
  while (activeArbiters.length > 0) {
    activeArbiters.pop()!.dispose()
  }

  vi.useRealTimers()

  if (originalLocks) {
    Object.defineProperty(navigator, 'locks', originalLocks)
  } else {
    Reflect.deleteProperty(navigator, 'locks')
  }

  if (originalUserActivation) {
    Object.defineProperty(navigator, 'userActivation', originalUserActivation)
  } else {
    Reflect.deleteProperty(navigator, 'userActivation')
  }

  if (originalGetAutoplayPolicy) {
    Object.defineProperty(navigator, 'getAutoplayPolicy', originalGetAutoplayPolicy)
  } else {
    Reflect.deleteProperty(navigator, 'getAutoplayPolicy')
  }

  if (originalAudioContext) {
    Object.defineProperty(window, 'AudioContext', originalAudioContext)
  } else {
    Reflect.deleteProperty(window, 'AudioContext')
  }

  if (originalIndexedDb) {
    Object.defineProperty(window, 'indexedDB', originalIndexedDb)
  } else {
    Reflect.deleteProperty(window, 'indexedDB')
  }

  if (originalVisibility) {
    Object.defineProperty(document, 'visibilityState', originalVisibility)
  } else {
    Reflect.deleteProperty(document, 'visibilityState')
  }

  if (originalLocalStorage) {
    Object.defineProperty(window, 'localStorage', originalLocalStorage)
  }

  window.localStorage.clear()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe('browser ambient cue deduplication', () => {
  describe('with IndexedDB primary ledger (secure and plain-HTTP LAN origins)', () => {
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

    it('keeps ownership separate from browser AudioContext state (fail-open for single suspended tab and non-blocking for speak:* claims)', async () => {
      removeWebLocks()
      removeIndexedDb()
      vi.stubGlobal('BroadcastChannel', undefined)
      Object.defineProperty(window, 'localStorage', {
        configurable: true,
        get() {
          throw new DOMException('Storage disabled', 'SecurityError')
        }
      })
      Object.defineProperty(navigator, 'userActivation', {
        configurable: true,
        value: { hasBeenActive: false, isActive: false }
      })
      Object.defineProperty(navigator, 'getAutoplayPolicy', {
        configurable: true,
        value: (type: string) => (type === 'mediaelement' ? 'allowed' : 'disallowed')
      })
      Object.defineProperty(window, 'AudioContext', {
        configurable: true,
        value: class SuspendedAudioContext {
          state: AudioContextState = 'suspended'
          close = vi.fn(async () => undefined)
        }
      })

      const solo = createArbiter({ basePath: '/suspended-solo', now: () => 5_000 })

      // Single never-interacted tab with suspended AudioContext and no storage/channel still fails open to true.
      expect(await solo.claim('sound:solo-suspended')).toBe(true)
      // Speech claims are never rejected solely because Web Audio is disallowed/suspended.
      expect(await solo.claim('speak:turn:media-allowed')).toBe(true)
    })

    it('keeps claims visible across transient IndexedDB failures in both fallback-to-IndexedDB and IndexedDB-to-fallback transitions', async () => {
      vi.useFakeTimers()
      stubBroadcastChannels()
      let clock = 40_000

      // 1. Tab A hits a transient IndexedDB failure and wins via localStorage fallback.
      Object.defineProperty(window, 'indexedDB', {
        configurable: true,
        value: {
          open: vi.fn(() => {
            throw new DOMException('Transient IDB failure', 'AbortError')
          })
        }
      })

      const tabA = createArbiter({ basePath: '/bridge', contentionWindowMs: 25, now: () => clock, tabId: 'tab-a' })
      const fallbackWin = tabA.claim('speak:turn:from-fallback')
      await vi.advanceTimersByTimeAsync(30)
      expect(await fallbackWin).toBe(true)

      // 2. Peer Tab B has working IndexedDB and claims the same key within the TTL: must see the fallback win and lose.
      installMockIndexedDb()
      const tabB = createArbiter({ basePath: '/bridge', contentionWindowMs: 25, now: () => clock, tabId: 'tab-b' })
      clock += 5_000
      expect(await tabB.claim('speak:turn:from-fallback')).toBe(false)

      // 3. Reverse direction: Tab B wins a fresh speech key via IndexedDB, then Tab C hits an IDB failure and falls back.
      const idbWin = tabB.claim('speak:turn:from-idb')
      await vi.advanceTimersByTimeAsync(30)
      expect(await idbWin).toBe(true)

      Object.defineProperty(window, 'indexedDB', {
        configurable: true,
        value: {
          open: vi.fn(() => {
            throw new DOMException('Transient IDB failure', 'AbortError')
          })
        }
      })
      const tabC = createArbiter({ basePath: '/bridge', contentionWindowMs: 25, now: () => clock, tabId: 'tab-c' })
      clock += 5_000
      const fallbackAfterIdb = tabC.claim('speak:turn:from-idb')
      await vi.advanceTimersByTimeAsync(30)
      expect(await fallbackAfterIdb).toBe(false)
    })

    it('arbitrates mixed-backend claims even when both reads see empty localStorage before either write, keeps unmirrored IndexedDB wins audible to fallback peers, and lets an already-waiting peer take over if the committing tab closes', async () => {
      vi.useFakeTimers()
      const channels = stubBroadcastChannels()
      let clock = 45_000

      // Part 1 (A3 + A9): Both tabs read empty localStorage before either write propagates (modeling
      // two separate Chromium renderer processes with async localStorage replication).
      // Keep the failing IndexedDB factory visible to the winning fallback tab through its backend attempt.
      let freezeStorageReads = true
      const rawGetItem = window.localStorage.getItem.bind(window.localStorage)
      const getItemSpy = vi
        .spyOn(window.localStorage, 'getItem')
        .mockImplementation(key => (freezeStorageReads ? null : rawGetItem(key)))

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

      const tabA = createArbiter({
        basePath: '/mixed-atomic',
        contentionWindowMs: 25,
        now: () => clock,
        tabId: 'tab-a'
      })
      const tabB = createArbiter({
        basePath: '/mixed-atomic',
        contentionWindowMs: 25,
        now: () => clock,
        tabId: 'tab-b'
      })
      const claimA = tabA.claim('speak:turn:both-read-first')
      const claimB = tabB.claim('speak:turn:both-read-first')

      await vi.advanceTimersByTimeAsync(35)
      freezeStorageReads = false

      const [aWon, bWon] = await Promise.all([claimA, claimB])
      expect([aWon, bWon]).toEqual([true, false])
      expect(failingOpenCalls).toBe(1)
      getItemSpy.mockRestore()

      // Part 1b (A3 quota mirror): Tab A wins via IndexedDB while localStorage is full (QuotaExceededError).
      // Its channel stays open until TTL expiry so a later peer whose IndexedDB fails still hears `owned`.
      installMockIndexedDb()
      const setItemSpy = vi.spyOn(window.localStorage, 'setItem').mockImplementation(() => {
        throw new DOMException('Quota exceeded', 'QuotaExceededError')
      })
      const quotaWinner = createArbiter({
        basePath: '/quota-mirror',
        contentionWindowMs: 25,
        now: () => clock,
        tabId: 'tab-idb'
      })
      const quotaWin = quotaWinner.claim('speak:turn:quota-mirror')
      await vi.advanceTimersByTimeAsync(30)
      expect(await quotaWin).toBe(true)
      expect(channels.size).toBe(1)

      let quotaPeerOpenCalls = 0
      Object.defineProperty(window, 'indexedDB', {
        configurable: true,
        value: {
          open: vi.fn(() => {
            quotaPeerOpenCalls += 1
            throw new DOMException('Transient IDB failure', 'AbortError')
          })
        }
      })
      clock += 5_000
      const quotaPeer = createArbiter({
        basePath: '/quota-mirror',
        contentionWindowMs: 25,
        now: () => clock,
        tabId: 'tab-fallback'
      })
      const quotaPeerClaim = quotaPeer.claim('speak:turn:quota-mirror')
      await vi.advanceTimersByTimeAsync(30)
      expect(await quotaPeerClaim).toBe(false)
      expect(quotaPeerOpenCalls).toBe(0)

      // Once the speech TTL expires, the unmirrored IndexedDB winner closes its channel automatically.
      clock += SPEECH_CLAIM_TTL_MS
      await vi.advanceTimersByTimeAsync(SPEECH_CLAIM_TTL_MS)
      expect(channels.size).toBe(0)
      setItemSpy.mockRestore()

      // Part 2 (A3 staggered): Tab A finishes contention and is mid-commit (slow failing IDB open)
      // while Tab B (working IDB) arrives before Tab A has written localStorage.
      let rejectSlowOpen!: () => void
      let slowOpenCalls = 0
      Object.defineProperty(window, 'indexedDB', {
        configurable: true,
        value: {
          open: vi.fn(() => {
            slowOpenCalls += 1
            const req: Record<string, unknown> = {
              error: new DOMException('Slow transient IDB failure', 'AbortError'),
              onblocked: null,
              onerror: null,
              onsuccess: null,
              onupgradeneeded: null,
              result: null
            }
            rejectSlowOpen = () => (req.onerror as (() => void) | null)?.()

            return req
          })
        }
      })
      const staggerA = createArbiter({
        basePath: '/mixed-stagger',
        contentionWindowMs: 25,
        now: () => clock,
        tabId: 'tab-z'
      })
      const staggerClaimA = staggerA.claim('speak:turn:stagger-commit')
      await vi.advanceTimersByTimeAsync(30)
      expect(slowOpenCalls).toBe(1)
      expect(rejectSlowOpen).toBeTypeOf('function')

      // Tab A is now in its commit phase awaiting slow IDB failure; Tab B arrives with a better tabId.
      installMockIndexedDb()
      const staggerB = createArbiter({
        basePath: '/mixed-stagger',
        contentionWindowMs: 25,
        now: () => clock,
        tabId: 'tab-a'
      })
      const staggerClaimB = staggerB.claim('speak:turn:stagger-commit')
      await vi.advanceTimersByTimeAsync(30)
      rejectSlowOpen()
      await vi.advanceTimersByTimeAsync(30)

      expect(await Promise.all([staggerClaimA, staggerClaimB])).toEqual([true, false])

      // Part 3 (A8 + A10): If a tab closes after IndexedDB getReq.onsuccess and before tx.oncomplete
      // (rollback handler never runs), no uncommitted reservation is published to localStorage AND
      // an already-waiting peer that arrived BEFORE the crash stays eligible, retries, and takes over.
      const uncommittedStores = new Map<string, Map<string, unknown>>([['ledgers', new Map()]])
      let stagedWrite: { key: string; value: unknown } | null = null
      let holdCommit = true

      const crashableDb = {
        close: vi.fn(),
        createObjectStore: (name: string) => {
          uncommittedStores.set(name, new Map())

          return {}
        },
        objectStoreNames: { contains: (name: string) => uncommittedStores.has(name) },
        onclose: null as (() => void) | null,
        onversionchange: null as (() => void) | null,
        transaction: (storeName: string) => {
          const tx: Record<string, unknown> = { error: null, onabort: null, oncomplete: null, onerror: null }
          const getQueue: Array<{ key: string; req: Record<string, unknown> }> = []
          const store = {
            delete: (k: string) => {
              uncommittedStores.get(storeName)?.delete(k)

              return {}
            },
            get: (k: string) => {
              const req: Record<string, unknown> = { onsuccess: null, result: undefined }
              getQueue.push({ key: k, req })

              return req
            },
            put: (v: unknown, k: string) => {
              stagedWrite = { key: k, value: structuredClone(v) }

              return {}
            }
          }
          tx.objectStore = () => store

          queueMicrotask(() => {
            for (const item of getQueue) {
              const existing = uncommittedStores.get(storeName)?.get(item.key)
              item.req.result = existing === undefined ? undefined : structuredClone(existing)
              ;(item.req.onsuccess as (() => void) | null)?.()
            }

            if (!holdCommit) {
              if (stagedWrite) {
                uncommittedStores.get(storeName)?.set(stagedWrite.key, stagedWrite.value)
                stagedWrite = null
              }

              ;(tx.oncomplete as (() => void) | null)?.()
            }
          })

          return tx
        }
      }

      Object.defineProperty(window, 'indexedDB', {
        configurable: true,
        value: {
          open: vi.fn(() => {
            const req: Record<string, unknown> = {
              error: null,
              onblocked: null,
              onerror: null,
              onsuccess: null,
              onupgradeneeded: null,
              result: crashableDb
            }
            queueMicrotask(() => (req.onsuccess as (() => void) | null)?.())

            return req
          })
        }
      })

      const crashEntryKey = ambientCueEntryStorageKey('/crash-before-commit', 'speak:turn:crashed-before-commit')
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

      // Surviving peer arrives BEFORE crashingTab closes and receives crashingTab's `committing` ack.
      // Even if crashingTab's IndexedDB transaction stalls past 21 deferred rounds (625 ms / > 1 s wall time)
      // before closing, the original waiting speech claim stays eligible and wins once crashingTab disappears.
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

      // Now simulate abrupt tab close before tx.oncomplete or tx.onabort runs: browser drops the
      // uncommitted IndexedDB write and closes crashingTab's BroadcastChannel.
      stagedWrite = null
      crashingTab.dispose()
      expect(window.localStorage.getItem(crashEntryKey)).toBeNull()

      // Allow the survivor's own IndexedDB commit to succeed once it retries after crashingTab disappears.
      holdCommit = false
      await vi.advanceTimersByTimeAsync(60)
      expect(await survivorClaim).toBe(true)
      expect(window.localStorage.getItem(crashEntryKey)).toBe(String(clock))

      // Bounded safety valve: for a short-TTL cue (sound:*), if a committing peer stalls past the
      // cue's own TTL without committing or closing, the waiting peer cleanly exits false instead of leaking.
      holdCommit = true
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

      // Tab 1 wins a 10-minute speech claim via IndexedDB, mirrors it to localStorage, and closes its channel.
      const tab1 = createArbiter({ basePath: '/unrelated-race', contentionWindowMs: 25, now: () => clock, tabId: 't1' })
      const win1 = tab1.claim('speak:turn:first')
      await vi.advanceTimersByTimeAsync(30)
      expect(await win1).toBe(true)
      expect(channels.size).toBe(0)

      // Tab 2 claims an unrelated key while seeing a stale pre-replication localStorage snapshot (getItem -> null).
      const getItemSpy = vi.spyOn(window.localStorage, 'getItem').mockReturnValue(null)
      const tab2 = createArbiter({ basePath: '/unrelated-race', contentionWindowMs: 25, now: () => clock, tabId: 't2' })
      const win2 = tab2.claim('sound:other-session')
      await vi.advanceTimersByTimeAsync(30)
      expect(await win2).toBe(true)
      getItemSpy.mockRestore()

      // Later Tab 3 hits a transient IndexedDB failure and checks fallback storage for Tab 1's speech key:
      // Tab 2's unrelated write must NOT have erased Tab 1's saved claim.
      Object.defineProperty(window, 'indexedDB', {
        configurable: true,
        value: {
          open: vi.fn(() => {
            throw new DOMException('Transient IDB failure', 'AbortError')
          })
        }
      })
      clock += 5_000
      const tab3 = createArbiter({ basePath: '/unrelated-race', contentionWindowMs: 25, now: () => clock, tabId: 't3' })
      const duplicateCheck = tab3.claim('speak:turn:first')
      await vi.advanceTimersByTimeAsync(30)
      expect(await duplicateCheck).toBe(false)

      // Sibling fallback path: two fallback tabs claiming unrelated keys under a stale snapshot preserve each other too.
      const fallbackA = createArbiter({
        basePath: '/unrelated-fallback',
        contentionWindowMs: 25,
        now: () => clock,
        tabId: 'fa'
      })
      const fbWinA = fallbackA.claim('speak:turn:fb-1')
      await vi.advanceTimersByTimeAsync(30)
      expect(await fbWinA).toBe(true)

      const fbStaleGet = vi.spyOn(window.localStorage, 'getItem').mockReturnValue(null)
      const fallbackB = createArbiter({
        basePath: '/unrelated-fallback',
        contentionWindowMs: 25,
        now: () => clock,
        tabId: 'fb'
      })
      const fbWinB = fallbackB.claim('sound:fb-2')
      await vi.advanceTimersByTimeAsync(30)
      expect(await fbWinB).toBe(true)
      fbStaleGet.mockRestore()

      clock += 5_000
      const fallbackC = createArbiter({
        basePath: '/unrelated-fallback',
        contentionWindowMs: 25,
        now: () => clock,
        tabId: 'fc'
      })
      const fbDup = fallbackC.claim('speak:turn:fb-1')
      await vi.advanceTimersByTimeAsync(30)
      expect(await fbDup).toBe(false)
    })
  })

  describe('fallback without IndexedDB (BroadcastChannel + localStorage)', () => {
    it('deduplicates simultaneous and staggered cross-tab claims via BroadcastChannel and closes idle channels', async () => {
      vi.useFakeTimers()
      removeWebLocks()
      removeIndexedDb()
      const channels = stubBroadcastChannels()
      let clock = 20_000

      const tabA = createArbiter({ basePath: '/lan', contentionWindowMs: 30, now: () => clock, tabId: 'tab-z' })
      const tabB = createArbiter({ basePath: '/lan', contentionWindowMs: 30, now: () => clock, tabId: 'tab-a' })

      // Simultaneous race: smaller tabId ('tab-a') wins deterministically, exactly one true.
      const race = Promise.all([tabA.claim('sound:s1'), tabB.claim('sound:s1')])
      await vi.advanceTimersByTimeAsync(35)
      expect(await race).toEqual([false, true])
      expect(channels.size).toBe(0)

      // Staggered race: tabA starts 15 ms before tabB, so tabA wins even with a larger tabId.
      clock = 25_000
      const first = tabA.claim('sound:s2')
      await vi.advanceTimersByTimeAsync(15)
      clock = 25_015
      const second = tabB.claim('sound:s2')
      await vi.advanceTimersByTimeAsync(35)
      expect(await Promise.all([first, second])).toEqual([true, false])
      expect(channels.size).toBe(0)

      // Late arrival after localStorage is already committed loses immediately (0 ms).
      clock = 25_200
      expect(await tabB.claim('sound:s2')).toBe(false)
      expect(channels.size).toBe(0)
    })

    it('prefers a visible tab over a hidden background tab during a simultaneous contention race', async () => {
      vi.useFakeTimers()
      removeWebLocks()
      removeIndexedDb()
      stubBroadcastChannels()
      const clock = 30_000

      // Hidden tab starts with a smaller tabId, yet visible tab still wins the simultaneous race.
      const hiddenTab = createArbiter({
        basePath: '/lan',
        contentionWindowMs: 30,
        isHidden: () => true,
        now: () => clock,
        tabId: 'tab-0'
      })
      const visibleTab = createArbiter({
        basePath: '/lan',
        contentionWindowMs: 30,
        now: () => clock,
        tabId: 'tab-9'
      })

      setVisibility('visible')
      const hiddenClaim = hiddenTab.claim('sound:visible-wins')
      const visibleClaim = visibleTab.claim('sound:visible-wins')

      await vi.advanceTimersByTimeAsync(35)
      expect(await Promise.all([hiddenClaim, visibleClaim])).toEqual([false, true])
    })

    it('falls back cleanly when indexedDB.open throws SecurityError', async () => {
      vi.useFakeTimers()
      removeWebLocks()
      const channels = stubBroadcastChannels()
      Object.defineProperty(window, 'indexedDB', {
        configurable: true,
        value: {
          open: vi.fn(() => {
            throw new DOMException('IDB disabled', 'SecurityError')
          })
        }
      })

      const tabA = createArbiter({ basePath: '/sandbox', contentionWindowMs: 25, now: () => 1_000, tabId: 'a' })
      const tabB = createArbiter({ basePath: '/sandbox', contentionWindowMs: 25, now: () => 1_000, tabId: 'b' })

      const pending = Promise.all([tabA.claim('sound:s1'), tabB.claim('sound:s1')])
      await vi.advanceTimersByTimeAsync(30)
      expect(await pending).toEqual([true, false])
      expect(channels.size).toBe(0)
    })

    it('recovers from malformed localStorage values in fallback mode, prunes expired per-cue entries, and deduplicates same-tab concurrent calls', async () => {
      vi.useFakeTimers()
      removeWebLocks()
      removeIndexedDb()
      stubBroadcastChannels()
      let clock = 1_000
      const entryKey = ambientCueEntryStorageKey('/corrupt-ls', 'sound:s1')
      const expiredKey = ambientCueEntryStorageKey('/corrupt-ls', 'sound:expired')
      const emptyKey = ambientCueEntryStorageKey('/corrupt-ls', 'sound:empty')
      window.localStorage.setItem(entryKey, '{not-valid-timestamp')
      window.localStorage.setItem(expiredKey, '100')
      window.localStorage.setItem(emptyKey, '')

      const tab = createArbiter({ basePath: '/corrupt-ls', contentionWindowMs: 30, now: () => clock })

      const pending = Promise.all([tab.claim('sound:s1'), tab.claim('sound:s1')])
      await vi.advanceTimersByTimeAsync(35)
      expect(await pending).toEqual([true, false])
      expect(window.localStorage.getItem(entryKey)).toBe('1000')
      expect(window.localStorage.getItem(emptyKey)).toBeNull()

      clock += 2_000
      const next = tab.claim('sound:s2')
      await vi.advanceTimersByTimeAsync(35)
      expect(await next).toBe(true)
      expect(window.localStorage.getItem(entryKey)).toBeNull()
      expect(window.localStorage.getItem(expiredKey)).toBeNull()
    })
  })

  describe('storage errors and restricted environments (fail-open guarantee)', () => {
    it('fails open for a single tab and still deduplicates two tabs over BroadcastChannel when storage throws SecurityError', async () => {
      vi.useFakeTimers()
      removeWebLocks()
      removeIndexedDb()
      const channels = stubBroadcastChannels()
      Object.defineProperty(window, 'localStorage', {
        configurable: true,
        get() {
          throw new DOMException('Storage disabled', 'SecurityError')
        }
      })

      let clock = 50_000
      const tabA = createArbiter({ basePath: '/private', contentionWindowMs: 25, now: () => clock, tabId: 'a' })
      const tabB = createArbiter({ basePath: '/private', contentionWindowMs: 25, now: () => clock, tabId: 'b' })

      // Simultaneous race with storage disabled: BroadcastChannel still picks one winner.
      const race = Promise.all([tabA.claim('speak:m1'), tabB.claim('speak:m1')])
      await vi.advanceTimersByTimeAsync(30)
      expect(await race).toEqual([true, false])

      // Winner keeps its channel open when storage is unavailable so late peers still hear `owned`.
      clock += 5_000
      const late = tabB.claim('speak:m1')
      await vi.advanceTimersByTimeAsync(30)
      expect(await late).toBe(false)

      // Distinct key in a single tab still succeeds (fail open).
      const single = tabA.claim('sound:solo')
      await vi.advanceTimersByTimeAsync(30)
      expect(await single).toBe(true)

      // pagehide / dispose closes channels cleanly.
      window.dispatchEvent(new Event('pagehide'))
      expect(channels.size).toBe(0)
    })

    it('closes the fallback BroadcastChannel automatically once the last unpersisted claim expires and reschedules on longer claims', async () => {
      vi.useFakeTimers()
      removeWebLocks()
      removeIndexedDb()
      const channels = stubBroadcastChannels()
      Object.defineProperty(window, 'localStorage', {
        configurable: true,
        get() {
          throw new DOMException('Storage disabled', 'SecurityError')
        }
      })

      let clock = 80_000
      const tabA = createArbiter({ basePath: '/expiry-close', contentionWindowMs: 25, now: () => clock, tabId: 'a' })
      const tabB = createArbiter({ basePath: '/expiry-close', contentionWindowMs: 25, now: () => clock, tabId: 'b' })

      // Single 1 s sound claim holds the channel open only while live, then closes automatically.
      const soundClaim = tabA.claim('sound:short')
      await vi.advanceTimersByTimeAsync(30)
      expect(await soundClaim).toBe(true)
      expect(channels.size).toBe(1)

      // Mid-TTL: channel is still open and answers a peer with `owned`.
      clock += 500
      await vi.advanceTimersByTimeAsync(500)
      expect(channels.size).toBe(1)
      const peerDuringTtl = tabB.claim('sound:short')
      await vi.advanceTimersByTimeAsync(30)
      expect(await peerDuringTtl).toBe(false)

      // Once the 1 s sound TTL elapses, the idle channel closes without pagehide/dispose.
      clock += 500
      await vi.advanceTimersByTimeAsync(500)
      expect(channels.size).toBe(0)

      // A later 10-minute speech claim reschedules cleanup past the earlier sound window.
      const sound2 = tabA.claim('sound:short-2')
      await vi.advanceTimersByTimeAsync(30)
      expect(await sound2).toBe(true)

      clock += 400
      await vi.advanceTimersByTimeAsync(400)
      const speechClaim = tabA.claim('speak:long-1')
      await vi.advanceTimersByTimeAsync(30)
      expect(await speechClaim).toBe(true)

      // Past sound:short-2's expiry, the channel stays open for speak:long-1 and still answers peers.
      clock += 1_000
      await vi.advanceTimersByTimeAsync(1_000)
      expect(channels.size).toBe(1)
      const peerSpeech = tabB.claim('speak:long-1')
      await vi.advanceTimersByTimeAsync(30)
      expect(await peerSpeech).toBe(false)

      // Once speak:long-1's full speech TTL elapses, the channel closes automatically.
      clock += SPEECH_CLAIM_TTL_MS
      await vi.advanceTimersByTimeAsync(SPEECH_CLAIM_TTL_MS)
      expect(channels.size).toBe(0)
    })

    it('still yields exactly one winner in a 3-tab staggered race when localStorage is unavailable', async () => {
      vi.useFakeTimers()
      removeWebLocks()
      removeIndexedDb()
      stubBroadcastChannels()
      Object.defineProperty(window, 'localStorage', {
        configurable: true,
        get() {
          throw new DOMException('Storage disabled', 'SecurityError')
        }
      })

      const clock = 60_000
      const tabA = createArbiter({ basePath: '/private-3', contentionWindowMs: 30, now: () => clock, tabId: 'tab-b' })
      const tabB = createArbiter({ basePath: '/private-3', contentionWindowMs: 30, now: () => clock, tabId: 'tab-c' })
      const tabC = createArbiter({ basePath: '/private-3', contentionWindowMs: 30, now: () => clock, tabId: 'tab-a' })

      // Warm up tabB's open channel (simulating storage-blocked tab staying open from an earlier win).
      const warmup = tabB.claim('sound:warmup')
      await vi.advanceTimersByTimeAsync(35)
      expect(await warmup).toBe(true)

      // Tab A and Tab B race first (B loses to A); before A commits, Tab C enters with the best bid.
      const claimA = tabA.claim('sound:three-way')
      const claimB = tabB.claim('sound:three-way')
      await vi.advanceTimersByTimeAsync(5)
      const claimC = tabC.claim('sound:three-way')

      await vi.advanceTimersByTimeAsync(40)
      expect(await Promise.all([claimA, claimB, claimC])).toEqual([false, false, true])
    })

    it('fails open when localStorage.setItem throws QuotaExceededError and IndexedDB is absent', async () => {
      vi.useFakeTimers()
      removeWebLocks()
      removeIndexedDb()
      stubBroadcastChannels()
      vi.spyOn(window.localStorage, 'setItem').mockImplementation(() => {
        throw new DOMException('Quota exceeded', 'QuotaExceededError')
      })

      const tabA = createArbiter({ basePath: '/quota', contentionWindowMs: 25, now: () => 1_000, tabId: 'a' })
      const tabB = createArbiter({ basePath: '/quota', contentionWindowMs: 25, now: () => 1_000, tabId: 'b' })

      const pending = Promise.all([tabA.claim('sound:quota'), tabB.claim('sound:quota')])
      await vi.advanceTimersByTimeAsync(30)
      expect(await pending).toEqual([true, false])
    })

    it('always fails open for a single tab when IndexedDB, locks, BroadcastChannel, and localStorage are all unavailable', async () => {
      removeWebLocks()
      removeIndexedDb()
      vi.stubGlobal('BroadcastChannel', undefined)
      Object.defineProperty(window, 'localStorage', {
        configurable: true,
        get() {
          throw new DOMException('Storage disabled', 'SecurityError')
        }
      })

      let clock = 1_000
      const solo = createArbiter({ basePath: '/locked-down', now: () => clock })

      expect(await solo.claim('sound:s1')).toBe(true)
      expect(await solo.claim('sound:s1')).toBe(false)

      clock += 1_000
      expect(await solo.claim('sound:s1')).toBe(true)
    })
  })
})
