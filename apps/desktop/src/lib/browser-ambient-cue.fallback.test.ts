// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import {
  createBrowserAmbientCueTestEnv,
  disableLocalStorage,
  installFailingIndexedDb,
  removeIndexedDb,
  removeWebLocks,
  setDocumentVisibility
} from '@/test/mock-indexed-db'
import { stubBroadcastChannels } from '@/test/webapp-windows'

import { SPEECH_CLAIM_TTL_MS } from '../../electron/event-dedupe'

import { ambientCueEntryPrefix } from './browser-ambient-cue-store'

const { cleanup, createArbiter } = createBrowserAmbientCueTestEnv()

afterEach(cleanup)

describe('browser ambient cue deduplication (fallback & restricted environments)', () => {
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

      setDocumentVisibility('visible')
      const hiddenClaim = hiddenTab.claim('sound:visible-wins')
      const visibleClaim = visibleTab.claim('sound:visible-wins')

      await vi.advanceTimersByTimeAsync(35)
      expect(await Promise.all([hiddenClaim, visibleClaim])).toEqual([false, true])
    })

    it('falls back cleanly when indexedDB.open throws SecurityError', async () => {
      vi.useFakeTimers()
      removeWebLocks()
      const channels = stubBroadcastChannels()
      installFailingIndexedDb('IDB disabled', 'SecurityError')

      const tabA = createArbiter({ basePath: '/sandbox', contentionWindowMs: 25, now: () => 1_000, tabId: 'a' })
      const tabB = createArbiter({ basePath: '/sandbox', contentionWindowMs: 25, now: () => 1_000, tabId: 'b' })

      const pending = Promise.all([tabA.claim('sound:s1'), tabB.claim('sound:s1')])
      await vi.advanceTimersByTimeAsync(30)
      expect(await pending).toEqual([true, false])
      expect(channels.size).toBe(0)
    })

    it('recovers from malformed localStorage values in fallback mode, prunes expired generation entries on write, and deduplicates same-tab concurrent calls', async () => {
      vi.useFakeTimers()
      removeWebLocks()
      removeIndexedDb()
      stubBroadcastChannels()
      let clock = 1_000
      const s1Prefix = ambientCueEntryPrefix('/corrupt-ls', 'sound:s1')
      const badS1Key = `${s1Prefix}corrupt`
      const expiredKey = `${ambientCueEntryPrefix('/corrupt-ls', 'sound:expired')}100:gen-old`
      const emptyKey = `${ambientCueEntryPrefix('/corrupt-ls', 'sound:empty')}0:gen-empty`
      window.localStorage.setItem(badS1Key, '{not-valid-timestamp')
      window.localStorage.setItem(expiredKey, '100')
      window.localStorage.setItem(emptyKey, '')

      const tab = createArbiter({ basePath: '/corrupt-ls', contentionWindowMs: 30, now: () => clock })

      const pending = Promise.all([tab.claim('sound:s1'), tab.claim('sound:s1')])
      await vi.advanceTimersByTimeAsync(35)
      expect(await pending).toEqual([true, false])
      expect(window.localStorage.getItem(badS1Key)).toBeNull()
      expect(window.localStorage.getItem(emptyKey)).toBeNull()

      const liveS1Keys = Array.from({ length: window.localStorage.length }, (_, i) =>
        window.localStorage.key(i)!
      ).filter(k => k.startsWith(s1Prefix))
      expect(liveS1Keys).toHaveLength(1)
      expect(window.localStorage.getItem(liveS1Keys[0]!)).toBe('1000')

      clock += 2_000
      const next = tab.claim('sound:s2')
      await vi.advanceTimersByTimeAsync(35)
      expect(await next).toBe(true)
      expect(window.localStorage.getItem(liveS1Keys[0]!)).toBeNull()
      expect(window.localStorage.getItem(expiredKey)).toBeNull()
    })

    it('preserves saved fallback claims when another fallback tab concurrently commits an unrelated cue with a stale localStorage snapshot', async () => {
      vi.useFakeTimers()
      removeWebLocks()
      removeIndexedDb()
      stubBroadcastChannels()
      let clock = 55_000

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

    it('deduplicates and prunes cue keys containing unpaired UTF-16 surrogates without throwing URIError', async () => {
      vi.useFakeTimers()
      removeWebLocks()
      removeIndexedDb()
      stubBroadcastChannels()
      let clock = 70_000
      const loneSurrogateKey = 'speak:turn:\uD800-lone-surrogate:%3A'

      const tabA = createArbiter({
        basePath: '/surrogate-\uDC00',
        contentionWindowMs: 25,
        now: () => clock,
        tabId: 'sa'
      })
      const first = tabA.claim(loneSurrogateKey)
      await vi.advanceTimersByTimeAsync(30)
      expect(await first).toBe(true)

      // Second tab loses fallback claim for the exact same lone-surrogate key within its 10-minute speech TTL.
      clock += 5_000
      const tabB = createArbiter({
        basePath: '/surrogate-\uDC00',
        contentionWindowMs: 25,
        now: () => clock,
        tabId: 'sb'
      })
      const second = tabB.claim(loneSurrogateKey)
      await vi.advanceTimersByTimeAsync(30)
      expect(await second).toBe(false)

      // After the 10-minute speech TTL expires, another write prunes the expired lone-surrogate entry cleanly.
      const prefix = ambientCueEntryPrefix('/surrogate-\uDC00', loneSurrogateKey)
      clock += SPEECH_CLAIM_TTL_MS
      const next = tabB.claim('sound:after-surrogate')
      await vi.advanceTimersByTimeAsync(30)
      expect(await next).toBe(true)

      const remaining = Array.from({ length: window.localStorage.length }, (_, i) =>
        window.localStorage.key(i)!
      ).filter(k => k.startsWith(prefix))
      expect(remaining).toEqual([])
    })
  })

  describe('storage errors and restricted environments (fail-open guarantee)', () => {
    it('fails open for a single tab and still deduplicates two tabs over BroadcastChannel when storage throws SecurityError', async () => {
      vi.useFakeTimers()
      removeWebLocks()
      removeIndexedDb()
      const channels = stubBroadcastChannels()
      disableLocalStorage()

      let clock = 50_000
      const tabA = createArbiter({ basePath: '/private', contentionWindowMs: 25, now: () => clock, tabId: 'a' })
      const tabB = createArbiter({ basePath: '/private', contentionWindowMs: 25, now: () => clock, tabId: 'b' })

      const race = Promise.all([tabA.claim('speak:m1'), tabB.claim('speak:m1')])
      await vi.advanceTimersByTimeAsync(30)
      expect(await race).toEqual([true, false])

      clock += 5_000
      const late = tabB.claim('speak:m1')
      await vi.advanceTimersByTimeAsync(30)
      expect(await late).toBe(false)

      const single = tabA.claim('sound:solo')
      await vi.advanceTimersByTimeAsync(30)
      expect(await single).toBe(true)

      window.dispatchEvent(new Event('pagehide'))
      expect(channels.size).toBe(0)
    })

    it('closes the fallback BroadcastChannel automatically once the last unpersisted claim expires and reschedules on longer claims', async () => {
      vi.useFakeTimers()
      removeWebLocks()
      removeIndexedDb()
      const channels = stubBroadcastChannels()
      disableLocalStorage()

      let clock = 80_000
      const tabA = createArbiter({ basePath: '/expiry-close', contentionWindowMs: 25, now: () => clock, tabId: 'a' })
      const tabB = createArbiter({ basePath: '/expiry-close', contentionWindowMs: 25, now: () => clock, tabId: 'b' })

      const soundClaim = tabA.claim('sound:short')
      await vi.advanceTimersByTimeAsync(30)
      expect(await soundClaim).toBe(true)
      expect(channels.size).toBe(1)

      clock += 500
      await vi.advanceTimersByTimeAsync(500)
      expect(channels.size).toBe(1)
      const peerDuringTtl = tabB.claim('sound:short')
      await vi.advanceTimersByTimeAsync(30)
      expect(await peerDuringTtl).toBe(false)

      clock += 500
      await vi.advanceTimersByTimeAsync(500)
      expect(channels.size).toBe(0)

      const sound2 = tabA.claim('sound:short-2')
      await vi.advanceTimersByTimeAsync(30)
      expect(await sound2).toBe(true)

      clock += 400
      await vi.advanceTimersByTimeAsync(400)
      const speechClaim = tabA.claim('speak:long-1')
      await vi.advanceTimersByTimeAsync(30)
      expect(await speechClaim).toBe(true)

      clock += 1_000
      await vi.advanceTimersByTimeAsync(1_000)
      expect(channels.size).toBe(1)
      const peerSpeech = tabB.claim('speak:long-1')
      await vi.advanceTimersByTimeAsync(30)
      expect(await peerSpeech).toBe(false)

      clock += SPEECH_CLAIM_TTL_MS
      await vi.advanceTimersByTimeAsync(SPEECH_CLAIM_TTL_MS)
      expect(channels.size).toBe(0)
    })

    it('still yields exactly one winner in a 3-tab staggered race when localStorage is unavailable', async () => {
      vi.useFakeTimers()
      removeWebLocks()
      removeIndexedDb()
      stubBroadcastChannels()
      disableLocalStorage()

      const clock = 60_000
      const tabA = createArbiter({ basePath: '/private-3', contentionWindowMs: 30, now: () => clock, tabId: 'tab-b' })
      const tabB = createArbiter({ basePath: '/private-3', contentionWindowMs: 30, now: () => clock, tabId: 'tab-c' })
      const tabC = createArbiter({ basePath: '/private-3', contentionWindowMs: 30, now: () => clock, tabId: 'tab-a' })

      const warmup = tabB.claim('sound:warmup')
      await vi.advanceTimersByTimeAsync(35)
      expect(await warmup).toBe(true)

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

    it('keeps ownership separate from browser AudioContext state (fail-open for single suspended tab and non-blocking for speak:* claims)', async () => {
      removeWebLocks()
      removeIndexedDb()
      vi.stubGlobal('BroadcastChannel', undefined)
      disableLocalStorage()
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

      expect(await solo.claim('sound:solo-suspended')).toBe(true)
      expect(await solo.claim('speak:turn:media-allowed')).toBe(true)
    })

    it('always fails open for a single tab when IndexedDB, locks, BroadcastChannel, and localStorage are all unavailable', async () => {
      removeWebLocks()
      removeIndexedDb()
      vi.stubGlobal('BroadcastChannel', undefined)
      disableLocalStorage()

      let clock = 1_000
      const solo = createArbiter({ basePath: '/locked-down', now: () => clock })

      expect(await solo.claim('sound:s1')).toBe(true)
      expect(await solo.claim('sound:s1')).toBe(false)

      clock += 1_000
      expect(await solo.claim('sound:s1')).toBe(true)

      // No extra microtask before synchronous fallback when IndexedDB and BroadcastChannel are absent.
      const quickDispose = createArbiter({ basePath: '/quick-dispose', now: () => clock })
      const pending = quickDispose.claim('sound:sync-fallback')
      queueMicrotask(() => queueMicrotask(() => quickDispose.dispose()))
      expect(await pending).toBe(true)
    })
  })
})
