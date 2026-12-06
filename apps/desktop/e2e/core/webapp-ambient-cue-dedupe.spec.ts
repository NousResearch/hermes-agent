/**
 * Real-build Webapp proof of cross-tab ambient cue deduplication (HADESK-150):
 *  - Two real Chromium tabs in the same browser context viewing the same live
 *    session both observe `message.complete`, yet exactly ONE tab wins the
 *    `sound:<sessionId>` claim while the peer stays quiet;
 *  - Simultaneous cross-tab `claimAmbientCue` races under real Chromium
 *    IndexedDB `readwrite` transactions produce sum(winners) === 1 for both
 *    instant sound keys (1 s TTL) and speech keys (10 min TTL), distinct keys
 *    both succeed, expired sound keys are pruned from IndexedDB and become
 *    re-claimable while speech keys remain claimed, and a single tab always
 *    succeeds;
 *  - Without `navigator.locks` (plain-HTTP LAN context), IndexedDB `readwrite`
 *    transactions still deduplicate concurrent tabs with sum(winners) === 1;
 *  - When `indexedDB` is blocked (strict privacy / sandbox), the
 *    `BroadcastChannel` + `localStorage` fallback still deduplicates concurrent
 *    tabs, and a single tab with blocked `localStorage` still fails open to
 *    `true`.
 */

import { expect, type Page, test } from '@playwright/test'

import { composer, recordWebSockets, send, storedSessionForMarker, webappLaunchLink, withWebapp } from './harness'

const IDB_NAME = 'hermes-browser-ambient-cues'
const IDB_STORE = 'ledgers'
const SCOPE_KEY = 'hermes:browser:ambient-cues:/'

interface RecordedClaim {
  hasBeenActive?: boolean
  key: string
  won: boolean
}

type DesktopBridgeWindow = Window & {
  __ambientClaims?: RecordedClaim[]
  hermesDesktop?: { claimAmbientCue: (key: string) => Promise<boolean> }
}

async function installSuspendedAutoplayAndRecorderOnInit(page: Page): Promise<void> {
  await page.addInitScript(() => {
    // Playwright's trace snapshotter evaluates with userGesture=true and flips userActivation on
    // every page. Override only on this peer tab to match a real never-interacted browser tab
    // under Chromium's default autoplay policy (hasBeenActive=false, AudioContext.state=suspended).
    Object.defineProperty(navigator, 'userActivation', {
      configurable: true,
      value: { hasBeenActive: false, isActive: false }
    })

    const NativeAudioContext = window.AudioContext

    if (typeof NativeAudioContext === 'function') {
      class SuspendedAudioContext {
        state: AudioContextState = 'suspended'
        close(): Promise<void> {
          return Promise.resolve()
        }
      }

      Object.defineProperty(window, 'AudioContext', {
        configurable: true,
        value: SuspendedAudioContext
      })
    }

    const win = window as DesktopBridgeWindow
    win.__ambientClaims = []
    let currentBridge: DesktopBridgeWindow['hermesDesktop']

    Object.defineProperty(win, 'hermesDesktop', {
      configurable: true,
      get() {
        return currentBridge
      },
      set(value: DesktopBridgeWindow['hermesDesktop']) {
        if (value && typeof value.claimAmbientCue === 'function') {
          const original = value.claimAmbientCue.bind(value)
          value.claimAmbientCue = async (key: string) => {
            const hasBeenActive = Boolean(navigator.userActivation?.hasBeenActive)
            const won = await original(key)
            win.__ambientClaims!.push({ hasBeenActive, key, won })

            return won
          }
        }

        currentBridge = value
      }
    })
  })
}

function trackSessionResumes(page: Page): Set<string> {
  const resumed = new Set<string>()
  const pending = new Map<string, string>()

  page.on('websocket', ws => {
    if (!ws.url().includes('/api/ws')) {
      return
    }

    ws.on('framesent', frame => {
      try {
        const msg = JSON.parse(String(frame.payload)) as {
          id?: unknown
          method?: string
          params?: { session_id?: string }
        }

        if (msg.method === 'session.resume' && msg.id != null && typeof msg.params?.session_id === 'string') {
          pending.set(String(msg.id), msg.params.session_id)
        }
      } catch {
        /* ignore non-JSON frames */
      }
    })

    ws.on('framereceived', frame => {
      try {
        const msg = JSON.parse(String(frame.payload)) as { error?: unknown; id?: unknown }

        if (msg.id == null) {
          return
        }

        const sid = pending.get(String(msg.id))

        if (sid) {
          pending.delete(String(msg.id))

          if (!msg.error) {
            resumed.add(sid)
          }
        }
      } catch {
        /* ignore non-JSON frames */
      }
    })
  })

  return resumed
}

async function claimCue(page: Page, key: string): Promise<boolean> {
  return page.evaluate(cueKey => (window as DesktopBridgeWindow).hermesDesktop!.claimAmbientCue(cueKey), key)
}

async function installClaimRecorder(page: Page): Promise<void> {
  await page.evaluate(() => {
    const win = window as DesktopBridgeWindow
    const desktop = win.hermesDesktop!
    const original = desktop.claimAmbientCue.bind(desktop)
    win.__ambientClaims = []

    desktop.claimAmbientCue = async (key: string) => {
      const won = await original(key)
      win.__ambientClaims!.push({ key, won })

      return won
    }
  })
}

async function readClaims(page: Page): Promise<RecordedClaim[]> {
  return page.evaluate(() => [...((window as DesktopBridgeWindow).__ambientClaims ?? [])])
}

async function readIndexedDbLedger(page: Page): Promise<Record<string, number>> {
  return page.evaluate(
    ({ dbName, scopeKey, storeName }) =>
      new Promise<Record<string, number>>((resolve, reject) => {
        const openReq = window.indexedDB.open(dbName, 1)

        openReq.onerror = () => reject(openReq.error ?? new Error('open failed'))
        openReq.onsuccess = () => {
          const db = openReq.result
          const tx = db.transaction(storeName, 'readonly')
          const getReq = tx.objectStore(storeName).get(scopeKey)
          getReq.onerror = () => {
            db.close()
            reject(getReq.error ?? new Error('get failed'))
          }
          getReq.onsuccess = () => {
            const value = getReq.result
            db.close()
            resolve(value && typeof value === 'object' ? (value as Record<string, number>) : {})
          }
        }
      }),
    { dbName: IDB_NAME, scopeKey: SCOPE_KEY, storeName: IDB_STORE }
  )
}

test('two Webapp tabs deduplicate turn-end sound and ambient cue claims across IndexedDB and fallback paths', async () => {
  await withWebapp('ambient-cue-dedupe', async (sandbox, provider, browser) => {
    const nonce = Math.random()
      .toString(36)
      .slice(2, 8)
      .replace(/[^a-z0-9]/g, 'x')
      .padEnd(4, 'q')

    // 1. Standard secure Webapp context: IndexedDB primary ledger + live two-tab turn completion.
    const context = await browser.newContext({ viewport: { width: 1280, height: 860 } })

    try {
      const tab1 = await context.newPage()
      const tab2 = await context.newPage()
      const ws1 = recordWebSockets(tab1)
      const tab2Resumed = trackSessionResumes(tab2)

      await tab1.goto(webappLaunchLink(sandbox))
      await expect(composer(tab1)).toBeVisible({ timeout: 60_000 })

      await tab2.goto(webappLaunchLink(sandbox))
      await expect(composer(tab2)).toBeVisible({ timeout: 60_000 })

      // Confirm real Chromium IndexedDB is active on this loopback origin.
      expect(await tab1.evaluate(() => typeof window.indexedDB?.open)).toBe('function')

      // Live turn-end sound deduplication across two tabs observing the same session.
      const u1 = `U1-cue${nonce}`
      const a1 = `A1-cue${nonce}`
      provider.script(u1, [{ text: [a1] }])
      await send(tab1, `${u1} start shared session`, 'Enter', ws1)
      await expect(tab1.getByText(a1).first()).toBeVisible({ timeout: 60_000 })
      await expect.poll(() => storedSessionForMarker(sandbox, 'default', u1), { timeout: 30_000 }).not.toBeNull()
      const sessionId = storedSessionForMarker(sandbox, 'default', u1)!

      // Open the exact same session in tab2 and wait until both tabs display the shared transcript.
      await tab2.evaluate(id => {
        window.location.hash = `#/${encodeURIComponent(id)}`
      }, sessionId)
      await expect(tab2.getByText(a1).first()).toBeVisible({ timeout: 60_000 })
      await expect(composer(tab2)).toBeVisible({ timeout: 30_000 })
      await expect
        .poll(() => tab2Resumed.has(sessionId), { timeout: 30_000, message: 'tab2 session.resume subscribed' })
        .toBe(true)

      // Wait until Turn 1's 1 s completion-sound dedupe window has elapsed before starting Turn 2.
      await expect
        .poll(
          async () => {
            const ledger = await readIndexedDbLedger(tab1)
            const liveSound = Object.entries(ledger).some(
              ([key, at]) => key.startsWith('sound:') && Date.now() - at < 1_050
            )

            return !liveSound
          },
          { timeout: 5_000, intervals: [150], message: 'Turn 1 sound dedupe window elapsed' }
        )
        .toBe(true)

      await installClaimRecorder(tab1)
      await installClaimRecorder(tab2)

      const u2 = `U2-cue${nonce}`
      const a2 = `A2-cue${nonce}`
      provider.script(u2, [{ text: [a2] }])
      await send(tab1, `${u2} complete turn in both tabs`, 'Enter', ws1)
      await expect(tab1.getByText(a2).first()).toBeVisible({ timeout: 60_000 })
      await expect(tab2.getByText(a2).first()).toBeVisible({ timeout: 60_000 })

      await expect
        .poll(
          async () => {
            const [c1, c2] = await Promise.all([readClaims(tab1), readClaims(tab2)])

            return {
              tab1Sound: c1.some(entry => entry.key.startsWith('sound:')),
              tab2Sound: c2.some(entry => entry.key.startsWith('sound:'))
            }
          },
          { timeout: 15_000, message: 'both tabs observe message.complete and claim the turn-end sound' }
        )
        .toEqual({ tab1Sound: true, tab2Sound: true })

      const [live1, live2] = await Promise.all([readClaims(tab1), readClaims(tab2)])
      const soundClaims = [...live1, ...live2].filter(entry => entry.key.startsWith('sound:'))
      const sharedSoundKey = soundClaims[0]!.key
      const matchingClaims = soundClaims.filter(entry => entry.key === sharedSoundKey)
      expect(matchingClaims.length).toBeGreaterThanOrEqual(2)
      expect(matchingClaims.filter(entry => entry.won)).toHaveLength(1)

      // 1b. A never-interacted (autoplay-suspended) tab watching the same session must not steal
      // the turn-end sound claim from an interacted playable peer tab.
      const suspendedTab = await context.newPage()
      const suspendedResumed = trackSessionResumes(suspendedTab)
      await installSuspendedAutoplayAndRecorderOnInit(suspendedTab)
      await suspendedTab.goto(webappLaunchLink(sandbox))
      await expect(composer(suspendedTab)).toBeVisible({ timeout: 60_000 })
      await suspendedTab.evaluate(id => {
        window.location.hash = `#/${encodeURIComponent(id)}`
      }, sessionId)
      await expect(suspendedTab.getByText(a2).first()).toBeVisible({ timeout: 60_000 })
      await expect(composer(suspendedTab)).toBeVisible({ timeout: 30_000 })
      await expect
        .poll(() => suspendedResumed.has(sessionId), {
          timeout: 30_000,
          message: 'suspendedTab session.resume subscribed'
        })
        .toBe(true)

      // Direct race where suspendedTab fires first: suspendedTab yields without claiming so tab1 wins.
      expect(await claimCue(suspendedTab, `sound:suspended-first-${nonce}`)).toBe(false)
      expect(await claimCue(tab1, `sound:suspended-first-${nonce}`)).toBe(true)

      // Wait until Turn 2's 1 s completion-sound dedupe window has elapsed before starting Turn 3.
      await expect
        .poll(
          async () => {
            const ledger = await readIndexedDbLedger(tab1)
            const liveSound = Object.entries(ledger).some(
              ([key, at]) => key === sharedSoundKey && Date.now() - at < 1_050
            )

            return !liveSound
          },
          { timeout: 5_000, intervals: [150], message: 'Turn 2 sound dedupe window elapsed' }
        )
        .toBe(true)

      // Close tab2 so only interacted tab1 and autoplay-suspended tab observe Turn 3.
      await tab2.close()
      await installClaimRecorder(tab1)
      await suspendedTab.evaluate(() => {
        ;(window as DesktopBridgeWindow).__ambientClaims = []
      })

      const u3 = `U3-cue${nonce}`
      const a3 = `A3-cue${nonce}`
      provider.script(u3, [{ text: [a3] }])
      await send(tab1, `${u3} playable tab wins over suspended tab`, 'Enter', ws1)
      await expect(tab1.getByText(a3).first()).toBeVisible({ timeout: 60_000 })

      await expect
        .poll(
          async () => {
            const [c1, cSuspended] = await Promise.all([readClaims(tab1), readClaims(suspendedTab)])

            return {
              playableObserved: c1.some(entry => entry.key.startsWith('sound:')),
              suspendedObserved: cSuspended.some(entry => entry.key.startsWith('sound:'))
            }
          },
          { timeout: 15_000, message: 'both playable tab1 and suspendedTab observed Turn 3 message.complete' }
        )
        .toEqual({ playableObserved: true, suspendedObserved: true })

      const [t3Playable, t3Suspended] = await Promise.all([readClaims(tab1), readClaims(suspendedTab)])
      const playableSound = t3Playable.find(entry => entry.key.startsWith('sound:'))
      const suspendedSound = t3Suspended.find(entry => entry.key.startsWith('sound:'))
      expect(suspendedSound?.hasBeenActive).toBe(false)
      expect(suspendedSound?.won).toBe(false)
      expect(playableSound?.won).toBe(true)

      // Reopen an interacted tab2 for the concurrent race matrix below.
      await suspendedTab.close()
      const raceTab2 = await context.newPage()
      await raceTab2.goto(webappLaunchLink(sandbox))
      await expect(composer(raceTab2)).toBeVisible({ timeout: 60_000 })
      await raceTab2.click('body')

      // Simultaneous two-tab races across 10 rounds under real Chromium IndexedDB.
      for (let round = 0; round < 10; round += 1) {
        const soundKey = `sound:race-${nonce}-${round}`
        const speakKey = `speak:turn:race-${nonce}-${round}`
        const [soundA, soundB] = await Promise.all([claimCue(tab1, soundKey), claimCue(raceTab2, soundKey)])
        expect(Number(soundA) + Number(soundB), `round ${round} sound race`).toBe(1)

        const [speakA, speakB] = await Promise.all([claimCue(tab1, speakKey), claimCue(raceTab2, speakKey)])
        expect(Number(speakA) + Number(speakB), `round ${round} speech race`).toBe(1)
      }

      // Distinct keys succeed independently across both tabs.
      const [distinct1, distinct2] = await Promise.all([
        claimCue(tab1, `sound:distinct-a-${nonce}`),
        claimCue(raceTab2, `sound:distinct-b-${nonce}`)
      ])
      expect([distinct1, distinct2]).toEqual([true, true])

      // Expired 1 s sound key is pruned from IndexedDB and becomes claimable again,
      // while the 10-minute speech claim stays suppressed.
      const expiringKey = `sound:ttl-expire-${nonce}`
      const persistentSpeakKey = `speak:turn:race-${nonce}-0`
      expect(await claimCue(tab1, expiringKey)).toBe(true)
      expect(await claimCue(raceTab2, expiringKey)).toBe(false)

      await expect
        .poll(
          async () => {
            await claimCue(tab1, `sound:prune-${Date.now()}`)
            const ledger = await readIndexedDbLedger(tab1)

            return Object.prototype.hasOwnProperty.call(ledger, expiringKey)
          },
          { timeout: 5_000, intervals: [200], message: 'expired sound key pruned from IndexedDB ledger' }
        )
        .toBe(false)

      expect(await claimCue(raceTab2, expiringKey)).toBe(true)
      expect(await claimCue(raceTab2, persistentSpeakKey)).toBe(false)

      // Single-tab always succeeds after peer tab closes.
      await raceTab2.close()
      expect(await claimCue(tab1, `sound:solo-${nonce}`)).toBe(true)
    } finally {
      await context.close()
    }

    // 2. Plain-HTTP LAN simulation (navigator.locks absent, IndexedDB active):
    // IndexedDB readwrite transactions still deduplicate concurrent tabs cleanly.
    const lanContext = await browser.newContext({ viewport: { width: 1280, height: 860 } })
    await lanContext.addInitScript(() => {
      Object.defineProperty(navigator, 'locks', {
        configurable: true,
        value: undefined
      })
    })

    try {
      const tab1 = await lanContext.newPage()
      const tab2 = await lanContext.newPage()

      await tab1.goto(webappLaunchLink(sandbox))
      await expect(composer(tab1)).toBeVisible({ timeout: 60_000 })

      await tab2.goto(webappLaunchLink(sandbox))
      await expect(composer(tab2)).toBeVisible({ timeout: 60_000 })

      expect(await tab1.evaluate(() => typeof navigator.locks)).toBe('undefined')

      for (let round = 0; round < 10; round += 1) {
        const key = `sound:lan-race-${nonce}-${round}`
        const [a, b] = await Promise.all([claimCue(tab1, key), claimCue(tab2, key)])
        expect(Number(a) + Number(b), `plain-HTTP IndexedDB round ${round}`).toBe(1)
      }
    } finally {
      await lanContext.close()
    }

    // 3. Restricted fallback (both navigator.locks absent AND indexedDB blocked):
    // BroadcastChannel + localStorage still deduplicate concurrent tabs, and blocked
    // localStorage still fails open to true for a single tab.
    const fallbackContext = await browser.newContext({ viewport: { width: 1280, height: 860 } })
    await fallbackContext.addInitScript(() => {
      Object.defineProperty(navigator, 'locks', {
        configurable: true,
        value: undefined
      })
      Object.defineProperty(window, 'indexedDB', {
        configurable: true,
        get() {
          throw new DOMException('IndexedDB disabled', 'SecurityError')
        }
      })
    })

    try {
      const tab1 = await fallbackContext.newPage()
      const tab2 = await fallbackContext.newPage()

      await tab1.goto(webappLaunchLink(sandbox))
      await expect(composer(tab1)).toBeVisible({ timeout: 60_000 })

      await tab2.goto(webappLaunchLink(sandbox))
      await expect(composer(tab2)).toBeVisible({ timeout: 60_000 })

      for (let round = 0; round < 5; round += 1) {
        const key = `sound:fallback-race-${nonce}-${round}`
        const [a, b] = await Promise.all([claimCue(tab1, key), claimCue(tab2, key)])
        expect(Number(a) + Number(b), `BroadcastChannel fallback round ${round}`).toBe(1)
      }

      // Single tab fails open to true even when localStorage also throws SecurityError.
      await tab2.close()
      const failOpen = await tab1.evaluate(async key => {
        Object.defineProperty(window, 'localStorage', {
          configurable: true,
          get() {
            throw new DOMException('Storage disabled', 'SecurityError')
          }
        })

        return (window as DesktopBridgeWindow).hermesDesktop!.claimAmbientCue(key)
      }, `sound:fail-open-${nonce}`)
      expect(failOpen).toBe(true)
    } finally {
      await fallbackContext.close()
    }
  })
})
