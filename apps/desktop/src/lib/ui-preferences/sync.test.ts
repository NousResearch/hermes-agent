// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { rebaseWrite } from '../../../../shared/src/ui-preferences-merge'
import { persistentAtom } from '../persisted'
import { writeKey } from '../storage'

import {
  captureOwnPreferences,
  startUiPreferencesSync,
  type UiPreferencesBridge,
  type UiPreferencesSnapshot
} from './sync'

// A bridge over an in-memory document with the store's semantics: per-key
// merge, null deletes, `seed` only adds the keys the store lacks.
function memoryStore(initial: null | Record<string, string>) {
  let doc: null | UiPreferencesSnapshot = initial
    ? { exists: true, generation: 'g1', revision: 1, values: { ...initial } }
    : null

  const writes: { fillFields?: Record<string, string[]>; seed?: boolean; values: Record<string, null | string> }[] = []
  const listeners = new Set<(snapshot: UiPreferencesSnapshot) => void>()
  const snapshot = (): UiPreferencesSnapshot => doc ?? { exists: false, revision: 0, values: {} }

  const bridge: UiPreferencesBridge = {
    read: async () => snapshot(),
    write: async payload => {
      writes.push(payload)

      const values = { ...(doc?.values ?? {}) }

      for (const [key, value] of Object.entries(payload.values)) {
        if (payload.seed) {
          if (value !== null && !(key in values)) {
            values[key] = value
          }
        } else if (value === null) {
          delete values[key]
        } else {
          values[key] = value
        }
      }

      doc = { exists: true, generation: doc?.generation ?? 'g1', revision: (doc?.revision ?? 0) + 1, values }

      return snapshot()
    },
    onChanged: callback => {
      listeners.add(callback)

      return () => listeners.delete(callback)
    }
  }

  const external = (values: Record<string, string>) => {
    doc = { exists: true, generation: doc?.generation ?? 'g1', revision: (doc?.revision ?? 0) + 1, values }
    listeners.forEach(listener => listener(snapshot()))
  }

  return { bridge, external, snapshot, writes }
}

const DENSITY = 'hermes.desktop.sessionListDensity'
const MODE = 'hermes-desktop-mode-v1'
const DRAFT = 'hermes.desktop.composerQueue.v1'
const EDGE_HOVER = 'hermes.desktop.edgeHoverReveal.v1'
const COMPOSER_AUTOPREDICT = 'hermes.desktop.composerAutopredict.v1'
const PLUGIN_DECISIONS = 'hermes.desktop.pluginDecisions.v2'
const BUNDLED_DECISIONS = 'hermes.desktop.bundledPluginDecisions.v1'

describe('machine UI preferences sync', () => {
  let stop: () => void = () => undefined

  beforeEach(() => {
    window.localStorage.clear()
    vi.useFakeTimers()
  })

  afterEach(() => {
    stop()
    vi.useRealTimers()
  })

  it('seeds a missing store with only this window’s shared preferences', async () => {
    window.localStorage.setItem(DENSITY, 'detailed')
    window.localStorage.setItem(DRAFT, '[{"text":"unsent"}]')
    const store = memoryStore(null)

    stop = startUiPreferencesSync(store.bridge)
    await vi.runAllTimersAsync()

    expect(store.writes[0]).toEqual({ seed: true, values: { [DENSITY]: 'detailed' } })
    expect(store.snapshot().values).toEqual({ [DENSITY]: 'detailed' })
  })

  it('adopts an existing store’s values and imports only the keys it lacks', async () => {
    window.localStorage.setItem(DENSITY, 'detailed')
    window.localStorage.setItem(MODE, 'light')
    const store = memoryStore({ [MODE]: 'dark' })

    stop = startUiPreferencesSync(store.bridge)
    await vi.runAllTimersAsync()

    expect(store.writes).toEqual([{ seed: true, values: { [DENSITY]: 'detailed', [MODE]: 'light' } }])
    expect(store.snapshot().values).toEqual({ [DENSITY]: 'detailed', [MODE]: 'dark' })
    expect(window.localStorage.getItem(MODE)).toBe('dark')
    expect(window.localStorage.getItem(DENSITY)).toBe('detailed')
  })

  it('merges local changes per key and follows changes made elsewhere live', async () => {
    const $density = persistentAtom(DENSITY, 'compact', { decode: raw => raw, encode: value => value })
    const store = memoryStore({ [MODE]: 'dark' })

    stop = startUiPreferencesSync(store.bridge)
    await vi.runAllTimersAsync()

    $density.set('detailed')
    writeKey(DRAFT, 'local only')
    await vi.runAllTimersAsync()

    expect(store.writes).toEqual([{ values: { [DENSITY]: 'detailed' } }])
    expect(store.snapshot().values).toEqual({ [DENSITY]: 'detailed', [MODE]: 'dark' })

    store.external({ [DENSITY]: 'comfortable', [MODE]: 'dark' })
    await vi.runAllTimersAsync()

    expect($density.get()).toBe('comfortable')
    expect(store.writes).toHaveLength(1)
  })

  it('shares the edge-hover reveal switch with every open window', async () => {
    const store = memoryStore(null)

    stop = startUiPreferencesSync(store.bridge)
    await vi.runAllTimersAsync()

    // Loaded here, not statically: the store persists its default as its module
    // evaluates, which must happen after this test's storage is set up.
    const { $edgeHoverReveal, setEdgeHoverReveal } = await import('@/store/edge-hover-reveal')

    setEdgeHoverReveal(false)
    await vi.runAllTimersAsync()
    expect(store.snapshot().values).toEqual({ [EDGE_HOVER]: 'false' })
    expect(window.localStorage.getItem(EDGE_HOVER)).toBe('false')

    // Another window turns it back on: this one follows without a reload.
    store.external({ [EDGE_HOVER]: 'true' })
    await vi.runAllTimersAsync()
    expect($edgeHoverReveal.get()).toBe(true)
    expect(window.localStorage.getItem(EDGE_HOVER)).toBe('true')
  })

  it('shares the composer autopredict switch with every open window', async () => {
    const store = memoryStore(null)

    stop = startUiPreferencesSync(store.bridge)
    await vi.runAllTimersAsync()

    // Loaded here, not statically: the store reads its seed as its module
    // evaluates, which must happen after this test's storage is set up.
    const { $composerAutopredict, setComposerAutopredict } = await import('@/store/composer-autopredict')

    expect($composerAutopredict.get()).toBe(true)

    setComposerAutopredict(false)
    await vi.runAllTimersAsync()
    expect(store.snapshot().values).toEqual({ [COMPOSER_AUTOPREDICT]: 'false' })
    expect(window.localStorage.getItem(COMPOSER_AUTOPREDICT)).toBe('false')

    // Another window turns it back on: this one follows without a reload.
    store.external({ [COMPOSER_AUTOPREDICT]: 'true' })
    await vi.runAllTimersAsync()
    expect($composerAutopredict.get()).toBe(true)
    expect(window.localStorage.getItem(COMPOSER_AUTOPREDICT)).toBe('true')
  })

  it('imports a bundled switch adopted after boot had captured this origin’s keys', async () => {
    // Upgrade: the pre-shared-map choice is local, and boot captured own keys before the app.
    window.localStorage.setItem(PLUGIN_DECISIONS, JSON.stringify({ kanban: true }))
    captureOwnPreferences()

    const plugins = await import('@/contrib/plugins-store')

    // This file shares module state (isolate: false): start from a known map.
    plugins.$pluginDecisions.set({ kanban: true })
    plugins.$bundledPluginDecisions.set({})
    plugins.seedBundledDecisions(['kanban'])

    const store = memoryStore(null)

    // main.tsx's boot wiring: the migration is published once the store has answered.
    stop = startUiPreferencesSync(store.bridge, { onSynced: plugins.recordBundledDecisions })

    try {
      await vi.runAllTimersAsync()

      expect(store.snapshot().values[BUNDLED_DECISIONS]).toBe(JSON.stringify({ kanban: true }))
    } finally {
      // Stop first: resetting the shared map under a running sync would leave it pending here.
      stop()
      stop = () => undefined
      plugins.$pluginDecisions.set({})
      plugins.$bundledPluginDecisions.set({})
    }
  })

  it('keeps a migration fill-only when a newer edit was queued while it was in flight', async () => {
    const doc: Record<string, string> = { [BUNDLED_DECISIONS]: '{}' }
    let revision = 1
    let writes = 0
    const gate: { release?: () => void } = {}

    const bridge: UiPreferencesBridge = {
      read: async () => ({ exists: true, generation: 'g1', revision, values: { ...doc } }),
      write: async payload => {
        writes += 1

        if (writes === 1) {
          // The migration's batch is in flight while the two writes below land.
          await new Promise<void>(resolve => {
            gate.release = resolve
          })
        }

        for (const [key, value] of Object.entries(payload.values)) {
          if (value === null) {
            delete doc[key]
          } else {
            // The real store's rule: rebase, keeping the entries the write only fills.
            doc[key] =
              rebaseWrite(
                payload.bases?.[key] ?? null,
                doc[key] ?? null,
                value,
                new Set(payload.fillFields?.[key] ?? [])
              ) ?? value
          }
        }

        revision += 1

        return { exists: true, generation: 'g1', revision, values: { ...doc } }
      }
    }

    stop = startUiPreferencesSync(bridge)
    await vi.runAllTimersAsync()

    writeKey(BUNDLED_DECISIONS, JSON.stringify({ kanban: true, radio: true }), { fillFields: ['kanban', 'radio'] })
    await vi.advanceTimersByTimeAsync(200)

    // A peer turns Kanban off, and the user turns Radio off, while the batch is in flight.
    doc[BUNDLED_DECISIONS] = JSON.stringify({ kanban: false })
    writeKey(BUNDLED_DECISIONS, JSON.stringify({ kanban: true, radio: false }))

    gate.release?.()
    await vi.runAllTimersAsync()

    // Kanban kept its fill-only mark, so the peer's off stands; Radio carries this window's edit.
    expect(JSON.parse(doc[BUNDLED_DECISIONS])).toEqual({ kanban: false, radio: false })
  })

  it('adopts a closed tab’s queued migration with its fill-only entries', async () => {
    const migrated = JSON.stringify({ kanban: true, radio: false })
    const store = memoryStore({ [BUNDLED_DECISIONS]: JSON.stringify({ kanban: true }) })

    window.localStorage.setItem(BUNDLED_DECISIONS, JSON.stringify({ kanban: true }))
    stop = startUiPreferencesSync(store.bridge)
    await vi.runAllTimersAsync()

    // This tab turns Radio off; its own edit is not fill-only, and it is still queued.
    writeKey(BUNDLED_DECISIONS, migrated)
    await vi.advanceTimersByTimeAsync(50)

    // A tab that closed had queued the Kanban migration for the same record.
    const orphan = `${'hermes:ui-preferences:outbox:'}gone`
    window.localStorage.setItem(
      orphan,
      JSON.stringify({
        bases: { [BUNDLED_DECISIONS]: JSON.stringify({ kanban: true }) },
        beat: Date.now(),
        closed: true,
        fillFields: { [BUNDLED_DECISIONS]: ['kanban'] },
        values: { [BUNDLED_DECISIONS]: migrated }
      })
    )
    window.dispatchEvent(new StorageEvent('storage', { key: orphan, newValue: window.localStorage.getItem(orphan) }))
    await vi.runAllTimersAsync()

    // The hand-off keeps Kanban fill-only instead of turning it into an edit.
    expect(store.writes.at(-1)?.fillFields).toEqual({ [BUNDLED_DECISIONS]: ['kanban'] })
  })

  it('lets a closed tab’s newer choice beat this tab’s queued reset', async () => {
    const store = memoryStore({ [BUNDLED_DECISIONS]: JSON.stringify({ kanban: true }) })

    window.localStorage.setItem(BUNDLED_DECISIONS, JSON.stringify({ kanban: true }))
    stop = startUiPreferencesSync(store.bridge)
    await vi.runAllTimersAsync()

    // This tab reset Kanban back to the default and the change is still queued.
    writeKey(BUNDLED_DECISIONS, null)
    await vi.advanceTimersByTimeAsync(50)

    // A tab that closed since saved a newer choice for the same record.
    const chose = JSON.stringify({ kanban: false })

    window.localStorage.setItem(BUNDLED_DECISIONS, chose)

    const orphan = `${'hermes:ui-preferences:outbox:'}chose`
    window.localStorage.setItem(
      orphan,
      JSON.stringify({
        bases: { [BUNDLED_DECISIONS]: JSON.stringify({ kanban: true }) },
        beat: Date.now(),
        closed: true,
        values: { [BUNDLED_DECISIONS]: chose }
      })
    )
    window.dispatchEvent(new StorageEvent('storage', { key: orphan, newValue: window.localStorage.getItem(orphan) }))
    await vi.runAllTimersAsync()

    // The newer choice stands; this tab's older reset does not erase it.
    expect(store.writes.at(-1)?.values[BUNDLED_DECISIONS]).toBe(chose)
  })

  it('sends a migration’s record write as fill-if-absent', async () => {
    const store = memoryStore({ [BUNDLED_DECISIONS]: JSON.stringify({}) })

    stop = startUiPreferencesSync(store.bridge)
    await vi.runAllTimersAsync()

    writeKey(BUNDLED_DECISIONS, JSON.stringify({ kanban: true }), { fillFields: ['kanban'] })
    await vi.runAllTimersAsync()

    // The store fills only the entries it still lacks, so a peer's answer in the gap survives.
    expect(store.writes.at(-1)?.fillFields).toEqual({ [BUNDLED_DECISIONS]: ['kanban'] })
  })

  it('keeps a change made right before a reload and writes it on the next load', async () => {
    const store = memoryStore({ [DENSITY]: 'compact' })

    stop = startUiPreferencesSync(store.bridge)
    await vi.runAllTimersAsync()
    writeKey(DENSITY, 'detailed')
    stop() // the tab reloads before the debounced write leaves

    expect(store.writes).toEqual([])

    stop = startUiPreferencesSync(store.bridge)
    await vi.runAllTimersAsync()

    expect(window.localStorage.getItem(DENSITY)).toBe('detailed')
    expect(store.snapshot().values).toEqual({ [DENSITY]: 'detailed' })
  })

  it('keeps one write in flight so a newer edit is never overwritten by an older batch', async () => {
    const store = memoryStore({ [DENSITY]: 'compact' })
    const write = store.bridge.write
    let release: () => void = () => undefined
    let held = true
    const sent: (null | string)[] = []

    store.bridge.write = payload => {
      sent.push(payload.values[DENSITY] ?? null)

      return held
        ? new Promise(resolve => {
            release = () => {
              held = false
              resolve(write(payload))
            }
          })
        : write(payload)
    }

    stop = startUiPreferencesSync(store.bridge)
    await vi.runAllTimersAsync()
    writeKey(DENSITY, 'comfortable')
    await vi.advanceTimersByTimeAsync(200)
    writeKey(DENSITY, 'detailed')
    await vi.advanceTimersByTimeAsync(2000)

    expect(sent).toEqual(['comfortable'])

    release()
    await vi.runAllTimersAsync()

    expect(sent).toEqual(['comfortable', 'detailed'])
    expect(store.snapshot().values[DENSITY]).toBe('detailed')
    expect(window.localStorage.getItem(DENSITY)).toBe('detailed')
  })

  it('does not hold later changes behind a batch the store refused', async () => {
    const store = memoryStore({ [DENSITY]: 'compact' })
    const write = store.bridge.write
    vi.spyOn(console, 'warn').mockImplementation(() => undefined)

    store.bridge.write = payload =>
      MODE in payload.values ? Promise.reject(new Error('400: unsupported value for ' + MODE)) : write(payload)

    stop = startUiPreferencesSync(store.bridge)
    await vi.runAllTimersAsync()
    writeKey(MODE, 'x'.repeat(10))
    await vi.runAllTimersAsync()
    writeKey(DENSITY, 'detailed')
    await vi.runAllTimersAsync()

    expect(store.snapshot().values).toEqual({ [DENSITY]: 'detailed' })
    expect(window.localStorage.getItem(MODE)).toBe('x'.repeat(10))
  })

  it('reads the store before the first write made on a host snapshot, retrying while it is unreachable', async () => {
    const store = memoryStore({ [DENSITY]: 'compact' })
    window.localStorage.setItem('hermes:ui-preferences:generation', 'g1')
    window.localStorage.setItem(DENSITY, 'compact')
    const read = vi.fn(store.bridge.read).mockRejectedValueOnce(new Error('offline'))

    stop = startUiPreferencesSync({ ...store.bridge, read, snapshot: store.snapshot() })
    await vi.advanceTimersByTimeAsync(200)

    expect(read).not.toHaveBeenCalled()

    writeKey(DENSITY, 'detailed')
    await vi.advanceTimersByTimeAsync(200)

    expect(read).toHaveBeenCalledTimes(1)
    expect(store.writes).toEqual([])

    await vi.advanceTimersByTimeAsync(5000)

    expect(read).toHaveBeenCalledTimes(2)
    expect(store.writes).toEqual([{ values: { [DENSITY]: 'detailed' } }])
  })
})

const OUTBOX_PREFIX = 'hermes:ui-preferences:outbox:'

/** The values still saved in this origin's outbox, null when it holds nothing. */
function savedOutboxValues(): null | Record<string, null | string> {
  for (let index = 0; index < window.localStorage.length; index += 1) {
    const key = window.localStorage.key(index)

    if (key?.startsWith(OUTBOX_PREFIX)) {
      // Test-local read of the doc outbox.ts wrote (`OutboxDoc.values`).
      const doc = JSON.parse(window.localStorage.getItem(key) ?? 'null') as null | {
        values?: Record<string, null | string>
      }

      return doc?.values ?? null
    }
  }

  return null
}

describe('machine UI preferences sync on a full disk', () => {
  let stop: () => void = () => undefined

  beforeEach(() => {
    window.localStorage.clear()
    vi.useFakeTimers()
  })

  afterEach(() => {
    stop()
    stop = () => undefined
    vi.useRealTimers()
    vi.restoreAllMocks()
  })

  it.each([
    ['ENOSPC', Object.assign(new Error('ENOSPC: no space left on device, write'), { code: 'ENOSPC' })],
    ['EDQUOT', Object.assign(new Error('EDQUOT: disk quota exceeded'), { code: 'EDQUOT' })]
  ])('pauses the automatic retries on %s and keeps the edit pending', async (_label, failure) => {
    const store = memoryStore({ [DENSITY]: 'compact' })
    const writes = vi.fn(store.bridge.write)
    vi.spyOn(console, 'warn').mockImplementation(() => undefined)

    stop = startUiPreferencesSync({ ...store.bridge, write: writes })
    await vi.runAllTimersAsync()
    writes.mockClear()
    writes.mockRejectedValue(failure)

    writeKey(DENSITY, 'detailed')
    await vi.advanceTimersByTimeAsync(200)

    expect(writes).toHaveBeenCalledTimes(1)
    // The edit is not settled away: it stays in the outbox for a reload.
    expect(savedOutboxValues()).toEqual({ [DENSITY]: 'detailed' })

    // Paused: hours of clock advance — the outbox heartbeat included — produce
    // no retry against a disk that cannot take the write.
    await vi.advanceTimersByTimeAsync(15 * 60_000)

    expect(writes).toHaveBeenCalledTimes(1)
    expect(window.localStorage.getItem(DENSITY)).toBe('detailed')
    expect(store.snapshot().values[DENSITY]).toBe('compact')

    // The next user edit is the retry trigger, and the kept edit goes with it.
    writes.mockImplementation(store.bridge.write)

    writeKey(MODE, 'comfortable')
    await vi.advanceTimersByTimeAsync(200)

    expect(writes).toHaveBeenCalledTimes(2)
    expect(store.snapshot().values).toEqual({ [DENSITY]: 'detailed', [MODE]: 'comfortable' })
    expect(savedOutboxValues()).toBeNull()
  })

  it('keeps a pending edit in the outbox across a reload and saves it once space returns', async () => {
    const store = memoryStore({ [DENSITY]: 'compact' })
    const write = store.bridge.write
    const failing = vi.fn(store.bridge.write)
    vi.spyOn(console, 'warn').mockImplementation(() => undefined)

    stop = startUiPreferencesSync({ ...store.bridge, write: failing })
    await vi.runAllTimersAsync()
    failing.mockClear()
    failing.mockRejectedValue(Object.assign(new Error('ENOSPC: no space left on device, write'), { code: 'ENOSPC' }))

    writeKey(DENSITY, 'detailed')
    await vi.advanceTimersByTimeAsync(200)

    expect(failing).toHaveBeenCalledTimes(1)
    stop() // the tab reloads while the disk is still full

    expect(savedOutboxValues()).toEqual({ [DENSITY]: 'detailed' })

    // Space is back: the next load takes its own outbox over and writes it.
    stop = startUiPreferencesSync({ ...store.bridge, write })
    await vi.runAllTimersAsync()

    expect(store.writes).toContainEqual({ values: { [DENSITY]: 'detailed' } })
    expect(store.snapshot().values[DENSITY]).toBe('detailed')
    expect(window.localStorage.getItem(DENSITY)).toBe('detailed')
    expect(savedOutboxValues()).toBeNull()
  })
})
