// @vitest-environment jsdom
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, expect, it, vi } from 'vitest'

import { parseUiPreferencesWrite, readUiPreferences, writeUiPreferences } from '../../../electron/ui-preferences'

import type { UiPreferencesBridge } from './sync'

// Hand-offs between clients and page loads, against the real native writer on
// a real file (#145536 re-review): an upgraded browser's old defaults, a closed
// tab's unsent edit, a first snapshot that lands after the app read its cache.
const KEYBINDS = 'hermes.desktop.keybinds'
const HAPTICS = 'hermes.desktop.hapticsMuted'
const MODE = 'hermes-desktop-mode-v1'
const FAVORITES = 'hermes.desktop.favorite-models'
const OUTBOX_PREFIX = 'hermes:ui-preferences:outbox:'
const CUSTOM_KEYBINDS = '{"composer.dictate":["mod+shift+d"]}'

// Every store that writes its value the moment its module evaluates.
const LOAD_WRITERS = [
  () => import('@/store/backdrop'),
  () => import('@/store/completion-sound'),
  () => import('@/store/external-links'),
  () => import('@/store/haptics'),
  () => import('@/store/keybinds'),
  () => import('@/store/profile'),
  () => import('@/store/reasoning-disclosure'),
  () => import('@/store/thread-timeline'),
  () => import('@/store/tool-view'),
  () => import('@/store/translucency')
]

const dirs: string[] = []
const stops: (() => void)[] = []
const tick = (ms = 400) => new Promise(resolve => setTimeout(resolve, ms))

function storeFile(): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-ui-handoff-'))
  dirs.push(dir)

  return path.join(dir, 'ui-preferences.json')
}

function bridgeFor(file: string, { offline = false, slow = false } = {}): UiPreferencesBridge {
  const down = () => Promise.reject(new Error('fetch failed'))

  return {
    read: async () => (offline ? down() : (slow && (await tick(300)), readUiPreferences(file))),
    write: async payload => (offline ? down() : writeUiPreferences(file, parseUiPreferencesWrite(payload))),
    onChanged: () => () => undefined
  }
}

interface LoadOptions {
  /** No snapshot before the app loads: the boot read timed out or failed. */
  late?: boolean
  offline?: boolean
  stores?: (() => Promise<unknown>)[]
}

/** One page load as entry.ts/boot.ts + main.tsx run it. */
async function pageLoad(file: string, { late = false, offline = false, stores = LOAD_WRITERS }: LoadOptions = {}) {
  vi.resetModules()
  const sync = await import('./sync')
  sync.captureOwnPreferences()
  sync.hydrateFromSnapshot(offline || late || !fs.existsSync(file) ? null : readUiPreferences(file))

  for (const load of stores) {
    await load()
  }

  stops.push(sync.startUiPreferencesSync(bridgeFor(file, { offline, slow: late })))
  await tick(late ? 700 : 400)
}

function closeTabs() {
  stops.splice(0).forEach(stop => stop())
}

/** This origin's storage is another client's: native Desktop, or a new browser profile. */
function becomeClient(values: Record<string, string>) {
  closeTabs()
  window.localStorage.clear()
  window.sessionStorage.clear()
  Object.entries(values).forEach(([key, value]) => window.localStorage.setItem(key, value))
}

const outboxes = () =>
  Array.from({ length: window.localStorage.length }, (_, index) => window.localStorage.key(index) ?? '').filter(key =>
    key.startsWith(OUTBOX_PREFIX)
  )

afterEach(() => {
  closeTabs()
  vi.useRealTimers()
  window.localStorage.clear()
  window.sessionStorage.clear()

  for (const dir of dirs.splice(0)) {
    fs.rmSync(dir, { force: true, recursive: true })
  }
})

it('a browser upgraded from a build that stored every default at load never seeds them over native’s choices', async () => {
  const file = storeFile()

  // What that build left in a browser: each load-time store's default, unmarked.
  await pageLoad(file, { offline: true })

  const oldDefaults = Object.fromEntries(
    Array.from({ length: window.localStorage.length }, (_, index) => window.localStorage.key(index) ?? '')
      .filter(key => key.startsWith('hermes.desktop.') || key.startsWith('hermes-desktop-'))
      .map(key => [key, window.localStorage.getItem(key) ?? ''])
  )

  expect(oldDefaults).toMatchObject({ [HAPTICS]: 'false', [KEYBINDS]: '{}' })

  becomeClient(oldDefaults)
  await pageLoad(file)

  becomeClient({ [HAPTICS]: 'true', [KEYBINDS]: CUSTOM_KEYBINDS })
  await pageLoad(file)

  expect([window.localStorage.getItem(KEYBINDS), window.localStorage.getItem(HAPTICS)]).toEqual([
    CUSTOM_KEYBINDS,
    'true'
  ])
  expect(readUiPreferences(file).values).toEqual({ [HAPTICS]: 'true', [KEYBINDS]: CUSTOM_KEYBINDS })
})

it('a tab closed with an edit still unsent hands it to the next tab, which writes it and removes the outbox', async () => {
  const file = storeFile()
  await writeUiPreferences(file, { values: { [MODE]: 'light' } })
  await pageLoad(file, { stores: [] })
  closeTabs()

  // The gateway is unreachable; the user switches to dark and closes the tab.
  await pageLoad(file, { offline: true, stores: [] })
  const { writeKey } = await import('@/lib/storage')
  writeKey(MODE, 'dark')
  // Closing fires pagehide and visibilitychange, in either order.
  window.dispatchEvent(new PageTransitionEvent('pagehide'))
  Object.defineProperty(document, 'visibilityState', { configurable: true, get: () => 'hidden' })
  document.dispatchEvent(new Event('visibilitychange'))
  Reflect.deleteProperty(document, 'visibilityState')
  window.sessionStorage.clear()

  // The next tab opens at once, with the gateway back; the closed tab's
  // module (and its sync) is gone.
  await pageLoad(file, { stores: [] })

  expect([window.localStorage.getItem(MODE), readUiPreferences(file).values[MODE]]).toEqual(['dark', 'dark'])
  expect(outboxes()).toEqual([])
})

it('a crashed tab’s outbox is adopted by the next load once its heartbeat is stale; a live sibling’s is left alone', async () => {
  const file = storeFile()
  await writeUiPreferences(file, { values: { [MODE]: 'light' } })
  await pageLoad(file, { offline: true, stores: [] })
  const { writeKey } = await import('@/lib/storage')
  writeKey(MODE, 'dark')
  window.sessionStorage.clear()

  // A sibling opening right away: the first tab is alive, its edit is its own.
  await pageLoad(file, { stores: [] })
  expect(readUiPreferences(file).values[MODE]).toBe('light')
  expect(outboxes()).toHaveLength(1)

  // The first tab died without a pagehide (a crash: no teardown, no more
  // heartbeats): its stamp ages out.
  vi.useFakeTimers({ now: Date.now() + 120_000, toFake: ['Date'] })
  window.sessionStorage.clear()
  await pageLoad(file, { stores: [] })

  expect(readUiPreferences(file).values[MODE]).toBe('dark')
  expect(outboxes()).toEqual([])
})

it('two unsent changes to one record keep each tab’s switch when the next load adopts them', async () => {
  const BUNDLED = 'hermes.desktop.bundledPluginDecisions.v1'
  const outbox = (id: string) => `${OUTBOX_PREFIX}${id}`

  vi.resetModules()

  // This tab's previous load turned Kanban off and never stored it.
  window.sessionStorage.setItem('hermes:ui-preferences:tab', 'mine')
  window.localStorage.setItem(
    outbox('mine'),
    JSON.stringify({
      bases: { [BUNDLED]: '{}' },
      beat: Date.now(),
      values: { [BUNDLED]: JSON.stringify({ kanban: false }) }
    })
  )
  // A tab that has closed since turned Radio off; its pending value is this origin's cache too.
  window.localStorage.setItem(BUNDLED, JSON.stringify({ radio: false }))
  window.localStorage.setItem(
    outbox('gone'),
    JSON.stringify({
      bases: { [BUNDLED]: '{}' },
      beat: Date.now() - 200_000,
      closed: true,
      values: { [BUNDLED]: JSON.stringify({ radio: false }) }
    })
  )

  const { claimOutboxKey, readOutbox } = await import('./outbox')
  const mine = claimOutboxKey()

  // Both switches survive the hand-over: one record, merged per entry.
  expect(JSON.parse(readOutbox().values.get(BUNDLED) ?? 'null')).toEqual({ kanban: false, radio: false })
  expect(outboxes()).toEqual([mine])
})

it('a reload keeps a queued migration fill-only when this tab only toggled another switch', async () => {
  const BUNDLED = 'hermes.desktop.bundledPluginDecisions.v1'
  const outbox = (id: string) => `${OUTBOX_PREFIX}${id}`
  const migrated = JSON.stringify({ kanban: true })
  const toggled = JSON.stringify({ kanban: true, radio: false })

  vi.resetModules()

  // This tab's previous load turned Radio off; the base it started from already had Kanban on.
  window.sessionStorage.setItem('hermes:ui-preferences:tab', 'mine')
  window.localStorage.setItem(
    outbox('mine'),
    JSON.stringify({
      bases: { [BUNDLED]: migrated },
      beat: Date.now(),
      values: { [BUNDLED]: toggled }
    })
  )

  // A tab that closed while its migration of Kanban was still pending.
  window.localStorage.setItem(BUNDLED, migrated)
  window.localStorage.setItem(
    outbox('gone'),
    JSON.stringify({
      bases: { [BUNDLED]: JSON.stringify({}) },
      beat: Date.now() - 60_000,
      closed: true,
      fillFields: { [BUNDLED]: ['kanban'] },
      values: { [BUNDLED]: migrated }
    })
  )

  const { claimOutboxKey, readOutbox } = await import('./outbox')
  claimOutboxKey()

  const held = readOutbox()

  expect(held.values.get(BUNDLED)).toBe(toggled)
  expect(held.fillFields.get(BUNDLED)).toEqual(['kanban'])
})

it('merges two unsent edits onto the base each of them was made on', async () => {
  const BUNDLED = 'hermes.desktop.bundledPluginDecisions.v1'
  const outbox = (id: string) => `${OUTBOX_PREFIX}${id}`
  const file = storeFile()

  await writeUiPreferences(file, { values: { [BUNDLED]: JSON.stringify({ kanban: true }) } })

  vi.resetModules()

  // This tab's previous load turned Kanban off, from a base with Kanban on.
  window.sessionStorage.setItem('hermes:ui-preferences:tab', 'mine')
  window.localStorage.setItem(
    outbox('mine'),
    JSON.stringify({
      bases: { [BUNDLED]: JSON.stringify({ kanban: true }) },
      beat: Date.now(),
      values: { [BUNDLED]: JSON.stringify({ kanban: false }) }
    })
  )

  // A tab that closed while its Radio edit — made from a base with Kanban already off — was unsent.
  window.localStorage.setItem(BUNDLED, JSON.stringify({ kanban: false, radio: false }))
  window.localStorage.setItem(
    outbox('gone'),
    JSON.stringify({
      bases: { [BUNDLED]: JSON.stringify({ kanban: false }) },
      beat: Date.now() - 60_000,
      closed: true,
      values: { [BUNDLED]: JSON.stringify({ kanban: false, radio: false }) }
    })
  )

  const sync = await import('./sync')
  sync.captureOwnPreferences()
  const stop = sync.startUiPreferencesSync(bridgeFor(file))
  stops.push(stop)
  await tick(600)

  // Both edits survive: the store's `kanban: true` does not read the queued `kanban: false` as
  // unchanged and revert it.
  expect(JSON.parse(readUiPreferences(file).values[BUNDLED] ?? 'null')).toEqual({ kanban: false, radio: false })
})

it('merges a first record write (no base) with a listed one without losing either switch', async () => {
  const BUNDLED = 'hermes.desktop.bundledPluginDecisions.v1'
  const outbox = (id: string) => `${OUTBOX_PREFIX}${id}`

  vi.resetModules()

  // A tab that closed while its first write of the record was still pending: no base at all.
  window.localStorage.setItem(BUNDLED, JSON.stringify({ kanban: false }))
  window.localStorage.setItem(
    outbox('gone'),
    JSON.stringify({
      bases: { [BUNDLED]: null },
      beat: Date.now() - 60_000,
      closed: true,
      values: { [BUNDLED]: JSON.stringify({ kanban: false }) }
    })
  )

  // This tab's previous load turned Radio off from a base that already had Kanban off.
  window.sessionStorage.setItem('hermes:ui-preferences:tab', 'mine')
  window.localStorage.setItem(
    outbox('mine'),
    JSON.stringify({
      bases: { [BUNDLED]: JSON.stringify({ kanban: false }) },
      beat: Date.now(),
      values: { [BUNDLED]: JSON.stringify({ kanban: false, radio: false }) }
    })
  )

  const { claimOutboxKey, readOutbox } = await import('./outbox')
  claimOutboxKey()

  const held = readOutbox()

  // A null base reads as an empty record: the two switches combine instead of one replacing all.
  expect(JSON.parse(held.values.get(BUNDLED) ?? 'null')).toEqual({ kanban: false, radio: false })
  expect(held.bases.get(BUNDLED)).toBe(JSON.stringify({}))
})

it('merges a listed record’s items onto the base each side added them from', async () => {
  const FAVORITES = 'hermes.desktop.favorite-models'
  const outbox = (id: string) => `${OUTBOX_PREFIX}${id}`

  vi.resetModules()

  // A tab that closed after starring B, from a base holding A only.
  window.localStorage.setItem(FAVORITES, JSON.stringify(['a', 'b']))
  window.localStorage.setItem(
    outbox('gone'),
    JSON.stringify({
      bases: { [FAVORITES]: JSON.stringify(['a']) },
      beat: Date.now() - 60_000,
      closed: true,
      values: { [FAVORITES]: JSON.stringify(['a', 'b']) }
    })
  )

  // This tab's previous load starred C from a base holding A and B.
  window.sessionStorage.setItem('hermes:ui-preferences:tab', 'mine')
  window.localStorage.setItem(
    outbox('mine'),
    JSON.stringify({
      bases: { [FAVORITES]: JSON.stringify(['a', 'b']) },
      beat: Date.now(),
      values: { [FAVORITES]: JSON.stringify(['a', 'b', 'c']) }
    })
  )

  const { claimOutboxKey, readOutbox } = await import('./outbox')
  claimOutboxKey()

  const held = readOutbox()

  expect(JSON.parse(held.values.get(FAVORITES) ?? 'null')).toEqual(['a', 'b', 'c'])
  expect(JSON.parse(held.bases.get(FAVORITES) ?? 'null')).toEqual(['a'])
})

it('a first snapshot that lands after the app read its cache never drops the store’s favorites on the next star', async () => {
  const file = storeFile()
  await writeUiPreferences(file, { values: { [FAVORITES]: JSON.stringify(['host::kept']) } })
  becomeClient({ [FAVORITES]: JSON.stringify(['mine::old']) })

  await pageLoad(file, { late: true, stores: [() => import('@/store/favorite-models')] })
  const { toggleFavoriteModel } = await import('@/store/favorite-models')
  toggleFavoriteModel('mine', 'new')
  toggleFavoriteModel('mine', 'old')
  await tick()

  expect(JSON.parse(readUiPreferences(file).values[FAVORITES] ?? '[]')).toEqual(['mine::new', 'host::kept'])
})

it('a star made before the late snapshot lands joins the store’s favorites instead of replacing them', async () => {
  const file = storeFile()
  await writeUiPreferences(file, { values: { [FAVORITES]: JSON.stringify(['host::kept']) } })
  becomeClient({ [FAVORITES]: JSON.stringify(['host::kept']) })
  await pageLoad(file)
  closeTabs()

  await writeUiPreferences(file, { values: { [FAVORITES]: JSON.stringify(['host::kept', 'host::added']) } })
  vi.resetModules()
  const sync = await import('./sync')
  sync.captureOwnPreferences()
  const { toggleFavoriteModel } = await import('@/store/favorite-models')
  stops.push(sync.startUiPreferencesSync(bridgeFor(file, { slow: true })))
  toggleFavoriteModel('mine', 'new')
  await tick(800)

  expect(JSON.parse(readUiPreferences(file).values[FAVORITES] ?? '[]')).toEqual([
    'host::kept',
    'mine::new',
    'host::added'
  ])
})
