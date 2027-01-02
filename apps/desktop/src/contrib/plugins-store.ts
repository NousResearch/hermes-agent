/**
 * PLUGIN INVENTORY — the reactive record of every desktop plugin the app
 * knows about (bundled `src/plugins/*`, the in-repo runtime example, the
 * `<hermes home>/desktop-plugins/*` disk door — incl. agent-written ones),
 * plus the persisted DISABLED set. The settings "Plugins" page renders this;
 * the loaders publish into it and consult the disabled set before
 * registering. Enable/disable is live: each record carries the loader's own
 * activate/deactivate handles, so toggling never needs an app reload.
 */

import { atom, computed } from 'nanostores'

import type { Codec } from '@/lib/persisted'
import { persistentAtom } from '@/lib/persisted'
import { readKey, writeKey } from '@/lib/storage'

/** True while the disk door's FIRST scan is in flight. Boot code that must
 *  not mistake a not-yet-registered plugin for a missing one (remembered-route
 *  restore, a chat's plugin card) waits on this instead of on timing. */
export const $diskPluginsScanPending = atom(false)

export type PluginKind = 'bundled' | 'disk' | 'runtime'
export type PluginStatus = 'disabled' | 'error' | 'loaded'

export interface PluginRecord {
  id: string
  name: string
  kind: PluginKind
  status: PluginStatus
  /** One-liner from the plugin's own metadata (what it adds). */
  description?: string
  /** Sensitive doors the plugin declared (`HermesPlugin.capabilities`). */
  capabilities?: string[]
  /** Load/registration failure message (status 'error'). */
  error?: string
  /** Absolute plugin.js path (disk plugins) — powers "Reveal in Finder". */
  file?: string
  /** Agent package this is the desktop half of (unified agent+desktop packages). */
  packageName?: string
  /** Where that package came from (catalog sidecar or git remote), when known. */
  packageOrigin?: PackageOrigin
  /** That package's `plugin.yaml` version when the app copied this half (the package marker). */
  packageVersion?: string
}

/** Where a disk plugin came from: a package half's marker origin, or the catalog entry a standalone plugin's
 *  installer recorded (`pin` is the tag object a tag pin names, beside the commit `sha` checked out). */
export interface PackageOrigin {
  catalogName?: string
  pin?: string
  repo?: string
  sha?: string
}

// Explicit user enable/disable choices, id -> boolean. ABSENCE means "no
// choice" — the plugin falls back to its own `defaultEnabled`. This is what
// lets an opt-in plugin ship off-by-default: absence ≠ enabled anymore.
//
// INSTALLED plugins (disk/runtime) keep their choice per origin: enabling
// third-party code is a grant, and a Webapp tab served to another device must
// not turn a disk plugin on inside the native app. BUNDLED plugins ship in both
// renderers as app code, so their switch is a machine choice shared with the
// Webapp (see `lib/ui-preferences/keys.ts`): the desktop app and every browser
// opening this machine's Webapp render the same rail (#166985).
const DECISIONS_KEY = 'hermes.desktop.pluginDecisions.v2'
const BUNDLED_DECISIONS_KEY = 'hermes.desktop.bundledPluginDecisions.v1'
const LEGACY_DISABLED_KEY = 'hermes.desktop.disabledPlugins.v1'

/** Keep only boolean entries: a hand-edited/corrupt map must not decide a plugin's fate. */
function sanitizeDecisions(value: unknown): Record<string, boolean> {
  return value && typeof value === 'object' && !Array.isArray(value)
    ? Object.fromEntries(
        Object.entries(value).filter((entry): entry is [string, boolean] => typeof entry[1] === 'boolean')
      )
    : {}
}

const decisionsCodec: Codec<Record<string, boolean>> = {
  decode: raw => sanitizeDecisions(JSON.parse(raw) as unknown),
  encode: value => JSON.stringify(value)
}

function loadDecisions(): Record<string, boolean> {
  try {
    const raw = window.localStorage.getItem(DECISIONS_KEY)

    if (raw) {
      return JSON.parse(raw) as Record<string, boolean>
    }

    // Migrate the v1 disabled-set: each disabled id becomes an explicit `false`.
    const legacy = window.localStorage.getItem(LEGACY_DISABLED_KEY)

    if (legacy) {
      return Object.fromEntries((JSON.parse(legacy) as string[]).map(id => [id, false]))
    }
  } catch {
    // Nonfatal — fall through to no choices.
  }

  return {}
}

export const $pluginDecisions = atom<Record<string, boolean>>(loadDecisions())

/** Bundled plugins' machine-wide switches: written by the desktop app, hydrated into every Webapp
 *  origin by the shared UI-preferences store, and kept live by `persistentAtom`. */
export const $bundledPluginDecisions = persistentAtom<Record<string, boolean>>(
  BUNDLED_DECISIONS_KEY,
  {},
  decisionsCodec
)

/** A BUNDLED plugin's switch: the machine-wide choice first (the desktop app and its Webapp answer
 *  together), then a per-origin choice made before that map existed, then the plugin's default. */
export function bundledPluginActive(id: string, defaultEnabled = true): boolean {
  const shared = $bundledPluginDecisions.get()

  return id in shared ? shared[id] : pluginActive(id, defaultEnabled)
}

/** The single decision view SDK readers see: a bundled plugin answers with the machine's switch
 *  when it has one, so Bot Mode's relay (and any plugin gate) agrees with what discovery loaded,
 *  while installed plugins keep this origin's grant. */
export const $effectivePluginDecisions = computed([$pluginDecisions, $bundledPluginDecisions], (local, shared) => ({
  ...local,
  ...shared
}))

/** Bundled ids discovery adopted from this origin's pre-shared-map choices. A snapshot apply can
 *  prune them out of the machine map (the store lacks the key, or answers another id only), so
 *  `recordBundledDecisions` publishes them once the store has answered. */
let migratedIds: string[] = []

/** The seeded ids the machine has not answered yet: a store with no snapshot to apply (a fresh
 *  machine) still marks these fill-only when the migration publishes. */
const seededIds = new Set<string>()

/** True once `recordBundledDecisions` published this boot's migration. */
let migrationPublished = false

/** Bundled switches storage refused, and the switches this window flipped before the store's first
 *  answer landed: neither is in the stored map, so every write here starts from them. */
const pendingBundledToggles: Record<string, boolean> = {}
const unsavedBundled: Record<string, boolean> = {}

/** True while this module writes the shared map itself, so its own change is not read as another
 *  window's answer. */
let writingBundled = false

/** Set the shared map as this window's own change. */
function setBundledMap(next: Record<string, boolean>): void {
  writingBundled = true

  try {
    $bundledPluginDecisions.set(next)
  } finally {
    writingBundled = false
  }
}

/** Every window's saved bundled switches plus the ones this window could not store yet. The stored
 *  map outranks this window's cached copy: another window can save a switch before its `storage`
 *  event lands here, and that answer must not be clobbered; `unsavedBundled` still overlays the
 *  choices this window kept after storage refused them. */
function bundledDecisions(): Record<string, boolean> {
  const stored = parseDecisions(readKey(BUNDLED_DECISIONS_KEY))

  return { ...(stored ? sanitizeDecisions(stored) : $bundledPluginDecisions.get()), ...unsavedBundled }
}

// Another window's answer for an id outranks a switch this window could not store: keeping the
// refused entry would revive it over theirs on this window's next toggle (#167887 review).
$bundledPluginDecisions.listen(value => {
  if (writingBundled) {
    return
  }

  for (const id of Object.keys(unsavedBundled)) {
    if (id in value) {
      delete unsavedBundled[id]
    }
  }

  for (const id of seededIds) {
    if (id in value) {
      seededIds.delete(id)
    }
  }
})

/** Fill in the ids the machine map has no answer for from this origin's pre-shared-map choices.
 *  Returns true when it adopted something. */
function adoptLocalChoices(ids: readonly string[]): boolean {
  const local = $pluginDecisions.get()
  const shared = $bundledPluginDecisions.get()
  const adopted = Object.fromEntries(ids.filter(id => !(id in shared) && id in local).map(id => [id, local[id]]))

  if (Object.keys(adopted).length === 0) {
    return false
  }

  setBundledMap({ ...shared, ...adopted })

  return true
}

/** Adopt the per-origin choices for these bundled ids into the machine-wide map. Discovery calls
 *  this once: a switch chosen before the machine-wide store existed (Kanban enabled in the desktop
 *  app) must reach its Webapp origins, and an id the machine already answers is never overwritten. */
export function seedBundledDecisions(ids: readonly string[]): void {
  const shared = $bundledPluginDecisions.get()
  const local = $pluginDecisions.get()

  migratedIds = ids.filter(id => !(id in shared) && id in local)

  for (const id of migratedIds) {
    seededIds.add(id)
  }

  adoptLocalChoices(migratedIds)
}

/** Whether discovery adopted a pre-shared-map choice this boot, i.e. whether there is a migration
 *  to publish. Boot uses it to leave ordinary launches on the preload fast path. */
export function hasBundledMigration(): boolean {
  return migratedIds.length > 0
}

/** Publish the migrated bundled switches to the machine store. Discovery adopts a pre-shared-map
 *  choice while the app's modules evaluate — after boot captured this origin's own keys, so the
 *  first-contact import skips it — and applying the first snapshot can prune it again. Boot passes
 *  this as the sync's `onSynced`, which runs only once the store's own answer is applied here: the
 *  map below is then the machine's, so an id it already answers keeps that answer and only the ids
 *  it has no entry for are filled in from this origin. */
export function recordBundledDecisions(): void {
  if (migratedIds.length === 0) {
    return
  }

  migrationPublished = true
  const shared = $bundledPluginDecisions.get()
  const local = $pluginDecisions.get()
  const adopted = Object.fromEntries(
    migratedIds.filter(id => !(id in shared) && id in local).map(id => [id, local[id]])
  )
  const toggled = { ...pendingBundledToggles }

  for (const id of Object.keys(pendingBundledToggles)) {
    delete pendingBundledToggles[id]
  }

  // The applied machine map, the ids it has no answer for, and the switches this window flipped
  // (or could not store) before that answer landed: the last are choices, so they outrank it.
  const switched = { ...unsavedBundled, ...toggled }
  const next = { ...shared, ...adopted, ...switched }

  // Re-emit the map as a change: the sync records this write and sends it on, so the migrated
  // choices land in the store instead of staying this origin's.
  setBundledMap(next)

  // A stored map now carries this window's refused switches too.
  if (readKey(BUNDLED_DECISIONS_KEY) === JSON.stringify(next)) {
    for (const id of Object.keys(unsavedBundled)) {
      delete unsavedBundled[id]
    }
  }

  // Only the ids migrated from this origin's pre-shared choices are fill-only: each fills where the
  // store has none, so an answer a peer saved between our read and this write stands. A switch the
  // user flipped here (`switched`) is a choice and keeps ordinary last-write-wins semantics — and
  // a store with no snapshot to apply (a fresh machine) still marks the seeded ids.
  const migrated = [...seededIds].filter(id => !(id in switched))

  for (const id of migrated) {
    seededIds.delete(id)
  }

  if (migrated.length > 0) {
    writeKey(BUNDLED_DECISIONS_KEY, JSON.stringify(next), { fillFields: migrated })
  }
}

/** Write a bundled plugin's switch to the machine map, and mirror it into the per-origin record so
 *  the inventory in this window and pre-shared-map readers agree immediately.
 *
 *  Both maps are read back from storage first, like `savePluginChoice`: this window's copy can be
 *  older than a choice made in another one, and writing it whole would undo that choice — a stale
 *  bundled toggle would put an installed plugin back on at the next launch. */
function saveBundledDecision(id: string, enabled: boolean) {
  const next = { ...bundledDecisions(), [id]: enabled }

  setBundledMap(next)

  // persistentAtom persists best-effort: keep what storage refused, so the next toggle in this
  // window starts from it instead of the older stored map and reverse it.
  if (readKey(BUNDLED_DECISIONS_KEY) === JSON.stringify(next)) {
    for (const saved of Object.keys(unsavedBundled)) {
      delete unsavedBundled[saved]
    }
  } else {
    unsavedBundled[id] = enabled
  }

  // Flipped while the migration is still on its way to the store: the machine's answer that lands
  // later is older than this choice, so `recordBundledDecisions` replays it on top.
  if (migratedIds.length > 0 && !migrationPublished) {
    pendingBundledToggles[id] = enabled
  }

  savePluginChoice(id, enabled)
}

/** Choices made in this window that storage refused: they hold here until the window closes or another window
 *  saves a newer one for the same plugin. */
const unsavedChoices: Record<string, boolean> = {}

/** Plugins turned off in this window, as opposed to an "off" it read. */
const offHere = new Set<string>()

function parseDecisions(raw: null | string): null | Record<string, boolean> {
  try {
    return raw ? (JSON.parse(raw) as Record<string, boolean>) : null
  } catch {
    return null
  }
}

/** Every window's saved choices plus this one's unsaved ones; null when nothing is saved or it cannot be read. */
function sharedDecisions(): null | Record<string, boolean> {
  try {
    const stored = parseDecisions(window.localStorage.getItem(DECISIONS_KEY))

    return stored && { ...stored, ...unsavedChoices }
  } catch {
    return null
  }
}

/** What this window goes by, given the shared record: a plugin turned off here stays off until it is turned on
 *  here or the window reloads. The record can be an old copy, written whole by a tab of an earlier version. */
function heldHere(shared: Record<string, boolean>): Record<string, boolean> {
  return { ...shared, ...Object.fromEntries([...offHere].map(id => [id, false])) }
}

// Every window shares the saved record. One that kept the copy it read at boot would load an updated plugin
// by an old choice.
if (typeof window !== 'undefined') {
  window.addEventListener('storage', event => {
    if (event.key !== DECISIONS_KEY) {
      return
    }

    const before = parseDecisions(event.oldValue) ?? {}

    for (const [id, on] of Object.entries(parseDecisions(event.newValue) ?? {})) {
      if (before[id] !== on) {
        delete unsavedChoices[id]
      }
    }

    const shared = sharedDecisions()

    if (shared) {
      $pluginDecisions.set(heldHere(shared))
    }
  })
}

/** Whether a plugin should register: the user's explicit choice if any, else
 *  the plugin's own default (true for ordinary plugins, false for opt-in). */
export function pluginActive(id: string, defaultEnabled = true): boolean {
  const decisions = $pluginDecisions.get()

  return id in decisions ? decisions[id] : defaultEnabled
}

/** The saved choice for *id*, or undefined when the user made none. */
export function savedPluginChoice(id: string): boolean | undefined {
  const decisions = $pluginDecisions.get()

  return Object.hasOwn(decisions, id) ? decisions[id] : undefined
}

/** Save one choice. The others are read back from storage first: this window's copy can be older than a choice
 *  made in another one, and writing it whole would undo that choice. */
export function savePluginChoice(id: string, enabled: boolean): void {
  if (enabled) {
    offHere.delete(id)
  } else {
    offHere.add(id)
  }

  const shared = sharedDecisions() ?? $pluginDecisions.get()
  const next = { ...shared, [id]: enabled }
  $pluginDecisions.set({ ...heldHere(shared), [id]: enabled })

  try {
    window.localStorage.setItem(DECISIONS_KEY, JSON.stringify(next))
    Object.keys(unsavedChoices).forEach(saved => delete unsavedChoices[saved])
  } catch {
    unsavedChoices[id] = enabled
  }
}

// What the last load of each disk plugin's plugin.js exported, by file. Choices are keyed by the exported
// id, which only the module knows: this is how the loader finds a folder's choice (and draws its row) before
// importing it.
const FOLDERS_KEY = 'hermes.desktop.pluginFolders.v1'

export type DiskPluginFolder = Pick<PluginRecord, 'capabilities' | 'description' | 'id' | 'name'>

/** This window's own loads, kept beside the stored ones for when storage cannot be written. */
const sessionFolders: Record<string, DiskPluginFolder> = {}

export function diskPluginFolders(): Record<string, DiskPluginFolder> {
  let stored: unknown

  try {
    stored = JSON.parse(window.localStorage.getItem(FOLDERS_KEY) ?? '{}')
  } catch {
    // Unreadable: nothing remembered.
  }

  const entries = Object.entries({ ...(stored as Record<string, DiskPluginFolder> | null), ...sessionFolders })

  return Object.fromEntries(entries.filter(([, folder]) => typeof folder?.id === 'string'))
}

export function rememberDiskPluginFolder(file: string, folder: DiskPluginFolder): void {
  sessionFolders[file] = folder

  try {
    window.localStorage.setItem(FOLDERS_KEY, JSON.stringify(diskPluginFolders()))
  } catch {
    // Nonfatal: remembered until this window closes.
  }
}

/** Forget a file whose plugin folder is gone. */
export function forgetDiskPluginFolder(file: string): void {
  delete sessionFolders[file]
  const { [file]: _forgotten, ...rest } = diskPluginFolders()

  try {
    window.localStorage.setItem(FOLDERS_KEY, JSON.stringify(rest))
  } catch {
    // Nonfatal: the next launch forgets it.
  }
}

export const $pluginRecords = atom<Record<string, PluginRecord>>({})

/** Loader-owned lifecycle controls for a plugin (activate/deactivate). */
export interface PluginHandle {
  activate: () => Promise<void> | void
  deactivate: () => void
  /** Rows of the disk door: switches the plugin and saves the choice itself, under the id the module
   *  exports. A row of a plugin that was never loaded can be named after its folder instead. *keepUserChoice*:
   *  leave it off when the file turns out to hold a plugin the user switched off. */
  choose?: (enabled: boolean, keepUserChoice?: boolean) => Promise<void>
  /** Whether a saved choice keeps this never-loaded row off, whatever id the row has. */
  switchedOff?: () => boolean
  /** The plugin id folder and page access is kept under for this row; null when that cannot be told. */
  grantId?: () => null | string
  /** Apply an effective switch to the live plugin. Idempotent: both a local toggle and a
   *  shared change from another window call it. */
  setActive?: (enabled: boolean) => Promise<void> | void
}

/** Loader-owned lifecycle handles, keyed by plugin id. */
const handles = new Map<string, PluginHandle>()

/** Publish/refresh a plugin's record + its activate/deactivate handles. */
export function publishPlugin(record: PluginRecord, handle?: PluginHandle): void {
  $pluginRecords.set({ ...$pluginRecords.get(), [record.id]: record })

  if (handle) {
    handles.set(record.id, handle)
  }
}

/** The id row *rowId*'s folder and page access is kept under: the one its plugin exports, which is not the
 *  row's own id while the row is named after its folder. Null when it cannot be told. */
export function pluginGrantId(rowId: string): null | string {
  const handle = handles.get(rowId)

  return handle?.grantId ? handle.grantId() : rowId
}

export function patchPlugin(id: string, patch: Partial<PluginRecord>): void {
  const current = $pluginRecords.get()[id]

  if (current) {
    $pluginRecords.set({ ...$pluginRecords.get(), [id]: { ...current, ...patch } })
  }
}

export function dropPlugin(id: string): void {
  const { [id]: _dropped, ...rest } = $pluginRecords.get()
  $pluginRecords.set(rest)
  handles.delete(id)
}

/** Turn on the desktop half of unified package *packageName*. A half ships
 *  opt-in to match its inert agent half, so turning the package on (the
 *  install dialog's "Enable after install", the hub's Agent switch) turns the
 *  half on too instead of leaving a second switch to find. *keepUserChoice*
 *  leaves a half the user explicitly switched off, or may have, alone. */
export async function enablePackageDesktopHalf(packageName: string, { keepUserChoice = false } = {}): Promise<void> {
  await enableDesktopPlugins(record => record.packageName === packageName, keepUserChoice)
}

/** The catalog entry a STANDALONE plugin was installed from; a package's half answers for no entry here. */
const standaloneCatalogName = (record: PluginRecord) =>
  record.packageName ? undefined : record.packageOrigin?.catalogName

/** The catalog entries the STANDALONE desktop plugins on disk were installed from, each with the commits
 *  that count as current for it (the one checked out, and the tag object a tag pin names). A desktop-only
 *  entry has no agent row to carry its `catalog_name`, so a surface asking "is this entry installed?" reads
 *  these too. A package's desktop half is left out: desktop plugins are app-wide, but whether a package is
 *  installed is the selected profile's agent inventory. */
export function installedDesktopCatalogEntries(records: Record<string, PluginRecord>): Map<string, string[]> {
  return new Map(
    Object.values(records).flatMap(record => {
      const name = standaloneCatalogName(record)
      const { pin, sha } = record.packageOrigin ?? {}

      return name ? [[name, [sha, pin].filter((value): value is string => Boolean(value))] as const] : []
    })
  )
}

/** Turn on the standalone desktop plugin installed from catalog entry *catalogName*. A plugin can
 *  ship off by default (`defaultEnabled: false`); a dialog that said "turns on right away" must not
 *  leave it off for the user to find. Ticking that is the user's choice, so an older "off" yields. */
export async function enableCatalogDesktopPlugin(catalogName: string): Promise<void> {
  await enableDesktopPlugins(record => standaloneCatalogName(record) === catalogName, false)
}

/** Whether some plugin was switched off under an id that no known plugin has. */
function hasUnclaimedOff(): boolean {
  const known = new Set([
    ...Object.keys($pluginRecords.get()).map(pluginGrantId),
    ...Object.values(diskPluginFolders()).map(folder => folder.id)
  ])

  return Object.entries($pluginDecisions.get()).some(([id, on]) => !on && !known.has(id))
}

async function enableDesktopPlugins(matches: (record: PluginRecord) => boolean, keepUserChoice: boolean) {
  for (const record of Object.values($pluginRecords.get())) {
    if (!matches(record) || record.status !== 'disabled') {
      continue
    }

    const id = pluginGrantId(record.id)
    const switchedOff = handles.get(record.id)?.switchedOff?.() || (id !== null && savedPluginChoice(id) === false)

    // The id is only known once it has loaded: a saved "off" that is no known plugin's may be this one's, and
    // is left to its own switch.
    if (keepUserChoice && id === null && hasUnclaimedOff()) {
      continue
    }

    if (!keepUserChoice || !switchedOff) {
      await setPluginEnabled(record.id, true, keepUserChoice)
    }
  }
}

/** Live toggle: deactivate + remember, or forget + reactivate. A BUNDLED plugin's choice is the
 *  machine's (shared with the Webapp); an installed plugin's stays in this origin. */
export async function setPluginEnabled(id: string, enabled: boolean, keepUserChoice = false): Promise<void> {
  const handle = handles.get(id)

  if (handle?.choose) {
    return handle.choose(enabled, keepUserChoice)
  }

  const bundled = $pluginRecords.get()[id]?.kind === 'bundled'

  if (bundled) {
    saveBundledDecision(id, enabled)
  } else {
    savePluginChoice(id, enabled)
  }

  if (!handle) {
    return
  }

  // A bundled plugin's lifecycle follows the shared switch, and a change from another window
  // reaches the same idempotent path; the store only records the choice here.
  if (bundled && handle.setActive) {
    await handle.setActive(enabled)

    return
  }

  if (enabled) {
    await handle.activate()
  } else {
    handle.deactivate()
    patchPlugin(id, { status: 'disabled' })
  }
}
