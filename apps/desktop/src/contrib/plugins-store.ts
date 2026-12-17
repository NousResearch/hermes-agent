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

// Migrate the v1 disabled-set before any store reads v2: each disabled id
// becomes an explicit `false`.
function migrateLegacyDisabledSet(): void {
  if (readKey(DECISIONS_KEY) !== null) {
    return
  }

  const legacy = readKey(LEGACY_DISABLED_KEY)

  if (!legacy) {
    return
  }

  try {
    const ids = JSON.parse(legacy) as unknown

    if (Array.isArray(ids)) {
      writeKey(
        DECISIONS_KEY,
        JSON.stringify(
          Object.fromEntries(ids.filter((id): id is string => typeof id === 'string').map(id => [id, false]))
        )
      )
    }
  } catch {
    // Nonfatal — fall through to no choices.
  }
}

migrateLegacyDisabledSet()

export const $pluginDecisions = persistentAtom<Record<string, boolean>>(DECISIONS_KEY, {}, decisionsCodec)

/** Bundled plugins' machine-wide switches: written by the desktop app, hydrated into every Webapp
 *  origin by the shared UI-preferences store, and kept live by `persistentAtom`. */
export const $bundledPluginDecisions = persistentAtom<Record<string, boolean>>(
  BUNDLED_DECISIONS_KEY,
  {},
  decisionsCodec
)

/** Whether a plugin should register: the user's explicit choice if any, else
 *  the plugin's own default (true for ordinary plugins, false for opt-in). */
export function pluginActive(id: string, defaultEnabled = true): boolean {
  const decisions = $pluginDecisions.get()

  return id in decisions ? decisions[id] : defaultEnabled
}

/** A BUNDLED plugin's switch: the machine-wide choice first (the desktop app and its Webapp answer
 *  together), then a per-origin choice made before that map existed, then the plugin's default. */
export function bundledPluginActive(id: string, defaultEnabled = true): boolean {
  const shared = $bundledPluginDecisions.get()

  return id in shared ? shared[id] : pluginActive(id, defaultEnabled)
}

/** The single decision view SDK readers see: a bundled plugin answers with the machine's switch
 *  when it has one, so Bot Mode's relay (and any plugin gate) agrees with what discovery loaded,
 *  while installed plugins keep this origin's grant. */
export const $effectivePluginDecisions = computed(
  [$pluginDecisions, $bundledPluginDecisions],
  (local, shared) => ({ ...local, ...shared })
)

/** Bundled ids discovery adopted from this origin's pre-shared-map choices. A snapshot apply can
 *  prune them out of the machine map (the store lacks the key), so `recordBundledDecisions`
 *  rebuilds the map from these once the store has answered. */
let migratedIds: string[] = []

/** Fill in the ids the machine map has no answer for from this origin's pre-shared-map choices.
 *  Returns true when it adopted something. */
function adoptLocalChoices(ids: readonly string[]): boolean {
  const local = $pluginDecisions.get()
  const shared = $bundledPluginDecisions.get()
  const adopted = Object.fromEntries(ids.filter(id => !(id in shared) && id in local).map(id => [id, local[id]]))

  if (Object.keys(adopted).length === 0) {
    return false
  }

  $bundledPluginDecisions.set({ ...shared, ...adopted })

  return true
}

/** Adopt the per-origin choices for these bundled ids into the machine-wide map. Discovery calls
 *  this once: a switch chosen before the machine-wide store existed (Kanban enabled in the desktop
 *  app) must reach its Webapp origins, and an id the machine already answers is never overwritten. */
export function seedBundledDecisions(ids: readonly string[]): void {
  const shared = $bundledPluginDecisions.get()
  const local = $pluginDecisions.get()

  migratedIds = ids.filter(id => !(id in shared) && id in local)
  adoptLocalChoices(migratedIds)
}

/** Publish the migrated bundled switches to the machine store. Discovery writes this key while
 *  the app's modules evaluate: after boot captured this origin's own keys, and before the sync
 *  listens for writes, so the first-contact import skips it. Boot passes this as the sync's
 *  `onSynced` callback, where a write is a normal recorded change.
 *
 *  Applying a joined snapshot prunes shared keys the store lacks, which removes the map discovery
 *  seeded; rebuild it from the ids discovery adopted, so the machine's answer still wins where it
 *  has one and the upgraded origin's choice lands where it does not (#167887 review). */
export function recordBundledDecisions(): void {
  if (adoptLocalChoices(migratedIds)) {
    return
  }

  const current = $bundledPluginDecisions.get()

  if (Object.keys(current).length === 0) {
    return
  }

  // Re-emit the map as a change: the sync records this write and sends it to the store.
  $bundledPluginDecisions.set({ ...current })
}

/** Write a bundled plugin's switch to the shared map, and mirror it into the per-origin record so
 *  the inventory in this window and pre-shared-map readers agree immediately. */
function saveBundledDecision(id: string, enabled: boolean) {
  $bundledPluginDecisions.set({ ...$bundledPluginDecisions.get(), [id]: enabled })
  $pluginDecisions.set({ ...$pluginDecisions.get(), [id]: enabled })
}

export const $pluginRecords = atom<Record<string, PluginRecord>>({})

/** Loader-owned lifecycle controls for a plugin (activate/deactivate). */
interface PluginHandle {
  activate: () => Promise<void> | void
  deactivate: () => void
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
 *  leaves a half the user explicitly switched off alone. */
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

async function enableDesktopPlugins(matches: (record: PluginRecord) => boolean, keepUserChoice: boolean) {
  const decisions = $pluginDecisions.get()

  for (const record of Object.values($pluginRecords.get())) {
    if (!matches(record) || record.status !== 'disabled') {
      continue
    }

    if (!keepUserChoice || !(record.id in decisions)) {
      await setPluginEnabled(record.id, true)
    }
  }
}

/** Live toggle: deactivate + remember, or forget + reactivate. A BUNDLED plugin's choice is the
 *  machine's (shared with the Webapp); an installed plugin's stays in this origin. */
export async function setPluginEnabled(id: string, enabled: boolean): Promise<void> {
  const bundled = $pluginRecords.get()[id]?.kind === 'bundled'

  if (bundled) {
    saveBundledDecision(id, enabled)
  } else {
    $pluginDecisions.set({ ...$pluginDecisions.get(), [id]: enabled })
  }

  const handle = handles.get(id)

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
