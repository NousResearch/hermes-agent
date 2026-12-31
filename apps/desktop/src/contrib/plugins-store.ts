/**
 * PLUGIN INVENTORY — the reactive record of every desktop plugin the app
 * knows about (bundled `src/plugins/*`, the in-repo runtime example, the
 * `<hermes home>/desktop-plugins/*` disk door — incl. agent-written ones),
 * plus the persisted DISABLED set. The settings "Plugins" page renders this;
 * the loaders publish into it and consult the disabled set before
 * registering. Enable/disable is live: each record carries the loader's own
 * activate/deactivate handles, so toggling never needs an app reload.
 */

import { atom } from 'nanostores'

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
const DECISIONS_KEY = 'hermes.desktop.pluginDecisions.v2'
const LEGACY_DISABLED_KEY = 'hermes.desktop.disabledPlugins.v1'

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

/** Live toggle: deactivate + remember, or forget + reactivate. */
export async function setPluginEnabled(id: string, enabled: boolean, keepUserChoice = false): Promise<void> {
  const handle = handles.get(id)

  if (handle?.choose) {
    return handle.choose(enabled, keepUserChoice)
  }

  savePluginChoice(id, enabled)

  if (!handle) {
    return
  }

  if (enabled) {
    await handle.activate()
  } else {
    handle.deactivate()
    patchPlugin(id, { status: 'disabled' })
  }
}
