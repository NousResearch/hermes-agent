import { createContext, type RefObject } from 'react'

import { getHermesConfigRecord, type ProfileScope, saveHermesConfig } from '@/hermes'
import type { HermesConfigRecord } from '@/types/hermes'

import { diffConfig, isPlainObject, mergeConfig } from './helpers'

/** An entry the user removed (Delete), stamped with the draft version that removed it. */
export interface DraftRemoval {
  path: readonly string[]
  version: number
}

export interface ConfigSettingsDraft {
  config: HermesConfigRecord
  baseline: HermesConfigRecord
  writeScope: ProfileScope | undefined
  version: number
  savedVersion: number
  /** Explicit removals not yet saved. Only these become `unset`: a key a snapshot merely lacks
   *  (an import that leaves a block out) stays on disk, as the merge keeps it. */
  removals: DraftRemoval[]
  /** Keys the backend owns (`selection_keys`: what `PUT .../provider` writes, e.g. `stt.provider`).
   *  The plain config save never sends them, and the page takes their value only from the
   *  backend's answer to a write of them (or its re-read), so no queued, stale or rolled-back
   *  snapshot can write one, whatever the timing. */
  ownedKeys: string[]
  /** Per owned key with writes queued: the value the latest one asks for (what the page is
   *  heading to), and how many are still open. An edit is compared against it, not the page. */
  ownedIntent: Record<string, { value: unknown; open: number }>
  queue: Promise<void>
  /** What imported files set and no save has landed yet: see rebaseOnFile. */
  imported?: HermesConfigRecord
}

/** Same config value (plain JSON data). */
export const sameConfigValue = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b)

/** *path* (dotted) is an owned key or lies under one. */
export function isOwnedPath(ownedKeys: readonly string[], path: readonly string[]): boolean {
  const dotted = path.join('.')

  return ownedKeys.some(key => dotted === key || dotted.startsWith(`${key}.`))
}

/** *config* with every owned key taken from *source* (removed where *source* lacks it). */
export function withOwnedFrom(
  config: HermesConfigRecord,
  source: HermesConfigRecord,
  ownedKeys: readonly string[]
): HermesConfigRecord {
  return ownedKeys.reduce((next, key) => {
    const path = key.split('.')
    const entry = entryAt(source, path)

    return entry ? withEntry(next, path, entry.value) : withoutEntry(next, path)
  }, config)
}

/** The owned keys an imported file sets (dotted key -> value; an explicit null unsets it) that it
 *  must write: a key the file leaves out stays untouched, like any key a snapshot merely lacks. A
 *  value is written when it differs from the page or a write of that key is still queued, so the
 *  import's choice lands after it (last intent wins; a refused pick cannot swallow it). */
export function importedOwnedWrites(
  pending: ConfigSettingsDraft,
  imported: HermesConfigRecord
): Record<string, unknown> {
  return Object.fromEntries(
    pending.ownedKeys.flatMap(key => {
      const entry = entryAt(imported, key.split('.'))

      if (!entry) {
        return []
      }

      const value = entry.value ?? null
      const queued = key in pending.ownedIntent
      const page = entryAt(pending.config, key.split('.'))?.value ?? null

      return queued || !sameConfigValue(value, page) ? [[key, value]] : []
    })
  )
}

/** *config* with the entries the backend reported writing (dotted key -> value; null: removed). */
export function withWritten(config: HermesConfigRecord, written: Record<string, unknown>): HermesConfigRecord {
  return Object.entries(written).reduce(
    (next, [key, value]) =>
      value === null || value === undefined
        ? withoutEntry(next, key.split('.'))
        : withEntry(next, key.split('.'), value),
    config
  )
}

/** A fresh draft seeded from *config*, writing to *writeScope*. */
export function newConfigDraft(config: HermesConfigRecord, writeScope: ProfileScope | undefined): ConfigSettingsDraft {
  return {
    config,
    baseline: config,
    writeScope,
    version: 0,
    savedVersion: 0,
    removals: [],
    ownedKeys: [],
    ownedIntent: {},
    queue: Promise.resolve()
  }
}

/** The owner route retains one editor draft when its presentation changes. */
export const ConfigSettingsDraftContext = createContext<RefObject<ConfigSettingsDraft | null> | null>(null)

/** The entry at *path* in *config*, read by segment (a name like `constructor` is data). */
function entryAt(config: HermesConfigRecord, path: readonly string[]): { value: unknown } | undefined {
  let node: unknown = config

  for (const key of path) {
    if (typeof node !== 'object' || node === null || !Object.prototype.hasOwnProperty.call(node, key)) {
      return undefined
    }

    node = (node as Record<string, unknown>)[key]
  }

  return { value: node }
}

/** *patch* with *value* at *path*, copying each object on the way. */
function withEntry(patch: HermesConfigRecord, path: readonly string[], value: unknown): HermesConfigRecord {
  const [key, ...rest] = path
  const child = patch[key]
  const nested = typeof child === 'object' && child !== null && !Array.isArray(child) ? child : {}

  return { ...patch, [key]: rest.length === 0 ? value : withEntry(nested as HermesConfigRecord, rest, value) }
}

/** *patch* without the entry at *path* (objects on the way copied; a missing path is a no-op). */
function withoutEntry(patch: HermesConfigRecord, path: readonly string[]): HermesConfigRecord {
  const [key, ...rest] = path

  if (!Object.prototype.hasOwnProperty.call(patch, key)) {
    return patch
  }

  if (rest.length === 0) {
    const { [key]: _removed, ...kept } = patch

    return kept
  }

  const child = patch[key]

  return typeof child === 'object' && child !== null && !Array.isArray(child)
    ? { ...patch, [key]: withoutEntry(child as HermesConfigRecord, rest) }
    : patch
}

/** *config*'s own values for the keys *imported* sets (an edit made since the import wins). */
function importedPart(config: HermesConfigRecord, imported: HermesConfigRecord): HermesConfigRecord {
  const part: HermesConfigRecord = {}

  for (const [key, asked] of Object.entries(imported)) {
    const value = Object.hasOwn(config, key) ? config[key] : undefined

    if (isPlainObject(value)) {
      // A null (or a scalar edited over) never replaced this section.
      if (isPlainObject(asked)) {
        part[key] = importedPart(value, asked)
      }
    } else if (value !== undefined) {
      part[key] = value
    }
  }

  return part
}

/** Before an import is saved, reread the file and put the draft on it. A save sends only what
 *  differs from the baseline, and a reset, another window or the CLI may have changed the file since
 *  the page loaded it: against that old copy an imported value can look unchanged and never be sent.
 *  Unsaved edits, removals and the import stay on top of what the file holds now. */
export async function rebaseOnFile(pending: ConfigSettingsDraft) {
  const current = await getHermesConfigRecord(pending.writeScope)
  const { baseline, config, imported = {}, removals } = pending
  const edited = mergeConfig(mergeConfig(current, diffConfig(baseline, config)), importedPart(config, imported))

  pending.config = removals.reduce((next, { path }) => {
    const recreated = entryAt(config, path)

    return recreated ? withEntry(next, path, recreated.value) : withoutEntry(next, path)
  }, edited)
  pending.baseline = current
}

/** Write draft version *v* (*snapshot*) and advance the baseline; returns the patch it sent and
 *  throws (draft untouched, so the next save retries) when the backend refuses.
 *
 *  The backend merges the patch over the file, so a removal travels as `unset`, which it applies
 *  BEFORE the merge: every removal the user made up to *v*. An entry *snapshot* holds again (a
 *  Delete, then a new one under the same name) goes in whole, so it replaces the deleted one
 *  instead of a diff merged over its old fields. The baseline is not consulted: after an import
 *  that left a block out, the file can hold entries the baseline lacks, and unsetting a missing
 *  key is a no-op. Stamping removals by version keeps a delete, re-create, delete queued behind a
 *  slow save from losing its last removal. */
export async function saveDraftSnapshot(
  pending: ConfigSettingsDraft,
  v: number,
  snapshot: HermesConfigRecord,
  failedMessage: string
): Promise<HermesConfigRecord> {
  const asked = pending.removals.filter(
    removal => removal.version <= v && !isOwnedPath(pending.ownedKeys, removal.path)
  )
  const unset = [...new Map(asked.map(removal => [JSON.stringify(removal.path), [...removal.path]])).values()]

  // Owned keys are the backend's: whatever the snapshot holds for them is never sent.
  const plain = withOwnedFrom(snapshot, pending.baseline, pending.ownedKeys)

  const patch = unset.reduce(
    (next, path) => {
      const recreated = entryAt(plain, path)

      return recreated ? withEntry(next, path, recreated.value) : next
    },
    diffConfig(pending.baseline, plain)
  )

  const imported = pending.imported
  const result = await saveHermesConfig(patch, pending.writeScope, { unset })

  if (!result.ok) {
    throw new Error(failedMessage)
  }

  // The saved snapshot becomes the new baseline, so the next autosave diffs against what's
  // actually on disk instead of the page-load (or last-baseline) copy — otherwise reverting a
  // field to its pre-save value diffs to nothing and the revert never reaches disk.
  pending.baseline = plain
  pending.savedVersion = v

  if (pending.imported === imported) {
    pending.imported = undefined
  }

  pending.removals = pending.removals.filter(
    removal => removal.version > v && !isOwnedPath(pending.ownedKeys, removal.path)
  )

  return patch
}
