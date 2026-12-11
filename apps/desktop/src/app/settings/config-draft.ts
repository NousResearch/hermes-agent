import { createContext, type RefObject } from 'react'

import { type ProfileScope, saveHermesConfig } from '@/hermes'
import type { HermesConfigRecord } from '@/types/hermes'

import { diffConfig } from './helpers'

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
  /** Keys the backend wrote itself (the STT provider pick). A save whose snapshot is no newer than
   *  the write and still holds the value it replaced carries the written value instead; a later
   *  choice the user made for that key stays theirs. */
  backendWrites: BackendWrite[]
  queue: Promise<void>
}

export interface BackendWrite {
  path: readonly string[]
  value: unknown
  /** The draft's value for *path* when the write was asked for: what a stale snapshot still holds. */
  previous: unknown
  /** The draft version current when the write landed. */
  version: number
}

/** Same config value (plain JSON data). */
export const sameConfigValue = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b)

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
  const asked = pending.removals.filter(removal => removal.version <= v)
  const unset = [...new Map(asked.map(removal => [JSON.stringify(removal.path), [...removal.path]])).values()]

  // A snapshot taken before a backend write landed still holds the superseded value; diffing it
  // against the post-write baseline would send that value back.
  const committed = pending.backendWrites
    .filter(write => write.version >= v && sameConfigValue(entryAt(snapshot, write.path)?.value, write.previous))
    .reduce((next, write) => withEntry(next, write.path, write.value), snapshot)

  const patch = unset.reduce(
    (next, path) => {
      const recreated = entryAt(committed, path)

      return recreated ? withEntry(next, path, recreated.value) : next
    },
    diffConfig(pending.baseline, committed)
  )

  const result = await saveHermesConfig(patch, pending.writeScope, { unset })

  if (!result.ok) {
    throw new Error(failedMessage)
  }

  // The saved snapshot becomes the new baseline, so the next autosave diffs against what's
  // actually on disk instead of the page-load (or last-baseline) copy — otherwise reverting a
  // field to its pre-save value diffs to nothing and the revert never reaches disk.
  pending.baseline = committed
  pending.savedVersion = v
  pending.backendWrites = pending.backendWrites.filter(write => write.version > v)
  pending.removals = pending.removals.filter(removal => removal.version > v)

  return patch
}
