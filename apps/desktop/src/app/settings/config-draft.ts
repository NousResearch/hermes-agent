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
  queue: Promise<void>
}

/** The owner route retains one editor draft when its presentation changes. */
export const ConfigSettingsDraftContext = createContext<RefObject<ConfigSettingsDraft | null> | null>(null)

/** Whether *config* has the entry at *path*, read by segment (a name like `constructor` is data). */
function hasEntry(config: HermesConfigRecord, path: readonly string[]): boolean {
  let node: unknown = config

  for (const key of path) {
    if (typeof node !== 'object' || node === null || !Object.prototype.hasOwnProperty.call(node, key)) {
      return false
    }

    node = (node as Record<string, unknown>)[key]
  }

  return true
}

/** Write draft version *v* (*snapshot*) and advance the baseline; returns the patch it sent and
 *  throws (draft untouched, so the next save retries) when the backend refuses.
 *
 *  The backend merges the patch over the file, so a removal travels as `unset`: each removal the
 *  user made up to *v* whose entry *snapshot* still lacks. The baseline is not consulted: after an
 *  import that left a block out, the file can hold entries the baseline lacks, and unsetting a
 *  missing key is a no-op. Stamping removals by version keeps a delete, re-create, delete queued
 *  behind a slow save from losing its last removal. */
export async function saveDraftSnapshot(
  pending: ConfigSettingsDraft,
  v: number,
  snapshot: HermesConfigRecord,
  failedMessage: string
): Promise<HermesConfigRecord> {
  const patch = diffConfig(pending.baseline, snapshot)
  const asked = pending.removals.filter(removal => removal.version <= v && !hasEntry(snapshot, removal.path))
  const unset = [...new Map(asked.map(removal => [JSON.stringify(removal.path), [...removal.path]])).values()]

  const result = await saveHermesConfig(patch, pending.writeScope, { unset })

  if (!result.ok) {
    throw new Error(failedMessage)
  }

  // The saved snapshot becomes the new baseline, so the next autosave diffs against what's
  // actually on disk instead of the page-load (or last-baseline) copy — otherwise reverting a
  // field to its pre-save value diffs to nothing and the revert never reaches disk.
  pending.baseline = snapshot
  pending.savedVersion = v
  pending.removals = pending.removals.filter(removal => removal.version > v)

  return patch
}
