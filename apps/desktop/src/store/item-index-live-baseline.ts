/**
 * The confirmed, transcript-backed baseline a chat keeps while it streams.
 *
 * A live turn writes provisional items and clears the persisted row position, so a later
 * in-session read reconciles from the last confirmed row instead of rescanning from row 0, while
 * dropping any live item the transcript never had (#173596). The baseline is tied to the `updatedAt`
 * of the chat entry it describes: another window's write replaces that entry, and the saved items
 * must never overwrite the newer read.
 */
import type { ArtifactRecord } from '@/app/artifacts/artifact-utils'

import {
  type IndexedChat,
  MAX_CONSECUTIVE_INCREMENTAL_READS,
  MAX_ITEMS_PER_CHAT
} from '@/app/artifacts/item-index-snapshot'

export interface ConfirmedChatBase {
  incrementalReads: number
  indexedCount: number
  items: ArtifactRecord[]
  lastRowId: number
  /** The owning chat entry's `updatedAt` when this baseline was captured: another window's write
   *  replaces the entry (with its own `updatedAt`), so the saved items no longer describe it. */
  version: number
}

// Pre-live transcript-backed baseline per chat key; held in memory only, so a cold reopen still
// reconciles from offset 0 across restarts (#173596).
const preLiveConfirmed = new Map<string, ConfirmedChatBase>()

/** Save the confirmed baseline when a live item first lands, or move the version this window's own
 *  later live writes belong to; the saved anchor stays put. */
export function saveLiveBaseline(key: string, base: IndexedChat | undefined, version: number): void {
  const saved = preLiveConfirmed.get(key)

  if (saved) {
    saved.version = version

    return
  }

  if (
    base &&
    base.marker !== null &&
    base.indexedCount !== undefined &&
    base.lastRowId !== undefined &&
    !base.needsFullRead
  ) {
    preLiveConfirmed.set(key, {
      incrementalReads: base.incrementalReads ?? 0,
      indexedCount: base.indexedCount,
      items: base.items,
      lastRowId: base.lastRowId,
      version
    })
  }
}

/** The baseline a read may reconcile from: only while it still describes the held entry, the chat
 *  is under the item cap, and fewer than {@link MAX_CONSECUTIVE_INCREMENTAL_READS} tail reads ran. */
export function liveBaselineFor(
  key: string,
  heldBefore: IndexedChat | undefined,
  reconcileFull: boolean
): ConfirmedChatBase | undefined {
  if (reconcileFull || !heldBefore?.needsFullRead || heldBefore.items.length >= MAX_ITEMS_PER_CHAT) {
    return undefined
  }

  const base = preLiveConfirmed.get(key)

  return base && base.version === heldBefore.updatedAt && base.incrementalReads < MAX_CONSECUTIVE_INCREMENTAL_READS
    ? base
    : undefined
}

/** Count a tail read that landed while a live item arrived, so repeated interruptions still reach
 *  the periodic full reconciliation; the saved anchor does not move. */
export function countInterruptedLiveRead(key: string, version: number): void {
  const saved = preLiveConfirmed.get(key)

  if (saved) {
    saved.incrementalReads += 1
    saved.version = version
  }
}

/** This window carried its own row title/activity onto the chat, which is not a replacement. */
export function retrackLiveBaseline(key: string, version: number): void {
  const saved = preLiveConfirmed.get(key)

  if (saved) {
    saved.version = version
  }
}

/** Drop saved baselines for chats another write replaced or dropped, so a stale one can never
 *  resurrect items a newer full read removed. */
export function pruneLiveBaselines(owner: string, chats: Record<string, IndexedChat>): void {
  const prefix = `${owner}\u0000`

  for (const [key, base] of preLiveConfirmed) {
    if (key.startsWith(prefix) && chats[key]?.updatedAt !== base.version) {
      preLiveConfirmed.delete(key)
    }
  }
}

/** Every baseline of an owner that can never be dialled again. */
export function forgetLiveBaselines(owner: string): void {
  const prefix = `${owner}\u0000`

  for (const key of preLiveConfirmed.keys()) {
    if (key.startsWith(prefix)) {
      preLiveConfirmed.delete(key)
    }
  }
}

export function dropLiveBaseline(key: string): void {
  preLiveConfirmed.delete(key)
}

export function clearLiveBaselines(): void {
  preLiveConfirmed.clear()
}
