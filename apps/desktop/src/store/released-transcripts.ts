import { atom } from 'nanostores'

import { $sessionTiles } from './session-states'

/** Chats whose warm transcript the memory cap evicted while a tab stayed bound to them.
 *
 *  A tab on screen that shows one reloads its full history. The mark is keyed by runtime id
 *  and lives outside the session state, so a later event that rebuilds that state (usage,
 *  metadata, a background turn) cannot erase it. Only a successful history reload clears it,
 *  and marks whose tab has closed or rebound are dropped at the next eviction, so the set
 *  never outgrows the open tabs. */
export const $releasedTranscripts = atom<ReadonlySet<string>>(new Set())

export function markTranscriptReleased(runtimeId: string): void {
  const bound = new Set($sessionTiles.get().flatMap(tile => (tile.runtimeId ? [tile.runtimeId] : [])))

  if (!bound.has(runtimeId)) {
    return
  }

  $releasedTranscripts.set(new Set([...$releasedTranscripts.get()].filter(id => bound.has(id))).add(runtimeId))
}

export function clearTranscriptReleased(...runtimeIds: string[]): void {
  const current = $releasedTranscripts.get()
  const next = new Set(current)

  for (const id of runtimeIds) {
    next.delete(id)
  }

  if (next.size !== current.size) {
    $releasedTranscripts.set(next)
  }
}
