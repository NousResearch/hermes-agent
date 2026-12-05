import { getLatestSessionMessages, type ProfileScope } from '@/hermes'
import type { TranscriptTailScope } from '@/store/transcript-tail-cache'
import type { SessionMessagesResponse } from '@/types/hermes'

import { sameTranscriptScope } from './provisional-transcript'

export interface HoistedTranscriptPrefetch {
  promise: Promise<SessionMessagesResponse | null>
  scope: TranscriptTailScope | undefined
}

/**
 * Dispatch the cold REST read before the owner lookup / gateway swap
 * (HADESK-427), so the click-time `GET /messages` overlaps profile resolution
 * instead of being sent after it. The ambient/listed scope is a best-effort
 * probe; `reuseHoistedTranscriptPrefetch` only reuses it when the RESOLVED
 * scope matches exactly, so a cross-profile session still reads its backend.
 */
export interface HoistedPrefetchGate {
  authoritativeSnapshot?: boolean
  watchWindow: boolean
  warmAtEntry: boolean
}

export function startHoistedTranscriptPrefetch(
  storedSessionId: string,
  scope: TranscriptTailScope | undefined,
  gate: HoistedPrefetchGate
): HoistedTranscriptPrefetch | null {
  if (gate.warmAtEntry || gate.authoritativeSnapshot || gate.watchWindow) {
    return null
  }

  return {
    promise: (async () => getLatestSessionMessages(storedSessionId, scope))().catch(() => null),
    scope
  }
}

/** Join the early read when its scope matches, else read the resolved scope. */
export function reuseHoistedTranscriptPrefetch(
  storedSessionId: string,
  hoisted: HoistedTranscriptPrefetch | null,
  resolvedScope: ProfileScope
): Promise<SessionMessagesResponse | null> {
  if (hoisted && sameTranscriptScope(hoisted.scope, resolvedScope)) {
    return hoisted.promise
  }

  return (async () => getLatestSessionMessages(storedSessionId, resolvedScope))()
}

/** The cold prefetch decision: no read for watch windows or authoritative
 *  snapshots; otherwise join the hoisted read or start one on the resolved scope. */
export function coldTranscriptPrefetch(
  storedSessionId: string,
  hoisted: HoistedTranscriptPrefetch | null,
  resolvedScope: ProfileScope,
  gate: Pick<HoistedPrefetchGate, 'authoritativeSnapshot' | 'watchWindow'>
): Promise<SessionMessagesResponse | null> | null {
  if (gate.watchWindow || gate.authoritativeSnapshot) {
    return null
  }

  return reuseHoistedTranscriptPrefetch(storedSessionId, hoisted, resolvedScope)
}
