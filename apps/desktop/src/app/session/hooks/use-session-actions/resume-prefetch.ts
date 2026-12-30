import { isGatewayReauthRequired } from '@hermes/shared'

import { getLatestSessionMessages, type ProfileScope } from '@/hermes'
import { sameTranscriptScope, type TranscriptTailScope } from '@/store/transcript-tail-cache'
import type { SessionMessagesResponse } from '@/types/hermes'

export interface HoistedTranscriptPrefetch {
  promise: Promise<SessionMessagesResponse | null>
  reauthError?: () => unknown
  scope: TranscriptTailScope | undefined
}

export interface HoistedPrefetchGate {
  authoritativeSnapshot?: boolean
  watchWindow: boolean
  warmAtEntry: boolean
}

/**
 * Dispatch the cold REST read before the owner lookup / gateway swap
 * (HADESK-427), so the click-time `GET /messages` overlaps profile resolution
 * instead of being sent after it. The ambient/listed scope is a best-effort
 * probe; `reuseHoistedTranscriptPrefetch` only reuses it when the RESOLVED scope matches
 * exactly, so a cross-profile session still reads its backend.
 */
export function startHoistedTranscriptPrefetch(
  storedSessionId: string,
  scope: TranscriptTailScope | undefined,
  gate: HoistedPrefetchGate
): HoistedTranscriptPrefetch | null {
  // An undefined scope proves nothing about the owner, and the ambient
  // connection may change across `openResumeGateway`. Never hoist that probe.
  if (!scope || gate.warmAtEntry || gate.authoritativeSnapshot || gate.watchWindow) {
    return null
  }

  let reauthError: unknown = null

  return {
    promise: (async () => getLatestSessionMessages(storedSessionId, scope, { handoff: 'consume' }))().catch(error => {
      if (isGatewayReauthRequired(error)) {
        reauthError = error
      }

      return null
    }),
    reauthError: () => reauthError,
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
    return hoisted.promise.then(page => {
      if (page) {
        return page
      }

      const reauth = hoisted.reauthError?.()

      if (reauth) {
        throw reauth
      }

      // A pre-dial failure (no owner yet) must not leave the chat blank: retry
      // once on the RESOLVED owner with a fresh read.
      return getLatestSessionMessages(storedSessionId, resolvedScope)
    })
  }

  return (async () => getLatestSessionMessages(storedSessionId, resolvedScope, { handoff: 'consume' }))()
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
