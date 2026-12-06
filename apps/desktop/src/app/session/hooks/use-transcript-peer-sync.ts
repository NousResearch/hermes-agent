import { type MutableRefObject, useEffect } from 'react'

import {
  hydrateStoredSessionTranscript,
  profileScopeForTranscriptSession,
  resolveActiveTranscriptSession
} from '@/app/contrib/hooks/use-background-sync'
import type { ClientSessionState } from '@/app/types'
import { sessionWindowKey } from '@/lib/browser-window'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection } from '@/store/session'
import { $sessionTiles } from '@/store/session-states'
import { onTranscriptChanged, type TranscriptChangedPayload } from '@/store/transcript-sync'
import { secondaryWindowOwnerRoute } from '@/store/windows'

function payloadMatchesViewScope(
  payload: TranscriptChangedPayload,
  storedSessionId: string,
  ownerScope: ReturnType<typeof profileScopeForTranscriptSession>
): boolean {
  if (payload.connectionId === undefined && payload.profile === undefined) {
    return true
  }

  const windowOwner = secondaryWindowOwnerRoute()
  const ambientConnectionId = $connection.get()?.connectionId ?? windowOwner?.connectionId ?? null
  const ambientProfile = $connection.get()?.profile ?? windowOwner?.profile ?? $activeGatewayProfile.get()

  const viewConnectionId =
    ownerScope && typeof ownerScope === 'object' ? (ownerScope.connectionId ?? ambientConnectionId) : ambientConnectionId
  const viewProfile =
    ownerScope && typeof ownerScope === 'object'
      ? ownerScope.profile
      : typeof ownerScope === 'string'
        ? ownerScope
        : ambientProfile

  return (
    sessionWindowKey({
      connectionId: payload.connectionId,
      profile: payload.profile,
      sessionId: storedSessionId
    }) ===
    sessionWindowKey({
      connectionId: viewConnectionId,
      profile: viewProfile,
      sessionId: storedSessionId
    })
  )
}

interface TranscriptPeerSyncOptions {
  activeSessionIdRef: MutableRefObject<string | null>
  busyRef: MutableRefObject<boolean>
  selectedStoredSessionIdRef: MutableRefObject<string | null>
  updateSessionState: (
    sessionId: string,
    updater: (state: ClientSessionState) => ClientSessionState,
    storedSessionId?: string | null
  ) => ClientSessionState
}

/**
 * When another window finishes a turn on a stored session this window is
 * showing, re-pull that transcript. The completing window does not receive
 * its own broadcast. Submit still refuses if this pull has not landed yet.
 */
export function useTranscriptPeerSync({
  activeSessionIdRef,
  busyRef,
  selectedStoredSessionIdRef,
  updateSessionState
}: TranscriptPeerSyncOptions): void {
  useEffect(() => {
    let cancelled = false

    const unsubscribe = onTranscriptChanged(payload => {
      const storedSessionId = payload.sessionId

      if (!storedSessionId) {
        return
      }
      void (async () => {
        const selected = selectedStoredSessionIdRef.current
        const runtimeId = activeSessionIdRef.current

        if (!cancelled && selected === storedSessionId && runtimeId && !busyRef.current) {
          const storedProfile = profileScopeForTranscriptSession(resolveActiveTranscriptSession(storedSessionId, runtimeId))

          if (payloadMatchesViewScope(payload, storedSessionId, storedProfile)) {
            await hydrateStoredSessionTranscript({
              attempts: 1,
              runtimeSessionId: runtimeId,
              storedProfile,
              storedSessionId,
              updateSessionState
            })
          }
        }

        if (cancelled) {
          return
        }

        for (const tile of $sessionTiles.get()) {
          if (tile.storedSessionId !== storedSessionId || !tile.runtimeId || tile.runtimeId === runtimeId) {
            continue
          }

          const owner = tile.ownerRoute
            ? { ownerRoute: tile.ownerRoute, profile: tile.ownerProfile ?? tile.ownerRoute.profile }
            : tile.ownerProfile
              ? { profile: tile.ownerProfile }
              : resolveActiveTranscriptSession(storedSessionId, tile.runtimeId)
          const storedProfile = profileScopeForTranscriptSession(owner)

          if (!payloadMatchesViewScope(payload, storedSessionId, storedProfile)) {
            continue
          }

          await hydrateStoredSessionTranscript({
            attempts: 1,
            runtimeSessionId: tile.runtimeId,
            storedProfile,
            storedSessionId,
            updateSessionState
          })

          if (cancelled) {
            return
          }
        }
      })()
    })

    return () => {
      cancelled = true
      unsubscribe()
    }
  }, [activeSessionIdRef, busyRef, selectedStoredSessionIdRef, updateSessionState])
}
