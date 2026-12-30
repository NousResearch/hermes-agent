import { useEffect, useRef } from 'react'

import { setPetActivity } from '@/store/pet'
import { setPetScale } from '@/store/pet-gallery'
import { setPetOverlayOpenAppHandler, setPetOverlayScaleHandler, setPetOverlaySubmitHandler } from '@/store/pet-overlay'
import { $activeGatewayProfile, normalizeProfileKey } from '@/store/profile'
import { $sessions } from '@/store/session'
import { $attentionSessionIds, $workingSessionIds } from '@/store/session-states'
import { isAuxiliaryWindow } from '@/store/windows'
import type { SessionInfo } from '@/types/hermes'

import type { GatewayRequester } from '../types'

/** Session ids that belong to the currently active profile. The pet only ever
 *  renders the active profile's mascot, so its animation state must be derived
 *  from that profile's sessions alone — otherwise a background profile thinking
 *  would animate the foreground profile's pet (cross-profile leakage). */
function activeProfileSessionIds(): Set<string> | null {
  const sessions = $sessions.get()
  if (sessions.length === 0) {
    // No session/profile metadata available (legacy single-profile or unit
    // tests) — don't filter, preserving the original "any session" behavior.
    return null
  }
  const active = normalizeProfileKey($activeGatewayProfile.get())
  const ids = new Set<string>()
  for (const s of sessions) {
    if (normalizeProfileKey(s.profile ?? 'default') === active) {
      ids.add(s.id)
    }
  }
  // If no sessions matched (e.g. profile field absent on all rows), fall back
  // to unfiltered so we never silently disable the pet.
  if (ids.size === 0) return null
  return ids
}

export function syncPetBusyFromSessions(): void {
  const activeIds = activeProfileSessionIds()
  const working = activeIds
    ? $workingSessionIds.get().filter(id => activeIds.has(id))
    : $workingSessionIds.get()
  setPetActivity({ busy: working.length > 0 })
}

interface PetBridgeParams {
  openStoredSession: (sessionId: string, session: SessionInfo) => void
  requestGateway: GatewayRequester
  submitText: (text: string) => Promise<unknown> | unknown
}

/**
 * Wires the popped-out pet overlay back into the app: submit a prompt, resize,
 * and open the most-recent thread, plus mirroring "a session is awaiting the
 * user" into the pet's pose. Handlers register ONCE through refs tracking the
 * latest callbacks — re-registering on identity churn leaves a nulled-handler
 * window that can drop a submit. Primary window only.
 */
export function usePetBridge({ openStoredSession, requestGateway, submitText }: PetBridgeParams): void {
  const submitTextRef = useRef(submitText)
  submitTextRef.current = submitText
  const openStoredSessionRef = useRef(openStoredSession)
  openStoredSessionRef.current = openStoredSession
  const requestGatewayRef = useRef(requestGateway)
  requestGatewayRef.current = requestGateway

  useEffect(() => {
    if (isAuxiliaryWindow()) {
      return
    }

    setPetOverlaySubmitHandler(text => void submitTextRef.current(text))
    // Alt+wheel resize from the popped-out pet — persist through this window's
    // gateway (the overlay has none) so it survives restart.
    setPetOverlayScaleHandler(scale => setPetScale(requestGatewayRef.current, scale))
    // Mail icon: $sessions is most-recent-first; the pet is global, so "most
    // recent" is the right target.
    setPetOverlayOpenAppHandler(() => {
      const recent = $sessions.get()[0]

      if (recent?.id) {
        openStoredSessionRef.current(recent.id, recent)
      }
    })

    return () => {
      setPetOverlaySubmitHandler(null)
      setPetOverlayOpenAppHandler(null)
      setPetOverlayScaleHandler(null)
    }
  }, [])

  // Mirror "a session is blocked on the user" (clarify/approval) into the pet's
  // awaitingInput flag so it shows the `waiting` pose. Filtered to the active
  // profile so a background profile awaiting input doesn't animate this pet.
  useEffect(() => {
    const sync = () => {
      const activeIds = activeProfileSessionIds()
      const attention = activeIds
        ? $attentionSessionIds.get().filter(id => activeIds.has(id))
        : $attentionSessionIds.get()
      setPetActivity({ awaitingInput: attention.length > 0 })
    }

    sync()

    const unsubs = [
      $attentionSessionIds.listen(sync),
      $activeGatewayProfile.listen(sync),
      $sessions.listen(sync),
    ]

    return () => {
      for (const u of unsubs) u()
    }
  }, [])

  // Mirror "any session is running the agent" into the pet's busy flag so the
  // pet reacts to background sessions too, not just the foreground one (#84282).
  // Filtered to the active profile so a background profile thinking doesn't
  // animate the foreground profile's pet (cross-profile independence).
  useEffect(() => {
    syncPetBusyFromSessions()

    const unsubs = [
      $workingSessionIds.listen(syncPetBusyFromSessions),
      $activeGatewayProfile.listen(() => {
        // Reset finer animation flags carried over from the previous profile,
        // then recompute busy for the newly active profile.
        setPetActivity({ toolRunning: false, reasoning: false })
        syncPetBusyFromSessions()
      }),
      $sessions.listen(syncPetBusyFromSessions),
    ]

    return () => {
      for (const u of unsubs) u()
    }
  }, [])
}