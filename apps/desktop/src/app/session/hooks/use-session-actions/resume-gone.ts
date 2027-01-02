import { $gatewaySwitching } from '@/store/gateway-switch'
import { announceGoneSessionDraft, goneChatOwner } from '@/store/gone-drafts'
import { $activeGatewayProfile, $gatewaySwapTarget, normalizeProfileKey } from '@/store/profile'
import { setResumeFailedSessionId } from '@/store/session'
import type { SessionOwnerRoute } from '@/store/session-request-router'
import type { SessionInfo } from '@/types/hermes'

import { sessionCreatedThisRun } from './created-this-run'
import { listedByGateway } from './listed-by-gateway'
import { goneSessionVerdict } from './utils'

interface GoneResumeRecovery {
  isCurrent: () => boolean
  onDraft: () => void
  /** The chat's agent as its link, or a remembered open, names it. */
  ownerRoute?: SessionOwnerRoute
  stored?: SessionInfo
  storedSessionId: string
}

/** Resolve the existing session-404 recovery ladder after the history fallback fails. */
export async function recoverGoneResume({
  isCurrent,
  onDraft,
  ownerRoute,
  stored,
  storedSessionId
}: GoneResumeRecovery) {
  const sessionProfile = stored?.profile
  const owner = goneChatOwner(ownerRoute, stored)

  // A 404 is only trustworthy from the backend that owns the session. A
  // cross-profile open races the gateway swap (#88540); re-resolve before
  // discarding a row that might still exist on another profile.
  const stillListed = await listedByGateway(storedSessionId)

  if (!isCurrent()) {
    return
  }

  const verdict = goneSessionVerdict({
    createdThisRun: sessionCreatedThisRun(storedSessionId),
    stillListed,
    switchInFlight:
      $gatewaySwitching.get() ||
      Boolean($gatewaySwapTarget.get()) ||
      // An unknown owner must not block recovery of genuinely dead sessions.
      Boolean(
        sessionProfile?.trim() &&
        normalizeProfileKey(sessionProfile) !== normalizeProfileKey($activeGatewayProfile.get())
      )
  })

  if (verdict === 'retry') {
    setResumeFailedSessionId(storedSessionId)

    return
  }

  // A definitively gone session's unsent text waits for a new chat with the same agent (#111868).
  announceGoneSessionDraft(storedSessionId, owner)
  onDraft()
}
