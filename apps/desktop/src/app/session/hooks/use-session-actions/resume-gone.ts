import { announceGoneSessionDraft } from '@/store/composer'
import { $gatewaySwitching } from '@/store/gateway-switch'
import { $activeGatewayProfile, $gatewaySwapTarget, normalizeProfileKey } from '@/store/profile'
import { setResumeFailedSessionId } from '@/store/session'

import { sessionCreatedThisRun } from './created-this-run'
import { askGateways } from './listed-by-gateway'
import { goneSessionVerdict } from './utils'

interface GoneResumeRecovery {
  isCurrent: () => boolean
  onDraft: () => void
  sessionProfile?: string | null
  storedSessionId: string
}

/** Resolve the existing session-404 recovery ladder after the history fallback fails. */
export async function recoverGoneResume({ isCurrent, onDraft, sessionProfile, storedSessionId }: GoneResumeRecovery) {
  // A 404 is only trustworthy from the backend that owns the session. A
  // cross-profile open races the gateway swap (#88540); re-resolve before
  // discarding a row that might still exist on another profile.
  // The machine in front is not the only one that can hold it: every saved
  // machine calls an agent `default`, so the others are asked before it is
  // called gone, and one that does not answer leaves it unproven.
  const { listed: stillListed, otherMachineUnanswered } = await askGateways(storedSessionId)

  if (!isCurrent()) {
    return
  }

  const verdict = goneSessionVerdict({
    createdThisRun: sessionCreatedThisRun(storedSessionId),
    otherMachineUnanswered,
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

  // A definitively gone session's unsent text still belongs to the draft.
  // The composer's swap carries it over with an undoable notice (#111868).
  announceGoneSessionDraft(storedSessionId)
  onDraft()
}
