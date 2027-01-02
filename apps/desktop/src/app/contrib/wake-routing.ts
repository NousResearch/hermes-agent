import { backendScopeKey, LOCAL_CONNECTION_ID } from '@hermes/shared'
import { useEffect } from 'react'

import { activateWakeIndicator } from '@/lib/wake-indicator'
import { playWakeSound } from '@/lib/wake-sound'
import { requestVoiceConversationStart } from '@/store/composer'
import { activeGatewayConnectionId } from '@/store/gateway'
import { $gatewaySwitching } from '@/store/gateway-switch'
import { notifyError } from '@/store/notifications'
import {
  $activeGatewayProfile,
  ensureGatewayProfile,
  freshSessionServed,
  newSessionInAgent,
  newSessionInProfile,
  normalizeProfileKey
} from '@/store/profile'
import {
  armWakeWord,
  offerWakeUtterance,
  releaseWakeForConnectionSwitch,
  releaseWakeUtteranceOffer,
  resumeWakeAfterVoice,
  stopClientCapture,
  wakeListenerConnectionId,
  wakeUtteranceHandoffPhase
} from '@/store/wake-word'

/** The `wake.detected` event payload: which enrolled agent the phrase belongs to. */
export interface WakeDetectedPayload {
  profile?: null | string
  start_new_session?: boolean
}

const sameConnection = (a: null | string, b: null | string) => (a || LOCAL_CONNECTION_ID) === (b || LOCAL_CONNECTION_ID)

const activeOwnerKey = (): string =>
  backendScopeKey(activeGatewayConnectionId(), normalizeProfileKey($activeGatewayProfile.get()))

/** Routing failed or landed on another owner: release the pending wake handoff
 *  and re-arm the ear instead of letting the previous profile claim its audio. */
function abandonWakeRoute(): void {
  if (!releaseWakeUtteranceOffer()) {
    void resumeWakeAfterVoice().catch(() => undefined)
  }
}

/**
 * A wake phrase fired: confirm it and start hands-free voice. For the agent on screen that is
 * exactly the call button — a call in the chat already open. Another agent's phrase opens that
 * agent's chat first. The phrase names a profile on `connectionId`, the backend whose listener
 * fired: two connections can both have a `default`, and a bare profile match opened the other
 * backend's agent.
 */
export function routeWakeDetection(payload: undefined | WakeDetectedPayload, connectionId: null | string = null): void {
  // Duplicate detection while this surface's client handoff is offered, claimed
  // or recording is not a new wake: never stop the stream it owns, chime, or
  // re-route the user. Only a genuinely absent client handoff falls back.
  if (wakeUtteranceHandoffPhase() !== 'absent') {
    return
  }

  const targetProfile = payload?.profile?.trim() || null
  const targetOwner = {
    connectionId,
    profile: normalizeProfileKey(targetProfile ?? $activeGatewayProfile.get())
  }
  const targetOwnerKey = backendScopeKey(targetOwner.connectionId, targetOwner.profile)

  // Preserve the first utterance: hand the retained pre-event PCM to the
  // voice conversation instead of killing the stream — speech spoken before
  // this event arrived is exactly what the handoff keeps. Null when there is
  // no client handoff (server-local capture, retired chain): fall back to the
  // old stop-and-start behavior then.
  const offer = offerWakeUtterance(targetOwner)

  if (offer) {
    // The handoff keeps the mic stream alive, so an audible chime now would
    // ride into the request audio — the visual indicator confirms the wake
    // instead. No capture gap is inserted to play a sound.
    activateWakeIndicator()
  } else {
    // Free the Mac mic so voice conversation can open getUserMedia.
    // Server already pauses the detector lease; this stops client PCM feed.
    stopClientCapture()

    // Audible confirmation that the wake registered, before voice capture
    // starts. Gated by the shared sound-mute toggle.
    playWakeSound()
    activateWakeIndicator()
  }

  /** Start voice only once the wake's own route is the active one; a switch
   *  that failed or landed elsewhere must not hand the wake to this profile. */
  const startVoiceOnOwner = () => {
    if (activeOwnerKey() !== targetOwnerKey) {
      abandonWakeRoute()

      return
    }

    requestVoiceConversationStart()
  }

  // Multi-profile routing: a wake phrase enrolled by another profile
  // re-homes the gateway to that profile first (live swap — same path
  // as clicking it in the profile rail), then opens the fresh session
  // and starts voice there.
  const activeProfile = normalizeProfileKey($activeGatewayProfile.get())

  if (targetProfile && connectionId && !sameConnection(connectionId, activeGatewayConnectionId())) {
    // Another backend's agent: open a fresh chat on THAT connection (a session there cannot
    // continue the one on screen), then start voice once its draft is served.
    // Spoken, not clicked: the keyboard stays where the user is typing.
    // The switch promise too, not just the fresh session: freshSessionServed() can settle
    // before $activeGatewayProfile changes, and comparing the owner before the switch lands
    // drops the wake meant for the agent being switched to.
    const switched = newSessionInAgent({ connectionId, profile: normalizeProfileKey(targetProfile) }, { byHand: false })
    void Promise.all([switched, freshSessionServed()]).then(startVoiceOnOwner)

    return
  }

  if (targetProfile && normalizeProfileKey(targetProfile) !== activeProfile) {
    if (payload?.start_new_session !== false) {
      const switched = newSessionInProfile(targetProfile, { byHand: false })
      // The woken agent's new chat replaces the on-screen draft a render later. A start
      // requested now is taken by the outgoing draft, and the composer ends a conversation
      // whose chat is switched away (HADESK-620): chime, agent switch, nobody listening.
      // Waiting on the switch promise (and not only the fresh session) keeps the owner
      // check from reading the previous agent and dropping the wake.
      void Promise.all([switched, freshSessionServed()]).then(startVoiceOnOwner)

      return
    }

    void ensureGatewayProfile(normalizeProfileKey(targetProfile))
      .then(startVoiceOnOwner)
      .catch((error: unknown) => {
        // #81094: the voice-path switch must surface its failure too.
        notifyError(error, `Failed to switch to profile "${normalizeProfileKey(targetProfile)}"`)
        abandonWakeRoute()
      })

    return
  }

  // The agent on screen: exactly what its call button does — a call in the chat already open.
  // Opening a fresh draft first raced the composer's start (the new draft took the request a
  // render later, half-mounted), which was the glitchy "new chat" a wake produced.
  startVoiceOnOwner()
}

/** Route a `wake.detected` frame (true: it was one) to the armed listener's own backend first. The
 *  primary stamps events with whichever connection is active at emission, not the one whose ear fired. */
export function routeWakeEvent(event: { connectionId?: null | string; payload?: unknown; type: string }): boolean {
  if (event.type !== 'wake.detected') {
    return false
  }

  routeWakeDetection(
    event.payload as undefined | WakeDetectedPayload,
    wakeListenerConnectionId() ?? event.connectionId ?? null
  )

  return true
}

/** Arm the wake word whenever the gateway (re)opens — status-then-arm, so the composer toggle
 *  reflects the listener this claims. A connection switch releases the outgoing backend's ear in
 *  the same synchronous step that raises the switch barrier, and re-arms when the barrier comes
 *  down, also when a failed switch lowers it in the same tick (no state change for an effect). */
export function useWakeWordAutoArm(gatewayState: string): void {
  useEffect(
    () =>
      $gatewaySwitching.listen(on => {
        if (on) {
          releaseWakeForConnectionSwitch()
        } else {
          void armWakeWord()
        }
      }),
    []
  )

  useEffect(() => {
    if (gatewayState === 'open' && !$gatewaySwitching.get()) {
      void armWakeWord()
    }
  }, [gatewayState])
}
