import { LOCAL_CONNECTION_ID } from '@hermes/shared'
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
  stopClientCapture,
  wakeListenerConnectionId
} from '@/store/wake-word'

/** The `wake.detected` event payload: which enrolled agent the phrase belongs to. */
export interface WakeDetectedPayload {
  profile?: null | string
  start_new_session?: boolean
}

const sameConnection = (a: null | string, b: null | string) => (a || LOCAL_CONNECTION_ID) === (b || LOCAL_CONNECTION_ID)

/**
 * A wake phrase fired: confirm it and start hands-free voice. For the agent on screen that is
 * exactly the call button — a call in the chat already open. Another agent's phrase opens that
 * agent's chat first. The phrase names a profile on `connectionId`, the backend whose listener
 * fired: two connections can both have a `default`, and a bare profile match opened the other
 * backend's agent.
 */
export function routeWakeDetection(payload: undefined | WakeDetectedPayload, connectionId: null | string = null): void {
  const targetProfile = payload?.profile?.trim() || null

  // Preserve the first utterance: hand the retained pre-event PCM to the
  // voice conversation instead of killing the stream — speech spoken before
  // this event arrived is exactly what the handoff keeps. Null when there is
  // no client handoff (server-local capture, retired chain): fall back to the
  // old stop-and-start behavior then.
  const offer = offerWakeUtterance(targetProfile)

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

  // Multi-profile routing: a wake phrase enrolled by another profile
  // re-homes the gateway to that profile first (live swap — same path
  // as clicking it in the profile rail), then opens the fresh session
  // and starts voice there.
  const activeProfile = normalizeProfileKey($activeGatewayProfile.get())

  if (targetProfile && connectionId && !sameConnection(connectionId, activeGatewayConnectionId())) {
    // Another backend's agent: open a fresh chat on THAT connection (a session there cannot
    // continue the one on screen), then start voice once its draft is served.
    // Spoken, not clicked: the keyboard stays where the user is typing.
    newSessionInAgent({ connectionId, profile: normalizeProfileKey(targetProfile) }, { byHand: false })
    void freshSessionServed().then(requestVoiceConversationStart)

    return
  }

  if (targetProfile && normalizeProfileKey(targetProfile) !== activeProfile) {
    if (payload?.start_new_session !== false) {
      newSessionInProfile(targetProfile, { byHand: false })
      // The woken agent's new chat replaces the on-screen draft a render later. A start
      // requested now is taken by the outgoing draft, and the composer ends a conversation
      // whose chat is switched away (HADESK-620): chime, agent switch, nobody listening.
      void freshSessionServed().then(requestVoiceConversationStart)

      return
    }

    void ensureGatewayProfile(normalizeProfileKey(targetProfile))
      .catch((error: unknown) => {
        // #81094: the voice-path switch must surface its failure too.
        notifyError(error, `Failed to switch to profile "${normalizeProfileKey(targetProfile)}"`)
      })
      // The composer consuming the wake handoff is the target profile's: let
      // the switch settle before asking it to start listening.
      .then(requestVoiceConversationStart)

    return
  }

  // The agent on screen: exactly what its call button does — a call in the chat already open.
  // Opening a fresh draft first raced the composer's start (the new draft took the request a
  // render later, half-mounted), which is the glitchy "new chat" a wake produced.
  requestVoiceConversationStart()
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
