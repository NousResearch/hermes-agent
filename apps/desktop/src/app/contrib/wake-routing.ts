import { LOCAL_CONNECTION_ID } from '@hermes/shared'
import { useStore } from '@nanostores/react'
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
 * A wake phrase fired: confirm it, open the chat it belongs to and start hands-free voice there.
 * `startFreshSessionDraft` is the chat controller's same-agent new-chat action. The phrase names a
 * profile on `connectionId`, the backend whose listener fired: two connections can both have a
 * `default`, and a bare profile match opened the other backend's agent.
 */
export function routeWakeDetection(
  payload: undefined | WakeDetectedPayload,
  startFreshSessionDraft: () => void,
  connectionId: null | string = null
): void {
  // Free the Mac mic so voice conversation can open getUserMedia.
  // Server already pauses the detector lease; this stops client PCM feed.
  stopClientCapture()

  // Audible confirmation that the wake registered, before voice capture
  // starts. Gated by the shared sound-mute toggle.
  playWakeSound()
  activateWakeIndicator()

  // Multi-profile routing: a wake phrase enrolled by another profile
  // re-homes the gateway to that profile first (live swap — same path
  // as clicking it in the profile rail), then opens the fresh session
  // and starts voice there.
  const targetProfile = payload?.profile?.trim()
  const activeProfile = normalizeProfileKey($activeGatewayProfile.get())

  if (targetProfile && connectionId && !sameConnection(connectionId, activeGatewayConnectionId())) {
    // Another backend's agent: open a fresh chat on THAT connection (a session there cannot
    // continue the one on screen), then start voice once its draft is served.
    newSessionInAgent({ connectionId, profile: normalizeProfileKey(targetProfile) })
    void freshSessionServed().then(requestVoiceConversationStart)

    return
  }

  if (targetProfile && normalizeProfileKey(targetProfile) !== activeProfile) {
    if (payload?.start_new_session !== false) {
      newSessionInProfile(targetProfile)
      // The woken agent's new chat replaces the on-screen draft a render later. A start
      // requested now is taken by the outgoing draft, and the composer ends a conversation
      // whose chat is switched away (HADESK-620): chime, agent switch, nobody listening.
      void freshSessionServed().then(requestVoiceConversationStart)

      return
    }

    void ensureGatewayProfile(normalizeProfileKey(targetProfile)).catch((error: unknown) => {
      // #81094: the voice-path switch must surface its failure too.
      notifyError(error, `Failed to switch to profile "${normalizeProfileKey(targetProfile)}"`)
    })
  } else if (payload?.start_new_session !== false) {
    startFreshSessionDraft()
  }

  requestVoiceConversationStart()
}

/** Route a `wake.detected` frame (true: it was one) to the armed listener's own backend first. The
 *  primary stamps events with whichever connection is active at emission, not the one whose ear fired. */
export function routeWakeEvent(
  event: { connectionId?: null | string; payload?: unknown; type: string },
  startFreshSessionDraft: () => void
): boolean {
  if (event.type !== 'wake.detected') {
    return false
  }

  routeWakeDetection(
    event.payload as undefined | WakeDetectedPayload,
    startFreshSessionDraft,
    wakeListenerConnectionId() ?? event.connectionId ?? null
  )

  return true
}

/** Arm the wake word whenever the gateway (re)opens — status-then-arm, so the composer toggle
 *  reflects the listener this claims. A connection switch first releases the outgoing backend's
 *  ear, in the same synchronous step that raises the switch barrier (before the next backend
 *  activates), and arming waits until the new connection settles. */
export function useWakeWordAutoArm(gatewayState: string): void {
  const switching = useStore($gatewaySwitching)

  useEffect(
    () =>
      $gatewaySwitching.listen(on => {
        if (on) {
          releaseWakeForConnectionSwitch()
        }
      }),
    []
  )

  useEffect(() => {
    if (gatewayState === 'open' && !switching) {
      void armWakeWord()
    }
  }, [gatewayState, switching])
}
