import { activateWakeIndicator } from '@/lib/wake-indicator'
import { playWakeSound } from '@/lib/wake-sound'
import { requestVoiceConversationStart } from '@/store/composer'
import { notifyError } from '@/store/notifications'
import {
  $activeGatewayProfile,
  ensureGatewayProfile,
  freshSessionServed,
  newSessionInProfile,
  normalizeProfileKey
} from '@/store/profile'
import { stopClientCapture } from '@/store/wake-word'

/** The `wake.detected` event payload: which enrolled agent the phrase belongs to. */
export interface WakeDetectedPayload {
  profile?: null | string
  start_new_session?: boolean
}

/**
 * A wake phrase fired: confirm it, open the chat it belongs to and start hands-free voice there.
 * `startFreshSessionDraft` is the chat controller's same-agent new-chat action.
 */
export function routeWakeDetection(payload: undefined | WakeDetectedPayload, startFreshSessionDraft: () => void): void {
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
