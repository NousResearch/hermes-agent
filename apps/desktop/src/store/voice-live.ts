import { backendScopeKey } from '@hermes/shared'
import { atom } from 'nanostores'

import { fetchVoiceLiveStatus, type VoiceChatMode, type VoiceLiveProviderStatus, type VoiceLiveStatus } from '@/lib/voice-live'
import { requestGatewayForActiveRoute } from '@/store/active-route-request'
import { activeGatewayConnectionId, activeGatewayProfileKey } from '@/store/gateway'

/**
 * `voice.voice_chat_mode` as the backend resolves it, plus whether GPT-Live can
 * actually start (an OpenAI key resolves on the gateway host). The composer
 * mounts the chained or the live conversation engine from this; refreshed with
 * the config snapshot so a Settings change applies to the next conversation.
 */
export const $voiceLiveStatus = atom<null | VoiceLiveStatus>(null)

// Bumped by every mode write: a fetch issued before the write reads the old
// mode, so it must neither be joined nor allowed to publish afterwards.
let writeEpoch = 0

let inflight: null | { key: string; promise: Promise<null | VoiceLiveStatus> } = null

// The single-flight slot is shared only within one (connection, profile, write)
// scope; a switch or a write strands the older fetch instead of joining it.
function voiceLiveScopeKey(): string {
  return `${backendScopeKey(activeGatewayConnectionId(), activeGatewayProfileKey())}::${writeEpoch}`
}

export async function refreshVoiceLiveStatus(): Promise<null | VoiceLiveStatus> {
  const key = voiceLiveScopeKey()

  if (inflight?.key === key) {
    return inflight.promise
  }

  const flight = {
    key,
    promise: fetchVoiceLiveStatus()
      .then(status => {
        // A late answer for a previous scope still resolves for its caller but
        // must not overwrite the status the current profile/connection reads.
        if (voiceLiveScopeKey() === key) {
          $voiceLiveStatus.set(status)
        }

        return status
      })
      .finally(() => {
        if (inflight === flight) {
          inflight = null
        }
      })
  }

  inflight = flight

  return flight.promise
}

export type LiveVoiceChatMode = 'gpt-live' | 'gemini-live'

export function isLiveVoiceMode(mode: VoiceChatMode): mode is LiveVoiceChatMode {
  return mode === 'gpt-live' || mode === 'gemini-live'
}

/** Resolve availability/config for a specific live voice provider, falling back
 *  cleanly for older backends that only return top-level GPT-Live fields. */
export function providerStatusFor(
  status: null | VoiceLiveStatus,
  mode: LiveVoiceChatMode
): null | VoiceLiveProviderStatus {
  if (!status) {
    return null
  }

  if (mode === 'gpt-live') {
    return (
      status.gpt_live ?? {
        available: status.available,
        model: status.model,
        reason: status.reason,
        voice: status.voice
      }
    )
  }

  if (status.gemini_live) {
    return status.gemini_live
  }

  if (status.mode === 'gemini-live') {
    return {
      available: status.available,
      model: status.model,
      reason: status.reason,
      voice: status.voice
    }
  }

  return null
}

/** Selected mode. `chained` until the backend answers, or when the backend predates the mode. */
export function selectedVoiceChatMode(status: null | VoiceLiveStatus = $voiceLiveStatus.get()): VoiceChatMode {
  if (status?.mode === 'gpt-live' || status?.mode === 'gemini-live') {
    return status.mode
  }

  return 'chained'
}

/**
 * Persist `voice.voice_chat_mode` on the live gateway (whichever profile/host
 * the app is talking to) and re-read the resolved status, so the menu shows
 * what the backend will actually mount next. Takes effect on the NEXT
 * conversation; an active one keeps its engine.
 *
 * Routed by (connection, profile), not by socket: `config.set` is
 * `@_profile_scoped`, so on the shared-primary route an unscoped write lands in
 * the LAUNCH profile's config.yaml, not the viewed one (#125969 class); and a
 * bare profile name would resolve through this machine's pool, missing a
 * profile served only by a remote gateway.
 */
export async function setVoiceChatMode(mode: VoiceChatMode): Promise<null | VoiceLiveStatus> {
  // The profile rides in the params too: on a backend shared by several
  // profiles an unscoped write edits its launch profile.
  const profile = activeGatewayProfileKey()
  await requestGatewayForActiveRoute(profile, 'config.set', { key: 'voice.voice_chat_mode', profile, value: mode })

  writeEpoch += 1

  return refreshVoiceLiveStatus()
}
