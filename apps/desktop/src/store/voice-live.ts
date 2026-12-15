import { backendScopeKey } from '@hermes/shared'
import { atom } from 'nanostores'

import type { OwnerScope, ProfileScope } from '@/api/client'
import {
  AUTO_LIVE_ENGINE_MODES,
  fetchVoiceLiveStatus,
  isLiveEngineMode,
  LIVE_ENGINE_SIGN_IN,
  type LiveAuthMode,
  type LiveEngineMode,
  type LiveEngineStatus,
  type LiveHistoryMessage,
  type VoiceChatMode,
  type VoiceLiveStatus
} from '@/lib/voice-live'
import { LIVE_ENGINES } from '@/lib/voice-live-engines'
import { clearLiveGrants } from '@/lib/voice-live-grant'
import { requestGatewayForActiveRoute } from '@/store/active-route-request'
import { activeGatewayConnectionId, activeGatewayProfileKey } from '@/store/gateway'
import { $desktopOnboarding, startManualProviderOAuth } from '@/store/onboarding'

/**
 * `voice.voice_chat_mode` as the backend resolves it (`auto` → the first live
 * engine with a key), plus every live engine's readiness under the talked-to
 * profile's keys. The composer mounts the chained or a live conversation engine
 * from this; refreshed with the config snapshot so a Settings change applies to
 * the next conversation.
 */
export const $voiceLiveStatus = atom<null | VoiceLiveStatus>(null)

// Bumped by every mode or credential write: a fetch issued before the write reads the old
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

/** Refresh the composer's own status after a credential change, bypassing pre-save reads. */
export function liveCredentialsChanged(): void {
  writeEpoch += 1
  clearLiveGrants()
  void refreshVoiceLiveStatus().catch(() => undefined)
}

/**
 * Start an engine's subscription sign-in for `scope` (the agent whose settings are open; the
 * talked-to profile otherwise). Once the flow closes, drop prewarmed grants (one minted on the
 * API key before the sign-in would otherwise start the next call) and re-read readiness.
 */
export function signInForLiveEngine(provider: string, scope?: ProfileScope): void {
  startManualProviderOAuth(provider, scope)
  const stop = $desktopOnboarding.listen(state => {
    if (!state.requested) {
      stop()
      clearLiveGrants()
      void refreshVoiceLiveStatus().catch(() => undefined)
    }
  })
}

/** One engine's readiness, or null until the backend answers / when it predates the engine. */
export function engineStatusFor(status: null | VoiceLiveStatus, mode: LiveEngineMode): LiveEngineStatus | null {
  return status?.engines[mode] ?? null
}

/** The mode the next conversation mounts (`auto` already resolved by the backend).
 *  `chained` until the backend answers, or when it predates the live engines. */
export function selectedVoiceChatMode(
  status: null | VoiceLiveStatus = $voiceLiveStatus.get()
): Exclude<VoiceChatMode, 'auto'> {
  return status?.mode ?? 'chained'
}

/** Where Auto goes when the engines in `refused` would not start: the next engine in Auto's order
 *  that has a credential, else chained. Mirrors `speech/voice/live_engines.py::AUTO_ORDER`. */
export function autoFallbackMode(
  status: null | VoiceLiveStatus,
  refused: readonly LiveEngineMode[]
): Exclude<VoiceChatMode, 'auto'> {
  return AUTO_LIVE_ENGINE_MODES.find(mode => !refused.includes(mode) && status?.engines[mode]?.available) ?? 'chained'
}

/** The live engine a conversation starts on now, or null for Voice Chat: the engine the backend
 *  resolved, when it says that engine can start (an expired Nous login the call refreshes counts:
 *  the start resolves it and reports a real refusal). */
export function liveEngineToStart(status: null | VoiceLiveStatus = $voiceLiveStatus.get()): LiveEngineMode | null {
  const mode = selectedVoiceChatMode(status)

  return isLiveEngineMode(mode) && engineStatusFor(status, mode)?.available ? mode : null
}

/** What the user picked (`auto` stays `auto`): the checked row in the engine menu. */
export function configuredVoiceChatMode(status: null | VoiceLiveStatus = $voiceLiveStatus.get()): VoiceChatMode {
  return status?.selected ?? 'chained'
}

/**
 * Mint the session grant for the engine the next call would mount, so pressing
 * the voice button does not wait on it (`voice-live-grant.ts`). Called when the
 * start button shows or is hovered; a no-op for chained, for an engine without
 * its key, and for GPT-Live (nothing can be made before the call).
 */
export function prewarmVoiceLive(owner: null | OwnerScope, history: () => LiveHistoryMessage[]): void {
  const status = $voiceLiveStatus.get()
  const mode = selectedVoiceChatMode(status)

  if (isLiveEngineMode(mode) && status?.available) {
    LIVE_ENGINES[mode].prewarm?.(owner, history())
  }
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
  return writeVoiceConfig('voice.voice_chat_mode', mode)
}

/** Persist `voice.<engine>.auth` (subscription / API key) the same way; the next call uses it. */
export async function setLiveEngineAuth(mode: LiveEngineMode, auth: LiveAuthMode): Promise<null | VoiceLiveStatus> {
  const key = LIVE_ENGINE_SIGN_IN[mode]?.authKey

  return key ? writeVoiceConfig(key, auth) : $voiceLiveStatus.get()
}

async function writeVoiceConfig(key: string, value: string): Promise<null | VoiceLiveStatus> {
  // The profile rides in the params too: on a backend shared by several
  // profiles an unscoped write edits its launch profile.
  const profile = activeGatewayProfileKey()
  await requestGatewayForActiveRoute(profile, 'config.set', {
    key,
    profile,
    value
  })

  writeEpoch += 1
  // A prewarmed grant carries the old engine's persona/voice.
  clearLiveGrants()

  return refreshVoiceLiveStatus()
}
