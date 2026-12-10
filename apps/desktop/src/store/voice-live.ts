import { backendScopeKey } from '@hermes/shared'
import { atom } from 'nanostores'

import type { OwnerScope, ProfileScope } from '@/api/client'
import { isTouchAudioDevice } from '@/lib/live-audio/secure-context'
import { Codecs, persistentAtom } from '@/lib/persisted'
import {
  fetchVoiceLiveStatus,
  VOICE_LIVE_KEY_ENV_VARS,
  type VoiceChatMode,
  type VoiceLiveStatus
} from '@/lib/voice-live'
import { requestGatewayForActiveRoute } from '@/store/active-route-request'
import { activeGatewayConnectionId, activeGatewayProfileKey } from '@/store/gateway'

/**
 * `voice.voice_chat_mode` as the backend resolves it, plus whether each live
 * engine can actually start (a key resolves on the gateway host). The composer
 * mounts the chained or a live conversation engine from this; refreshed with
 * the config snapshot so a Settings change applies to the next conversation.
 */
export const $voiceLiveStatus = atom<null | VoiceLiveStatus>(null)

/**
 * Counts live-engine credential saves/clears. Views that cache a per-engine
 * answer outside `$voiceLiveStatus` (a scoped status read for another owner)
 * re-read when it changes.
 */
export const $voiceLiveCredentialEpoch = atom(0)

/**
 * Whether the user's voice may interrupt a Gemini Live reply while the speaker
 * plays. `null` is the device default (see `speakerBargeInAllowed`). Per
 * device, not per profile: echo depends on the hardware in the user's hands.
 */
export const $speakerBargeIn = persistentAtom<null | boolean>(
  'hermes.desktop.voiceLive.speakerBargeIn',
  null,
  Codecs.json(value => (typeof value === 'boolean' ? value : null))
)

// Bumped by every mode write and credential change: a fetch issued before
// either reads the old state, so it must neither be joined nor allowed to
// publish afterwards.
let writeEpoch = 0

let inflight: null | { key: string; promise: Promise<null | VoiceLiveStatus> } = null

// The single-flight slot is shared only within one (connection, profile, write)
// scope; a switch or a write strands the older fetch instead of joining it.
function voiceLiveScopeKey(): string {
  return `${backendScopeKey(activeGatewayConnectionId(), activeGatewayProfileKey())}::${writeEpoch}`
}

// `fresh` is for a read that follows a write: the HTTP layer would otherwise
// hand it an identical GET still in flight from before the write.
export async function refreshVoiceLiveStatus({ fresh = false } = {}): Promise<null | VoiceLiveStatus> {
  const key = voiceLiveScopeKey()

  if (inflight?.key === key) {
    return inflight.promise
  }

  const flight = {
    key,
    promise: fetchVoiceLiveStatus(undefined, { fresh })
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

/**
 * Selected mode. `chained` until the backend answers, or when the backend
 * predates the mode. `gemini-live` additionally needs the `engines` block: a
 * backend that does not report it cannot mint a Gemini session.
 */
export function selectedVoiceChatMode(status: null | VoiceLiveStatus = $voiceLiveStatus.get()): VoiceChatMode {
  if (status?.mode === 'gpt-live') {
    return 'gpt-live'
  }

  return status?.mode === 'gemini-live' && status.engines['gemini-live'] ? 'gemini-live' : 'chained'
}

/**
 * Speaker barge-in for Gemini Live. Phones and tablets echo the reply into the
 * mic, so they default to half-duplex (off); an explicit choice always wins.
 */
export function speakerBargeInAllowed(value: null | boolean = $speakerBargeIn.get()): boolean {
  return value ?? !isTouchAudioDevice()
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

  return refreshVoiceLiveStatus({ fresh: true })
}

/**
 * A key was written (saved or cleared) in `owner`'s env. The one post-success
 * handler for every key editor: a live-engine key changes which engines that
 * owner's backend offers, so re-read exactly that owner's status. The active
 * slot's `$voiceLiveStatus` is only touched when the owner IS the active
 * scope; editing another agent must not repaint the chat in front of the user.
 * Views that cache a per-owner answer re-read on the epoch bump, which lands
 * after the fresh read starts so they join it rather than a pre-write GET.
 *
 * Call only once the write reached the backend; other keys are ignored.
 */
export function noteVoiceLiveKeyWritten(key: string, scope: ProfileScope): Promise<null | VoiceLiveStatus> {
  if (!VOICE_LIVE_KEY_ENV_VARS.includes(key)) {
    return Promise.resolve(null)
  }

  const owner: OwnerScope = typeof scope === 'object' && scope ? scope : { profile: scope }

  writeEpoch += 1

  const read = ownerIsActiveScope(owner)
    ? refreshVoiceLiveStatus({ fresh: true })
    : fetchVoiceLiveStatus(owner, { fresh: true })

  $voiceLiveCredentialEpoch.set($voiceLiveCredentialEpoch.get() + 1)

  return read
}

// Missing halves of an owner mean "the active route", as for every other request.
function ownerIsActiveScope(owner: OwnerScope): boolean {
  const active = backendScopeKey(activeGatewayConnectionId(), activeGatewayProfileKey())

  return (
    backendScopeKey(owner.connectionId ?? activeGatewayConnectionId(), owner.profile ?? activeGatewayProfileKey()) ===
    active
  )
}
