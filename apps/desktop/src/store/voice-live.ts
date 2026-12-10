import { backendScopeKey } from '@hermes/shared'
import { atom } from 'nanostores'

import { $apiRequestScope, type OwnerScope, type ProfileScope } from '@/api/client'
import { isTouchAudioDevice } from '@/lib/live-audio/secure-context'
import { Codecs, persistentAtom } from '@/lib/persisted'
import {
  fetchVoiceLiveStatus,
  VOICE_LIVE_KEY_ENV_VARS,
  type VoiceChatMode,
  type VoiceLiveStatus
} from '@/lib/voice-live'
import { activeGatewayConnectionId, activeGatewayProfileKey, requestGatewayForAgent } from '@/store/gateway'

/**
 * `voice.voice_chat_mode` as the backend resolves it, plus whether each live
 * engine can actually start (a key resolves on the gateway host). The composer
 * mounts the chained or a live conversation engine from this; refreshed with
 * the config snapshot so a Settings change applies to the next conversation.
 */
export const $voiceLiveStatus = atom<null | VoiceLiveStatus>(null)

/**
 * Per-owner counts of live-engine credential saves/clears and voice config
 * writes, keyed by `voiceLiveOwnerKey`. A view caching an owner's answer
 * outside `$voiceLiveStatus` (a scoped status read) re-reads when ITS owner's
 * count moves; a write to another agent never re-keys it.
 */
export const $voiceLiveCredentialEpochs = atom<Record<string, number>>({})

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

// Per owner: a mode write or credential change makes a fetch issued before it
// read the old state, so it must neither be joined nor allowed to publish
// afterwards. An off-owner write must not strand the active owner's fetch.
const writeEpochs = new Map<string, number>()

let inflight: null | { key: string; promise: Promise<null | VoiceLiveStatus> } = null

/** One owner as one string; missing halves mean "the active route", as for every other request. */
export function voiceLiveOwnerKey(owner: OwnerScope): string {
  return backendScopeKey(owner.connectionId || activeGatewayConnectionId(), owner.profile || activeGatewayProfileKey())
}

/**
 * The exact (connection, profile) a REST write for `scope` lands on: the scope's own halves, else
 * the ambient request scope every `hermesApi` call fills them from, else the active route. Resolve
 * once BEFORE the first `await` (after the confirm of a destructive write) and pass the result to
 * both the dispatch and the refresh: a gateway switch in flight must move neither.
 */
export function resolveVoiceLiveOwner(scope?: null | ProfileScope): OwnerScope {
  const given: OwnerScope = typeof scope === 'object' && scope ? scope : { profile: scope }
  const ambient = $apiRequestScope.get()

  return {
    connectionId: given.connectionId?.trim() || ambient.connectionId || activeGatewayConnectionId(),
    profile: given.profile || ambient.profile || activeGatewayProfileKey()
  }
}

function bumpWriteEpoch(owner: OwnerScope): void {
  const key = voiceLiveOwnerKey(owner)

  writeEpochs.set(key, (writeEpochs.get(key) ?? 0) + 1)
}

function bumpCredentialEpoch(owner: OwnerScope): void {
  const key = voiceLiveOwnerKey(owner)
  const epochs = $voiceLiveCredentialEpochs.get()

  $voiceLiveCredentialEpochs.set({ ...epochs, [key]: (epochs[key] ?? 0) + 1 })
}

// The single-flight slot is shared only within one (owner, write) scope; a
// switch or a write strands the older fetch instead of joining it. The active
// owner is the effective REST owner (what an ambient GET targets), which is not
// the socket's launch owner when a chat on another profile is displayed.
function voiceLiveScopeKey(owner: OwnerScope): string {
  const key = voiceLiveOwnerKey(owner)

  return `${key}::${writeEpochs.get(key) ?? 0}`
}

// `fresh` is for a read that follows a write: the HTTP layer would otherwise
// hand it an identical GET still in flight from before the write.
function readActiveStatus(owner: OwnerScope, fresh: boolean): Promise<null | VoiceLiveStatus> {
  const key = voiceLiveScopeKey(owner)

  if (inflight?.key === key) {
    return inflight.promise
  }

  const flight = {
    key,
    promise: fetchVoiceLiveStatus(owner, { fresh })
      .then(status => {
        // A late answer for a previous scope still resolves for its caller but
        // must not overwrite the status the current profile/connection reads.
        if (voiceLiveScopeKey(resolveVoiceLiveOwner()) === key) {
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

export function refreshVoiceLiveStatus({ fresh = false } = {}): Promise<null | VoiceLiveStatus> {
  return readActiveStatus(resolveVoiceLiveOwner(), fresh)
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
 * Persist `voice.voice_chat_mode` for `owner` (default: the active agent) and
 * re-read that owner's resolved status, so the menu shows what the backend will
 * actually mount next. Takes effect on the NEXT conversation; an active one
 * keeps its engine.
 *
 * Routed by (connection, profile), not by socket: `config.set` is
 * `@_profile_scoped`, so on the shared-primary route an unscoped write lands in
 * the LAUNCH profile's config.yaml, not the viewed one (#125969 class); and a
 * bare profile name would resolve through this machine's pool, missing a
 * profile served only by a remote gateway. The owner is resolved before the
 * write so a switch mid-flight cannot redirect the refresh.
 */
export async function setVoiceChatMode(mode: VoiceChatMode, owner?: null | OwnerScope): Promise<null | VoiceLiveStatus> {
  const target = resolveVoiceLiveOwner(owner)

  // The profile rides in the params too: on a backend shared by several
  // profiles an unscoped write edits its launch profile.
  await requestGatewayForAgent(target.connectionId ?? null, target.profile ?? '', 'config.set', {
    key: 'voice.voice_chat_mode',
    profile: target.profile,
    value: mode
  })

  return refreshVoiceLiveOwner(target)
}

/**
 * Re-read `owner`'s readiness after something that decides it was written (a
 * live-engine key, the voice mode/model). The active slot's `$voiceLiveStatus`
 * is only touched when the owner IS the active scope; editing another agent
 * must not repaint the chat in front of the user. Views that cache a per-owner
 * answer re-read on the owner's epoch bump, which lands after the fresh read
 * starts so they join it rather than a pre-write GET. Never rejects.
 */
export function refreshVoiceLiveOwner(owner: OwnerScope): Promise<null | VoiceLiveStatus> {
  const target = resolveVoiceLiveOwner(owner)

  bumpWriteEpoch(target)

  // Always the exact written owner: an ambient GET would target the displayed
  // owner, which differs from the written one on a shared socket.
  const read =
    voiceLiveOwnerKey(target) === voiceLiveOwnerKey(resolveVoiceLiveOwner())
      ? readActiveStatus(target, true)
      : fetchVoiceLiveStatus(target, { fresh: true })

  bumpCredentialEpoch(target)

  return read
}

/**
 * A key was written (saved or cleared) in `owner`'s env: a live-engine key
 * changes which engines that owner's backend offers. Call only once the write
 * reached the backend, with an owner captured before it; other keys are ignored.
 */
export function noteVoiceLiveKeyWritten(key: string, owner: OwnerScope): Promise<null | VoiceLiveStatus> {
  return VOICE_LIVE_KEY_ENV_VARS.includes(key) ? refreshVoiceLiveOwner(owner) : Promise.resolve(null)
}
