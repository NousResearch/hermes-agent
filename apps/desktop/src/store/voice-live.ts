import { backendScopeKey } from '@hermes/shared'
import { atom } from 'nanostores'

import { type OwnerScope, type ProfileScope, resolveOwnerNow } from '@/api/client'
import {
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
import { activeGatewayConnectionId, activeGatewayProfileKey, requestGatewayForAgent } from '@/store/gateway'
import { $desktopOnboarding, startManualProviderOAuth } from '@/store/onboarding'
import {
  $voiceLiveOwnerStatuses,
  retainedVoiceLiveOwners,
  voiceLiveOwnerGeneration,
  voiceLiveOwnerKey,
  voiceLiveOwnerRetained
} from '@/store/voice-live-owners'

/**
 * `voice.voice_chat_mode` as the backend resolves it (`auto` → the first live
 * engine with a key), plus every live engine's readiness under the talked-to
 * profile's keys. The composer mounts the chained or a live conversation engine
 * from this; refreshed with the config snapshot so a Settings change applies to
 * the next conversation.
 */
export const $voiceLiveStatus = atom<null | VoiceLiveStatus>(null)

// Bumped by every mode write: a fetch issued before the write reads the old
// mode, so it must neither be joined nor allowed to publish afterwards.
let writeEpoch = 0

// One in-flight read per status slot (an owner's entry, or the ambient route).
// Only the slot's newest flight publishes: a switch away and back (A → B → A)
// or a write strands the older read instead of letting it land last.
const inflight = new Map<string, { epoch: number; generation: number; promise: Promise<null | VoiceLiveStatus> }>()

function ambientSlot(): string {
  return `ambient:${backendScopeKey(activeGatewayConnectionId(), activeGatewayProfileKey())}`
}

function statusSlot(owner?: null | OwnerScope): string {
  const key = voiceLiveOwnerKey(owner)

  return key ? `owner:${key}` : ambientSlot()
}

/** The status `owner`'s composer reads: its own entry when it names a profile, else the ambient one. */
export function voiceLiveStatusFor(owner?: null | OwnerScope): null | VoiceLiveStatus {
  const key = voiceLiveOwnerKey(owner)

  return key ? ($voiceLiveOwnerStatuses.get()[key] ?? null) : $voiceLiveStatus.get()
}

function resolvedFlightKey(owner?: null | OwnerScope): string {
  const { connectionId, profile } = resolveOwnerNow(owner && voiceLiveOwnerKey(owner) ? owner : undefined)

  return JSON.stringify([connectionId, profile])
}

function refreshVoiceLiveStatusInBatch(
  owner?: null | OwnerScope,
  batch?: Map<string, Promise<null | VoiceLiveStatus>>
): Promise<null | VoiceLiveStatus> {
  const ownerKey = voiceLiveOwnerKey(owner)
  const slot = statusSlot(owner)
  const current = inflight.get(slot)
  // An owner entry released by its last composer strands its reads: a remount must not join one.
  const generation = ownerKey ? voiceLiveOwnerGeneration(ownerKey) : 0

  if (current?.epoch === writeEpoch && current.generation === generation) {
    return current.promise
  }

  // Within one synchronous refresh batch, a retained composer owner and the ambient
  // route can resolve to the exact same (connection, profile). Share one fresh GET
  // across both slots instead of sending two identical requests on the same tick.
  const batchKey = batch ? `${writeEpoch}\0${resolvedFlightKey(owner)}` : null
  const shared = batchKey ? batch?.get(batchKey) : undefined
  const rawPromise =
    shared ??
    // Fresh, not joined onto a GET already in flight: that one may predate a write or a sign-in.
    fetchVoiceLiveStatus(ownerKey ? { connectionId: owner?.connectionId, profile: owner?.profile } : undefined, {
      fresh: true
    })

  if (batchKey && !shared) {
    batch?.set(batchKey, rawPromise)
  }

  const flight = {
    epoch: writeEpoch,
    generation,
    promise: rawPromise
      .then(status => {
        // A late answer still resolves for its caller but must not overwrite a
        // newer read of its slot, nor the ambient status of another route.
        if (inflight.get(slot) === flight) {
          if (ownerKey) {
            // Only for an owner a mounted composer still shows, in the generation the read began.
            if (voiceLiveOwnerRetained(ownerKey) && voiceLiveOwnerGeneration(ownerKey) === generation) {
              $voiceLiveOwnerStatuses.set({ ...$voiceLiveOwnerStatuses.get(), [ownerKey]: status })
            }
          } else if (ambientSlot() === slot) {
            $voiceLiveStatus.set(status)
          }
        }

        return status
      })
      .finally(() => {
        if (inflight.get(slot) === flight) {
          inflight.delete(slot)
        }
      })
  }

  inflight.set(slot, flight)

  return flight.promise
}

/** Re-read `owner`'s voice status (the active route's without one). */
export async function refreshVoiceLiveStatus(owner?: null | OwnerScope): Promise<null | VoiceLiveStatus> {
  return refreshVoiceLiveStatusInBatch(owner)
}

/** A config snapshot changed: re-read the ambient status and every mounted composer's owner. */
export function refreshVoiceLiveStatuses(): Promise<null | VoiceLiveStatus> {
  const batch = new Map<string, Promise<null | VoiceLiveStatus>>()

  for (const owner of retainedVoiceLiveOwners()) {
    void refreshVoiceLiveStatusInBatch(owner, batch).catch(() => undefined)
  }

  return refreshVoiceLiveStatusInBatch(undefined, batch)
}

/**
 * Start an engine's subscription sign-in for `scope` (the agent whose settings are open; the
 * talked-to profile otherwise). Once the flow closes, drop prewarmed grants (one minted on the
 * API key before the sign-in would otherwise start the next call) and re-read readiness.
 */
export function signInForLiveEngine(provider: string, scope?: ProfileScope): void {
  const owner = typeof scope === 'string' ? { profile: scope } : (scope ?? undefined)
  // The agent signing in, captured before the flow opens: the route may switch while it runs.
  const agent = voiceAgentKey(owner)
  startManualProviderOAuth(provider, scope)
  const stop = $desktopOnboarding.listen(state => {
    if (!state.requested) {
      stop()
      clearLiveGrants()
      // Credentials changed: a read already in flight answers for the old ones.
      writeEpoch += 1
      void refreshAgentVoiceLiveStatus(owner, agent).catch(() => undefined)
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

// Gateways predating auto_candidates allowed only these engines in Auto
// (`speech/voice/live_engines.py::AUTO_ORDER`; ElevenLabs is opt-in only).
const LEGACY_AUTO_ORDER = ['gpt-live', 'grok-live', 'gemini-live'] as const

/** Where Auto goes when the engines in `refused` would not start: the next of the backend's Auto
 *  candidates (in Auto's order) that can start, else chained. ElevenLabs is never an Auto retry. */
export function autoFallbackMode(
  status: null | VoiceLiveStatus,
  refused: readonly LiveEngineMode[]
): Exclude<VoiceChatMode, 'auto'> {
  const candidates: readonly LiveEngineMode[] = status?.autoCandidates ?? LEGACY_AUTO_ORDER

  return (
    candidates.find(
      mode => mode !== 'elevenlabs-live' && !refused.includes(mode) && engineStatusFor(status, mode)?.available
    ) ?? 'chained'
  )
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
  const status = voiceLiveStatusFor(owner)
  const mode = selectedVoiceChatMode(status)

  if (isLiveEngineMode(mode) && status?.available) {
    // Warmed for the owner resolved now: the shape a call pins and its session takes the grant with.
    LIVE_ENGINES[mode].prewarm?.(resolveOwnerNow(owner ?? undefined), history())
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
export async function setVoiceChatMode(
  mode: VoiceChatMode,
  owner?: null | OwnerScope
): Promise<null | VoiceLiveStatus> {
  return writeVoiceConfig('voice.voice_chat_mode', mode, owner)
}

/** Persist `voice.<engine>.auth` (subscription / API key) the same way; the next call uses it. */
export async function setLiveEngineAuth(
  mode: LiveEngineMode,
  auth: LiveAuthMode,
  owner?: null | OwnerScope
): Promise<null | VoiceLiveStatus> {
  const key = LIVE_ENGINE_SIGN_IN[mode]?.authKey

  return key ? writeVoiceConfig(key, auth, owner) : voiceLiveStatusFor(owner)
}

/** `owner` is the agent whose picker or notice made the change (a Bot chat on the launch
 *  profile included), passed by the caller: never inferred from whichever chat is current. */
async function writeVoiceConfig(
  key: string,
  value: string,
  owner?: null | OwnerScope
): Promise<null | VoiceLiveStatus> {
  // The profile rides in the params too: on a backend shared by several
  // profiles an unscoped write edits its launch profile.
  // An owner without a connection is on the active one: the same gateway its status was read from.
  const ownerProfile = owner?.profile?.trim()
  const profile = ownerProfile || activeGatewayProfileKey()
  const connectionId = ownerProfile ? owner?.connectionId?.trim() || activeGatewayConnectionId() : null
  const params = { key, profile, value }
  // Captured once, before the write: where it lands even if the route switches while it runs.
  const agent = backendScopeKey(connectionId ?? activeGatewayConnectionId(), profile)
  await (connectionId
    ? requestGatewayForAgent(connectionId, profile, 'config.set', params)
    : requestGatewayForActiveRoute(profile, 'config.set', params))

  writeEpoch += 1
  // A prewarmed grant carries the old engine's persona/voice.
  clearLiveGrants()

  return refreshAgentVoiceLiveStatus(owner, agent)
}

/** The agent a write or sign-in for `owner` lands on, captured ONCE before it starts. */
function voiceAgentKey(owner?: null | OwnerScope): string {
  return voiceLiveOwnerKey(owner) ?? ambientAgentKey()
}

/** After a write or sign-in for agent `agent` (captured before it started), re-read every status
 *  slot that still names that agent now: `owner`'s own, the ambient one, and each mounted pane's
 *  entry. A slot that moved to another agent meanwhile (the route switched) is left alone. */
function refreshAgentVoiceLiveStatus(
  owner: null | OwnerScope | undefined,
  agent: string
): Promise<null | VoiceLiveStatus> {
  const batch = new Map<string, Promise<null | VoiceLiveStatus>>()
  const own = voiceLiveOwnerKey(owner)

  if (own && agent === ambientAgentKey()) {
    void refreshVoiceLiveStatusInBatch(undefined, batch).catch(() => undefined)
  }

  for (const pane of retainedVoiceLiveOwners()) {
    const key = voiceLiveOwnerKey(pane)

    if (key === agent && key !== own) {
      void refreshVoiceLiveStatusInBatch(pane, batch).catch(() => undefined)
    }
  }

  return voiceAgentKey(owner) === agent
    ? refreshVoiceLiveStatusInBatch(owner, batch)
    : Promise.resolve(voiceLiveStatusFor(owner))
}

function ambientAgentKey(): string {
  return backendScopeKey(activeGatewayConnectionId(), activeGatewayProfileKey())
}
