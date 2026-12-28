import type {
  ActionResponse,
  ActionStatusResponse,
  AudioSpeakResponse,
  AudioSttLeaseResponse,
  AudioTranscriptionResponse,
  AudioTtsLeaseResponse,
  BackendUpdateCheckResponse,
  CancelUpdateResponse,
  CuratorStatusResponse,
  DebugShareResponse,
  ElevenLabsVoicesResponse,
  MemoryProviderConfig,
  MemoryProviderOAuthStatus,
  MemoryStatusResponse,
  PendingMemoryApproveResponse,
  PendingMemoryDiscardResponse,
  PendingMemoryResponse,
  UpdateActiveWorkResponse,
} from '@/types/hermes'

import {
  capabilityScoped,
  hermesApi,
  hermesApiAs,
  type OwnerScope,
  ownerScoped,
  type ProfileScope,
  profileScoped,
  type ResolvedOwner
} from './client'

export const AUDIO_SPEAK_MIN_REQUEST_TIMEOUT_MS = 180_000
export const AUDIO_SPEAK_MAX_REQUEST_TIMEOUT_MS = 600_000
const AUDIO_SPEAK_TIMEOUT_MS_PER_CHAR = 35

export function audioSpeakRequestTimeoutMs(text: string): number {
  const estimated = Math.max(
    AUDIO_SPEAK_MIN_REQUEST_TIMEOUT_MS,
    Math.ceil(String(text || '').length * AUDIO_SPEAK_TIMEOUT_MS_PER_CHAR)
  )

  return Math.min(AUDIO_SPEAK_MAX_REQUEST_TIMEOUT_MS, estimated)
}

export const AUDIO_TRANSCRIBE_MIN_REQUEST_TIMEOUT_MS = 180_000
export const AUDIO_TRANSCRIBE_MAX_REQUEST_TIMEOUT_MS = 600_000
// The transcribe payload is the base64 audio data URL itself, so its string
// length tracks clip size: the recorder's 32kbps Opus is ~5.3k chars per second
// of audio. 0.4ms/char budgets ~2s of timeout per 1s of audio up to the cap.
// A take long enough to outgrow the cap gets its own length instead (~1s per 1s),
// so a slow engine is not cut off and the take refused on every retry.
const AUDIO_TRANSCRIBE_TIMEOUT_MS_PER_CHAR = 0.4
const AUDIO_TRANSCRIBE_LONG_TAKE_TIMEOUT_MS_PER_CHAR = 0.2

export function audioTranscribeRequestTimeoutMs(dataUrl: string): number {
  const chars = String(dataUrl || '').length

  const estimated = Math.max(
    AUDIO_TRANSCRIBE_MIN_REQUEST_TIMEOUT_MS,
    Math.ceil(chars * AUDIO_TRANSCRIBE_TIMEOUT_MS_PER_CHAR)
  )

  return Math.max(
    Math.min(AUDIO_TRANSCRIBE_MAX_REQUEST_TIMEOUT_MS, estimated),
    Math.ceil(chars * AUDIO_TRANSCRIBE_LONG_TAKE_TIMEOUT_MS_PER_CHAR)
  )
}

// surface=declared serves the curated desktop schema; the dashboard consumes the raw plugin schema.
export function getMemoryProviderConfig(provider: string, profile?: ProfileScope): Promise<MemoryProviderConfig> {
  return hermesApi<MemoryProviderConfig>({
    ...capabilityScoped(profile),
    path: `/api/memory/providers/${encodeURIComponent(provider)}/config?surface=declared`
  })
}

export function saveMemoryProviderConfig(
  provider: string,
  values: Record<string, string>,
  profile?: ProfileScope
): Promise<{ ok: boolean }> {
  return hermesApi<{ ok: boolean }>({
    ...capabilityScoped(profile),
    path: `/api/memory/providers/${encodeURIComponent(provider)}/config?surface=declared`,
    method: 'PUT',
    body: { values }
  })
}

// Memory-provider OAuth connect (provider-keyed; 404s for providers without an
// OAuth flow). Profile-scoped: the grant lands in the active profile's config.
export function startMemoryProviderOAuth(provider: string, profile?: ProfileScope): Promise<MemoryProviderOAuthStatus> {
  return hermesApi<MemoryProviderOAuthStatus>({
    ...capabilityScoped(profile),
    path: `/api/memory/providers/${encodeURIComponent(provider)}/oauth/start`,
    method: 'POST'
  })
}

export function getMemoryProviderOAuthStatus(
  provider: string,
  profile?: ProfileScope
): Promise<MemoryProviderOAuthStatus> {
  return hermesApi<MemoryProviderOAuthStatus>({
    ...capabilityScoped(profile),
    path: `/api/memory/providers/${encodeURIComponent(provider)}/oauth/status`
  })
}

// ---------------------------------------------------------------------------
// Memory data + curator (parity with `hermes memory` / `hermes curator`).
// ---------------------------------------------------------------------------

export function getMemoryStatus(profile?: ProfileScope): Promise<MemoryStatusResponse> {
  return hermesApi<MemoryStatusResponse>({
    ...capabilityScoped(profile),
    path: '/api/memory'
  })
}

function pendingMemoryApi<T>(
  profile: ProfileScope | undefined,
  request: { body?: unknown; method?: 'GET' | 'POST'; path: string }
): Promise<T> {
  if (profile && typeof profile === 'object') {
    // Explicit OwnerScope (including frozen untagged `{ connectionId: null, profile }`):
    // route via `hermesApiAs` so an untagged half never inherits a newly switched ambient connection.
    return hermesApiAs<T>(
      {
        connectionId: (profile.connectionId ?? '').trim() || null,
        profile: (profile.profile ?? '').trim() || null
      },
      {
        ...(profile.authHost ? { authHost: true as const } : {}),
        priority: 'foreground',
        ...request
      }
    )
  }

  return hermesApi<T>({
    ...capabilityScoped(profile),
    ...request
  })
}

export function getPendingMemoryWrites(profile?: ProfileScope): Promise<PendingMemoryResponse> {
  return pendingMemoryApi<PendingMemoryResponse>(profile, {
    path: '/api/memory/pending'
  })
}

/** `pendingId` is an 8-hex record id or `all`; `ids` narrows an `all` batch to
 *  the exact records the user reviewed. */
export function approvePendingMemoryWrite(
  pendingId: string,
  profile?: ProfileScope,
  ids?: string[]
): Promise<PendingMemoryApproveResponse> {
  return pendingMemoryApi<PendingMemoryApproveResponse>(profile, {
    body: ids ? { ids } : {},
    method: 'POST',
    path: `/api/memory/pending/${encodeURIComponent(pendingId)}/approve`
  })
}

/** `pendingId` is an 8-hex record id or `all`; `ids` narrows an `all` batch to
 *  the exact records the user reviewed. */
export function discardPendingMemoryWrite(
  pendingId: string,
  profile?: ProfileScope,
  ids?: string[]
): Promise<PendingMemoryDiscardResponse> {
  return pendingMemoryApi<PendingMemoryDiscardResponse>(profile, {
    body: ids ? { ids } : {},
    method: 'POST',
    path: `/api/memory/pending/${encodeURIComponent(pendingId)}/discard`
  })
}

export function resetMemory(target: 'all' | 'memory' | 'user'): Promise<{ ok: boolean; deleted: string[] }> {
  return hermesApi<{ ok: boolean; deleted: string[] }>({
    ...profileScoped(),
    path: '/api/memory/reset',
    method: 'POST',
    body: { target }
  })
}

export function getCuratorStatus(): Promise<CuratorStatusResponse> {
  return hermesApi<CuratorStatusResponse>({
    ...profileScoped(),
    path: '/api/curator'
  })
}

export function setCuratorPaused(paused: boolean): Promise<{ ok: boolean; paused: boolean }> {
  return hermesApi<{ ok: boolean; paused: boolean }>({
    ...profileScoped(),
    path: '/api/curator/paused',
    method: 'PUT',
    body: { paused }
  })
}

export function runCurator(): Promise<ActionResponse> {
  return hermesApi<ActionResponse>({
    ...profileScoped(),
    path: '/api/curator/run',
    method: 'POST',
    body: {}
  })
}

export function restartGateway(profile?: ProfileScope): Promise<ActionResponse> {
  return hermesApi<ActionResponse>({
    ...capabilityScoped(profile),
    path: '/api/gateway/restart',
    method: 'POST'
  })
}

export function updateHermes(options?: {
  force?: boolean
  escalate?: boolean
  actionId?: string
  owner?: ResolvedOwner
}): Promise<ActionResponse> {
  const body: Record<string, unknown> = {}

  if (options?.force) {
    body.force = true
  }

  if (options?.escalate) {
    body.escalate = true
  }

  if (options?.actionId) {
    body.action_id = options.actionId
  }

  const request = {
    path: '/api/hermes/update',
    method: 'POST' as const,
    ...(Object.keys(body).length > 0 ? { body } : {})
  }

  return options?.owner
    ? hermesApiAs<ActionResponse>(options.owner, request)
    : hermesApi<ActionResponse>({ ...profileScoped(), ...request })
}

export function getUpdateActiveWork(owner?: ResolvedOwner): Promise<UpdateActiveWorkResponse> {
  const request = { path: '/api/hermes/update/active-work' }

  return owner
    ? hermesApiAs<UpdateActiveWorkResponse>(owner, request)
    : hermesApi<UpdateActiveWorkResponse>({ ...profileScoped(), ...request })
}

export function cancelHermesUpdate(
  options?: { owner?: ResolvedOwner; actionId?: string }
): Promise<CancelUpdateResponse> {
  const owner = options?.owner
  const actionId = options?.actionId
  const request = {
    path: '/api/hermes/update/cancel',
    method: 'POST' as const,
    ...(actionId ? { body: { action_id: actionId } } : {})
  }

  return owner
    ? hermesApiAs<CancelUpdateResponse>(owner, request)
    : hermesApi<CancelUpdateResponse>({ ...profileScoped(), ...request })
}

/** Query the connected backend's own update state. In remote mode this is the
 *  authoritative source for the backend's behind-count + "what's changed",
 *  distinct from the Electron client clone's git state. `passive` asks only an
 *  already-warm backend (main never dials, bootstraps or spawns for it);
 *  `timeoutMs` bounds the request for a caller the user is waiting on. */
export function checkHermesUpdate(
  force = false,
  owner?: ResolvedOwner,
  { passive, timeoutMs }: { passive?: boolean; timeoutMs?: number } = {}
): Promise<BackendUpdateCheckResponse> {
  const request = {
    path: `/api/hermes/update/check${force ? '?force=true' : ''}`,
    ...(passive ? { passive: true } : {}),
    ...(timeoutMs ? { timeoutMs } : {})
  }

  return owner
    ? hermesApiAs<BackendUpdateCheckResponse>(owner, request)
    : hermesApi<BackendUpdateCheckResponse>({ ...profileScoped(), ...request })
}

/** Persist the connected source backend's update channel (`stable` | `canary` | `main`)
 *  in its root config.yaml and return a fresh forced update check against that channel. */
export function setHermesUpdateChannel(
  channel: 'stable' | 'canary' | 'main',
  owner?: ResolvedOwner
): Promise<BackendUpdateCheckResponse> {
  const request = { path: '/api/hermes/update/channel', method: 'POST', body: { channel } }

  return owner
    ? hermesApiAs<BackendUpdateCheckResponse>(owner, request)
    : hermesApi<BackendUpdateCheckResponse>({ ...profileScoped(), ...request })
}

export function getActionStatus(
  name: string,
  lines = 200,
  profile?: ProfileScope,
  owner?: ResolvedOwner,
  actionId?: string
): Promise<ActionStatusResponse> {
  const actionQuery = actionId ? `&action_id=${encodeURIComponent(actionId)}` : ''
  const path = `/api/actions/${encodeURIComponent(name)}/status?lines=${Math.max(1, lines)}${actionQuery}`

  if (owner) {
    return hermesApiAs<ActionStatusResponse>(owner, { path })
  }

  return window.hermesDesktop.api<ActionStatusResponse>({
    ...capabilityScoped(profile),
    path
  })
}

/** The parts of the full update receipt that its summary leaves out. */
export interface UpdateReceiptDetail {
  action_id?: string | null
  /** Recorded when each stage ENDS (skipped ones too). */
  stages?: { name: string; outcome: string }[]
  stop_reason?: string | null
}

/** The full receipt of the machine's latest update, for the stages the status route's summary
 *  leaves out. It may be another run's: match `action_id` before believing it. */
export function getUpdateReceipt(owner: ResolvedOwner): Promise<{ receipt: UpdateReceiptDetail }> {
  return hermesApiAs(owner, { path: '/api/hermes/update/receipt' })
}

/** `owner` = the recording's owner, resolved when the mic opened: the audio is
 *  decoded on the backend its STT warm-up targeted. Omitted → the active scope.
 *  `handsFree`: an open-mic take, which comes back empty when nobody spoke in it. */
export function transcribeAudio(
  dataUrl: string,
  mimeType?: string,
  owner?: ResolvedOwner,
  handsFree = false
): Promise<AudioTranscriptionResponse> {
  const request = {
    path: handsFree ? '/api/audio/transcribe?purpose=conversation' : '/api/audio/transcribe',
    method: 'POST',
    body: {
      data_url: dataUrl,
      mime_type: mimeType
    },
    // Transcription blocks until provider STT, file handling, and response
    // encoding finish. Remote providers and long clips regularly exceed the
    // default 15s Electron backend timeout.
    timeoutMs: audioTranscribeRequestTimeoutMs(dataUrl)
  }

  return owner
    ? hermesApiAs<AudioTranscriptionResponse>(owner, request)
    : hermesApi<AudioTranscriptionResponse>({ ...profileScoped(), ...request })
}

/** Safari on iOS before 18.4 and macOS before 15.4 plays MP3 but not Ogg: the server then converts.
 *  Asked of the browser itself. Nothing is sent where Ogg plays, as on Desktop and in Chrome. */
function oggSupport(): { plays_ogg?: false } {
  const audio = typeof Audio === 'undefined' ? null : new Audio()

  return audio?.canPlayType('audio/mpeg') && !audio.canPlayType('audio/ogg; codecs="opus"') ? { plays_ogg: false } : {}
}

// `owner` = the speaking session's (connection, profile) — a Bot's own TTS
// voice on its own gateway; omitted halves → the active scope.
export function speakText(text: string, owner?: OwnerScope): Promise<AudioSpeakResponse> {
  return hermesApi<AudioSpeakResponse>({
    ...ownerScoped(owner),
    path: '/api/audio/speak',
    method: 'POST',
    body: { text, ...oggSupport() },
    // TTS blocks until provider synthesis, file read, and base64 encoding
    // finish. Remote providers and large messages regularly exceed the
    // default 15s Electron backend timeout.
    timeoutMs: audioSpeakRequestTimeoutMs(text)
  })
}

// Acquiring a lease pre-loads the configured TTS engine. For local engines
// that is a model load and, on a fresh install, a voice download — well past
// the default 15s Electron backend timeout.
export const AUDIO_TTS_LEASE_REQUEST_TIMEOUT_MS = 180_000

/**
 * Tell the backend a speech-output toggle flipped so it can warm the TTS engine
 * (`active: true`) or release it once no surface needs it (`active: false`).
 * `lease` names the toggle — `desktop:read-aloud`, `desktop:conversation`.
 */
/** `owner`: the agent whose engine the lease warms (a call's pinned agent); omitted, the active route. */
export function setTtsLease(lease: string, active: boolean, owner?: ResolvedOwner): Promise<AudioTtsLeaseResponse> {
  const request = {
    path: '/api/audio/tts-lease',
    method: 'POST',
    body: { active, lease },
    timeoutMs: AUDIO_TTS_LEASE_REQUEST_TIMEOUT_MS
  }

  return owner
    ? hermesApiAs<AudioTtsLeaseResponse>(owner, request)
    : hermesApi<AudioTtsLeaseResponse>({ ...profileScoped(), ...request })
}

// Same cold-start class as TTS: acquiring a lease pre-loads the local STT
// model (first-use download + load), which on CPU-bound hosts can exceed the
// transcription floor on its own (issue #105955). The desktop acquires when
// the mic opens so the load happens while the user is still speaking.
export const AUDIO_STT_LEASE_REQUEST_TIMEOUT_MS = 180_000

/**
 * Tell the backend a voice-input session started (`active: true`) so it can
 * warm the STT engine, or ended (`active: false`), which the backend only
 * acknowledges: the model stays loaded.
 * `lease` names the session — `desktop:voice-input:<renderer>`. `owner` is
 * the voice operation's owner, resolved once when it started, so a queued call
 * is never re-routed by a later gateway/profile switch.
 */
export function setSttLease(lease: string, active: boolean, owner: ResolvedOwner): Promise<AudioSttLeaseResponse> {
  return hermesApiAs<AudioSttLeaseResponse>(owner, {
    path: '/api/audio/stt-lease',
    method: 'POST',
    body: { active, lease },
    timeoutMs: AUDIO_STT_LEASE_REQUEST_TIMEOUT_MS
  })
}

export function getElevenLabsVoices(profile?: ProfileScope): Promise<ElevenLabsVoicesResponse> {
  return hermesApi<ElevenLabsVoicesResponse>({
    path: '/api/audio/elevenlabs/voices',
    ...capabilityScoped(profile)
  })
}

// ---------------------------------------------------------------------------
// Maintenance operations (parity with `hermes doctor` / `hermes security
// audit` / `hermes backup` / `hermes debug share` and the dashboard System
// page). All except debug share are spawn-based background actions tailed via
// getActionStatus().
//
// Every one carries the ambient profile: Electron pins the whole /api/ops
// family to the shared primary backend (connection-config's
// LOCAL_PRIMARY_SCOPED_ROUTES), so an unprofiled call acts on that backend's
// LAUNCH profile — and debug share uploads a home's logs and config.
// ---------------------------------------------------------------------------

export function runDoctor(): Promise<ActionResponse> {
  return hermesApi<ActionResponse>({ ...profileScoped(), path: '/api/ops/doctor', method: 'POST', body: {} })
}

export function runSecurityAudit(): Promise<ActionResponse> {
  return hermesApi<ActionResponse>({
    ...profileScoped(),
    path: '/api/ops/security-audit',
    method: 'POST',
    body: {}
  })
}

export function runBackup(): Promise<ActionResponse & { archive?: string }> {
  return hermesApi<ActionResponse & { archive?: string }>({
    ...profileScoped(),
    path: '/api/ops/backup',
    method: 'POST',
    body: {}
  })
}

// `owner` is resolved before the consent dialog opens: profile shortcuts stay
// live behind it, so the ambient scope at upload time may be another profile.
export function runDebugShare(owner: ResolvedOwner): Promise<DebugShareResponse> {
  return hermesApiAs<DebugShareResponse>(owner, {
    path: '/api/ops/debug-share',
    method: 'POST',
    // Only called after the user confirmed the Nous-private notice. `nous_consent`, not the old
    // `consent`: an older backend refuses this body (400) instead of publishing a public paste.
    body: { nous_consent: true },
    // Synchronous: collect the full logs and upload them to Nous diagnostics storage.
    timeoutMs: 120_000
  })
}

// A backend from before the private debug share knows only the public-paste `consent` field, so it
// refuses `nous_consent` with this 400. Nothing was uploaded; the fix is updating Hermes on that
// machine, not retrying. The current backend's own refusal names `nous_consent` and is not this.
export function isPreNousDebugShareRefusal(error: unknown): boolean {
  const message = error instanceof Error ? error.message : String(error ?? '')

  return /\b400\b/.test(message) && message.includes('(consent: true)') && !message.includes('nous_consent')
}
