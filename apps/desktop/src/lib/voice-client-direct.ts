import { hermesApiAs, type OwnerScope, ownerScoped, type ResolvedOwner } from '@/api/client'
import { getApiRequestConnection, getApiRequestProfile, hermesApi } from '@/hermes'
import { unlessNobodySpoke } from '@/lib/voice-speech-check'
import { isVoiceStopCommand } from '@/lib/voice-stop-word'

/**
 * Client-direct voice: call the active profile's STT/TTS providers straight
 * from the desktop, cutting the audio relay hop through the gateway.
 *
 * The gateway stays the single source of truth for WHICH provider and WHICH
 * credentials to use — `GET /api/audio/voice-config` returns the same
 * resolution the gateway's own relay endpoints would apply (see
 * `speech/voice/client_config.py`). This module only executes the provider
 * call locally. Direction of travel:
 *
 *   mic → provider (audio up, once) → text → gateway   (STT)
 *   gateway → text (already streaming) → provider → speaker   (TTS)
 *
 * Keys live in renderer MEMORY only — never persisted, never logged. A
 * provider that can only run on the gateway host resolves to
 * `{mode:'relay'}` and callers fall back to the existing relay endpoints.
 */

export interface DirectSttConfig {
  mode: 'direct'
  wire: 'elevenlabs-stt' | 'openai-multipart' | 'xai-stt'
  provider: string
  base_url: string
  api_key: string
  model: null | string
  language: null | string
  /** Seconds the gateway allows one transcription request (`stt.openai.timeout`); absent on older backends. */
  timeout_s?: null | number
  /** Silence-hallucination contract the relay path applies (`is_whisper_hallucination`);
   *  absent on older backends — a matching transcript is still returned as-is then. */
  hallucination_filter?: null | { keep?: string[]; phrases: string[]; repeat_regex: string }
  /** Form fields the relay sends for the same settings, sent as they are; absent on older backends. */
  extra_fields?: Record<string, string>
  /** The provider's display name for errors, the same one the relay path uses; absent on older backends. */
  label?: string
}

export interface DirectTtsConfig {
  mode: 'direct'
  wire: 'elevenlabs-tts' | 'openai-speech'
  provider: string
  base_url: string
  api_key: string
  model: null | string
  voice: null | string
  speed: null | number
  /** tts.streaming.min_len — shortest first sentence (chars) cut on its own; absent on older backends. */
  min_len?: null | number
  /** Optional tts.openai fields the server forwards verbatim (lang_code, consent_attestation). */
  extra_body?: Record<string, unknown>
  /** tts.openai.pcm_sample_rate: the rate a compatible server streams PCM at; absent on older backends. */
  pcm_sample_rate?: null | number
  /** The gateway itself can synthesize, which `available` does not say here; absent on older backends. */
  relay_available?: boolean
}

interface RelayConfig {
  mode: 'relay'
  reason?: string
}

export interface VoiceClientConfig {
  /** `streaming`: the host serves live dictation over /api/audio/transcribe-stream (stt.streaming).
   *  `streaming_conversation`: the same wire serves Voice Chat turns (voice.streaming_stt). */
  stt: (DirectSttConfig | RelayConfig) & {
    /** No live wire, but the host re-transcribes the take for display-only live words (preview.py). */
    preview?: boolean
    preview_conversation?: boolean
    streaming?: boolean
    streaming_conversation?: boolean
  }
  /** `available`: the agent can speak at all (its text_to_speech check); absent on older backends. */
  tts: (DirectTtsConfig | RelayConfig) & { available?: boolean }
}

// ---------------------------------------------------------------------------
// Config fetch + cache. Keyed by (connection, profile) so a profile/backend
// switch never reuses another scope's credentials; TTL'd so a config change
// on the gateway propagates within a minute without a per-utterance fetch.
// ---------------------------------------------------------------------------

const CONFIG_TTL_MS = 60_000
let cached: { key: string; at: number; config: VoiceClientConfig } | null = null
let inflight: { key: string; promise: Promise<null | VoiceClientConfig> } | null = null

// `owner` is the speaking session's (connection, profile) — a Bot chat runs
// on its own profile, on its own gateway; missing halves → the active scope.
function scopeKey(owner?: OwnerScope): string {
  return `${owner?.connectionId || getApiRequestConnection() || 'local'}::${owner?.profile || getApiRequestProfile() || 'default'}`
}

/** Drop cached credentials (used by tests; scope changes rotate the key). */
export function clearVoiceClientConfigCache(): void {
  cached = null
  inflight = null
}

export async function fetchVoiceClientConfig(owner?: OwnerScope): Promise<null | VoiceClientConfig> {
  // hermesApi carries connectionScoped(); profileScoped() adds the profile —
  // the same routing every relay audio call uses, so the config comes from
  // the backend the user is actually talking to.
  return loadVoiceClientConfig(scopeKey(owner), () =>
    hermesApi<VoiceConfigResponse>({ ...ownerScoped(owner), path: '/api/audio/voice-config' })
  )
}

/** The config for an owner resolved once for a whole voice operation: the
 *  lookup cannot drift to whatever scope is ambient by the time it runs. */
export async function fetchVoiceClientConfigFor(owner: ResolvedOwner): Promise<null | VoiceClientConfig> {
  return loadVoiceClientConfig(`${owner.connectionId || 'local'}::${owner.profile || 'default'}`, () =>
    hermesApiAs<VoiceConfigResponse>(owner, { path: '/api/audio/voice-config' })
  )
}

type VoiceConfigResponse = { ok: boolean } & VoiceClientConfig

/**
 * Whether a provider address names a server other than the one that served this page. In the Webapp
 * the page's own origin is the gateway, which has its own audio relay.
 *
 * The address is read the way a request reads it: with the start of the endpoint path added, and
 * against the page. `http:host` is a full address on its own but a relative path on an http page, so
 * both readings have to agree. A browser can load an `http:` address over https when the page itself
 * is https, so there the two count as the same server.
 */
function hasOwnAddress(baseUrl: string): boolean {
  try {
    const address = `${baseUrl.replace(/\/+$/, '')}/`
    const url = new URL(address)

    if (!['http:', 'https:'].includes(url.protocol) || url.origin !== new URL(address, document.baseURI).origin) {
      return false
    }

    if (window.location.protocol === 'https:') {
      url.protocol = 'https:'
    }

    return url.origin !== window.location.origin
  } catch {
    return false
  }
}

/**
 * A direct entry without an address of its own uses the gateway's relay. Its live dictation flags are
 * about the gateway already; speech is available there when the gateway itself can synthesize.
 */
function directOrRelay({ stt, tts }: VoiceClientConfig): VoiceClientConfig {
  return {
    stt:
      stt.mode === 'direct' && !hasOwnAddress(stt.base_url)
        ? {
            mode: 'relay',
            preview: stt.preview,
            preview_conversation: stt.preview_conversation,
            streaming: stt.streaming,
            streaming_conversation: stt.streaming_conversation
          }
        : stt,
    tts: tts.mode === 'direct' && !hasOwnAddress(tts.base_url) ? { mode: 'relay', available: tts.relay_available } : tts
  }
}

async function loadVoiceClientConfig(
  key: string,
  fetchConfig: () => Promise<VoiceConfigResponse>
): Promise<null | VoiceClientConfig> {
  if (cached && cached.key === key && Date.now() - cached.at < CONFIG_TTL_MS) {
    return cached.config
  }

  if (inflight && inflight.key === key) {
    return inflight.promise
  }

  const promise = (async () => {
    try {
      const response = await fetchConfig()

      if (!response?.ok || !response.stt || !response.tts) {
        return null
      }

      const config = directOrRelay(response)
      cached = { key, at: Date.now(), config }

      return config
    } catch {
      // Older backend without the endpoint / transient failure → relay.
      return null
    } finally {
      inflight = null
    }
  })()

  inflight = { key, promise }

  return promise
}

// ---------------------------------------------------------------------------
// STT — audio blob → transcript, provider-direct.
// ---------------------------------------------------------------------------

function sttFileName(audio: Blob): string {
  const subtype = (audio.type.split(';')[0].split('/')[1] || 'webm').toLowerCase()

  return `recording.${subtype === 'mpeg' ? 'mp3' : subtype}`
}

/** The name STT errors give the provider: the backend's label (one source with the relay path). */
const sttLabel = (stt: DirectSttConfig) => stt.label || stt.provider

async function providerErrorText(response: Response): Promise<string> {
  return providerErrorBody(await response.text().catch(() => ''))
}

function providerErrorBody(body: string): string {
  try {
    const parsed = JSON.parse(body)
    const detail = parsed?.error?.message ?? parsed?.detail ?? parsed?.error

    if (typeof detail === 'string' && detail) {
      return detail
    }
  } catch {
    // fall through to raw body
  }

  return body.slice(0, 300)
}

function transcriptFromSttJson(payload: unknown): string {
  if (!payload || typeof payload !== 'object' || Array.isArray(payload)) {
    throw new Error('Invalid transcription response')
  }

  const result = payload as Record<string, unknown>

  if (result.error != null || result.detail != null) {
    throw new Error('Transcription provider returned an error response')
  }

  if (typeof result.text !== 'string') {
    throw new Error('Invalid transcription response')
  }

  return result.text.trim()
}

// Conservative allowlist for speculative decoding of an already-extracted
// transcript string (e.g. Bifrost double-encoding). A text-only object is
// indistinguishable from a minimal nested envelope, so we unwrap it; any
// unfamiliar key stops unwrapping so dictated literal JSON stays intact.
const nestedTranscriptFields = new Set([
  'text',
  'usage',
  'logprobs',
  'language',
  'languages',
  'duration',
  'segments',
  'words',
  'task',
  'model',
  'finish_reason',
  'extra_fields',
  'x_groq'
])

function hasOnlyNestedTranscriptFields(payload: object): boolean {
  return Object.keys(payload).every(key => nestedTranscriptFields.has(key))
}

function isJsonContentType(contentType?: null | string): boolean {
  const mediaType = (contentType || '').split(';', 1)[0].trim().toLowerCase()

  return (
    mediaType === 'application/json' ||
    mediaType === 'text/json' ||
    /^[a-z0-9!#$&^_.+-]+\/[a-z0-9!#$&^_.+-]+\+json$/.test(mediaType)
  )
}

// When no explicit JSON Content-Type is present (e.g. a bare-string/text-plain
// response or a direct body-only call), treat the outer object as a provider
// envelope only if all keys are recognized transcription fields (including
// nullish `error`/`detail` slots already validated by `transcriptFromSttJson`).
function isRecognizedOuterEnvelope(payload: object): boolean {
  return Object.keys(payload).every(key => nestedTranscriptFields.has(key) || key === 'error' || key === 'detail')
}

/**
 * Normalize an OpenAI-compatible transcription HTTP body to spoken text.
 *
 * The direct request asks for `response_format=json` — OpenRouter rejects
 * `text` (HTTP 400, "Only json and verbose_json are supported") and every
 * OpenAI-compatible endpoint accepts `json`. OpenAI/Groq answer
 * `{ text }`; an endpoint that ignores the flag and returns a bare string is
 * kept as-is; Mistral Voxtral's JSON `{ text, model, usage, ... }` is
 * unwrapped instead of dumped into the Desktop composer as raw JSON.
 * Some gateways (observed on Bifrost) double-encode: the outer `{ text }`
 * holds a *string* that is itself a JSON `{ text, usage }` envelope.
 * Outer transport-envelope extraction is kept separate from the conservative
 * nested check so provider metadata (and empty-text silence) still unwraps
 * while dictated literal JSON stays intact.
 */
export function transcriptFromOpenAiMultipartBody(body: string, contentType?: null | string): string {
  const trimmed = String(body || '').trim()

  if (!trimmed) {
    return ''
  }

  if (trimmed.startsWith('{')) {
    let parsed: unknown

    try {
      parsed = JSON.parse(trimmed)
    } catch {
      // JSON-looking speech remains literal, but parsed provider errors must throw.
      return trimmed
    }

    if (
      parsed &&
      typeof parsed === 'object' &&
      !Array.isArray(parsed) &&
      ('text' in parsed || 'error' in parsed || 'detail' in parsed)
    ) {
      const text = transcriptFromSttJson(parsed) // Validate provider errors before considering literal speech.

      if (isJsonContentType(contentType) || isRecognizedOuterEnvelope(parsed)) {
        return unwrapNestedTranscript(text)
      }

      return trimmed
    }
  }

  return trimmed
}

function unwrapNestedTranscript(text: string): string {
  let transcript = text

  for (let depth = 0; depth < 8 && transcript.startsWith('{'); depth += 1) {
    let parsed: unknown

    try {
      parsed = JSON.parse(transcript)
    } catch {
      break
    }

    if (
      !parsed ||
      typeof parsed !== 'object' ||
      Array.isArray(parsed) ||
      !('text' in parsed) ||
      typeof parsed.text !== 'string'
    ) {
      break
    }

    if (!hasOnlyNestedTranscriptFields(parsed)) {
      break
    }

    transcript = parsed.text.trim() // an empty inner layer is silence, not JSON
  }

  return transcript
}

const DEFAULT_STT_TIMEOUT_S = 60

/** Same budget the gateway's own transcription client uses (`stt.openai.timeout`, default 60 s). */
export function sttTimeoutSeconds(stt: Pick<DirectSttConfig, 'timeout_s'>): number {
  const value = Number(stt.timeout_s)

  return Number.isFinite(value) && value > 0 ? value : DEFAULT_STT_TIMEOUT_S
}

/**
 * The relay path's Whisper-silence filter (`is_whisper_hallucination`,
 * speech/voice_mode_transcript.py): empty, an exact known hallucination
 * (lowercased, trailing `.!` and emoji stripped), only fillers and sign-offs
 * ("Thank you. Thank you."), or only a sound caption ("**BEEP**"). A client-direct transcript must agree with a
 * relayed one instead of submitting "thank you" on silence as a real turn.
 * No filter on the config (older backend) → the transcript passes through.
 */
export function isSttSilenceHallucination(
  transcript: string,
  filter: DirectSttConfig['hallucination_filter']
): boolean {
  if (!filter) {
    return false
  }

  const cleaned = transcript.trim().toLowerCase()

  if (!cleaned) {
    return true
  }

  // A configured `voice.stop_phrases` entry, matched like the relay's `is_voice_stop_phrase`.
  if (filter.keep && isVoiceStopCommand(transcript, { mode: 'custom', phrases: filter.keep })) {
    return false
  }

  // Trailing `.!` and emoji only, like the relay's `_TRAILING_MARKS_RE`, so an
  // internal period (`thank. you`) stays internal and the transcript stays
  // a real turn on both paths, never just one.
  if (filter.phrases.includes(cleaned.replace(/(?:[.!\s\u2600-\u27bf\u{1f300}-\u{1faff}]|\ufe0f)+$/u, ''))) {
    return true
  }

  try {
    return new RegExp(filter.repeat_regex, 'i').test(cleaned)
  } catch {
    return false
  }
}

/** The renderer can lose its route to a provider the gateway can still reach. The gateway
 *  can also transcode a rejected recording (speech/transcription/cloud.py). */
export class DirectSttError extends Error {
  readonly reason: 'network' | 'timeout' | number
  readonly modelGone: boolean

  constructor(reason: 'network' | 'timeout' | number, message: string, modelGone = false) {
    super(message)
    this.reason = reason
    this.modelGone = modelGone
  }

  get canRelay(): boolean {
    return (
      this.modelGone ||
      this.reason === 'network' ||
      this.reason === 'timeout' ||
      this.reason >= 500 ||
      this.reason === 415 ||
      (this.reason === 400 && /invalid file|unsupported (?:audio|file|format)|corrupted audio/i.test(this.message))
    )
  }
}

/**
 * `fetch` with the STT deadline. A slow or wedged endpoint otherwise keeps the
 * dictation UI in "transcribing" forever — the browser applies no timeout of
 * its own to a POST that never answers.
 */
async function sttFetch(
  stt: DirectSttConfig,
  url: string,
  { onHeaders, ...init }: RequestInit & { onHeaders?: (headers: Headers) => void }
): Promise<string> {
  const seconds = sttTimeoutSeconds(stt)
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), seconds * 1000)
  let response: Response | undefined

  try {
    response = await fetch(url, { ...init, signal: controller.signal })
    // Headers alone do not finish a transcription. Keep the same deadline while
    // reading success AND error bodies, and let read failures reach the caller.
    const body = await response.text()

    if (!response.ok) {
      // OpenAI answers 404 for a model it has shut down. The gateway knows the
      // replacement, so relay this take and re-read the config for the next one.
      const modelGone = response.status === 404 && stt.provider === 'openai'

      if (modelGone) {
        clearVoiceClientConfigCache()
      }

      throw new DirectSttError(
        response.status,
        `${sttLabel(stt)} STT error (HTTP ${response.status}): ${providerErrorBody(body)}`,
        modelGone
      )
    }

    onHeaders?.(response.headers)

    return body
  } catch (error) {
    if (controller.signal.aborted) {
      throw new DirectSttError(
        response && !response.ok ? response.status : 'timeout',
        `Transcription timed out after ${seconds}s (${sttLabel(stt)} did not answer)`
      )
    }

    if (!response || (response.ok && error instanceof TypeError)) {
      throw new DirectSttError('network', `Could not reach ${sttLabel(stt)} for transcription`)
    }

    throw error
  } finally {
    clearTimeout(timer)
  }
}

function setExtraFields(form: FormData, fields: DirectSttConfig['extra_fields']): void {
  for (const [name, value] of Object.entries(fields ?? {})) {
    form.set(name, value)
  }
}

/** Multipart body for xAI `POST /v1/stt`. */
function xaiSttForm(audio: Blob, stt: DirectSttConfig): FormData {
  const form = new FormData()

  if (stt.model) {
    form.set('model', stt.model)
  }

  if (stt.language) {
    form.set('language', stt.language)
  }

  // Older backends: xAI rejects format=true without a language (HTTP 400), so auto-detect drops the flag.
  setExtraFields(form, stt.extra_fields ?? (stt.language ? { format: 'true' } : {}))
  // xAI's API reference: the file "must be the last field in the multipart form".
  form.set('file', audio, sttFileName(audio))

  return form
}

/**
 * Transcribe provider-direct. Returns the transcript ('' = silence), or null
 * when the profile's provider isn't client-callable — the caller relays.
 * A failed request throws so the recording owner can decide whether to relay.
 * `owner` pins the provider config to the
 * recording's owner (resolved when the mic opened); omitted → the active scope.
 * `handsFree`: an open-mic take; '' when the owner's machine hears no speech in it.
 */
export async function transcribeAudioClientDirect(
  audio: Blob,
  owner?: ResolvedOwner,
  handsFree = false
): Promise<null | string> {
  const config = await (owner ? fetchVoiceClientConfigFor(owner) : fetchVoiceClientConfig())
  const stt = config?.stt

  if (!stt || stt.mode !== 'direct') {
    return null
  }

  const words = transcribeWithProvider(audio, stt)

  return handsFree ? unlessNobodySpoke(words, audio, owner) : words
}

async function transcribeWithProvider(audio: Blob, stt: DirectSttConfig): Promise<null | string> {
  if (stt.wire === 'openai-multipart') {
    let contentType: null | string = null
    const form = new FormData()
    form.set('file', audio, sttFileName(audio))

    if (stt.model) {
      form.set('model', stt.model)
    }

    // `json`, never `text`: OpenRouter 400s on "text" and every OpenAI-compatible
    // endpoint accepts json (the parser unwraps `{ text }` and still tolerates a
    // bare-string body). A hardcoded format is a 400 on every dictation elsewhere.
    form.set('response_format', 'json')

    if (stt.model === 'gpt-transcribe') {
      // Takes a list, one code per item: "en, ko" as a single code is an HTTP 400.
      for (const code of (stt.language ?? '').split(',')) {
        if (code.trim()) {
          form.append('languages[]', code.trim())
        }
      }
    } else if (stt.language) {
      form.set('language', stt.language)
    }

    setExtraFields(form, stt.extra_fields)

    const body = await sttFetch(stt, `${stt.base_url.replace(/\/+$/, '')}/audio/transcriptions`, {
      method: 'POST',
      headers: { Authorization: `Bearer ${stt.api_key}` },
      body: form,
      onHeaders: headers => {
        contentType = headers.get('content-type')
      }
    })

    const transcript = transcriptFromOpenAiMultipartBody(body, contentType)

    // Silence hallucination ("thank you" on quiet audio): treat as silence,
    // exactly like the relay endpoint, instead of submitting a phantom turn.
    return isSttSilenceHallucination(transcript, stt.hallucination_filter) ? '' : transcript
  }

  if (stt.wire === 'xai-stt') {
    const body = await sttFetch(stt, `${stt.base_url.replace(/\/+$/, '')}/stt`, {
      method: 'POST',
      headers: { Authorization: `Bearer ${stt.api_key}` },
      body: xaiSttForm(audio, stt)
    })

    const transcript = transcriptFromSttJson(JSON.parse(body))

    // Silence hallucination: same contract as the relay endpoint.
    return isSttSilenceHallucination(transcript, stt.hallucination_filter) ? '' : transcript
  }

  if (stt.wire === 'elevenlabs-stt') {
    const form = new FormData()
    form.set('file', audio, sttFileName(audio))

    if (stt.model) {
      form.set('model_id', stt.model)
    }

    if (stt.language) {
      form.set('language_code', stt.language)
    }

    // Without the field ElevenLabs labels noises ("[clicking]") in the words: off, as on the relay.
    setExtraFields(form, { tag_audio_events: 'false', ...stt.extra_fields })

    const body = await sttFetch(stt, `${stt.base_url.replace(/\/+$/, '')}/speech-to-text`, {
      method: 'POST',
      headers: { 'xi-api-key': stt.api_key },
      body: form
    })

    const transcript = transcriptFromSttJson(JSON.parse(body))

    // Silence hallucination: same contract as the relay endpoint.
    return isSttSilenceHallucination(transcript, stt.hallucination_filter) ? '' : transcript
  }

  return null
}

// ---------------------------------------------------------------------------
// TTS — text → audio bytes, provider-direct. One call per sentence/segment;
// the playback queue in voice-playback.ts owns ordering and barge-in.
// ---------------------------------------------------------------------------

/** Resolve the profile's TTS config when it is client-callable, else null. */
export async function directTtsConfig(owner?: OwnerScope): Promise<DirectTtsConfig | null> {
  const config = await fetchVoiceClientConfig(owner)

  return config?.tts && config.tts.mode === 'direct' ? config.tts : null
}

/** A provider's refusal of a synthesis request; `status` tells a rejected key (401/403) apart. */
export class TtsProviderError extends Error {
  readonly provider: string
  readonly status: number

  constructor(provider: string, status: number, detail: string) {
    super(`${provider} TTS error (HTTP ${status}): ${detail}`)
    this.name = 'TtsProviderError'
    this.provider = provider
    this.status = status
  }
}

/** Raw PCM from a streaming wire: 24 kHz unless the endpoint says otherwise, mono, signed 16-bit LE. */
export const DIRECT_PCM_SAMPLE_RATE = 24_000

const positiveRate = (value: unknown): null | number => {
  const rate = Number(value)

  return Number.isInteger(rate) && rate > 0 ? rate : null
}

/**
 * The rate a PCM stream plays at, as the server path picks it (speech/synthesis/streaming.py):
 * the rate the response reports (`X-Audio-Sample-Rate`, or `rate=` in its Content-Type), else
 * `tts.openai.pcm_sample_rate`, else 24 kHz. ElevenLabs is asked for 24 kHz by name.
 */
export function directPcmSampleRate(tts: DirectTtsConfig, headers?: Headers): number {
  if (tts.wire === 'elevenlabs-tts') {
    return DIRECT_PCM_SAMPLE_RATE
  }

  const reported =
    positiveRate(headers?.get('x-audio-sample-rate')) ??
    positiveRate(/(?:^|[;\s])rate\s*=\s*(\d+)/i.exec(headers?.get('content-type') ?? '')?.[1])

  return reported ?? positiveRate(tts.pcm_sample_rate) ?? DIRECT_PCM_SAMPLE_RATE
}

type TtsFormat = 'mp3' | 'pcm'

interface TtsRequest {
  body: Record<string, unknown>
  headers: Record<string, string>
  url: string
}

const TTS_REQUESTS: Record<
  DirectTtsConfig['wire'],
  (tts: DirectTtsConfig, text: string, format: TtsFormat) => TtsRequest
> = {
  'openai-speech': (tts, text, format) => ({
    body: {
      ...(tts.extra_body ?? {}),
      model: tts.model,
      voice: tts.voice,
      input: text,
      response_format: format,
      ...(tts.speed && tts.speed !== 1 ? { speed: tts.speed } : {})
    },
    headers: { Authorization: `Bearer ${tts.api_key}`, 'Content-Type': 'application/json' },
    url: `${tts.base_url.replace(/\/+$/, '')}/audio/speech`
  }),
  'elevenlabs-tts': (tts, text, format) => ({
    body: { text, model_id: tts.model },
    headers: {
      'xi-api-key': tts.api_key,
      'Content-Type': 'application/json',
      Accept: format === 'pcm' ? 'audio/pcm' : 'audio/mpeg'
    },
    url:
      `${tts.base_url.replace(/\/+$/, '')}/text-to-speech/${encodeURIComponent(tts.voice || '')}` +
      (format === 'pcm' ? `/stream?output_format=pcm_${DIRECT_PCM_SAMPLE_RATE}` : '')
  })
}

/** Wires that stream raw PCM as it is synthesized. OpenAI's own endpoint does;
 *  other OpenAI-compatible hosts (DeepInfra) are only known to return whole files. */
export function directTtsStreamsPcm(tts: DirectTtsConfig): boolean {
  return tts.wire === 'elevenlabs-tts' || (tts.wire === 'openai-speech' && tts.provider === 'openai')
}

// How long a provider may take to start answering a synthesis request: the gateway's own TTS
// clients use a fixed 60 s too. Without it a wedged endpoint leaves the reply "speaking" forever.
const TTS_RESPONSE_TIMEOUT_MS = 60_000

async function ttsFetch(tts: DirectTtsConfig, text: string, format: TtsFormat, signal?: AbortSignal) {
  const build = TTS_REQUESTS[tts.wire]

  if (!build) {
    throw new Error(`Unknown TTS wire: ${(tts as { wire?: string }).wire}`)
  }

  const request = build(tts, text, format)
  // The deadline covers the wait for the answer only: a streamed PCM body keeps flowing past it.
  const deadline = new AbortController()
  const timer = setTimeout(() => deadline.abort(), TTS_RESPONSE_TIMEOUT_MS)
  let response: Response

  try {
    response = await fetch(request.url, {
      method: 'POST',
      headers: request.headers,
      body: JSON.stringify(request.body),
      signal: signal ? AbortSignal.any([signal, deadline.signal]) : deadline.signal
    })
  } catch (error) {
    if (deadline.signal.aborted && !signal?.aborted) {
      throw new Error(
        `Speech synthesis timed out after ${TTS_RESPONSE_TIMEOUT_MS / 1000}s (${tts.provider} did not answer)`
      )
    }

    throw error
  } finally {
    clearTimeout(timer)
  }

  if (!response.ok) {
    const provider = tts.wire === 'elevenlabs-tts' ? 'ElevenLabs' : tts.provider
    throw new TtsProviderError(provider, response.status, await providerErrorText(response))
  }

  return response
}

/** Synthesize one text segment to audio bytes (mp3). Throws on provider rejection. */
export async function synthesizeSpeechClientDirect(
  tts: DirectTtsConfig,
  text: string,
  signal?: AbortSignal
): Promise<ArrayBuffer> {
  return (await ttsFetch(tts, text, 'mp3', signal)).arrayBuffer()
}

/** Synthesize one segment as a PCM byte stream; chunks arrive as the provider produces them, so
 *  playback can start on the first one. `onRate` hears the stream's rate before the first chunk. */
export async function* streamSpeechClientDirect(
  tts: DirectTtsConfig,
  text: string,
  signal?: AbortSignal,
  onRate?: (sampleRate: number) => void
): AsyncGenerator<Uint8Array> {
  const response = await ttsFetch(tts, text, 'pcm', signal)
  onRate?.(directPcmSampleRate(tts, response.headers))

  if (!response.body) {
    yield new Uint8Array(await response.arrayBuffer())

    return
  }

  const reader = response.body.getReader()

  try {
    for (;;) {
      const { done, value } = await reader.read()

      if (done) {
        return
      }

      if (value?.length) {
        yield value
      }
    }
  } finally {
    reader.releaseLock()
  }
}
