import { capabilityScoped, type ProfileScope, profileScoped } from '@/api/client'
import { hermesApi } from '@/hermes'

/** The live (speech-to-speech) engines — `speech/voice/live_engines.py::LIVE_ENGINES`. */
export const LIVE_ENGINE_MODES = ['gpt-live', 'grok-live', 'gemini-live', 'elevenlabs-live'] as const

export type LiveEngineMode = (typeof LIVE_ENGINE_MODES)[number]

/** The subscription sign-in that also runs an engine (GPT-Live on ChatGPT, Grok Voice on a
 *  SuperGrok / X Premium+ account). Gemini Live has none: no Google plan covers Live. */
export const LIVE_ENGINE_SIGN_IN: Partial<
  Record<LiveEngineMode, { account: string; authKey: string; nous?: boolean; plan: string; provider: string }>
> = {
  // `nous`: the Nous tool gateway also runs GPT-Live on the user's paid Nous credits.
  'gpt-live': {
    account: 'ChatGPT',
    authKey: 'voice.gpt_live.auth',
    nous: true,
    plan: 'ChatGPT',
    provider: 'openai-codex'
  },
  'grok-live': { account: 'xAI', authKey: 'voice.grok_live.auth', plan: 'SuperGrok / X Premium+', provider: 'xai-oauth' }
}

/** The env key each live engine reads; a missing-key row opens Providers → API keys on that
 *  vendor's card (GPT-Live's Nous-credits route needs no key of the user's). */
const ENGINE_KEY: Record<LiveEngineMode, string> = {
  'elevenlabs-live': 'ELEVENLABS_API_KEY',
  'gemini-live': 'GEMINI_API_KEY',
  'gpt-live': 'OPENAI_API_KEY',
  'grok-live': 'XAI_API_KEY'
}

/** Settings → Providers → API keys, scrolled to and expanding `mode`'s vendor key. */
export function engineKeyRoute(mode: LiveEngineMode): string {
  return `/settings?${new URLSearchParams({ key: ENGINE_KEY[mode], pview: 'keys', tab: 'providers' })}`
}

/** `voice.voice_chat_mode`: `auto` resolves to the first live engine with a key, else chained. */
export type VoiceChatMode = 'auto' | 'chained' | LiveEngineMode

/** Whose account each live engine runs on (brand names, not translated). */
export const LIVE_ENGINE_VENDOR: Record<LiveEngineMode, string> = {
  'elevenlabs-live': 'ElevenLabs',
  'gemini-live': 'Google',
  'gpt-live': 'OpenAI',
  'grok-live': 'xAI'
}

export function isLiveEngineMode(mode: unknown): mode is LiveEngineMode {
  return typeof mode === 'string' && (LIVE_ENGINE_MODES as readonly string[]).includes(mode)
}

/** `voice.<engine>.auth`: which credential a live engine runs on (`speech/voice/live_auth.py`);
 *  `nous` only for an engine whose `LIVE_ENGINE_SIGN_IN` row says `nous`. */
export const LIVE_AUTH_MODES = ['auto', 'subscription', 'api_key', 'nous'] as const

export type LiveAuthMode = (typeof LIVE_AUTH_MODES)[number]

export interface LiveEngineStatus {
  available: boolean
  reason: null | string
  /** Which credential the engine runs on (e.g. `ChatGPT subscription`); null without one. */
  source: null | string
  model: string
  voice: string
  /** The configured preference; `api_key` for an engine no subscription covers. Absent from a
   *  backend that predates the choice. */
  auth?: LiveAuthMode
  /** Which credentials the profile holds (never the credentials); `nous` from an engine with a
   *  Nous route (a paid Nous account can run it). */
  credentials?: { apiKey: boolean; nous?: boolean; subscription: boolean }
  /** `refresh`: the Nous login has expired and the next call refreshes it (not verified yet). */
  nousLogin?: 'ready' | 'refresh'
}

/** A credential a live engine runs on (`speech/voice/live_auth.py` `KIND_*`). */
export type LiveCredentialKind = 'api_key' | 'nous' | 'subscription'

const LIVE_CREDENTIAL_KINDS: readonly LiveCredentialKind[] = ['api_key', 'nous', 'subscription']

/** A call that moved off a credential Auto tried earlier (`auth_fallback` on the session answer):
 *  that credential could not take it, so it runs on the next one. */
export interface LiveAuthFallback {
  reason: 'quota' | 'refused'
  detail: string
  /** Which credential could not take the call. */
  from: LiveCredentialKind
  /** Where the call moved. */
  to: LiveCredentialKind
}

function credentialKind(raw: unknown, otherwise: LiveCredentialKind): LiveCredentialKind {
  return LIVE_CREDENTIAL_KINDS.find(kind => kind === raw) ?? otherwise
}

export function parseAuthFallback(raw: unknown): LiveAuthFallback | null {
  if (!raw || typeof raw !== 'object') {
    return null
  }

  const record = raw as Record<string, unknown>

  return {
    detail: typeof record.detail === 'string' ? record.detail : '',
    from: credentialKind(record.from, 'subscription'),
    reason: record.reason === 'quota' ? 'quota' : 'refused',
    to: credentialKind(record.to, 'api_key')
  }
}

export interface VoiceLiveStatus {
  /** What config says (`auto` stays `auto`). */
  selected: VoiceChatMode
  /** What the next conversation mounts: `auto` resolved, never `auto`. */
  mode: Exclude<VoiceChatMode, 'auto'>
  /** Readiness of `mode`'s engine. */
  available: boolean
  reason: null | string
  model: string
  voice: string
  /** `voice.greeting`: the voice greets on connect. */
  greeting: boolean
  /** Every engine the backend knows, under the talked-to profile's keys. */
  engines: Partial<Record<LiveEngineMode, LiveEngineStatus>>
}

export interface LiveHistoryMessage {
  type: 'message'
  role: 'assistant' | 'developer' | 'user'
  content: Array<{ type: 'input_text' | 'output_text'; text: string }>
}

function parseEngineStatus(raw: unknown): LiveEngineStatus | undefined {
  if (!raw || typeof raw !== 'object') {
    return undefined
  }

  const record = raw as Record<string, unknown>
  const held =
    record.credentials && typeof record.credentials === 'object' ? (record.credentials as Record<string, unknown>) : null

  return {
    ...((LIVE_AUTH_MODES as readonly unknown[]).includes(record.auth) && { auth: record.auth as LiveAuthMode }),
    ...(held && {
      credentials: {
        apiKey: held.api_key === true,
        ...(typeof held.nous === 'boolean' && { nous: held.nous }),
        subscription: held.subscription === true
      }
    }),
    ...((record.nous_login === 'ready' || record.nous_login === 'refresh') && { nousLogin: record.nous_login }),
    available: Boolean(record.available),
    model: typeof record.model === 'string' ? record.model : '',
    reason: typeof record.reason === 'string' ? record.reason : null,
    source: typeof record.source === 'string' ? record.source : null,
    voice: typeof record.voice === 'string' ? record.voice : ''
  }
}

function parseMode(raw: unknown): VoiceChatMode {
  return raw === 'auto' || isLiveEngineMode(raw) ? raw : 'chained'
}

/** The status route's answer, parsed where it enters. An older backend sends only
 *  `mode`/`available` for GPT-Live: that row is synthesized so the menu still offers it. */
export function parseVoiceLiveStatus(response: Record<string, unknown>): VoiceLiveStatus {
  const resolved = parseMode(response.mode)
  const mode = resolved === 'auto' ? 'chained' : resolved
  const rawEngines = response.engines && typeof response.engines === 'object' ? response.engines : {}
  const engines: VoiceLiveStatus['engines'] = {}

  for (const engine of LIVE_ENGINE_MODES) {
    const parsed = parseEngineStatus((rawEngines as Record<string, unknown>)[engine])

    if (parsed) {
      engines[engine] = parsed
    }
  }

  const top = parseEngineStatus(response) ?? { available: false, model: '', reason: null, source: null, voice: '' }

  if (!response.engines) {
    engines['gpt-live'] = top
  }

  return {
    ...top,
    engines,
    greeting: response.greeting === true,
    mode,
    selected: response.selected === undefined ? mode : parseMode(response.selected)
  }
}

/** The talked-to profile's status, or `scope`'s (a Settings page editing another agent). */
export async function fetchVoiceLiveStatus(scope?: ProfileScope): Promise<null | VoiceLiveStatus> {
  try {
    const response = await hermesApi<{ ok: boolean } & Record<string, unknown>>({
      ...(scope === undefined ? profileScoped() : capabilityScoped(scope)),
      path: '/api/audio/voice-live/status'
    })

    return response?.ok ? parseVoiceLiveStatus(response) : null
  } catch {
    // Older backend without the endpoint → chained.
    return null
  }
}

export function toLiveHistory(
  turns: Array<{ role: 'assistant' | 'user'; text: string }>,
  maxMessages = 24,
  maxChars = 6_000
): LiveHistoryMessage[] {
  const out: LiveHistoryMessage[] = []
  let budget = maxChars

  for (const turn of [...turns].reverse()) {
    const text = turn.text.replace(/\s+/g, ' ').trim().slice(0, 1_200)

    if (!text) {
      continue
    }

    if (out.length >= maxMessages || budget - text.length < 0) {
      break
    }

    budget -= text.length
    out.unshift({
      content: [{ text, type: turn.role === 'assistant' ? 'output_text' : 'input_text' }],
      role: turn.role,
      type: 'message'
    })
  }

  return out
}
