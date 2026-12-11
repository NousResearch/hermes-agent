import { profileScoped } from '@/api/client'
import { hermesApi } from '@/hermes'

/**
 * Live voice chat: the full-duplex voice frontend that DELEGATES to Hermes.
 *
 * `voice.voice_chat_mode: gemini-live` swaps the chained mic → STT → turn → TTS
 * loop for one Google Gemini Live native-audio model that listens and speaks
 * at the same time over a WebSocket and has no tools of its own. Whenever the
 * user asks for real work it calls a delegation tool (`ask_hermes`,
 * `steer_hermes`, `cancel_hermes`); the desktop turns that into an ordinary
 * Hermes turn on the open session (surface `voice-live`) and feeds the reply
 * back to the voice, which paraphrases it aloud. Hermes keeps every
 * capability — model choice, tools, memory, approvals.
 *
 * This module owns the shared surface only: the status probe (session
 * creation via the gateway — the Gemini key never reaches the renderer —
 * lives in `lib/gemini-live.ts`), transcript fragments, history seeding and
 * the command surface the conversation hook drives.
 */

export type VoiceChatMode = 'chained' | 'gemini-live'

export interface VoiceLiveProviderStatus {
  available: boolean
  reason: null | string
  model: string
  voice: string
}

export interface VoiceLiveStatus {
  mode: VoiceChatMode
  available: boolean
  reason: null | string
  model: string
  voice: string
  gemini_live?: VoiceLiveProviderStatus
}

export interface LiveHistoryMessage {
  type: 'message'
  role: 'assistant' | 'developer' | 'user'
  content: Array<{ type: 'input_text' | 'output_text'; text: string }>
}

export interface LiveTranscriptFragment {
  speaker: 'assistant' | 'user'
  text: string
  startMs: number
  endMs: number
}

export interface VoiceLiveDelegationOptions {
  request?: string
  action?: 'ask' | 'steer' | 'cancel'
}

export interface VoiceLiveTransport {
  readonly connected: boolean
  sessionId: null | string
  activeDelegationId: null | string
  start(history: LiveHistoryMessage[]): Promise<void>
  think(delegationId: null | string, content: string): void
  speak(delegationId: null | string, content: string): void
  instruct(content: string): void
  setMuted(muted: boolean): void
  close(): void
}

export interface VoiceLiveHandlers {
  /** Live voice model asked the backend (Hermes) for help. `context` is the recent
   *  transcript window, newest last; Gemini Live also passes the explicit
   *  request/action via `options`. */
  onDelegation: (delegationId: string, context: LiveTranscriptFragment[], options?: VoiceLiveDelegationOptions) => void
  /** Vendor-side error. `fatal` when the session is gone. */
  onError: (message: string, fatal: boolean) => void
  /** The session closed (or the transport dropped). */
  onClosed: (reason: string, usageSeconds: null | number) => void
  /** Transcript deltas, for captions / live UI. */
  onTranscript?: (fragment: LiveTranscriptFragment) => void
  /** Assistant audio output level hint: the remote track is speaking. */
  onSpeakingChange?: (speaking: boolean) => void
}

// Vendor cap: 500 tokens per append. ~4 chars/token, keep headroom.
const APPEND_CHAR_LIMIT = 1_400

function parseProviderStatus(raw: unknown): undefined | VoiceLiveProviderStatus {
  if (!raw || typeof raw !== 'object') {
    return undefined
  }

  const record = raw as Record<string, unknown>

  return {
    available: Boolean(record.available),
    model: typeof record.model === 'string' ? record.model : '',
    reason: typeof record.reason === 'string' ? record.reason : null,
    voice: typeof record.voice === 'string' ? record.voice : ''
  }
}

export async function fetchVoiceLiveStatus(): Promise<null | VoiceLiveStatus> {
  try {
    const response = await hermesApi<{ ok: boolean } & VoiceLiveStatus>({
      ...profileScoped(),
      path: '/api/audio/voice-live/status'
    })

    if (!response?.ok) {
      return null
    }

    const mode: VoiceChatMode = response.mode === 'gemini-live' ? 'gemini-live' : 'chained'
    const geminiLive = parseProviderStatus(response.gemini_live)

    return {
      available: Boolean(response.available),
      mode,
      model: response.model,
      reason: response.reason ?? null,
      voice: response.voice,
      ...(geminiLive ? { gemini_live: geminiLive } : {})
    }
  } catch {
    // Older backend without the endpoint → chained.
    return null
  }
}

/** Split a reply into append-sized chunks on sentence boundaries. */
export function chunkForCommentary(text: string, limit = APPEND_CHAR_LIMIT): string[] {
  const clean = text.replace(/\s+/g, ' ').trim()

  if (!clean) {
    return []
  }

  if (clean.length <= limit) {
    return [clean]
  }

  const chunks: string[] = []
  let current = ''

  for (const sentence of clean.split(/(?<=[.!?])\s+/)) {
    if (sentence.length > limit) {
      if (current) {
        chunks.push(current)
        current = ''
      }

      for (let index = 0; index < sentence.length; index += limit) {
        chunks.push(sentence.slice(index, index + limit))
      }

      continue
    }

    const candidate = current ? `${current} ${sentence}` : sentence

    if (candidate.length > limit) {
      chunks.push(current)
      current = sentence
    } else {
      current = candidate
    }
  }

  if (current) {
    chunks.push(current)
  }

  return chunks
}

/** Seed history for a new Live session from the chat transcript (text turns only). */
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
