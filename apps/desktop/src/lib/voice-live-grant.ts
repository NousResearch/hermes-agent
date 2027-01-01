import { type OwnerScope, ownerScoped } from '@/api/client'
import { hermesApi } from '@/hermes'

import type { LiveEngineMode, LiveHistoryMessage } from './voice-live'

/**
 * Session grants for the WebSocket live engines (Grok Voice, Gemini Live, ElevenLabs):
 * the short-lived token + server-built setup that `POST
 * /api/audio/voice-live/session` mints. Minting is the one network round trip
 * a call start waits on besides the vendor handshake, and it bills nothing, so
 * the composer prewarms it when the voice button shows or is hovered and the
 * call takes the ready grant. A grant is single-use and is dropped once it is
 * older than the vendor lets a fresh token open a session.
 *
 * GPT-Live has nothing to prewarm: its session is created from the call's own
 * WebRTC offer, and creating it starts billing.
 */

interface CachedGrant {
  historyKey: string
  mintedAt: number
  promise: Promise<Record<string, unknown>>
}

/** How long a minted grant may wait for its call (inside each vendor's own window). */
export const GRANT_TTL_MS: Partial<Record<LiveEngineMode, number>> = {
  // Gemini: newSessionExpireTime is 2 minutes after minting.
  'gemini-live': 90_000,
  // xAI and ElevenLabs: the client secret is minted for 300 s.
  'elevenlabs-live': 240_000,
  'grok-live': 240_000,
  // OpenRouter: the grant only carries the key and the built session (nothing expires upstream).
  'openrouter-live': 240_000
}

const cache = new Map<string, CachedGrant>()

function cacheKey(engine: LiveEngineMode, owner: null | OwnerScope): string {
  return `${engine}|${JSON.stringify(ownerScoped(owner ?? undefined))}`
}

// The grant bakes the history into the persona, so only the exact same history may reuse it:
// a shape summary collides across chats once their replies hit the history caps.
function historyKey(history: LiveHistoryMessage[]): string {
  return JSON.stringify(history)
}

let configRevision: null | string = null

/**
 * The `voice` config the grants were minted under (its persona, voice, model and greeting).
 * A different revision drops every cached grant, so a Settings edit applies to the next call.
 */
export function noteLiveGrantConfig(revision: string): void {
  if (revision !== configRevision) {
    configRevision = revision
    cache.clear()
  }
}

/** One mint, no cache. Throws with the backend's detail (no key, vendor refusal). */
export async function mintLiveGrant<T extends Record<string, unknown>>(
  engine: LiveEngineMode,
  owner: null | OwnerScope,
  body: Record<string, unknown>
): Promise<T> {
  const response = await hermesApi<{ detail?: string; ok?: boolean } & T>({
    ...ownerScoped(owner ?? undefined),
    body: { ...body, engine },
    method: 'POST',
    path: '/api/audio/voice-live/session',
    // Above the backend's whole-start budget (speech/voice/live_auth.py STARTUP_BUDGET_S, 40 s).
    timeoutMs: 45_000
  })

  if (!response?.ok) {
    throw new Error(response?.detail || `${engine} session creation failed`)
  }

  return response
}

/** Mint now so the next call on `engine` starts without waiting. Idempotent while a fresh grant waits. */
export function prewarmLiveGrant(
  engine: LiveEngineMode,
  owner: null | OwnerScope,
  history: LiveHistoryMessage[]
): void {
  const ttl = GRANT_TTL_MS[engine]

  if (!ttl) {
    return
  }

  const key = cacheKey(engine, owner)
  const cached = cache.get(key)
  const wanted = historyKey(history)

  if (cached && cached.historyKey === wanted && Date.now() - cached.mintedAt < ttl) {
    return
  }

  const promise = mintLiveGrant(engine, owner, history.length ? { history } : {})
  // A failed prewarm is not an error the user sees: the call mints again and reports that one.
  promise.catch(() => cache.get(key)?.promise === promise && cache.delete(key))
  cache.set(key, { historyKey: wanted, mintedAt: Date.now(), promise })
}

/** The prewarmed grant when it is fresh and was minted for this history, else a new mint. */
export async function takeLiveGrant<T extends Record<string, unknown>>(
  engine: LiveEngineMode,
  owner: null | OwnerScope,
  history: LiveHistoryMessage[]
): Promise<T> {
  const key = cacheKey(engine, owner)
  const cached = cache.get(key)
  cache.delete(key)
  const ttl = GRANT_TTL_MS[engine] ?? 0

  if (cached && cached.historyKey === historyKey(history) && Date.now() - cached.mintedAt < ttl) {
    try {
      return (await cached.promise) as T
    } catch {
      // Fall through to a fresh mint.
    }
  }

  return mintLiveGrant<T>(engine, owner, history.length ? { history } : {})
}

/** Drop every prewarmed grant (a config change invalidates their persona/voice). */
export function clearLiveGrants(): void {
  cache.clear()
}
