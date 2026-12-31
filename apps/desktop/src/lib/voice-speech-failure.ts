import type { ResolvedOwner } from '@/api/client'
import { $voiceSpeechFailure, type VoiceSpeechFailure } from '@/store/voice-speech-failure'

import { TtsProviderError } from './voice-client-direct'

// Provider names as they appear in a relayed error message → the name the notice shows.
const PROVIDER_NAMES: ReadonlyArray<readonly [RegExp, string]> = [
  [/elevenlabs/i, 'ElevenLabs'],
  [/openai/i, 'OpenAI'],
  [/deepinfra/i, 'DeepInfra'],
  [/\bxai\b|grok/i, 'xAI'],
  [/gemini|google/i, 'Gemini'],
  [/minimax/i, 'MiniMax'],
  [/mistral/i, 'Mistral'],
  [/\bedge\b/i, 'Edge']
]

const KEY_REJECTED_RE =
  /\b(?:401|403)\b|invalid[_ ]api[_ ]key|incorrect api key|unauthori[sz]ed|invalid[_ ]?key|api key (?:is )?(?:invalid|missing)/i

const logged = new Set<string>()

function providerName(error: unknown, message: string): null | string {
  if (error instanceof TtsProviderError) {
    return PROVIDER_NAMES.find(([pattern]) => pattern.test(error.provider))?.[1] ?? error.provider
  }

  return PROVIDER_NAMES.find(([pattern]) => pattern.test(message))?.[1] ?? null
}

export function classifySpeechFailure(error: unknown): VoiceSpeechFailure {
  const detail = error instanceof Error ? error.message : String(error ?? '')

  const keyRejected =
    error instanceof TtsProviderError ? error.status === 401 || error.status === 403 : KEY_REJECTED_RE.test(detail)

  return { detail, provider: providerName(error, detail), reason: keyRejected ? 'key' : 'other' }
}

/**
 * A TTS rung failed during a voice conversation: show it in the voice strip
 * (the reply stays as text) and log it once per distinct failure, so an
 * invalid key is never a silently unspoken conversation.
 */
export function reportVoiceSpeechFailure(error: unknown): void {
  const failure = classifySpeechFailure(error)
  const key = `${failure.provider}|${failure.reason}|${failure.detail}`

  $voiceSpeechFailure.set(failure)

  if (!logged.has(key)) {
    logged.add(key)
    // warn: the level desktop.log keeps for this prefix (electron/renderer-log.ts).
    console.warn(`[voice-tts] spoken reply failed (${failure.provider ?? 'tts'}, ${failure.reason}): ${failure.detail}`)
  }
}

/** The call's agent cannot speak at all (its TTS check failed): said once, at call start. */
export function reportVoiceSpeechUnavailable(owner: ResolvedOwner): void {
  $voiceSpeechFailure.set({ detail: 'text_to_speech unavailable', owner, provider: null, reason: 'unavailable' })
  console.warn('[voice-tts] this call cannot speak replies: the agent has no usable voice (TTS)')
}

export function clearVoiceSpeechFailure(): void {
  if ($voiceSpeechFailure.get()) {
    $voiceSpeechFailure.set(null)
  }
}
