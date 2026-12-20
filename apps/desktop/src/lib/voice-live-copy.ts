import type { Translations } from '@/i18n'

import {
  type BuiltinLiveMode,
  isLiveEngineMode,
  isPluginLiveMode,
  LIVE_ENGINE_SIGN_IN,
  LIVE_ENGINE_VENDOR,
  type LiveAuthFallback,
  type LiveEngineMode,
  type PluginLiveMode,
  type VoiceChatMode
} from './voice-live'

type ComposerCopy = Translations['composer']

/** Each engine's menu row, short name and missing-key hint (the composer menu and Voice settings). */
export const ENGINE_COPY: Record<
  BuiltinLiveMode,
  (c: ComposerCopy) => { label: string; needsKey: string; short: string }
> = {
  'elevenlabs-live': c => ({
    label: c.voiceEngineElevenLabsLive,
    needsKey: c.voiceEngineElevenLabsLiveNeedsKey,
    short: c.voiceEngineElevenLabsLiveShort
  }),
  'gemini-live': c => ({
    label: c.voiceEngineGeminiLive,
    needsKey: c.voiceEngineGeminiLiveNeedsKey,
    short: c.voiceEngineGeminiLiveShort
  }),
  'gpt-live': c => ({ label: c.voiceEngineLive, needsKey: c.voiceEngineLiveNeedsKey, short: c.voiceEngineLiveShort }),
  'grok-live': c => ({
    label: c.voiceEngineGrokLive,
    needsKey: c.voiceEngineGrokLiveNeedsKey,
    short: c.voiceEngineGrokLiveShort
  })
}

/** A plugin ID is also its user-visible identity. Never accept markup or key actions from a provider. */
export function pluginVoiceName(mode: PluginLiveMode): string {
  return mode
    .slice(7)
    .replace(/[-_]/g, ' ')
    .replace(/\b[a-z]/g, letter => letter.toUpperCase())
}

export function engineShortName(c: ComposerCopy, mode: Exclude<VoiceChatMode, 'auto'>): string {
  if (isPluginLiveMode(mode)) {
    return pluginVoiceName(mode)
  }

  return isLiveEngineMode(mode) ? ENGINE_COPY[mode](c).short : c.voiceEngineChainedShort
}

/** The one-time notice for a call Auto moved off a credential that could not take it (`auth_fallback`):
 *  onto the user's Nous credits, or from the plan onto the API key. Null on an engine without a sign-in. */
export function authFallbackNotice(t: Translations, fallback: LiveAuthFallback, mode: LiveEngineMode): string | null {
  const signIn = LIVE_ENGINE_SIGN_IN[mode]

  if (!signIn || isPluginLiveMode(mode)) {
    return null
  }

  const copy = t.notifications.voice
  const engine = engineShortName(t.composer, mode)
  const vendor = LIVE_ENGINE_VENDOR[mode]

  if (fallback.to === 'nous') {
    return copy.authFallbackToNous(engine, signIn.plan, vendor, fallback.from === 'api_key')
  }

  return (fallback.reason === 'quota' ? copy.authFallbackQuota : copy.authFallbackRefused)(engine, signIn.plan, vendor)
}
