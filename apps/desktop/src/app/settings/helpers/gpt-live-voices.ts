import { asText } from '@/lib/text'
import type { LiveCredentialKind } from '@/lib/voice-live'

import { ENUM_OPTIONS } from '../constants'

export const GPT_LIVE_VOICE_KEY = 'voice.gpt_live.voice'

// Mirrors speech/voice/live.py::CHATGPT_LIVE_VOICES.
const CHATGPT_LIVE_VOICES = ['sol', 'arbor', 'breeze', 'cove', 'ember', 'juniper', 'maple', 'spruce', 'vale']

/** GPT-Live has one voice catalog per route, and a ChatGPT sign-in call drops voices outside its own. `route` is
 *  the credential the next call runs on, or the `voice.gpt_live.auth` preference where that is not known: `auto`
 *  can land on either route, so it offers both, the sign-in's (tried first) leading. */
export function gptLiveVoices(route: unknown): string[] {
  const auth = asText(route).trim().toLowerCase().replace(/-/g, '_')
  const apiVoices = ENUM_OPTIONS[GPT_LIVE_VOICE_KEY]!

  if (auth === 'subscription') {
    return CHATGPT_LIVE_VOICES
  }

  return auth === 'api_key' || auth === 'nous' ? apiVoices : [...CHATGPT_LIVE_VOICES, ...apiVoices]
}

/** A ChatGPT sign-in call cannot use the saved voice and takes ChatGPT's own default. */
export function gptLiveVoiceIgnored(key: string, voice: unknown, route?: LiveCredentialKind | null): boolean {
  const name = asText(voice).trim().toLowerCase()

  return key === GPT_LIVE_VOICE_KEY && route === 'subscription' && name !== '' && !CHATGPT_LIVE_VOICES.includes(name)
}
