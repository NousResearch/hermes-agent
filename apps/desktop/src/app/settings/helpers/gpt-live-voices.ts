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

/** Which credential the next call runs on when it cannot use the saved voice and takes that route's default, else
 *  null. API and Nous calls take any other name as a custom voice. */
export function gptLiveVoiceIgnoredOn(
  key: string,
  voice: unknown,
  route?: LiveCredentialKind | null
): LiveCredentialKind | null {
  const name = asText(voice).trim().toLowerCase()

  if (key !== GPT_LIVE_VOICE_KEY || !route || !name) {
    return null
  }

  return CHATGPT_LIVE_VOICES.includes(name) === (route === 'subscription') ? null : route
}
